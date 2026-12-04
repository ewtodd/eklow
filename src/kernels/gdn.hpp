// Gated DeltaNet layers' serving kernels (Qwen 4 35B-A3B, llama.cpp's `qwen4exp`, whose DeltaNet layers are Qwen3.6's but for the output gate: sigmoid, not silu; first written for Qwen3.6-35B-A3B and removed in 9548266): everything
// between the input matmuls and ssm_out, for a step that holds tokens of several slots (sequences), each slot's tokens
// contiguous and in order, as the engine's steps are: prefill chunks, single decode tokens, DFlash verify blocks.
//
// One token t of one slot, per layer, from x = attn_qkv . h [8192], z = attn_gate . h [4096], a = ssm_alpha . h [32],
// b = ssm_beta . h [32] (the engine's matmuls):
//   c = silu(conv4(x)) per channel over x at t-3..t (earlier rows from the slot's conv state);
//   q, k = l2_norm of c's first two 2048 slices as 16 heads of 128 (x / sqrt(sum x^2 + eps)); v = the rest, 32 heads of
//   128. The GGUF stores V heads tiled: value head h reads key head h % 16;
//   g = ssm_a * softplus(a + dt_bias), beta = sigmoid(b); per value head, state S (128 x 128, fp32), q scaled by 1/sqrt(128):
//     S *= exp(g); kv = S^T k; d = beta (v - kv); S += k d^T; o = S^T q;
//   y = rmsnorm(o_h) * norm_w * sigmoid(z_h) (Qwen 4; Qwen3.6 had silu), into the activations ssm_out's matmul takes.
// Two forms do it. For steps of at most kFusedMaxTokens new tokens a slot (decode, verify blocks) one kernel, step_fused: a
// work-group per (slot, value head) with the intermediates in shared local memory. For longer ones three: prepare (conv,
// silu, l2 norm, g, beta), scan (the recurrence, a thread holding two columns of a head's state in registers and walking the
// slot's tokens) and gated_norm (the norm, sigmoid gate and quantization). step() picks.
//
// Speculative rollback without a state copy: each slot's step carries `accept` and `commit` counts (SlotStep).
// A verify block of B tokens runs with commit 0: its outputs come from the committed state walked through B tokens in
// registers, nothing is written back to the state, and the tokens' post-conv inputs (q, k, v, exp(g), beta) and raw
// pre-conv rows are saved in the slot's *pending* buffer. The slot's next step says how many of them were accepted:
// the scan replays those onto the committed state first (the same code on the same saved values, so the result is
// bit-identical to having run only those tokens), the conv state advances through them the same way, and the rest are
// dropped. A step may also leave only its last tokens pending (commit < n), e.g. to commit a prefix and verify the rest.
// Plain prefill and decode commit everything. Bit-identity holds within a form: the fused and split kernels round alike to
// a few ulp but are different programs, so a slot that alternates between them is not bit-reproducible across histories.
//
// Layouts (this file's own; all fp32):
//   ssm state per (slot, layer): [32 value heads][128 value index][128 key index], so a column's 128 rows are contiguous;
//   conv state per (slot, layer): [32 value heads][3][384]: the last three pre-conv rows of x, oldest first (zeros at a
//   sequence's start), for the 384 channels the head reads: its key head's q (128) and k (128) and its own v (128). Heads h
//   and h + 16 share their key head, so those 256 channels are kept twice, which lets a work-group own everything it reads
//   and writes (the fused kernel needs that);
//   pending per (slot, layer): inputs [32 heads][max_pending][384] (q | k | v, post-conv, q already scaled) and raw x rows
//   [32][max_pending][384] in the same channel order, and [max_pending][64] (exp(g)[32] | beta[32]).
// A slot's states for all layers are contiguous (one copy each to and from the host for a snapshot).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

#include "kernels/xmx.hpp"

namespace eklow::gdn {

constexpr int kKeyHeads = 16, kValueHeads = 32, kHead = 128, kConvTaps = 4;
constexpr int kQk = kKeyHeads * kHead;       // 2048: q's (and k's) width
constexpr int kInner = kValueHeads * kHead;  // 4096: v's, o's, z's and y's width
constexpr int kChannels = 2 * kQk + kInner;  // 8192: x's width
constexpr int kMaxPendingLimit = 16;         // most tokens a slot may leave pending
constexpr int kHeadChannels = 3 * kHead;    // 384: the channels one value head reads (q, k of its key head, its v)
constexpr int kFusedMaxTokens = 16;        // most new tokens a slot may have in a step for the fused kernel

// One slot's part of a step; device arrays of these (the layout is what the kernels read).
struct SlotStep {
  int32_t slot;    // which slot's state
  int32_t tok0;    // first row of its tokens in the step's arrays
  int32_t n;       // new tokens
  int32_t accept;  // of the tokens left pending by its previous step, how many were accepted (0..pending)
  int32_t commit;  // of the n new tokens, how many are written to the state (0..n); the rest stay pending
  int32_t shift;   // set by make_plan: the accepted pending tokens of the slots up to and including this one (see Scratch)
  int32_t pad[2];
};

// What the host must remember per slot: how many tokens its last step left pending. next() builds the SlotStep for its
// next step: `accept` of the pending ones (all of them when negative), `n` new tokens at row tok0, `commit` of them
// (all when negative), and updates `pending`. Throws when the counts do not fit.
struct SlotBook {
  int32_t pending = 0;
  SlotStep next(int32_t slot, int32_t tok0, int32_t n, int32_t accept = -1, int32_t commit = -1, int32_t max_pending = kMaxPendingLimit);
};

// A step's slots, on the card and the host. n_tokens is the sum of the slots' n, n_rows that plus their accepted pending tokens.
// The slots must be listed in the order of their tokens (tok0 ascending, ranges disjoint).
struct Plan {
  const SlotStep* dev = nullptr;
  int32_t n_slots = 0, n_tokens = 0, n_rows = 0, max_n = 0;
  bool plain = true;  // every slot has accept 0 and commit n (plain prefill and decode): the chunkwise scan applies
};
// Uploads (to a device allocation that free_plan frees) / frees.
Plan make_plan(sycl::queue& q, const std::vector<SlotStep>& slots);
void free_plan(sycl::queue& q, Plan& p);

// The recurrent state of `n_slots` slots over `n_layers` layers.
struct Cache {
  int32_t n_layers = 0, n_slots = 0, max_pending = 0;
  float* ssm = nullptr;      // [slot][layer][32][128][128]
  float* conv = nullptr;     // [slot][layer][32][3][384]
  float* pend_in = nullptr;  // [slot][layer][32][max_pending][384]
  float* pend_gb = nullptr;  // [slot][layer][max_pending][64]
  float* pend_x = nullptr;   // [slot][layer][32][max_pending][384]
  int64_t ssm_floats_per_layer() const { return int64_t(kValueHeads) * kHead * kHead; }
  int64_t conv_floats_per_layer() const { return int64_t(kValueHeads) * 3 * kHeadChannels; }
  // One slot's committed state, all layers: the snapshot's two pieces.
  int64_t ssm_bytes() const { return int64_t(n_layers) * ssm_floats_per_layer() * 4; }
  int64_t conv_bytes() const { return int64_t(n_layers) * conv_floats_per_layer() * 4; }
  int64_t snapshot_bytes() const { return ssm_bytes() + conv_bytes(); }
};
Cache alloc_cache(sycl::queue& q, int n_layers, int n_slots, int max_pending);
void free_cache(sycl::queue& q, Cache& c);
// Zeroes a slot's state (the start of a sequence); only enqueues. Pending contents need no reset.
void reset_slot(sycl::queue& q, const Cache& c, int slot);
// A slot's committed state to / from host memory (snapshot_bytes bytes: ssm then conv; pinned memory copies fastest).
// The slot must have nothing pending that is still to be accepted (step it with n = 0 and accept = pending first).
// Enqueued; returns the event, and the host buffer must stay put until it completes.
sycl::event snapshot_to_host(sycl::queue& q, const Cache& c, int slot, void* host);
sycl::event restore_from_host(sycl::queue& q, const Cache& c, int slot, const void* host);

// ssm_conv1d as llama.cpp stores it (raw: [8192][4], the 4 taps of each channel) into the layout the kernels read; a new
// device allocation, freed with sycl::free. Waits.
float* repack_conv_w(sycl::queue& q, const float* raw);

struct Weights {
  const float* conv_w;   // from repack_conv_w: [64 groups of 128 channels][4 taps][128], tap 3 on the newest row
  const float* ssm_a;    // [32], -exp(A_log)
  const float* dt_bias;  // [32]
  const float* norm_w;   // [128]: ssm_norm
  float eps;             // the norms' epsilon
};

// Chunkwise scan (gdn_chunk.cpp): chunks of 64 tokens, the intra-chunk work on the matrix units. A prefill step's scan runs in
// rounds of kChunkEntries chunks (all slots together), each a prep kernel (the UT transform and the operand tiles, parallel
// over chunks) and a scan kernel (the state carried chunk to chunk, a thread per head and 8 value rows).
constexpr int kChunkTokens = 64;
constexpr int kChunkEntries = 16;           // chunks a round holds
constexpr int kChunkMinTokens = 128;        // the shortest slot step (its longest slot) that uses the chunkwise form
constexpr int64_t kChunkRecHalves = 36864;  // fp16 operands of one (chunk, head)

// Per-step buffers shared by all layers (every kernel of a layer runs before the next layer's). Their rows are the step's tokens
// with each slot's accepted pending tokens in front of its own (prepare copies their saved inputs there), so that the scan walks
// one run of rows: slot s's token j is row tok0 + shift + j, preceded by its `accept` replayed ones. Plan::n_rows rows are needed.
struct Scratch {
  int64_t max_rows = 0;  // the rows allocated
  float* in = nullptr;  // [n_rows][8192]: q | k | v after conv, silu, l2 norm (q scaled)
  float* gb = nullptr;  // [n_rows][64]: exp(g) | beta
  float* o = nullptr;   // [n_rows][4096]: the scan's output
  // The chunkwise scan's operands (gdn_chunk.cpp); null for scratch of fewer than kChunkMinTokens rows.
  sycl::half* rec = nullptr;  // [kChunkEntries][32 heads][kChunkRecHalves]
  float* glast = nullptr;     // [kChunkEntries][32]: exp of a chunk's total log decay
};
Scratch alloc_scratch(sycl::queue& q, int64_t max_rows);
void free_scratch(sycl::queue& q, Scratch& s);

// A layer's inputs for the step: x [t][ldx], z [t][ldz], a and b [t][lda], [t][ldb] (row t = step row, tok0 + j).
struct Inputs {
  const float *x, *z, *a, *b;
  int64_t ldx = kChannels, ldz = kInner, lda = kValueHeads, ldb = kValueHeads;
};

// The kernels, one layer. They only enqueue (the queue must be in order) and return the kernel's event, for timing.
sycl::event prepare(sycl::queue& q, const Weights& w, const Cache& c, int layer, const Plan& p, const Inputs& in, const Scratch& s);
// The recurrence: the sequential kernel, or with EKLOW_GDN_SCAN=chunk (a plain step of kChunkMinTokens+ tokens a slot) the chunkwise kernels (DECISIONS 2026-12-05: slower so far).
sycl::event scan(sycl::queue& q, const Cache& c, int layer, const Plan& p, const Scratch& s);
sycl::event scan_seq(sycl::queue& q, const Cache& c, int layer, const Plan& p, const Scratch& s);
sycl::event scan_chunked(sycl::queue& q, const Cache& c, int layer, const Plan& p, const Scratch& s, int stages = 3);  // stages: 1 prep, 2 scan (bench)
bool chunked_ok(const Plan& p, const Scratch& s);
// y = rmsnorm(o_h) * norm_w * sigmoid(z_h) into `out` (set_rows(out, n_tokens, 4096): int8 up to xmx::kFp16Rows rows, fp16
// above), and the tokens left pending saved into the pending buffers.
sycl::event gated_norm(sycl::queue& q, const Weights& w, const Cache& c, int layer, const Plan& p, const Inputs& in, const Scratch& s,
                xmx::Activations& out);
// One kernel for a step whose slots each have at most kFusedMaxTokens new tokens (decode, verify blocks): a work-group per
// (slot, value head) does the convolution, the scan and the gated norm with the intermediates in shared local memory, writing
// `out` and the state. Needs no Scratch. `debug_o`, when given, receives o ([tokens][4096], as
// Scratch::o would hold it) for tests.
sycl::event step_fused(sycl::queue& q, const Weights& w, const Cache& c, int layer, const Plan& p, const Inputs& in,
                       xmx::Activations& out, float* debug_o = nullptr);

// A whole layer: the fused kernel when the step allows it (and `path` is not Split), else the three above.
enum class Path { Auto, Split, Fused };
sycl::event step(sycl::queue& q, const Weights& w, const Cache& c, int layer, const Plan& p, const Inputs& in, const Scratch& s,
                 xmx::Activations& out, Path path = Path::Auto);

}  // namespace eklow::gdn
