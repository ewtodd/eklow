// The serving forward pass of Qwen 4 35B-A3B (llama.cpp's qwen4exp, DECISIONS 2026-12-03) on the A770M from unsloth's UD-Q4_K_M as it
// is (a split GGUF, model::GgufSet): the model's computation is model/qwen4.hpp's reference forward, with the serving kernels. Per
// layer, over four residual streams (hyper-connections):
//   [layer 1: the n-gram embedding's rows added to the streams]
//   cur, inject = hc_mix(x);  block = Gated DeltaNet(cur) or QSA attention(cur);  x += block * 2 sigmoid(inject)   (per stream)
//   cur, inject = hc_mix(x);  ffn = MoE(cur) + shared expert;                      x += ffn * 2 sigmoid(inject)
// and at the end logits = output(hc_mix_head(x)).
//
// What is this file's (the Qwen3.6 engine's, from 9548266^, on today's main): the dense matrices on the matrix units in their
// formats (Q8_0 as Q8_0I, int8 activations up to 32 rows, fp16 above), the Gated DeltaNet layers through gdn::step (a recurrent
// state a slot), the attention layers' projections, norms and rope (qwenk::attn_heads), the experts through moe::ffn (the hot ones on
// the card, placed by a routing profile), the cold ones on the CPU (cpu::experts_ffn_pairs), the shared expert, the router and the
// head. What is not: hyper-connections (hc_mix, hc_combine, the head's mix), the n-gram embedding (ple) and the QSA attention (the
// indexer, the selection, the K/V in host memory with a card cache, the sparse attention), which another worker writes as kernels
// (branch qwen4/kernels, src/kernels/hc.*, qsa.*, ple.*): they come in through `Extras`, whose default fails loudly.
//
// A step is a list of chunks, one per sequence slot (a prefill chunk or decode tokens); each slot's positions continue where its
// previous step left off. Logits come back for the last `logits_rows` tokens of each chunk.
//
// Checks against llama.cpp's dumps (tools/engine_run_qwen4): a `Teacher` replaces what a stage computed by the dump's tensor
// (hc_mixed-L, hc_inject-L, hc_combine-L, attn_output-L and l_last-L, with "#1" after the name for the FFN's of a layer, as
// the oracle numbers the repeats), so that every module can be checked on llama.cpp's own inputs, with or without the Extras.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu/expert.hpp"
#include "kernels/gdn.hpp"
#include "kernels/hc.hpp"
#include "kernels/moe.hpp"
#include "kernels/xmx.hpp"
#include "model/dump.hpp"
#include "model/image_rows.hpp"
#include "model/qwen4.hpp"
#include "rt/copy_engine.hpp"

namespace eklow::engine::qwen4 {

struct Config {
  int n_slots = 2;
  int64_t max_ctx = 262144;  // positions a slot may hold (the K/V pool is the Extras')
  int64_t max_batch = 2048;  // tokens per step
  int64_t max_chunk = 2048;  // tokens per chunk
  // A step of one chunk of up to this many tokens (no images, no dumps) runs layer-major in sub-batches of max_batch rows: each layer over every sub-batch before the next,
  // so that a layer's cold set is staged once for the whole chunk (DECISIONS 2026-12-04, qwen4/opt-prefill). 0: max_batch (off). The streams of all its rows live on the card.
  int64_t max_group = 0;
  // The staging regions as a dynamic expert cache while decoding (DECISIONS 2026-12-04, qwen4/opt-prefill): extra card slots per layer, filled by swaps (every cache_every counted
  // decode steps, up to cache_swaps experts a layer: the likeliest non-resident in place of the least likely resident, by pick counts decayed by cache_decay a step plus the
  // profile as a prior); a long prefill empties the cache first. EKLOW_EXPERT_CACHE=0/1 overrides.
  bool expert_cache = false;
  bool expert_cache_static = false;  // with expert_cache: the extra slots hold a fixed set (the profile's next candidates), refilled after every prefill that emptied them, and never swapped (deterministic decode)
  int cache_every = 4, cache_swaps = 2;
  double cache_decay = 0.999;
  int64_t max_logits = 64;   // logits rows per step
  // The routing profile (JSON {"decode": [layer][expert] counts}); empty: every layer's first experts by id, evenly, as many as
  // fit. Experts_per_layer >= 0 (without a profile) puts that many of each layer on the card (-1: as many as fit).
  std::string expert_profile;
  int64_t experts_per_layer = -1;
  uint64_t card_margin_bytes = uint64_t(1) << 30;  // free card memory left after the experts
  uint64_t card_reserve_bytes = 0;                 // and what is loaded after the engine (the Extras' K/V cache, side models)
  int cpu_threads = 8;                             // the cold experts' pool, the calling thread included
  int max_pending = 16;                            // DeltaNet tokens a slot may leave pending (verify blocks)
  bool mtp = false;                                // the MTP block (blk.<n_layer>, llama.cpp's nextn layer) as a draft: needs Extras built with it (DECISIONS 2026-12-04)
  int64_t mtp_vocab = 0;                           // the MTP draft's head over the first this many token ids (0: all)
};

// Thrown by step() before it changes anything, and by restore(), when the K/V pool (or a slot's context) cannot hold the rows: the request
// ends with `length`, as Inkling's pool does.
struct PoolFull : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Chunk {
  int slot;
  int64_t start_pos;  // position of tokens[0]
  std::vector<int32_t> tokens;
  int64_t logits_rows = 1;
  // A verify block (speculative decoding): tokens[0] is the anchor (the last accepted token, not yet run), the rest are drafted. Ask for
  // logits_rows = tokens.size() to get each row's. The rows' DeltaNet updates stay pending (at most Config::max_pending rows) and the slot may
  // not step again until Engine::accept(slot, a) says how many of the rows stay; the K/V, indexer and n-gram state of the others go.
  bool verify = false;
  // Images (Qwen3-VL's family: model/image_rows.hpp, DECISIONS "Qwen 4 images"). Spans of `tokens` whose input rows are given (host fp32
  // [n][n_embd], unscaled) in place of embedding lookups; the tokens of a span are the image pad (248056), which is what the n-gram embedding
  // hashes for them as llama.cpp does. The spans are in order, never split by a chunk, and an image takes max(nx, ny) positions of the text
  // for its nx * ny rows: the rotary positions are (t, row, column) = (p, p + i / nx, p + i % nx) from its first, the text after it continues at
  // p + max(nx, ny). rope_delta is the slot's sequence index minus its rotary position at start_pos (0 until an image has passed; the caller
  // adds each image's n - max(nx, ny) as `model::mrope_positions` returns it for the chunk). K/V cells and the attention mask stay by the
  // sequence index start_pos + i.
  std::vector<model::ImageRows> images = {};
  // -1 (the default): the slot's own, which the engine tracks across steps (Engine::rope_delta, carried by snapshots); the vision driver passes its own.
  int64_t rope_delta = -1;
};

// A step's rows, chunk after chunk, for the Extras.
struct Rows {
  int64_t n = 0;
  std::vector<int32_t> token, slot;  // per row, host
  std::vector<int64_t> pos;          // per row: position in its slot's sequence (the K/V cell)
  std::vector<int32_t> rpos;         // [3][n]: the rotary positions (time, row, column; all equal for text), model::mrope_positions
  struct Span {
    int slot;
    int64_t row0, n, start_pos;
    bool verify = false;
  };
  std::vector<Span> chunks;
  const int32_t* slot_dev = nullptr;  // the same on the card (pos as int32)
  const int32_t* pos_dev = nullptr;
  const int32_t* rpos_dev = nullptr;  // rpos on the card, [3][n]
};

// What Qwen 4 adds to Qwen3.6's family. Every method only enqueues on the in-order queue the engine runs on.
class Extras {
 public:
  virtual ~Extras() = default;
  // Layer `layer`'s n-gram embedding added to the streams x [n][hc][n_embd] (llama.cpp's build_ple), for the layers the GGUF lists
  // (ple.layers). The Extras read the token history (Rows::token, and the slot's earlier tokens for the hash and the convolution).
  virtual void ple(sycl::queue& q, int layer, const Rows& rows, float* x) = 0;
  // The hyper-connection mixer of layer `layer`'s attention (ffn false) or FFN (true): cur [n][n_embd] = mean over streams of
  // rmsnorm(x_s) sigmoid(gate_s), inject [n][hc] (llama.cpp's hc_mixed-L, hc_inject-L).
  virtual void hc_mix(sycl::queue& q, int layer, bool ffn, const float* x, int64_t n, float* cur, float* inject) = 0;
  // x[t][s][:] += block[t][:] * 2 sigmoid(inject[t][s]).
  virtual void hc_combine(sycl::queue& q, const float* block, const float* inject, int64_t n, float* x) = 0;
  // Decode-sized steps (qwen4/opt-decode): the previous block's combine folded into the next mix. hc_mix_fused writes
  // x_out = x_in + block * 2 sigmoid(inject_prev) (x_out another buffer than x_in) and mixes it, in two launches in place of three;
  // hc_combine_to is the combine alone into another buffer. Off (hc_fused false) for Extras without them.
  virtual bool hc_fused() const { return false; }
  virtual void hc_mix_fused(sycl::queue& q, int layer, bool ffn, const float* x_in, float* x_out, const float* block, const float* inject_prev, int64_t n, float* cur,
                            float* inject) {
    (void)q, (void)layer, (void)ffn, (void)x_in, (void)x_out, (void)block, (void)inject_prev, (void)n, (void)cur, (void)inject;
    throw std::runtime_error("qwen4 extras: no fused mix");
  }
  virtual void hc_combine_to(sycl::queue& q, const float* x_in, const float* block, const float* inject, int64_t n, float* x_out) {
    (void)q, (void)x_in, (void)block, (void)inject, (void)n, (void)x_out;
    throw std::runtime_error("qwen4 extras: no combine into another buffer");
  }
  // The output's mix (llama.cpp's result_norm): cur [n][n_embd] from the streams of the n rows given.
  virtual void hc_head(sycl::queue& q, const float* x, int64_t n, float* cur) = 0;
  // A QSA attention layer's whole attention from the raw projections (QSA owns the heads: its prep norms and rotates q and k): qkv [n][9216] =
  // per row [q | gate] x 16 heads (8192), k (512), v (512) as the stacked attn_q|attn_k|attn_v matmul wrote them, and the layer's input `cur`
  // [n][n_embd] (the indexer's projections). Stores the K/V of the rows' positions (the slots' pools) and writes att [n][16][256]: the
  // attention over the picked cells times sigmoid(gate), ready for the output projection.
  virtual void attention(sycl::queue& q, int layer, const Rows& rows, const float* cur, const float* qkv, float* att) = 0;
  // A slot's sequence ended (or restarts at position 0): its K/V and histories go.
  virtual void release(int slot) { (void)slot; }

  // ---- slots on one pool, snapshots, rollback (Q3). The defaults are for Extras that keep nothing a slot owns.
  // Called by Engine::step before anything else with the step's chunks: makes room for them (the pages of the K/V pool) or throws PoolFull
  // having changed nothing.
  virtual void reserve(const std::vector<Rows::Span>& chunks) { (void)chunks; }
  // Positions the pool can still take (all slots' and snapshots' pages counted), INT64_MAX when there is no pool.
  virtual int64_t free_positions() const { return INT64_MAX; }
  // A slot's state at position `pos` (= its length): kept in host memory, or shared pool pages the state holds a reference to.
  // restore() puts it into any slot (releasing what the slot held); the object's destructor lets go of what it holds.
  struct State {
    virtual ~State() = default;
    virtual uint64_t host_bytes() const = 0;  // the copies it holds (shared pool pages are not counted)
  };
  virtual std::unique_ptr<State> snapshot(int slot, int64_t pos) { (void)slot, (void)pos; return nullptr; }
  virtual void restore(int slot, const State* s, int64_t pos) { (void)slot, (void)s, (void)pos; }
  // Positions >= `pos` of the slot are forgotten (a verify's rejected rows, after Engine::accept): K/V, indexer, n-gram state. Only the
  // rows of the slot's last verify block (and a few before it) may be dropped this way; anything earlier is a restore().
  virtual void truncate(int slot, int64_t pos) { (void)slot, (void)pos; }
  // ---- the MTP layer (DECISIONS 2026-12-04, qwen4/mtp): layer index n_layer, its own K/V in the same pool's pages and its own hyper-connection head.
  // The MTP block's output mix: cur [n][n_embd] from the streams of n rows (llama.cpp's nextn.hc_head_*).
  virtual void hc_head_mtp(sycl::queue& q, const float* x, int64_t n, float* cur) { (void)q, (void)x, (void)n, (void)cur; throw std::runtime_error("qwen4 extras: no MTP head"); }
  // Cells >= `cells` of the MTP layer (layer `layer`) of the slot are forgotten (its draft chain's provisional rows): K/V of later cells are simply
  // overwritten, the indexer's ring and the decode cache go back to the state at `cells`.
  virtual void truncate_layer(int layer, int slot, int64_t cells) { (void)layer, (void)slot, (void)cells; }
};

// The Extras of an engine whose kernels are not wired: every call throws, naming the missing piece.
std::unique_ptr<Extras> missing_extras();

// Replaces a stage's result by llama.cpp's: returns true and fills `data` ([n][width] fp32, ggml order of the dump) to take it.
using Teacher = std::function<bool(const std::string& name, std::vector<float>& data)>;

class Engine {
 public:
  // The weights go to the card (cold experts stay in the GGUF's mapping, which must outlive the engine). `extras`: null for
  // the missing ones.
  Engine(sycl::queue& q, const model::Qwen4Model& m, const Config& cfg, std::unique_ptr<Extras> extras = nullptr);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Logits for each chunk's last logits_rows tokens, chunk after chunk, [row][n_vocab]. `dump` receives llama.cpp's tensor names
  // over the step's rows (a step of one chunk); `teacher` replaces stage results (see above).
  std::vector<float> step(const std::vector<Chunk>& chunks, const model::DumpSink* dump = nullptr, const Teacher* teacher = nullptr);

  // Test only: a fresh slot continues at `pos` as if that many positions were present (the DeltaNet state stays zero, the Extras' K/V empty).
  void skip(int slot, int64_t pos) { length_[size_t(slot)] = pos; }
  // Forgets a slot's sequence.
  void release(int slot);
  int64_t length(int slot) const { return length_[size_t(slot)]; }
  // The slot's rope_delta after its last step (see Chunk::images): what the next chunk starts with.
  int64_t rope_delta(int slot) const { return rope_delta_[size_t(slot)]; }

  // ---- Q3: snapshots (prefix reuse, rewind) and verify blocks.
  // A slot's whole state at its length (DeltaNet state and conv, the Extras' K/V pages, pooled keys, indexer ring, n-gram history), kept in
  // host memory; the slot goes on. The K/V pages are shared, not copied (a reference each), so a snapshot costs the DeltaNet state (~66 MB)
  // plus its partial tail page, and the pool's free positions drop by the pages only snapshots still hold. Not while a verify block is
  // unresolved.
  using SnapshotId = uint64_t;
  SnapshotId snapshot(int slot);
  // Replaces the slot's state (whatever it held) by the snapshot's, same slot or another; the slot's length becomes the snapshot's. Throws
  // PoolFull, the slot then empty, when the tail page finds no room. rewind() is restore() into the slot the snapshot came from.
  void restore(int slot, SnapshotId id);
  void rewind(int slot, SnapshotId id) { restore(slot, id); }
  // Lets the snapshot go (its pages return to the pool when no slot or other snapshot holds them).
  void drop(SnapshotId id);
  int64_t snapshot_length(SnapshotId id) const;
  uint64_t snapshot_host_bytes(SnapshotId id) const;
  size_t snapshots() const { return snaps_.size(); }
  // After a verify block of n rows (Chunk::verify) at positions p .. p + n - 1: keeps its first `a` rows (0 <= a <= n), the slot's length is
  // p + a, and the next step continues from there. The rolled-back rows' K/V etc. are dropped now; DeltaNet's pending rows are accepted or
  // dropped by the slot's next step (or by a snapshot).
  void accept(int slot, int64_t a);
  // Positions the K/V pool can still take (see Extras).
  int64_t free_positions() const { return extras_->free_positions(); }
  // Called after every layer's last combine with the step's streams on the card [rows][hc][n_embd] and the step's rows: the draft's taps.
  using LayerTap = std::function<void(int layer, const float* streams, const Rows& rows)>;
  void set_layer_tap(LayerTap t) { tap_ = std::move(t); }

  // ---- the MTP draft (Config::mtp; src/engine/mtp_qwen4.cpp, DECISIONS 2026-12-04). llama.cpp's nextn block: for the pair (h_j, x_{j+1}) of the
  // target's final residual after row j (all 4 streams) and the token after it, one full layer (QSA with its own K/V cell j, MoE) over
  // eh_proj([enorm(e); hnorm_s(h_s)]) gives the next h (the block's own output streams) and, through its hc head and the target's head,
  // the logits of x_{j+2}. A drafted token is fed back as the next pair's token with the block's own h. Every step on a slot must be
  // followed by a feed before the slot's next step, or the slot's draft is off (mtp_active() false) until release/restore.
  struct MtpFeed {
    int slot;
    int64_t n;      // the first n rows of the slot's chunk in the last step() are fed (a prefill chunk's rows; a verify block's accepted rows)
    int32_t next;   // the token after the n-th row (the sampled one); -1 when not known yet (a non-final prefill chunk: the last pair waits)
    int k = 0;      // drafted tokens wanted after it (0: feed only)
  };
  struct MtpDraft {
    std::vector<int32_t> tokens;  // d_1..d_k as picked
    std::vector<int32_t> cand;    // [k][16]: each step's top 16 by logit
    std::vector<float> logit;     // [k][16]
  };
  // step -> index into the 16 candidates (argmax for greedy; a sample for temperature > 0). Called once per step and slot.
  using MtpPick = std::function<int(int slot, int step, const int32_t* cand, const float* logit)>;
  // Feeds the rows of the last step() and drafts. Rows are read from that step's final residuals, so no other step may come between. Returns
  // one MtpDraft per feed (empty for k == 0 or an inactive slot). Rolls the previous round's provisional pairs back first.
  std::vector<MtpDraft> mtp_draft(const std::vector<MtpFeed>& feeds, const MtpPick& pick);
  // Counts how often the MTP block routes to each expert (per token and expert, over every pass from now on): the profile its experts are placed by.
  void set_mtp_routing_count(bool on) { mtp_count_ = on; }
  const std::vector<int64_t>& mtp_expert_counts() const { return mtp_counts_; }
  bool mtp_active(int slot) const { return c_.mtp && mtp_ok_[size_t(slot)]; }
  int64_t mtp_cells(int slot) const { return mtp_len_[size_t(slot)]; }
  // Tests: the logits [pair][vocab] and output streams [pair][hc][E] of every pair the feeds run (appended; null: off).
  void set_mtp_dump(std::vector<float>* logits, std::vector<float>* h) { mtp_dump_logits_ = logits, mtp_dump_h_ = h; }
  // Tests: the last step's final residuals of its first `rows` rows, [row][hc][E] (what the draft reads).
  std::vector<float> final_streams(int64_t rows) {
    std::vector<float> v(size_t(rows * cfg_.hc_dim()));
    q_.memcpy(v.data(), x_, v.size() * 4).wait();
    return v;
  }

  const model::Qwen4Config& model() const { return cfg_; }
  const Config& config() const { return c_; }
  uint64_t weight_bytes() const { return weight_bytes_; }
  uint64_t host_expert_bytes() const { return host_expert_bytes_; }
  int64_t cold_experts() const { return n_cold_; }
  int64_t hot_experts() const { return n_hot_; }
  uint64_t free_at_placement() const { return free_at_placement_; }
  void set_profile(std::map<std::string, double>* p) { profile_ = p; }
  // Decode optimizations (qwen4/opt-decode), each switchable for interleaved A/B runs (EKLOW_Q4_OPT="-name,+name" at construction, or set_opt).
  struct Opt {
    bool hc_fuse = true;       // the combine folded into the next hyper-connection mix (steps of up to 16 rows)
    bool hc_prefill_fuse = true;  // the same at prefill rows (needs the MTP buffers)
    bool shared_early = true;  // the shared expert queued before the host waits for the cold experts' rows
    bool q8_threads = true;    // one-row Q8_0 GEMVs with 16,384 threads, not 4,096 (xmx::g_q8_threads1; process-wide)
    bool route_pack = true;    // the routing and the cold path's host copies in one launch
    bool router_fused = false;  // (off: no gain measured, 36.85 against 36.91 ms) the router's matmul, top-k and the cold path's host copies in one launch (counter in rcount_)
    bool up4 = true;           // the hyper-connection mix's second kernel with a sub-group a stream (hc::g_up4; process-wide)
  };
  const Opt& opt() const { return opt_; }
  void set_opt(const Opt& o) {
    opt_ = o;
    xmx::g_q8_threads1 = o.q8_threads ? 16384 : 4096;
    hc::g_up4 = o.up4;
  }
  void drain() { q_.wait(); }
  // The step buffers (device memory, >= 8 MiB each, largest first): idle while no step runs (the scheduler held), for another user of the card to work in, as
  // the vision tower does (VisionQwen3VL::use_workspace). Valid for the engine's life.
  std::vector<std::pair<void*, size_t>> idle_workspace() const;
  Extras& extras() { return *extras_; }

 private:
  struct Layer {
    bool recurrent = false;
    int gdn_index = -1;
    // Gated DeltaNet
    xmx::Weight qkvz;                   // attn_qkv_gate: qkv (8192) then z (4096) rows
    const float* ba = nullptr;          // ssm_beta_alpha [64][n_embd] fp32: beta (32) then alpha (32)
    xmx::Weight ssm_out;
    gdn::Weights gdn_w{};
    // attention
    xmx::Weight qkv;                    // attn_q | attn_k | attn_v stacked
    xmx::Weight o;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;      // [n_expert][n_embd] fp32
    xmx::Weight shexp_gu, shexp_dn;     // the shared expert: gate | up interleaved, down
    const float* shexp_gate = nullptr;  // [n_embd] fp32
    moe::Layer experts;                 // the hot experts on the card
    std::vector<int32_t> cold_slot;     // per expert: its index in cold_ref, or -1
    std::vector<cpu::ExpertRef> cold_ref;
    // prefill's cold set: copied from the GGUF's mapping onto the card for a step (stage_cold_) and run there instead of on the CPU
    moe::Layer cold_set;                // the tables of the cold experts, laid out for a staging region (base set when a step uses it)
    std::vector<moe::ExpertSrc> cold_src;
    int32_t* cold_slot_host = nullptr;  // pinned: the cold set's slot_of
    ref::Weight gate_w{}, down_w{};
    uint64_t gate_stride = 0, down_stride = 0;
    // dynamic cache (Config::expert_cache): n_cache extra slots after the n_hot of `experts`; cold_ref then holds every expert (cold_slot[e] = e when e is not on the card, else -1)
    int64_t n_cache = 0;
    std::vector<int32_t> slot_host;  // per expert: its slot on the card (the mirror of experts.slot_of), or -1
    std::vector<int32_t> owner;      // per slot, n_hot + n_cache of them: the expert in it, or -1
    std::vector<double> prior;       // per expert: the profile's rate, scaled
    const uint8_t* up_data = nullptr;
    bool cold_dirty = false;         // the cold set must be laid out again from slot_host before the next prefill
  };

  float* dev(int64_t n);
  void place_experts(const model::Qwen4Model& m);
  static cpu::QType cpu_type(gguf::Type t);
  // The step's cold pairs on the host (their routing and inputs in hids_, hw_, hx_ once `packed` is done), then their weighted rows
  // added to f_.
  void cold(const Layer& L, int64_t T, sycl::event packed);

  sycl::queue& q_;
  Config c_;
  model::Qwen4Config cfg_;
  const model::Qwen4Model& m_;
  std::unique_ptr<Extras> extras_;
  std::vector<void*> owned_;
  std::vector<std::pair<void*, size_t>> idle_regions_;
  uint64_t weight_bytes_ = 0, host_expert_bytes_ = 0, free_at_placement_ = 0;
  int64_t n_cold_ = 0, n_hot_ = 0;
  std::vector<Layer> layers_;
  std::vector<int64_t> length_;
  // A slot's verify block: rows left pending (unresolved until accept), and the rows accepted whose DeltaNet update the next step applies.
  std::vector<int64_t> pending_, accepted_;
  std::vector<int64_t> rope_delta_;
  struct Snap;
  std::map<SnapshotId, std::unique_ptr<Snap>> snaps_;
  SnapshotId next_snap_ = 1;
  LayerTap tap_;

  // the MTP block: weights, per slot the cells fed (mtp_len_: the pairs of positions < mtp_len_ are in), whether it is consistent, the carried
  // last row (the pair that waits for its token), whether a draft chain left provisional cells, and whether the slot's last step awaits its feed
  xmx::Weight mtp_eh_;
  const float *mtp_enorm_ = nullptr, *mtp_hnorm_ = nullptr;
  std::vector<int64_t> mtp_len_;
  std::vector<uint8_t> mtp_ok_, mtp_has_carry_, mtp_chain_, mtp_fresh_;
  std::vector<float*> mtp_carry_;
  float *mx_ = nullptr, *mh_ = nullptr, *min_ = nullptr;
  std::vector<float*> mtp_chain_h_, mtp_carry_next_;  // per slot: the chain's h, the next carry (swapped in after a feed)
  int32_t *tk_ids_ = nullptr, *tk_sids_ = nullptr;
  float *tk_vals_ = nullptr, *tk_svals_ = nullptr;
  std::vector<float> *mtp_dump_logits_ = nullptr, *mtp_dump_h_ = nullptr;
  std::vector<std::pair<std::vector<int32_t>, std::vector<float>>> mtp_top16(const float* x, const std::vector<int64_t>& row_idx);
  std::vector<int32_t> last_tokens_;       // the last step's rows
  std::vector<Rows::Span> last_spans_;
  // One pass of the MTP block over `n` pairs: tokens, cells, slots (host), h rows in mh_ [n][hc][E]; leaves the block's streams in mx_.
  void mtp_pass(const std::vector<int32_t>& tok, const std::vector<int64_t>& cell, const std::vector<int32_t>& slot, const std::vector<Rows::Span>& runs);
  // Applies a slot's accepted pending rows to its DeltaNet state now (a step of no new tokens).
  void flush_accepted(int slot);

  // The head and the embedding.
  xmx::Weight head_w_;
  const gguf::Tensor* embd_ = nullptr;
  float* emb_host_ = nullptr;  // the step's embedding rows, dequantized, in pinned memory
  int32_t* up_host_ = nullptr;
  float* inv_freq_ = nullptr;  // the rope's, [n_rot / 2]
  int rope_sections_[4] = {};

  // The DeltaNet state.
  gdn::Cache gcache_;
  gdn::Scratch gscratch_;
  xmx::F32Split rsplit_;  // the router on the matrix units at prefill rows (fp16 hi/lo split of both operands); n == 0 when off
  std::vector<gdn::SlotBook> gbook_;

  // The cold path (pinned host memory the card writes the routing and inputs to, and the cold rows come back through).
  int32_t* hids_ = nullptr;
  float *hw_ = nullptr, *hx_ = nullptr, *hrows_ = nullptr;
  std::vector<float> cold_y_;

  // Prefill's cold experts on the card (DECISIONS 2026-12-04, qwen4/opt-prefill): two regions of the largest cold set, filled a layer ahead by a
  // worker thread (ColdStager) while the card computes the layer before.
  static constexpr int kStageGroup = 16, kStageRing = 3;
  bool stage_cold_ = true;
  int64_t cold_card_min_ = 1024;  // steps of more tokens run the cold sets on the card
  uint8_t* staging_[2] = {nullptr, nullptr};
  std::unique_ptr<rt::CopyEngine> copy_;
  std::unique_ptr<moe::ColdStager> stager_;
  sycl::event used_[2];
  std::future<sycl::event> staged_;  // the layer being staged, joined when its step reaches it
  std::unique_ptr<cpu::Pool> pool_;

  // The dynamic expert cache. Swaps: planned at a step's start (the victims unmapped at once), copied by a worker thread, published (mapped) at a later step's start once the repacks are done.
  struct Swap {
    int layer, expert, slot;
  };
  struct SlotUpd {
    int32_t* dst;
    int32_t val;
  };
  bool cache_on_ = false;
  std::vector<std::vector<double>> cache_score_;  // per layer and expert: pick counts, each weighted by cache_inc_ of its step (so that the decay costs nothing)
  double cache_inc_ = 1.0;
  int64_t cache_steps_ = 0;
  std::vector<Swap> swaps_;
  std::future<sycl::event> swap_fut_;
  sycl::event swap_last_;
  bool swap_issued_ = false;
  SlotUpd* upd_host_ = nullptr;  // pinned
  std::vector<SlotUpd> upd_;
  void cache_begin(bool card_cold, int64_t T);
  bool cache_harvest(bool force);
  void cache_flush();
  void cache_unmap(int l, int e);
  void cache_map(int l, int e, int slot);
  void cache_apply();
  void cache_rebuild_cold_set(int l);
  int32_t* slot_of_dev(const Layer& L) { return reinterpret_cast<int32_t*>(L.experts.base + L.experts.slot_of_offset); }
  int64_t cache_slots_ = 0;
  std::chrono::steady_clock::time_point restore_t0_;
  bool cache_full_ = false;  // static mode: every cache slot holds its expert
  uint64_t region_bytes_ = 0;

  // Workspace, sized for max_batch tokens.
  Opt opt_;
  bool mtp_count_ = false;
  std::vector<int64_t> mtp_counts_;
  double cold_wait_ms_ = 0, cold_cpu_ms_ = 0;  // EKLOW_STEP_TIMING: a step's host time waiting for the routing, and in the CPU experts
  sycl::event card_done_;
  int cold_layers_ = 0, cold_cpu_last_ = 0;
  double cold_card_late_ms_ = 0;
  int32_t* rcount_ = nullptr;  // the fused router's counter
  float* xalt_ = nullptr;  // the second residual buffer of the fused mixes (kFuseRows rows)
  static constexpr int64_t kFuseRows = 16;
  float *x_ = nullptr, *cur_ = nullptr, *inj_ = nullptr, *o_ = nullptr, *f_ = nullptr, *fm_ = nullptr, *sh_ = nullptr, *sg_ = nullptr;
  float *qkvz_ = nullptr, *ba_ = nullptr, *qkv_ = nullptr, *Q_ = nullptr, *K_ = nullptr, *V_ = nullptr, *G_ = nullptr, *att_ = nullptr;
  float *lg_ = nullptr, *wts_ = nullptr, *rows_ = nullptr, *logits_ = nullptr, *e0_ = nullptr, *zbuf_ = nullptr;
  int32_t *ids_ = nullptr, *tok_ = nullptr, *slot_ = nullptr, *pos_ = nullptr, *pos3_ = nullptr, *lrows_ = nullptr;
  xmx::Activations act_, act_ssm_, act_sh_, act_head_;
  float* sh_gu_ = nullptr;
  moe::Scratch* moe_scratch_ = nullptr;
  std::map<std::string, double>* profile_ = nullptr;
};

}  // namespace eklow::engine::qwen4
