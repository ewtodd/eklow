// Inkling 2 Mini's mixture of experts on the card (DECISIONS 2026-11-24, M2): one layer's FFN over a step's tokens, as
// model/inkling2.hpp's reference computes it (ref::matmul_experts, ref::inkling::situ, ref::inkling::moe_combine):
//   out[t] = sum_s w[t][s] * down_scale[e] * down_e( situ( gate_up_scale[e] * gate_up_e(x[t]) ) ),  e = ids[t][s]
// with situ(g, u) = beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb), the gate the first n_ff outputs of gate_up and up the
// last n_ff (the GGUF's ffn_gate_up_exps rows). The routing (ids, w) comes from the caller.
//
// The experts keep the GGUF's bits (4.5 bits a weight for NVFP4, layers 0-19; Q5_K gate_up and Q8_0 down, layers 20-23), in
// layouts of their own (moe.cpp): every matrix is records of 8 output columns x 64 K, [column unit][K step][column], loaded
// contiguously, and decoded to fp16 on the way to the matrix units (e2m1 x ue4m3 is exact in fp16, a K=16 dpas is one NVFP4
// scale group). Activations are fp16 throughout. A step of few tokens runs grouped GEMVs over the experts' row tiles of 8; a
// prefill step sorts the (token, expert) pairs by expert and runs grouped GEMMs.
//
// One layer's data is one device allocation (Layer::base, Layer::bytes: both matrices' records and the per-expert scales), so
// that the engine can keep it in host memory and copy it back: `rebase` points a Layer at a copy of the bytes.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "kernels/ref.hpp"
#include "rt/copy_engine.hpp"

namespace eklow::moe {

enum class Format : uint8_t { NVFP4, Q5_K, Q8_0, Q4_K, Q6_K, IQ4_XS };

// One expert matrix: k inputs, n outputs; expert e's records at base + offset + e * expert_bytes. `cg` records of the
// same K step sit together (the gate and up halves of gate_up, which are interleaved by 8-column group; down's pairs).
struct Table {
  Format format = Format::NVFP4;
  int64_t k = 0, n = 0;
  int cg = 2;
  uint64_t offset = 0, expert_bytes = 0;
};

// One layer's experts on the card.
struct Layer {
  Table gate_up, down;
  uint64_t gate_up_scale_offset = 0, down_scale_offset = 0;  // in base; valid when the matching *_scale is non-null
  const float* gate_up_scale = nullptr;                      // per expert (NVFP4's second-level scale), or null for 1; inside base
  const float* down_scale = nullptr;
  int64_t n_embd = 0, n_ff = 0, n_expert = 0;
  // Residency: with only some experts on the card, expert e lives in slot slot_of[e] (-1: cold, computed elsewhere) and the
  // tables and scales are indexed by slot. slot_of is null when every expert is hot (slot = id). n_hot counts the slots.
  uint64_t slot_of_offset = 0;
  const int32_t* slot_of = nullptr;  // inside base
  int64_t n_hot = 0;
  uint8_t* base = nullptr;  // the one device allocation holding everything above
  uint64_t bytes = 0;       // its size
  // A dynamic cache (qwen4/opt-prefill, set_cache): n_cache more slots, numbered from n_hot, in an allocation of the engine's (the staging regions, idle in
  // decode): gate_up's records from cache_gu_off, down's from cache_dn_off. slot_of may map an expert to any slot below n_hot + n_cache.
  uint8_t* cache_base = nullptr;
  uint64_t cache_gu_off = 0, cache_dn_off = 0;
  int64_t n_cache = 0;
};

// The layer's experts from the GGUF's tensors as stored (in host memory; raw.data points at expert 0, expert e at
// raw.data + e * stride; scales host pointers or null, per expert), repacked onto the card. With `hot` (n_expert flags) only the
// hot experts and their scales are uploaded, compacted into slots in id order; `bytes` is then theirs only. NVFP4 and Q5_K gate_up, NVFP4 and Q8_0 down.
Layer upload(sycl::queue& q, const ref::Weight& gate_up_raw, uint64_t gate_up_stride, const float* gate_up_scale,
             const ref::Weight& down_raw, uint64_t down_stride, const float* down_scale, int64_t n_expert,
             const std::vector<bool>* hot = nullptr);
// The same for a GGUF whose gate and up matrices are tensors of their own (Qwen 4's ffn_gate_exps and ffn_up_exps, n_ff rows
// an expert each, the same format): they are laid out as the merged tensor's rows would be (gate, then up). gate_up Q4_K, IQ4_XS,
// Q5_K or NVFP4; down Q5_K, Q6_K, Q8_0 or NVFP4. No scales (Qwen has none).
Layer upload_split(sycl::queue& q, const ref::Weight& gate_raw, uint64_t gate_stride, const ref::Weight& up_raw, uint64_t up_stride,
                   const ref::Weight& down_raw, uint64_t down_stride, int64_t n_expert, const std::vector<bool>* hot = nullptr);
// ---- Prefill's cold experts (qwen4/opt-prefill): a layer's cold set copied from the GGUF's mapping onto the card for a step and repacked there.
// The layout of the experts in `set` (n_expert flags) as upload_split would make it, without the data: L.base is null until the caller rebase()s
// it onto a region of L.bytes bytes of its own, which stage() then fills (the tables' offsets, slot_of included, are the region's).
Layer plan_split(sycl::queue& q, const ref::Weight& gate_raw, const ref::Weight& up_raw, const ref::Weight& down_raw, int64_t n_expert,
                 const std::vector<bool>& set);
// One expert's three matrices in the GGUF (host memory).
struct ExpertSrc {
  const uint8_t *gate, *up, *down;
};
// Copies the experts (in slot order) through a ring of pinned host slots and card slots of `group` experts on the copy engine, and repacks
// them on a queue of its own into `dst`. One stage() at a time; it blocks the calling thread until the data are all submitted (run it on a
// worker thread), and returns the event of the last repack for the compute queue to wait on.
class ColdStager {
 public:
  ColdStager(sycl::queue& q, rt::CopyEngine& ce, size_t max_gu_stride, size_t max_down_stride, int group = 16, int ring = 3);
  ~ColdStager();
  uint64_t ring_bytes() const;  // on the card
  // gate_stride: bytes of one expert's gate (= up) matrix, down_stride its down matrix. slot_of_pinned: L.n_expert int32 in pinned host memory
  // (copied to L.slot_of_offset). region_free: when the region's earlier use has finished (waited for on the host).
  // One expert (qwen4/opt-prefill's dynamic cache): its gate_up and down records repacked into gu_dst and dn_dst; the ring's next slot. One call at a time (not with stage()).
  // Returns the event of the repack on the stager's in-order queue (earlier calls' repacks are done when it is).
  sycl::event stage_one(const Layer& L, uint8_t* gu_dst, uint8_t* dn_dst, const ref::Weight& gate_raw, const ref::Weight& down_raw, uint64_t gate_stride,
                        uint64_t down_stride, const ExpertSrc& src);
  sycl::event stage(const Layer& L, uint8_t* dst, const ref::Weight& gate_raw, const ref::Weight& down_raw, uint64_t gate_stride, uint64_t down_stride,
                    const std::vector<ExpertSrc>& src, const int32_t* slot_of_pinned, sycl::event region_free);

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

// Frees L.base (not for a rebased layer: its bytes are the engine's).
// The bytes an expert takes on the card in these layouts (both matrices; the layer's tables and rounding come on top).
uint64_t expert_card_bytes(gguf::Type gate_up, gguf::Type down, int64_t n_embd, int64_t n_ff);
void free_layer(sycl::queue& q, Layer& L);
// Points L at a copy of its bytes at new_base (the engine has copied base..base + bytes there): the tables' addresses and the
// scale pointers follow. Host-side only; L.base is not freed.
void rebase(sycl::queue& q, Layer& L, uint8_t* new_base);
// The bytes n slots of the cache take (gate_up's then down's records), and L pointed at a cache of n slots at base (host-side only).
uint64_t cache_bytes(const Layer& L, int64_t n);
void set_cache(Layer& L, uint8_t* base, int64_t n);
// Where slot s of the layer is: its gate_up and down records.
uint8_t* slot_gate_up(const Layer& L, int64_t s);
uint8_t* slot_down(const Layer& L, int64_t s);

// Device workspace for steps of up to max_tokens tokens with n_used experts each (ffn runs longer steps in slabs of
// scratch_slab() tokens; max_tokens above it costs nothing).
struct Scratch;
Scratch* reserve(sycl::queue& q, int64_t max_tokens, int64_t n_used, int64_t n_embd, int64_t n_ff);
void free_scratch(sycl::queue& q, Scratch* s);
uint64_t scratch_bytes(const Scratch& s);
// The scratch's activation buffers (one block): idle between ffn calls on the same in-order queue, so another kernel may use
// them in between (the Inkling engine lends them to attention's long prefill, attn::Scratch::lent).
std::pair<void*, size_t> lendable(const Scratch& s);
int64_t scratch_slab();
// With EKLOW_MOE_PROFILE=1 in the environment, ffn times its stages (waiting after each); prints the means per call and resets.
void profile_print(bool print = true);

// out[t][:] for t < n_tok, fp32 [n_tok][n_embd]; x fp32 [n_tok][n_embd]; ids int32 and w fp32 [n_tok][n_used] on the
// device. Enqueues only (in-order queue).
// Pairs whose expert is cold are skipped; cold_rows (device fp32 [n_tok][n_embd], when given) is added to each token's sum
// after the hot experts' (the caller's sum of w * the cold experts' outputs).
// The activation between gate_up and down: SITU with situ_beta > 0 (Inkling), SwiGLU, silu(gate) * up, with situ_beta <= 0 (Qwen).
void ffn(sycl::queue& q, const Layer& L, const float* x, int64_t n_tok, const int32_t* ids, const float* w, int64_t n_used,
         float situ_beta, float situ_linear_beta, Scratch& s, float* out, const float* cold_rows = nullptr);

}  // namespace eklow::moe
