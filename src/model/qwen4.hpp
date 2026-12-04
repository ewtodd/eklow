// Qwen 4 35B-A3B (llama.cpp's qwen4exp) from a GGUF: its configuration and the reference forward pass, in
// plain C++20 with OpenMP and fp32 arithmetic, no SYCL. It is the ground truth every later kernel and K/V format
// is held to, so it takes the plainest route and follows llama.cpp's graph (src/models/qwen4exp.cpp at the
// oracle's revision, 59b71652) tensor by tensor:
//   x = embed(token) repeated into hc = 4 residual streams [n_embd, hc]
//   per layer:
//     layers listed in ple.layers (layer 1): x += gate * value + conv(...) from the n-gram hash rows (build_ple)
//     attn mix:  xn = rmsnorm per stream * hc_attn_norm; lo = silu(xn Wdown / hc); gate = lo Wup; inject = xn Winject / hc
//                m = mean over streams of xn * sigmoid(gate)
//     token mixer on m:
//       Gated DeltaNet (all but every 4th layer): as Qwen3.5's, except that its output gate is sigmoid, not silu,
//         and the value heads number 48 against 16 key heads (head h reads key head h % 16)
//       QSA attention (every 4th layer): gated GQA attention, [q | gate] per head, q and k RMS-normed, IMRoPE;
//         each query attends to the top kpool-cell blocks that the indexer scores highest plus the incomplete
//         tail block, not to all earlier cells (build_qsa_sel)
//     x[s] += block_out * 2 sigmoid(inject[s])
//     ffn mix (the same mixer with its own weights), then MoE on m: softmax router, top n_expert_used with the
//       weights renormalised, SwiGLU experts, plus a shared expert times sigmoid(m . ffn_gate_inp_shexp)
//     x[s] += moe_out * 2 sigmoid(inject[s])
//   head: the final mixer is the output norm (there is none): m = mixer(x); logits = m Wout
// Weights are dequantized to fp32 when a layer starts, except the routed experts, which are dequantized one
// expert at a time while the tokens routed to it are computed. Dump names and shapes are llama.cpp's graph tensors
// (hc_norm-0, ple_conv_out-1, indexer_score-3, ffn_moe_weights-2, l_last-3, result_norm), ggml order.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "model/dump.hpp"
#include "model/gguf.hpp"

namespace eklow::model {

// Bytes per block and elements per block of a ggml type, including Q2_0 (type 42: 64 elements, an fp16 scale and two
// bits an element), which gguf::traits does not know.
std::optional<gguf::TypeTraits> type_traits(gguf::Type t);

// A GGUF, or the shards of a split one (llama-gguf-split: NAME-00001-of-0000K.gguf, the first holding the metadata, each
// tensor in exactly one shard), mapped read-only: its metadata and its tensors found by name. It is a reader of its own
// because gguf::File refuses a file with a Q2_0 tensor (traits() has no such type) and knows nothing of splits. String
// arrays (the tokenizer's) are read past, not kept: nothing here needs them.
class GgufSet {
 public:
  explicit GgufSet(const std::vector<std::string>& paths);  // the shards in order; one path for a plain file
  GgufSet(GgufSet&&) noexcept;
  GgufSet& operator=(GgufSet&&) noexcept;
  GgufSet(const GgufSet&) = delete;
  ~GgufSet();

  const std::string& path() const;  // the first shard's
  const gguf::Value* find(std::string_view key) const;  // nullptr when absent
  const gguf::Value& at(std::string_view key) const;    // throws when absent
  const gguf::Tensor* tensor(std::string_view name) const;
  const std::vector<gguf::Tensor>& tensors() const;
  const gguf::Metadata& metadata() const;  // the first shard's

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct Qwen4Config {
  int n_layer = 0;  // the trunk: block_count less the MTP block
  int n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0, n_vocab = 0;
  int rope_sections[4] = {0, 0, 0, 0};  // IMRoPE frequency pairs taken by t, h, w and e (llama.cpp ggml_rope_multi)
  float rope_base = 0, eps = 0;
  float expert_weights_scale = 0;  // qwen4exp's hparams never read it: 0, which the graph treats as no scaling
  int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
  int ssm_conv = 0, ssm_inner = 0, ssm_head_dim = 0, ssm_k_heads = 0, ssm_v_heads = 0;
  int hc = 0, hc_rank = 0;                           // hyper-connection streams, low rank of the mixer
  int idx_heads = 0, idx_dim = 0, idx_top_k = 0;     // the QSA indexer
  int kpool = 0;                                     // cells per pooled block (compress_ratio of the QSA layers)
  std::vector<int> compress_ratio;                   // per layer; > 0 makes the layer QSA
  std::vector<bool> recurrent;                       // per layer: Gated DeltaNet
  std::vector<bool> is_ple;                          // per layer
  int ple_ngram = 0, ple_heads_per_ngram = 0, ple_kernel = 0, ple_head_dim = 0, ple_n_heads = 0;
  uint32_t ple_eos = 0;
  std::vector<uint64_t> ple_multipliers, ple_head_vocab, ple_head_offsets;

  // Throws when the file is not a qwen4exp this code runs; an MTP block after the trunk is ignored.
  static Qwen4Config from_gguf(const GgufSet& f);
  int conv_dim() const { return 2 * ssm_k_heads * ssm_head_dim + ssm_inner; }
  int hc_dim() const { return hc * n_embd; }
};

// ggml's dequantization of `n` elements (a whole number of blocks) of type `t` at `src`, as dequantize_row_*
// in ggml-quants.c; throws for a type it does not know.
void dequantize_row(gguf::Type t, const uint8_t* src, int64_t n, float* dst);
// Bytes of a row of `k` elements; throws when k is not a whole number of blocks or the type is unknown.
uint64_t row_bytes(gguf::Type t, int64_t k);

// The model's tensors, found by name across the files of a (possibly split) GGUF.
class Qwen4Model {
 public:
  explicit Qwen4Model(const std::vector<std::string>& paths) : set_(paths), cfg_(Qwen4Config::from_gguf(set_)) {}
  const GgufSet& gguf() const { return set_; }
  const gguf::Tensor* tensor(const std::string& name) const { return set_.tensor(name); }  // nullptr when absent
  const Qwen4Config& config() const { return cfg_; }

 private:
  GgufSet set_;
  Qwen4Config cfg_;
};

// Replaces each matmul's activations by their round trip through the quantization llama.cpp's CPU backend applies to
// match the weights (Q8_0 or Q8_K blocks, BF16), so the forward reproduces that backend's noise. Off by default: the
// reference is the exact fp32 forward. Global, set before qwen4_forward.
void qwen4_emulate_cpu_quantization(bool on);

// Teacher forcing: before each layer il, `fn` is asked for the residual stream entering it (the graph tensor "hc_init" for
// layer 0, "l_last-(il-1)" after), [token][hc][n_embd]; when it fills `out` with the right size the forward continues
// from it instead of its own. Lets a dump of every layer's input be checked layer by layer without the drift of a
// free-running forward. Global; an empty function turns it off.
void qwen4_set_teacher(std::function<bool(const std::string& name, std::vector<float>& out)> fn);

// The reference forward over one sequence (positions 0..tokens-1, one ubatch, an empty cache), as llama.cpp's
// oracle runs it. Returns the logits of the last `logits_rows` positions, [row][vocab]. `dump`, when given, receives
// the graph tensors it wants; `routing`, when non-null, receives the chosen expert ids, layer by layer, token by
// token, n_expert_used each, best first. `max_layers` > 0 stops after that many layers and returns no logits.
std::vector<float> qwen4_forward(const Qwen4Model& m, const std::vector<int32_t>& tokens, int64_t logits_rows,
                                  const DumpSink* dump, std::vector<int32_t>* routing = nullptr,
                                  int max_layers = 0);


// The MTP block (llama.cpp's graph_mtp, blk.<n_layer>) over pairs (h_t, x_{t+1}), t < T: `h` [T][hc][n_embd] the trunk's final residual
// (Q0's l_last-<n_layer - 1>, or an engine's), `next` [T] the tokens after the rows. Cell t holds the pair of row t (the block's K/V),
// so row t attends over the cells of the pairs before it as the trunk's QSA layers do. Returns the logits of the last `logits_rows`
// pairs [row][vocab]; `h_out`, when given, receives the block's output streams [T][hc][n_embd] (the next pair's h in a chain).
std::vector<float> qwen4_mtp_forward(const Qwen4Model& m, const std::vector<float>& h, const std::vector<int32_t>& next, int64_t logits_rows,
                                     std::vector<float>* h_out = nullptr);
}  // namespace eklow::model
