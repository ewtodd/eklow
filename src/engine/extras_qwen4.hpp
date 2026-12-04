// The Extras of engine_qwen4 from the kernels of branch qwen4/kernels that are in this tree: the hyper-connections (kernels/hc.hpp) and
// the n-gram embedding (model/ple.hpp on the host, kernels/ple.hpp on the card). The QSA attention is not among them yet: `attention`
// forwards to `qsa` when one is given, else it fails as the missing Extras do.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "engine/engine_qwen4.hpp"
#include "kernels/hc.hpp"
#include "kernels/ple.hpp"
#include "model/ple.hpp"

namespace eklow::engine::qwen4 {

class KernelExtras final : public Extras {
 public:
  // `m` must outlive this; `table_shard` is the path of the shard that holds per_layer_token_embd.weight; max_rows: the engine's max_batch.
  KernelExtras(sycl::queue& q, const model::Qwen4Model& m, int n_slots, int64_t max_rows, const std::string& table_shard, int ple_threads = 8,
               std::unique_ptr<Extras> qsa = nullptr);
  ~KernelExtras() override;
  void ple(sycl::queue& q, int layer, const Rows& rows, float* x) override;
  void hc_mix(sycl::queue& q, int layer, bool ffn, const float* x, int64_t n, float* cur, float* inject) override;
  void hc_combine(sycl::queue& q, const float* block, const float* inject, int64_t n, float* x) override;
  void hc_head(sycl::queue& q, const float* x, int64_t n, float* cur) override;
  void attention(sycl::queue& q, int layer, const Rows& rows, const float* cur, const float* Q, const float* K, const float* V, float* att) override;
  void release(int slot) override;

 private:
  sycl::queue& q_;
  const model::Qwen4Model& m_;
  std::vector<hc::Mixer> attn_, ffn_;
  hc::Mixer head_;
  hc::Scratch hcs_;
  // the n-gram embedding: weights of the one layer that has it, a conv history and the last tokens a slot
  int ple_layer_ = -1;
  ple::Weights pw_;
  std::vector<ple::State> pstate_;
  ple::Scratch pscratch_;
  std::vector<std::vector<int32_t>> last_;  // per slot: the tokens before the next chunk, newest first (ngram - 1), -1 for none
  model::PleParams pp_;
  std::unique_ptr<model::PleTable> table_;
  float* emb_host_ = nullptr;  // pinned [rows][2048]
  float* emb_dev_ = nullptr;
  std::unique_ptr<Extras> qsa_;
};

}  // namespace eklow::engine::qwen4
