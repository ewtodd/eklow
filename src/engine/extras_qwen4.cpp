#include "engine/extras_qwen4.hpp"

#include <cstring>
#include <stdexcept>

namespace eklow::engine::qwen4 {

namespace {
const gguf::Tensor& need(const model::Qwen4Model& m, const std::string& n) {
  const gguf::Tensor* t = m.tensor(n);
  if (!t) throw std::runtime_error(m.gguf().path() + ": missing tensor " + n);
  return *t;
}
}  // namespace

KernelExtras::KernelExtras(sycl::queue& q, const model::Qwen4Model& m, int n_slots, int64_t max_rows, const std::string& table_shard,
                           int ple_threads, std::unique_ptr<Extras> qsa)
    : q_(q), m_(m), qsa_(std::move(qsa)) {
  const model::Qwen4Config& c = m.config();
  for (int l = 0; l < c.n_layer; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    attn_.push_back(hc::make_mixer(q, need(m, b + "hc_attn_down_inject.weight").data, need(m, b + "hc_attn_up.weight").data,
                                   reinterpret_cast<const float*>(need(m, b + "hc_attn_norm.weight").data), false));
    ffn_.push_back(hc::make_mixer(q, need(m, b + "hc_ffn_down_inject.weight").data, need(m, b + "hc_ffn_up.weight").data,
                                  reinterpret_cast<const float*>(need(m, b + "hc_ffn_norm.weight").data), false));
  }
  head_ = hc::make_mixer(q, need(m, "output_hc_down.weight").data, need(m, "output_hc_up.weight").data,
                         reinterpret_cast<const float*>(need(m, "output_hc_norm.weight").data), true);
  hcs_ = hc::alloc_scratch(q, max_rows, true);
  for (int l = 0; l < c.n_layer; ++l)
    if (c.is_ple[size_t(l)]) {
      if (ple_layer_ >= 0) throw std::runtime_error("qwen4 extras: more than one layer with the n-gram embedding");
      ple_layer_ = l;
    }
  if (ple_layer_ >= 0) {
    const std::string b = "blk." + std::to_string(ple_layer_) + ".";
    pw_ = ple::make_weights(q, need(m, b + "ple_key.weight").data, need(m, b + "ple_value.weight").data,
                            reinterpret_cast<const float*>(need(m, b + "ple_norm_key.weight").data),
                            reinterpret_cast<const float*>(need(m, b + "ple_norm_query.weight").data),
                            reinterpret_cast<const float*>(need(m, b + "ple_norm_conv.weight").data), need(m, b + "ple_conv1d.weight").data);
    for (int s = 0; s < n_slots; ++s) pstate_.push_back(ple::make_state(q));
    pscratch_ = ple::alloc_scratch(q, max_rows);
    pp_ = model::PleParams::from_config(c);
    last_.assign(size_t(n_slots), std::vector<int32_t>(size_t(pp_.ngram - 1), -1));
    table_ = std::make_unique<model::PleTable>(m, table_shard, ple_threads);
    emb_host_ = sycl::malloc_host<float>(size_t(max_rows) * ple::kInDim, q);
    emb_dev_ = sycl::malloc_device<float>(size_t(max_rows) * ple::kInDim, q);
    if (!emb_host_ || !emb_dev_) throw std::runtime_error("qwen4 extras: out of memory for the n-gram rows");
  }
  q.wait();
}

KernelExtras::~KernelExtras() {
  q_.wait();
  for (auto& x : attn_) hc::free_mixer(q_, x);
  for (auto& x : ffn_) hc::free_mixer(q_, x);
  hc::free_mixer(q_, head_);
  hc::free_scratch(q_, hcs_);
  if (ple_layer_ >= 0) {
    ple::free_weights(q_, pw_);
    for (auto& s : pstate_) ple::free_state(q_, s);
    ple::free_scratch(q_, pscratch_);
    if (emb_host_) sycl::free(emb_host_, q_);
    if (emb_dev_) sycl::free(emb_dev_, q_);
  }
}

void KernelExtras::ple(sycl::queue& q, int layer, const Rows& rows, float* x) {
  if (layer != ple_layer_) throw std::runtime_error("qwen4 extras: the n-gram embedding is asked for a layer without it");
  for (const auto& c : rows.chunks) {
    std::vector<int32_t>& hist = last_[size_t(c.slot)];
    if (c.start_pos == 0) {
      std::fill(hist.begin(), hist.end(), -1);
      ple::reset_state(q, pstate_[size_t(c.slot)]);
    }
    std::vector<int64_t> ids(size_t(c.n * pp_.n_heads));
    model::ple_rows(pp_, rows.token.data() + c.row0, c.n, hist.data(), ids.data());
    table_->gather(ids.data(), int64_t(ids.size()), emb_host_);
    q.memcpy(emb_dev_, emb_host_, size_t(c.n) * ple::kInDim * sizeof(float));
    ple::forward(q, pw_, pstate_[size_t(c.slot)], emb_dev_, x + c.row0 * ple::kDim, c.n, pscratch_);
    // the tokens before the next chunk, newest first
    std::vector<int32_t> all(rows.token.begin() + c.row0, rows.token.begin() + c.row0 + c.n);
    std::vector<int32_t> nh(hist.size(), -1);
    for (size_t i = 0; i < nh.size(); ++i) {
      if (i < all.size()) nh[i] = all[all.size() - 1 - i];
      else nh[i] = hist[i - all.size()];
    }
    hist = nh;
  }
}

void KernelExtras::hc_mix(sycl::queue& q, int layer, bool ffn, const float* x, int64_t n, float* cur, float* inject) {
  hc::mix(q, (ffn ? ffn_ : attn_)[size_t(layer)], x, nullptr, n, hcs_, cur, inject);
}

void KernelExtras::hc_combine(sycl::queue& q, const float* block, const float* inject, int64_t n, float* x) {
  hc::combine(q, x, block, inject, n, x);
}

void KernelExtras::hc_head(sycl::queue& q, const float* x, int64_t n, float* cur) { hc::mix(q, head_, x, nullptr, n, hcs_, cur, nullptr); }

void KernelExtras::attention(sycl::queue& q, int layer, const Rows& rows, const float* cur, const float* Q, const float* K, const float* V, float* att) {
  if (!qsa_) throw std::runtime_error("qwen4 extras: the QSA attention is not wired: it is a kernel of branch qwen4/kernels (src/kernels/qsa.*), not yet in this tree");
  qsa_->attention(q, layer, rows, cur, Q, K, V, att);
}

void KernelExtras::release(int slot) {
  if (ple_layer_ >= 0) {
    std::fill(last_[size_t(slot)].begin(), last_[size_t(slot)].end(), -1);
    ple::reset_state(q_, pstate_[size_t(slot)]);
  }
  if (qsa_) qsa_->release(slot);
}

}  // namespace eklow::engine::qwen4
