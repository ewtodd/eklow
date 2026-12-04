#include "engine/qsa_extras.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>

#include "kernels/qsa.hpp"
#include "kernels/qwen4_fast.hpp"
#include "kernels/ref.hpp"

namespace eklow::engine::qwen4 {

namespace {

using namespace eklow::qsa;

[[noreturn]] void no(const char* w) { throw std::runtime_error(std::string("qwen4 qsa extras: ") + w + " is not this object's"); }

const gguf::Tensor& need(const model::Qwen4Model& m, const std::string& n) {
  const gguf::Tensor* t = m.tensor(n);
  if (!t) throw std::runtime_error(m.gguf().path() + ": missing tensor " + n);
  return *t;
}

float* up_f32(sycl::queue& q, const gguf::Tensor& t, int64_t n) {
  float* d = sycl::malloc_device<float>(size_t(n), q);
  if (!d) throw std::runtime_error("qwen4 qsa extras: out of device memory");
  q.memcpy(d, t.data, size_t(n) * 4).wait();
  return d;
}

xmx::Weight bf16_matrix(sycl::queue& q, const gguf::Tensor& t) {
  uint8_t* dev = sycl::malloc_device<uint8_t>(t.nbytes, q);
  if (!dev) throw std::runtime_error("qwen4 qsa extras: out of device memory");
  q.memcpy(dev, t.data, t.nbytes).wait();
  xmx::Weight w = xmx::repack(q, ref::Weight{t.type, int64_t(t.ne[0]), int64_t(t.ne[1]), dev, t.nbytes / t.ne[1]});
  q.wait();
  sycl::free(dev, q);
  return w;
}

constexpr int kBatch = 256;  // prefill queries a batch (its scores: [kBatch][stride] floats)

struct LayerState {
  int layer = -1;
  Weights w;
  xmx::Weight idx_q, idx_k;  // F16 tiles: 2048 -> 512 and 2048 -> 128
  HostPool host;
  float* pooled = nullptr;   // [pages][128]
  std::vector<Cache> cache;  // per slot
  std::vector<Indexer> idx;  // per slot
  std::vector<int32_t> step; // per slot
};

class Qsa final : public Extras {
 public:
  Qsa(sycl::queue& q, const model::Qwen4Model& m, const QsaConfig& c) : q_(q), c_(c) {
    const model::Qwen4Config& mc = m.config();
    rope_ = make_rope(mc.rope_base);
    pages_ = (c.pool_positions + kBlock - 1) / kBlock + 1;
    max_blocks_ = int((c.max_ctx + kBlock - 1) / kBlock) + 8;
    stride_ = max_blocks_ + 8;
    for (int l = 0; l < mc.n_layer; ++l)
      if (!mc.recurrent[size_t(l)]) {
        if (mc.compress_ratio[size_t(l)] <= 0) throw std::runtime_error("qwen4 qsa extras: a full layer without QSA");
        const std::string b = "blk." + std::to_string(l) + ".";
        LayerState s;
        s.layer = l;
        s.w.q_norm = up_f32(q, need(m, b + "attn_q_norm.weight"), kDim);
        s.w.k_norm = up_f32(q, need(m, b + "attn_k_norm.weight"), kDim);
        s.w.idx_q_norm = up_f32(q, need(m, b + "indexer.q_norm.weight"), kIdxDim);
        s.w.idx_k_norm = up_f32(q, need(m, b + "indexer.k_norm.weight"), kIdxDim);
        s.idx_q = bf16_matrix(q, need(m, b + "indexer.q_proj.weight"));
        s.idx_k = bf16_matrix(q, need(m, b + "indexer.k_proj.weight"));
        s.host = alloc_host_pool(q, pages_);
        s.pooled = sycl::malloc_device<float>(size_t(pages_) * kIdxDim, q);
        if (!s.pooled) throw std::runtime_error("qwen4 qsa extras: out of device memory for the pooled keys");
        q.memset(s.pooled, 0, size_t(pages_) * kIdxDim * 4);
        for (int sl = 0; sl < c.n_slots; ++sl) {
          s.cache.push_back(alloc_cache(q, c.cache_blocks, max_blocks_));
          reset_cache(q, s.cache.back());
          s.idx.push_back(alloc_indexer(q, s.pooled));
          s.step.push_back(0);
        }
        layer_index_[l] = int(layers_.size());
        layers_.push_back(std::move(s));
      }
    for (int sl = 0; sl < c.n_slots; ++sl) {
      ptab_dev_.push_back(sycl::malloc_device<int32_t>(size_t(max_blocks_), q));
      ptab_host_.emplace_back();
    }
    for (int64_t p = pages_ - 1; p >= 0; --p) free_.push_back(int32_t(p));
    const int64_t R = c.max_rows;
    qfull_ = dev(R * 8192), k_ = dev(R * 512), v_ = dev(R * 512), kraw_ = dev(R * 128), qraw_ = dev(R * 512);
    qo_ = dev(R * 4096), go_ = dev(R * 4096);
    scores_ = dev(int64_t(kBatch) * stride_);
    sel_ = sycl::malloc_device<int32_t>(size_t(kBatch) * kTop, q);
    nsel_ = sycl::malloc_device<int32_t>(kBatch, q);
    ts_ = sycl::malloc_device<int32_t>(kBatch, q);
    tc_ = sycl::malloc_device<int32_t>(kBatch, q);
    slots_ = sycl::malloc_device<int32_t>(kEntries, q);
    miss_ = sycl::malloc_device<int32_t>(2 * kEntries, q);
    asx_ = alloc_attn_scratch(q, kBatch);
    act_ = xmx::alloc_activations(q, R, mc.n_embd);
    const int64_t stage_blocks = max_blocks_;
    stage_ = sycl::malloc_device<uint8_t>(size_t(stage_blocks) * kPageBytes, q);
    if (!stage_) throw std::runtime_error("qwen4 qsa extras: out of device memory for the prefill stage");
    q.wait();
  }
  ~Qsa() override {
    q_.wait();
    for (auto& s : layers_) {
      free_host_pool(q_, s.host);
      sycl::free(s.pooled, q_);
      for (auto& c : s.cache) free_cache(q_, c);
      for (auto& i : s.idx) free_indexer(q_, i);
    }
    for (auto p : ptab_dev_) sycl::free(p, q_);
    for (void* p : owned_) sycl::free(p, q_);
    free_attn_scratch(q_, asx_);
    sycl::free(sel_, q_), sycl::free(nsel_, q_), sycl::free(ts_, q_), sycl::free(tc_, q_), sycl::free(slots_, q_), sycl::free(miss_, q_), sycl::free(stage_, q_);
  }

  void ple(sycl::queue&, int, const Rows&, float*) override { no("ple"); }
  void hc_mix(sycl::queue&, int, bool, const float*, int64_t, float*, float*) override { no("hc_mix"); }
  void hc_combine(sycl::queue&, const float*, const float*, int64_t, float*) override { no("hc_combine"); }
  void hc_head(sycl::queue&, const float*, int64_t, float*) override { no("hc_head"); }

  void release(int slot) override {
    for (int32_t p : ptab_host_[size_t(slot)]) free_.push_back(p);
    ptab_host_[size_t(slot)].clear();
    for (auto& s : layers_) {
      reset_cache(q_, s.cache[size_t(slot)]);
      s.step[size_t(slot)] = 0;
    }
  }

  void attention(sycl::queue& q, int layer, const Rows& rows, const float* cur, const float* qkv, float* att) override {
    auto it = layer_index_.find(layer);
    if (it == layer_index_.end()) throw std::runtime_error("qwen4 qsa extras: not a QSA layer");
    LayerState& L = layers_[size_t(it->second)];
    const int64_t T = rows.n, E = 2048;
    if (T > c_.max_rows) throw std::runtime_error("qwen4 qsa extras: more rows than max_rows");
    // the raw projections apart (prep wants [R][16][512], [R][2][256], [R][2][256] contiguous) and the indexer's
    eklow::qwen4::copy_cols(q, qkv, 9216, T, 8192, qfull_);
    eklow::qwen4::copy_cols(q, qkv + 8192, 9216, T, 512, k_);
    eklow::qwen4::copy_cols(q, qkv + 8704, 9216, T, 512, v_);
    for (const auto& ch : rows.chunks) {
      // pages for the blocks the chunk reaches, the slot's page table
      auto& pt = ptab_host_[size_t(ch.slot)];
      const size_t need_blocks = size_t((ch.start_pos + ch.n + kBlock - 1) / kBlock);
      if (pt.size() < need_blocks) {
        const size_t from = pt.size();
        for (size_t b = from; b < need_blocks; ++b) {
          if (free_.empty()) throw std::runtime_error("qwen4 qsa extras: the K/V pool is full");
          pt.push_back(free_.back());
          free_.pop_back();
        }
        if (int64_t(need_blocks) > max_blocks_) throw std::runtime_error("qwen4 qsa extras: a sequence past max_ctx");
        q.memcpy(ptab_dev_[size_t(ch.slot)] + from, pt.data() + from, (need_blocks - from) * 4);
      }
      const int32_t* ptab = ptab_dev_[size_t(ch.slot)];
      // the indexer's projections of the chunk's rows, on the matrix units in fp16
      act_.k = E;
      xmx::quantize(q, cur + ch.row0 * E, ch.n, act_, true);
      xmx::matmul(q, act_, L.idx_q, qraw_ + ch.row0 * 512);
      xmx::matmul(q, act_, L.idx_k, kraw_ + ch.row0 * 128);
      const float* qf = qfull_ + ch.row0 * 8192;
      const float *kk = k_ + ch.row0 * 512, *vv = v_ + ch.row0 * 512;
      float* qo = qo_ + ch.row0 * 4096;
      float* go = go_ + ch.row0 * 4096;
      float* out = att + ch.row0 * 4096;
      Indexer& idx = L.idx[size_t(ch.slot)];
      if (ch.n == 1) {
        Cache& cache = L.cache[size_t(ch.slot)];
        const int64_t pos = ch.start_pos;
        prep(q, L.w, rope_, qf, kk, vv, pos, 1, ptab, L.host, Mirror{cache.data, cache.map}, qo, go);
        idx_pool(q, L.w, rope_, kraw_ + ch.row0 * 128, pos, 1, ptab, idx);
        idx_scores(q, L.w, rope_, qraw_ + ch.row0 * 512, pos, 1, ptab, idx, scores_, stride_);
        select(q, scores_, stride_, pos, 1, sel_, nsel_);
        resolve(q, cache, sel_, nsel_, pos, ++L.step[size_t(ch.slot)], slots_, tc_, miss_);
        gather(q, cache, miss_, ptab, L.host);
        Picks pk{slots_, kEntries, nsel_, slots_ + kTop, tc_};
        attend(q, cache.data, qo, go, pk, 1, asx_, out);
        stage_hook(q, layer, ch.slot, pos, 1, qo, out);
        if (c_.on_picks || c_.on_misses) {
          int32_t n = 0, m = 0;
          std::vector<int32_t> sel(kTop);
          q.memcpy(&n, nsel_, 4);
          q.memcpy(sel.data(), sel_, kTop * 4);
          q.memcpy(&m, cache.ctl, 4).wait();
          if (c_.on_picks) c_.on_picks(layer, ch.slot, pos, sel.data(), n);
          if (c_.on_misses) c_.on_misses(layer, ch.slot, pos, m);
        }
      } else {
        const int64_t pos0 = ch.start_pos;
        const int64_t before = (pos0 + kBlock - 1) / kBlock;
        if (before > 0) stage_from_host(q, stage_, ptab, before, L.host);
        prep(q, L.w, rope_, qf, kk, vv, pos0, int(ch.n), ptab, L.host, Mirror{stage_, nullptr}, qo, go);
        idx_pool(q, L.w, rope_, kraw_ + ch.row0 * 128, pos0, int(ch.n), ptab, idx);
        for (int64_t b0 = 0; b0 < ch.n; b0 += kBatch) {
          const int nb = int(std::min<int64_t>(kBatch, ch.n - b0));
          std::vector<int32_t> ts(static_cast<size_t>(nb)), tc(static_cast<size_t>(nb));
          for (int i = 0; i < nb; ++i) ts[size_t(i)] = int32_t((pos0 + b0 + i) / kBlock), tc[size_t(i)] = int32_t((pos0 + b0 + i + 1) % kBlock);
          q.memcpy(ts_, ts.data(), size_t(nb) * 4);
          q.memcpy(tc_, tc.data(), size_t(nb) * 4);
          idx_scores(q, L.w, rope_, qraw_ + (ch.row0 + b0) * 512, pos0 + b0, nb, ptab, idx, scores_, stride_);
          select(q, scores_, stride_, pos0 + b0, nb, sel_, nsel_);
          Picks pk{sel_, kTop, nsel_, ts_, tc_};
          attend(q, stage_, qo + b0 * 4096, go + b0 * 4096, pk, nb, asx_, out + b0 * 4096);
          if (c_.on_picks) {
            std::vector<int32_t> sel(static_cast<size_t>(nb) * kTop), ns(static_cast<size_t>(nb));
            q.memcpy(sel.data(), sel_, sel.size() * 4);
            q.memcpy(ns.data(), nsel_, ns.size() * 4).wait();
            for (int i = 0; i < nb; ++i) c_.on_picks(layer, ch.slot, pos0 + b0 + i, &sel[size_t(i) * kTop], ns[size_t(i)]);
          }
          stage_hook(q, layer, ch.slot, pos0 + b0, nb, qo + b0 * 4096, out + b0 * 4096);
        }
      }
    }
  }

  void stage_hook(sycl::queue& q, int layer, int slot, int64_t pos0, int n, const float* qo, const float* att) {
    if (!c_.on_stage) return;
    std::vector<float> v(size_t(n) * 4096);
    q.memcpy(v.data(), qo, v.size() * 4).wait();
    c_.on_stage("Qcur", layer, slot, pos0, n, v);
    q.memcpy(v.data(), att, v.size() * 4).wait();
    c_.on_stage("attn_gated", layer, slot, pos0, n, v);
  }

 private:
  float* dev(int64_t n) {
    float* p = sycl::malloc_device<float>(size_t(n), q_);
    if (!p) throw std::runtime_error("qwen4 qsa extras: out of device memory");
    owned_.push_back(p);
    return p;
  }
  sycl::queue& q_;
  QsaConfig c_;
  Rope rope_;
  int64_t pages_ = 0, max_blocks_ = 0, stride_ = 0;
  std::vector<LayerState> layers_;
  std::map<int, int> layer_index_;
  std::vector<int32_t*> ptab_dev_;
  std::vector<std::vector<int32_t>> ptab_host_;
  std::vector<int32_t> free_;
  std::vector<void*> owned_;
  float *qfull_, *k_, *v_, *kraw_, *qraw_, *qo_, *go_, *scores_;
  int32_t *sel_, *nsel_, *ts_, *tc_, *slots_, *miss_;
  uint8_t* stage_;
  AttnScratch asx_;
  xmx::Activations act_;
};

}  // namespace

std::unique_ptr<Extras> make_qsa(sycl::queue& q, const model::Qwen4Model& m, const QsaConfig& c) { return std::make_unique<Qsa>(q, m, c); }

}  // namespace eklow::engine::qwen4
