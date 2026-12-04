#include "engine/qsa_extras.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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

constexpr int kBatch = 1024;
constexpr int64_t kDecodePathRows = 8;  // chunks of up to this many rows take the decode path (cache, resolve_rows, the same split count as one row)
constexpr int kHist = 32;  // raw indexer keys kept per (layer, slot) for rollbacks  // prefill queries a batch (its scores: [kBatch][stride] floats)

struct LayerState {
  int layer = -1;
  Weights w;
  xmx::Weight idx_q, idx_k;  // F16 tiles: 2048 -> 512 and 2048 -> 128
  HostPool host;
  sycl::half* pooled = nullptr;  // [pages][128] fp16
  std::vector<Cache> cache;  // per slot
  std::vector<Indexer> idx;  // per slot
  std::vector<int32_t> step; // per slot
  std::vector<float*> hist;  // per slot: the indexer's last kHist raw keys by position % kHist (a rollback restores the ring from them)
  std::vector<int32_t*> hist_rp;  // per slot: [3][kHist], the M-RoPE position of each of those rows (the ring's first member is the block start's)
};

class Qsa final : public Extras {
 public:
  Qsa(sycl::queue& q, const model::Qwen4Model& m, const QsaConfig& c) : q_(q), c_(c) {
    const model::Qwen4Config& mc = m.config();
    rope_ = make_rope(mc.rope_base);
    pages_ = (c.pool_positions + kBlock - 1) / kBlock + 1;
    max_blocks_ = int((c.max_ctx + kBlock - 1) / kBlock) + 8;
    stride_ = max_blocks_ + 8;
    n_trunk_ = 0;
    for (int l = 0; l < mc.n_layer + (c.mtp ? 1 : 0); ++l)
      if (l == mc.n_layer || !mc.recurrent[size_t(l)]) {  // the MTP block (layer n_layer) is a QSA layer after the trunk
        if (l < mc.n_layer && mc.compress_ratio[size_t(l)] <= 0) throw std::runtime_error("qwen4 qsa extras: a full layer without QSA");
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
        s.pooled = sycl::malloc_device<sycl::half>(size_t(pages_) * kIdxDim, q);
        if (!s.pooled) throw std::runtime_error("qwen4 qsa extras: out of device memory for the pooled keys");
        q.memset(s.pooled, 0, size_t(pages_) * kIdxDim * 2);
        for (int sl = 0; sl < c.n_slots; ++sl) {
          s.cache.push_back(alloc_cache(q, c.cache_blocks, max_blocks_));
          reset_cache(q, s.cache.back());
          s.idx.push_back(alloc_indexer(q, s.pooled));
          s.step.push_back(0);
          s.hist.push_back(sycl::malloc_device<float>(size_t(kHist) * kIdxDim, q));
          if (!s.hist.back()) throw std::runtime_error("qwen4 qsa extras: out of device memory");
          q.memset(s.hist.back(), 0, size_t(kHist) * kIdxDim * 4);
          s.hist_rp.push_back(sycl::malloc_device<int32_t>(size_t(3 * kHist), q));
          if (!s.hist_rp.back()) throw std::runtime_error("qwen4 qsa extras: out of device memory");
          q.memset(s.hist_rp.back(), 0, size_t(3 * kHist) * 4);
        }
        if (l < mc.n_layer) n_trunk_ = int(layers_.size()) + 1;
        layer_index_[l] = int(layers_.size());
        layers_.push_back(std::move(s));
      }
    for (int sl = 0; sl < c.n_slots; ++sl) {
      ptab_dev_.push_back(sycl::malloc_device<int32_t>(size_t(max_blocks_), q));
      ptab_host_.emplace_back();
    }
    for (int64_t p = pages_ - 1; p >= 0; --p) free_.push_back(int32_t(p));
    refs_.assign(size_t(pages_), 0);
    written_.assign(size_t(c.n_slots), 0);
    mtp_layer_ = c.mtp ? mc.n_layer : -1;
    mtp_written_.assign(size_t(c.n_slots), 0);
    const int64_t R = c.max_rows;
    kraw_ = dev(R * 128), qraw_ = dev(R * 512);
    qo_ = kKvMode == 4 && !c.on_stage ? nullptr : dev(R * 4096);  // fp32 q: the hook, or the scalar kernel
    go_ = kKvMode == 4 ? nullptr : dev(R * 4096);  // the gate is read from the projections where it lies (the scalar kernel wants it packed)
    qb_ = static_cast<sycl::half*>(sycl::malloc_device(size_t(R) * 4096 * sizeof(sycl::half), q));
    if (!qb_) throw std::runtime_error("qwen4 qsa extras: out of device memory");
    owned_.push_back(qb_);
    scores_ = dev(score_cap_);
    sel_ = sycl::malloc_device<int32_t>(size_t(kBatch) * kTop, q);
    nsel_ = sycl::malloc_device<int32_t>(kBatch, q);
    ts_ = sycl::malloc_device<int32_t>(kBatch, q);
    tc_ = sycl::malloc_device<int32_t>(kBatch, q);
    slots_ = sycl::malloc_device<int32_t>(size_t(kResolveRows) * kEntries, q);
    tslot_ = sycl::malloc_device<int32_t>(kResolveRows, q);
    miss_ = sycl::malloc_device<int32_t>(size_t(2) * kResolveRows * kEntries, q);
    asx_ = alloc_attn_scratch(q, kBatch);
    act_ = xmx::alloc_activations(q, R, mc.n_embd);
    int64_t want_blocks = c.stage_blocks;
    if (const char* e = std::getenv("EKLOW_QSA_STAGE_BLOCKS")) want_blocks = std::atoll(e);  // (a test: the windows at a depth the stage would hold)
    stage_blocks_ = std::min<int64_t>(max_blocks_, std::max<int64_t>(want_blocks, 64));  // a chunk reaching past it goes through the stage a window at a time
    stage_ = sycl::malloc_device<uint8_t>(size_t(stage_blocks_) * kPageBytes, q);
    if (stage_blocks_ < max_blocks_) {  // the windows share the whole chunk's picks and keep a running maximum and sum a row and head
      sel_all_ = sycl::malloc_device<int32_t>(size_t(R) * kTop, q), nsel_all_ = sycl::malloc_device<int32_t>(size_t(R), q);
      ts_all_ = sycl::malloc_device<int32_t>(size_t(R), q), tc_all_ = sycl::malloc_device<int32_t>(size_t(R), q);
      cm_ = dev(R * kHeads), cl_ = dev(R * kHeads);
      if (!sel_all_ || !nsel_all_ || !ts_all_ || !tc_all_) throw std::runtime_error("qwen4 qsa extras: out of device memory for the windowed prefill");
    }
    if (!stage_) throw std::runtime_error("qwen4 qsa extras: out of device memory for the prefill stage");
    overlap_ = c.overlap_stage || std::getenv("EKLOW_QSA_OVERLAP") != nullptr;
    if (overlap_) {
      uint8_t* s2 = sycl::malloc_device<uint8_t>(size_t(stage_blocks_) * kPageBytes, q);
      if (!s2) throw std::runtime_error("qwen4 qsa extras: out of device memory for the second stage");
      bufs_[0] = stage_, bufs_[1] = s2;
      q2_ = std::make_unique<sycl::queue>(q.get_context(), q.get_device(), sycl::property_list{sycl::property::queue::in_order{}});
    }
    {  // what the extras hold on the card, and in pinned host memory
      const double MiB = 1048576.0;
      const double nl = double(layers_.size());
      const double pooled_b = nl * double(pages_) * kIdxDim * 2, cache_b = nl * c.n_slots * (double(c.cache_blocks) * kPageBytes + double(max_blocks_) * 4 + c.cache_blocks * 8.0),
                   stage_b = double(stage_blocks_) * kPageBytes + (stage_blocks_ < max_blocks_ ? double(R) * (kTop * 4 + 8 + 2 * kHeads * 4) : 0.0),
                   rows_b = double(R) * (128 * 4 + 512 * 4 + 4096 * 2 + 2048 * 2 + (qo_ ? 4096 * 4 : 0) + (go_ ? 4096 * 4 : 0)), scores_b = double(score_cap_) * 4,
                   weights_b = nl * 2048.0 * (512 + 128) * 2,
                   attn_b = double(std::min<int64_t>(kMaxSplitRows, kBatch * kMaxSplits)) * kHeads * (kDim + 2) * 4,
                   other_b = double(kBatch) * (kTop * 4 + 12) + double(kResolveRows) * kEntries * 12 + c.n_slots * double(max_blocks_) * 4 + nl * c.n_slots * (kHist * (kIdxDim * 4 + 12) + 4 * kIdxDim * 4);
      std::fprintf(stderr,
                   "qwen4 qsa extras: %.0f MiB on the card (pooled keys %.0f, decode caches %.0f, prefill stage %.0f for %lld blocks, per-row buffers %.0f for %lld rows, scores %.0f, "
                   "indexer weights %.0f, attention partials %.0f, other %.0f); %.2f GiB of pinned host memory for the K/V of %lld positions\n",
                   (pooled_b + cache_b + stage_b + rows_b + scores_b + weights_b + attn_b + other_b) / MiB, pooled_b / MiB, cache_b / MiB, stage_b / MiB, (long long)stage_blocks_, rows_b / MiB,
                   (long long)R, scores_b / MiB, weights_b / MiB, attn_b / MiB, other_b / MiB, double(layers_.size()) * double(pages_) * kPageBytes / double(1ull << 30),
                   (long long)c.pool_positions);
    }
    q.wait();
  }
  ~Qsa() override {
    for (const auto& [k, v] : hs_map_) std::fprintf(stderr, "qsa host section: %-14s %.1f us total\n", k.c_str(), v);
    for (const auto& [k, v] : prof_map_) std::fprintf(stderr, "qsa prof: %-8s %.3f s in %ld calls, the longest %.3f s\n", k.c_str(), v, prof_n_[k], prof_max_[k]);
    if (host_time_)
      for (int n = 0; n < 10; ++n)
        if (host_stats_[n].calls) std::fprintf(stderr, "qsa host time: %s%d rows: %.1f us a layer call, %.1f kernels, %ld calls\n", n == 9 ? ">" : "", n == 9 ? 8 : n, host_stats_[n].us / host_stats_[n].calls, double(host_stats_[n].kernels) / host_stats_[n].calls, host_stats_[n].calls);
    q_.wait();
    for (auto& s : layers_) {
      free_host_pool(q_, s.host);
      sycl::free(s.pooled, q_);
      for (auto& c : s.cache) free_cache(q_, c);
      for (auto& i : s.idx) free_indexer(q_, i);
      for (auto h : s.hist) sycl::free(h, q_);
      for (auto h : s.hist_rp) sycl::free(h, q_);
    }
    for (auto p : ptab_dev_) sycl::free(p, q_);
    for (void* p : owned_) sycl::free(p, q_);
    free_attn_scratch(q_, asx_);
    sycl::free(sel_, q_), sycl::free(nsel_, q_), sycl::free(ts_, q_), sycl::free(tc_, q_), sycl::free(slots_, q_), sycl::free(tslot_, q_), sycl::free(miss_, q_), sycl::free(stage_, q_);
    if (bufs_[1]) sycl::free(bufs_[1], q_);
    for (int32_t* p : {sel_all_, nsel_all_, ts_all_, tc_all_}) if (p) sycl::free(p, q_);
  }

  void ple(sycl::queue&, int, const Rows&, float*) override { no("ple"); }
  void hc_mix(sycl::queue&, int, bool, const float*, int64_t, float*, float*) override { no("hc_mix"); }
  void hc_combine(sycl::queue&, const float*, const float*, int64_t, float*) override { no("hc_combine"); }
  void hc_head(sycl::queue&, const float*, int64_t, float*) override { no("hc_head"); }

  void release(int slot) override {
    for (int32_t p : ptab_host_[size_t(slot)]) unref(p);
    ptab_host_[size_t(slot)].clear();
    written_[size_t(slot)] = 0;
    mtp_written_[size_t(slot)] = 0;
    for (auto& s : layers_) {
      reset_cache(q_, s.cache[size_t(slot)]);
      s.step[size_t(slot)] = 0;
    }
  }

  // ---- slots on one pool, snapshots and rollback (Q3) ---------------------------------------------------------------------------
  // The K/V pages of the pool are shared by reference: a page is free at 0 references; a slot's page table and each snapshot hold one
  // each. Only a slot's partial tail block is ever written, so a page shared with a snapshot is copied (copy-on-write) when a rollback
  // makes it the tail again; a snapshot takes a private copy of the tail block it holds, and restore copies it into a fresh page.
  void reserve(const std::vector<Rows::Span>& chunks) override {
    int64_t need = 0;
    for (const auto& sp : chunks) {
      const int64_t end = sp.start_pos + sp.n;
      if (end > c_.max_ctx) throw PoolFull("qwen4 qsa extras: a sequence past max_ctx");
      need += std::max<int64_t>(0, (end + kBlock - 1) / kBlock - int64_t(ptab_host_[size_t(sp.slot)].size()));
    }
    if (need > int64_t(free_.size())) throw PoolFull("qwen4 qsa extras: the K/V pool is full");
    for (const auto& sp : chunks) ensure_pages(sp.slot, sp.start_pos + sp.n);
  }
  int64_t free_positions() const override { return int64_t(free_.size()) * kBlock; }

  struct Snap final : Extras::State {
    Qsa* owner = nullptr;
    std::vector<int32_t> pages;  // the full blocks, a reference each
    std::vector<uint8_t> tail;   // the partial block's page of every layer ([layers][kPageBytes]) when pos % 4 != 0
    std::vector<float> ring;     // [layers][4][128]
    std::vector<int32_t> ring_pos;  // [layers][3]
    ~Snap() override {
      for (int32_t p : pages) owner->unref(p);
    }
    uint64_t host_bytes() const override { return tail.size() + ring.size() * 4 + pages.size() * 4; }
  };

  std::unique_ptr<Extras::State> snapshot(int slot, int64_t pos) override {
    if (pos != written_[size_t(slot)]) throw std::runtime_error("qwen4 qsa extras: snapshot at a position that is not the slot's length");
    q_.wait();
    auto s = std::make_unique<Snap>();
    s->owner = this;
    const auto& pt = ptab_host_[size_t(slot)];
    const size_t full = size_t(pos / kBlock);
    for (size_t b = 0; b < full; ++b) {
      ++refs_[size_t(pt[b])];
      s->pages.push_back(pt[b]);
    }
    if (pos % kBlock) {
      s->tail.resize(layers_.size() * size_t(kPageBytes));
      for (size_t l = 0; l < layers_.size(); ++l) std::memcpy(&s->tail[l * kPageBytes], layers_[l].host.data + int64_t(pt[full]) * kPageBytes, kPageBytes);
    }
    s->ring.resize(layers_.size() * size_t(4 * kIdxDim));
    s->ring_pos.resize(layers_.size() * 3);
    for (size_t l = 0; l < layers_.size(); ++l) q_.memcpy(&s->ring[l * 4 * kIdxDim], layers_[l].idx[size_t(slot)].ring, 4 * kIdxDim * 4);
    for (size_t l = 0; l < layers_.size(); ++l) q_.memcpy(&s->ring_pos[l * 3], layers_[l].idx[size_t(slot)].ring_pos, 12);
    q_.wait();
    return s;
  }

  void restore(int slot, const Extras::State* st, int64_t pos) override {
    auto* s = static_cast<const Snap*>(st);
    if (!s) throw std::runtime_error("qwen4 qsa extras: restore without a state");
    if (!ptab_host_[size_t(slot)].empty()) throw std::runtime_error("qwen4 qsa extras: restore into a slot that was not released");
    const bool tail = pos % kBlock != 0;
    if (tail && free_.empty()) throw PoolFull("qwen4 qsa extras: the K/V pool is full (the restored tail block)");
    q_.wait();
    auto& pt = ptab_host_[size_t(slot)];
    for (int32_t p : s->pages) {
      ++refs_[size_t(p)];
      pt.push_back(p);
    }
    if (tail) {
      const int32_t p = take_page();
      pt.push_back(p);
      for (size_t l = 0; l < layers_.size(); ++l) std::memcpy(layers_[l].host.data + int64_t(p) * kPageBytes, &s->tail[l * kPageBytes], kPageBytes);
    }
    if (!pt.empty()) q_.memcpy(ptab_dev_[size_t(slot)], pt.data(), pt.size() * 4);
    for (size_t l = 0; l < layers_.size(); ++l) {
      LayerState& L = layers_[l];
      q_.memcpy(L.idx[size_t(slot)].ring, &s->ring[l * 4 * kIdxDim], 4 * kIdxDim * 4);
      q_.memcpy(L.idx[size_t(slot)].ring_pos, &s->ring_pos[l * 3], 12);
      if (pos % kBlock) for (int c = 0; c < 3; ++c) q_.memcpy(L.hist_rp[size_t(slot)] + c * kHist + (pos - pos % kBlock) % kHist, &s->ring_pos[l * 3 + c], 4);
      for (int64_t p = pos - pos % kBlock; p < pos; ++p) q_.memcpy(L.hist[size_t(slot)] + (p % kHist) * kIdxDim, &s->ring[l * 4 * kIdxDim + (p % kBlock) * kIdxDim], kIdxDim * 4);
    }
    q_.wait();
    written_[size_t(slot)] = pos;
    mtp_written_[size_t(slot)] = pos;
  }

  void truncate(int slot, int64_t pos) override {
    auto& pt = ptab_host_[size_t(slot)];
    const int64_t old = written_[size_t(slot)];
    if (pos > old) throw std::runtime_error("qwen4 qsa extras: truncate past the slot's length");
    if (pos == old) return;
    const int64_t keep = (pos + kBlock - 1) / kBlock;
    // the partial block that stays is written again: a page a snapshot also holds becomes a private copy first
    const bool cow = pos % kBlock != 0 && refs_[size_t(pt[size_t(pos / kBlock)])] > 1;
    if (pos % kBlock != 0 && pos - pos % kBlock < old - kHist) throw std::runtime_error("qwen4 qsa extras: truncate deeper than the indexer's kept keys");
    if (cow) {
      int64_t freed = 0;
      for (size_t b = size_t(keep); b < pt.size(); ++b) freed += refs_[size_t(pt[b])] == 1;
      if (int64_t(free_.size()) + freed < 1) throw PoolFull("qwen4 qsa extras: no page to copy a shared block into");
    }
    q_.wait();
    for (size_t b = size_t(keep); b < pt.size(); ++b) unref(pt[b]);
    pt.resize(size_t(keep));
    for (int li = 0; li < n_trunk_; ++li) invalidate_blocks(layers_[size_t(li)].cache[size_t(slot)], pos / kBlock, old / kBlock + 2);
    if (pos % kBlock != 0) {
      const size_t b = size_t(pos / kBlock);
      if (cow) {
        const int32_t src = pt[b], dst = take_page();
        for (auto& L : layers_) std::memcpy(L.host.data + int64_t(dst) * kPageBytes, L.host.data + int64_t(src) * kPageBytes, kPageBytes);  // (every layer's, the MTP block's too)
        unref(src);
        pt[b] = dst;
        q_.memcpy(ptab_dev_[size_t(slot)] + b, &pt[b], 4);
      }
      // the ring holds the raw keys of the block in progress: the rolled-back rows' keys may have replaced the ones before `pos`
      for (int li = 0; li < n_trunk_; ++li) {
        LayerState& L = layers_[size_t(li)];
        for (int64_t p = pos - pos % kBlock; p < pos; ++p)
          q_.memcpy(L.idx[size_t(slot)].ring + (p % kBlock) * kIdxDim, L.hist[size_t(slot)] + (p % kHist) * kIdxDim, kIdxDim * 4);
        for (int c = 0; c < 3; ++c) q_.memcpy(L.idx[size_t(slot)].ring_pos + c, L.hist_rp[size_t(slot)] + c * kHist + (pos - pos % kBlock) % kHist, 4);
      }
    }
    q_.wait();
    written_[size_t(slot)] = pos;
  }


  // The MTP layer's cells >= `cells` of the slot are forgotten (the draft chain's provisional pairs): their K/V are overwritten by the next
  // pairs, so what goes back is the indexer's ring (the keys of the block in progress) and the decode cache's entries.
  void truncate_layer(int layer, int slot, int64_t cells) override {
    if (layer != mtp_layer_) throw std::runtime_error("qwen4 qsa extras: truncate_layer is the MTP layer's");
    LayerState& L = layers_[size_t(layer_index_.at(layer))];
    const int64_t old = mtp_written_[size_t(slot)];
    if (cells > old) throw std::runtime_error("qwen4 qsa extras: truncate_layer past the layer's cells");
    if (cells == old) return;
    if (cells % kBlock != 0 && cells - cells % kBlock < old - kHist) throw std::runtime_error("qwen4 qsa extras: MTP truncate deeper than the indexer's kept keys");
    q_.wait();
    invalidate_blocks(L.cache[size_t(slot)], cells / kBlock, old / kBlock + 2);
    if (cells % kBlock != 0) {
      for (int64_t p = cells - cells % kBlock; p < cells; ++p)
        q_.memcpy(L.idx[size_t(slot)].ring + (p % kBlock) * kIdxDim, L.hist[size_t(slot)] + (p % kHist) * kIdxDim, kIdxDim * 4);
      for (int c = 0; c < 3; ++c) q_.memcpy(L.idx[size_t(slot)].ring_pos + c, L.hist_rp[size_t(slot)] + c * kHist + (cells - cells % kBlock) % kHist, 4);
    }
    q_.wait();
    mtp_written_[size_t(slot)] = cells;
  }
  // EKLOW_QSA_HOSTTIME=1: the host time of each attention() call (submission only) and the kernels it submitted, printed at exit by call size
  void attention(sycl::queue& q, int layer, const Rows& rows, const float* cur, const float* qkv, float* att) override {
    if (prof_) q.wait(), prof_t_ = std::chrono::steady_clock::now();
    if (!host_time_) return attention_impl(q, layer, rows, cur, qkv, att);
    const long l0 = g_launches;
    hs_t_ = std::chrono::steady_clock::now();
    const auto t0 = std::chrono::steady_clock::now();
    attention_impl(q, layer, rows, cur, qkv, att);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    auto& h = host_stats_[rows.n > 8 ? 9 : int(rows.n)];
    h.calls += 1, h.us += us, h.kernels += g_launches - l0;
  }
  void attention_impl(sycl::queue& q, int layer, const Rows& rows, const float* cur, const float* qkv, float* att) {
    auto it = layer_index_.find(layer);
    if (it == layer_index_.end()) throw std::runtime_error("qwen4 qsa extras: not a QSA layer");
    LayerState& L = layers_[size_t(it->second)];
    const int64_t T = rows.n, E = 2048;
    if (T > c_.max_rows) throw std::runtime_error("qwen4 qsa extras: more rows than max_rows");
    // the raw projections apart (prep wants [R][16][512], [R][2][256], [R][2][256] contiguous) and the indexer's
    for (const auto& ch : rows.chunks) {
      // pages for the blocks the chunk reaches, the slot's page table
      hs("entry", 0);
      ensure_pages(ch.slot, ch.start_pos + ch.n);
      hs("ensure_pages", 7);
      const int32_t* ptab = ptab_dev_[size_t(ch.slot)];
      if (layer == mtp_layer_) mtp_written_[size_t(ch.slot)] = ch.start_pos + ch.n;
      else written_[size_t(ch.slot)] = ch.start_pos + ch.n;
      // the indexer's projections of the chunk's rows, on the matrix units in fp16
      act_.k = E;
      xmx::quantize(q, cur + ch.row0 * E, ch.n, act_, true);
      xmx::matmul(q, act_, L.idx_q, qraw_ + ch.row0 * 512);
      xmx::matmul(q, act_, L.idx_k, kraw_ + ch.row0 * 128);
      Indexer& idx = L.idx[size_t(ch.slot)];
      // A single row, or a verify block's few rows together as one decode step (kResolveRows at a time: their scores and picks in one pass, the
      // cache looked up once for all, one attend; the picks of each row are what a decode run would have picked, and no layer's whole K/V is staged
      // for a handful of rows).
      // (a handful of plain rows goes the same way: a row's bits are the same as a verify row's, which the speculative paths rely on; Q3 "verify")
      if (ch.n == 1 || ch.verify || ch.n <= kDecodePathRows) {
        Cache& cache = L.cache[size_t(ch.slot)];
        for (int64_t i0 = 0; i0 < ch.n; i0 += kResolveRows) {
          const int nr = int(std::min<int64_t>(kResolveRows, ch.n - i0));
          const int64_t r0 = ch.row0 + i0, pos0 = ch.start_pos + i0;
          const RPos rp{rows.rpos_dev + r0, rows.n};
          const float* qf = qkv + r0 * 9216;
          const float *kk = qf + 8192, *vv = qf + 8704;
          float* qo = qo_ ? qo_ + r0 * 4096 : nullptr;
          float* go = go_ ? go_ + r0 * 4096 : nullptr;
          float* out = att + r0 * 4096;
          hs("idx_proj", 1);
          prep(q, L.w, rope_, qf, kk, vv, pos0, nr, ptab, L.host, Mirror{cache.data, cache.map}, qo, go, rp, qb_ + r0 * 4096, 9216, 9216);
          hs("prep", 0);
          idx_pool(q, L.w, rope_, kraw_ + r0 * 128, pos0, nr, ptab, idx, rp);
          hs("pool", 0);
          const int64_t sst = (pos0 + nr) / kBlock + 8;  // the scores rows only as long as the context
          idx_scores(q, L.w, rope_, qraw_ + r0 * 512, pos0, nr, ptab, idx, scores_, sst, rp);
          hs("scores", 0);
          select(q, scores_, sst, pos0, nr, sel_, nsel_);
          hs("select", 0);
          if (nr == 1) {
            resolve(q, cache, sel_, nsel_, pos0, ++L.step[size_t(ch.slot)], slots_, tc_, miss_);
            gather(q, cache, miss_, ptab, L.host);
            hs("resolve+gather", 0);
          } else {
            resolve_rows(q, cache, sel_, nsel_, pos0, nr, ++L.step[size_t(ch.slot)], slots_, tslot_, tc_, miss_);
            gather(q, cache, miss_, ptab, L.host, nr * kEntries);
          }
          Picks pk{slots_, kEntries, nsel_, nr == 1 ? slots_ + kTop : tslot_, tc_};
          hs("pre_attend", 3);
          attend(q, cache.data, qo, go ? go : qf + 256, pk, nr, asx_, out, qb_ + r0 * 4096, int(std::min<int64_t>(kTop, (pos0 + nr) / kBlock)), go ? kHeads * kDim : 9216,
                 go ? kDim : 512);
          hs("attend", 0);
          stage_hook(q, layer, ch.slot, pos0, nr, qo, out);
          if (c_.on_picks || c_.on_misses) {
            std::vector<int32_t> n(static_cast<size_t>(nr)), sel(static_cast<size_t>(nr) * kTop);
            int32_t m = 0;
            q.memcpy(n.data(), nsel_, size_t(nr) * 4);
            q.memcpy(sel.data(), sel_, sel.size() * 4);
            q.memcpy(&m, cache.ctl, 4).wait();
            for (int i = 0; i < nr; ++i) {
              if (c_.on_picks) c_.on_picks(layer, ch.slot, pos0 + i, &sel[size_t(i) * kTop], n[size_t(i)]);
              if (c_.on_misses) c_.on_misses(layer, ch.slot, pos0 + i, i == 0 ? m : 0);
            }
          }
        }
        hs("keep_raw", 5);
        keep_raw_keys(L, ch, rows);
        hs("keep_raw_keys", 6);
      } else {
        const float* qf = qkv + ch.row0 * 9216;
        const float *kk = qf + 8192, *vv = qf + 8704;
        float* qo = qo_ ? qo_ + ch.row0 * 4096 : nullptr;
        float* go = go_ ? go_ + ch.row0 * 4096 : nullptr;
        float* out = att + ch.row0 * 4096;
        const int64_t pos0 = ch.start_pos;
        ph(q, "pre");
        invalidate_blocks(L.cache[size_t(ch.slot)], ch.start_pos / kBlock, (ch.start_pos + ch.n + kBlock - 1) / kBlock + 1);
        // The layer's K/V of the blocks the chunk reaches go through the stage whole, or, where they do not fit it, a window at a time
        // (after the scores and picks of all the chunk's rows: the picks of a window's blocks are what its attend uses).
        const int64_t total_blocks = (pos0 + ch.n + kBlock - 1) / kBlock;
        const bool windowed = total_blocks > stage_blocks_;
        const int64_t before = (pos0 + kBlock - 1) / kBlock;
        uint8_t* stg = stage_;
        int sbuf = 0;
        if (!windowed && overlap_ && before > 0) {
          // the stage of the layer before this one's attend came in on the second queue, into the buffer the previous layer was not using
          if (pf_layer_ == layer && pf_slot_ == ch.slot && pf_before_ == before) {
            sbuf = pf_buf_;
            q.ext_oneapi_submit_barrier({ready_ev_});
          } else {
            q2_->wait();
            sbuf = cur_buf_ ^ 1;
            stage_from_host(q, bufs_[sbuf], ptab, before, L.host);
          }
          pf_layer_ = -1;
          cur_buf_ = sbuf;
          stg = bufs_[sbuf];
          const int nl = it->second + 1;
          if (nl < n_trunk_) {  // the next trunk layer's, on the other buffer once its last reader (the previous layer's attend) is done
            const int ob = sbuf ^ 1;
            if (free_valid_[ob]) q2_->ext_oneapi_submit_barrier({free_ev_[ob]});
            stage_from_host(*q2_, bufs_[ob], ptab, before, layers_[size_t(nl)].host);
            ready_ev_ = q2_->ext_oneapi_submit_barrier();
            pf_layer_ = layers_[size_t(nl)].layer, pf_slot_ = ch.slot, pf_before_ = before, pf_buf_ = ob;
          }
        } else if (!windowed && before > 0) {
          stage_from_host(q, stage_, ptab, before, L.host);
        }
        ph(q, "stage");
        const RPos rp{rows.rpos_dev + ch.row0, rows.n};
        prep(q, L.w, rope_, qf, kk, vv, pos0, int(ch.n), ptab, L.host, Mirror{windowed ? nullptr : stg, nullptr}, qo, go, rp, qb_ + ch.row0 * 4096, 9216, 9216);
        idx_pool(q, L.w, rope_, kraw_ + ch.row0 * 128, pos0, int(ch.n), ptab, idx, rp);
        keep_raw_keys(L, ch, rows);
        ph(q, "prep");
        const int64_t sst = (pos0 + ch.n) / kBlock + 8;  // a scores row as long as the context at the chunk's end; the batch as many rows as the scores buffer holds
        const int64_t nbat = std::max<int64_t>(1, std::min<int64_t>(kBatch, score_cap_ / sst));
        for (int64_t b0 = 0; b0 < ch.n; b0 += nbat) {
          const int nb = int(std::min<int64_t>(nbat, ch.n - b0));
          int32_t *selp = windowed ? sel_all_ + b0 * kTop : sel_, *nselp = windowed ? nsel_all_ + b0 : nsel_, *tsp = windowed ? ts_all_ + b0 : ts_,
                  *tcp = windowed ? tc_all_ + b0 : tc_;
          {  // the rows' tail blocks (a block of the chunk: the stage's slot is the block) and valid cells, on the card
            const int64_t p0 = pos0 + b0;
            q.parallel_for(sycl::range<1>(size_t(nb)), [=](sycl::id<1> id) {
              const int64_t p = p0 + int64_t(id[0]);
              tsp[id[0]] = int32_t(p / kBlock);
              tcp[id[0]] = int32_t((p + 1) % kBlock);
            });
          }
          idx_scores(q, L.w, rope_, qraw_ + (ch.row0 + b0) * 512, pos0 + b0, nb, ptab, idx, scores_, sst, RPos{rows.rpos_dev + ch.row0 + b0, rows.n});
          ph(q, "scores");
          select(q, scores_, sst, pos0 + b0, nb, selp, nselp);
          ph(q, "select");
          if (!windowed) {
            Picks pk{selp, kTop, nselp, tsp, tcp};
            attend(q, stg, qo ? qo + b0 * 4096 : nullptr, go ? go + b0 * 4096 : qf + b0 * 9216 + 256, pk, nb, asx_, out + b0 * 4096, qb_ + (ch.row0 + b0) * 4096,
                   int(std::min<int64_t>(kTop, (pos0 + b0 + nb) / kBlock)), go ? kHeads * kDim : 9216, go ? kDim : 512);
            ph(q, "attend");
            stage_hook(q, layer, ch.slot, pos0 + b0, nb, qo ? qo + b0 * 4096 : nullptr, out + b0 * 4096);
          }
          if (c_.on_picks) {
            std::vector<int32_t> sel(static_cast<size_t>(nb) * kTop), ns(static_cast<size_t>(nb));
            q.memcpy(sel.data(), selp, sel.size() * 4);
            q.memcpy(ns.data(), nselp, ns.size() * 4).wait();
            for (int i = 0; i < nb; ++i) c_.on_picks(layer, ch.slot, pos0 + b0 + i, &sel[size_t(i) * kTop], ns[size_t(i)]);
          }
        }
        if (windowed) {
          const int64_t nw = (total_blocks + stage_blocks_ - 1) / stage_blocks_, wsz = (total_blocks + nw - 1) / nw;
          for (int64_t w = 0; w < nw; ++w) {
            const int64_t w0 = w * wsz, wn = std::min(wsz, total_blocks - w0);
            stage_from_host(q, stage_, ptab + w0, wn, L.host);
            AttnWindow win;
            win.w0 = int32_t(w0), win.wn = int32_t(wn), win.carry_in = w > 0, win.carry_out = w + 1 < nw, win.cm = cm_, win.cl = cl_;
            Picks pk{sel_all_, kTop, nsel_all_, ts_all_, tc_all_};
            attend(q, stage_, nullptr, go ? go : qf + 256, pk, int(ch.n), asx_, out, qb_ + ch.row0 * 4096, int(std::min<int64_t>(kTop, total_blocks)),
                   go ? kHeads * kDim : 9216, go ? kDim : 512, &win);
          }
          stage_hook(q, layer, ch.slot, pos0, int(ch.n), qo, out);
        }
        if (overlap_ && !windowed && before > 0) free_ev_[sbuf] = q.ext_oneapi_submit_barrier(), free_valid_[sbuf] = true;
      }
    }
  }

  // EKLOW_QSA_PROF=1: the prefill phases of a layer call, each timed to its own queue wait (the host and the card together)
  // EKLOW_QSA_HOSTTIME: the host time between submission points of a decode call, by name
  void hs(const char* n, int) {
    if (!host_time_) return;
    const auto t = std::chrono::steady_clock::now();
    hs_map_[n] += std::chrono::duration<double, std::micro>(t - hs_t_).count();
    hs_t_ = t;
  }
  void ph(sycl::queue& q, const char* n) {
    if (!prof_) return;
    q.wait();
    const auto t = std::chrono::steady_clock::now();
    const double d = std::chrono::duration<double>(t - prof_t_).count();
    prof_map_[n] += d;
    auto& mx = prof_max_[n];
    mx = std::max(mx, d);
    ++prof_n_[n];
    prof_t_ = t;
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
  int32_t take_page() {
    if (free_.empty()) throw PoolFull("qwen4 qsa extras: the K/V pool is full");
    const int32_t p = free_.back();
    free_.pop_back();
    refs_[size_t(p)] = 1;
    return p;
  }
  void unref(int32_t p) {
    if (--refs_[size_t(p)] == 0) free_.push_back(p);
  }
  // The slot's page table covers positions [0, upto).
  void ensure_pages(int slot, int64_t upto) {
    auto& pt = ptab_host_[size_t(slot)];
    const size_t need_blocks = size_t((upto + kBlock - 1) / kBlock);
    if (pt.size() >= need_blocks) return;
    if (int64_t(need_blocks) > max_blocks_) throw PoolFull("qwen4 qsa extras: a sequence past max_ctx");
    const size_t from = pt.size();
    for (size_t b = from; b < need_blocks; ++b) pt.push_back(take_page());
    q_.memcpy(ptab_dev_[size_t(slot)] + from, pt.data() + from, (need_blocks - from) * 4);
  }
  // The decode cache's entries for blocks [b0, b1) go (their cells changed behind its back, or are being forgotten).
  void invalidate_blocks(Cache& c, int64_t b0, int64_t b1) {
    b1 = std::min<int64_t>(b1, c.max_blocks);
    if (b1 <= b0) return;
    int32_t *map = c.map, *owner = c.owner, *stamp = c.stamp;
    q_.parallel_for(sycl::range<1>(size_t(b1 - b0)), [=](sycl::id<1> id) {
      const int b = int(b0 + int64_t(id[0]));
      const int s = map[b];
      if (s >= 0) {
        owner[s] = -1;
        stamp[s] = -(1 << 29);
        map[b] = -1;
      }
    });
  }
  // The chunk's last raw indexer keys (kraw_ of the layer just run), by position % kHist.
  void keep_raw_keys(LayerState& L, const Rows::Span& ch, const Rows& rows) {
    float* h = L.hist[size_t(ch.slot)];
    int32_t* hr = L.hist_rp[size_t(ch.slot)];
    const int64_t m = std::min<int64_t>(ch.n, kHist);
    for (int64_t i = ch.n - m; i < ch.n;) {
      const int64_t p = ch.start_pos + i, run = std::min<int64_t>(ch.n - i, kHist - p % kHist);
      q_.memcpy(h + (p % kHist) * kIdxDim, kraw_ + (ch.row0 + i) * kIdxDim, size_t(run) * kIdxDim * 4);
      for (int c = 0; c < 3; ++c) q_.memcpy(hr + c * kHist + p % kHist, rows.rpos_dev + c * rows.n + ch.row0 + i, size_t(run) * 4);
      i += run;
    }
  }
  float* dev(int64_t n) {
    float* p = sycl::malloc_device<float>(size_t(n), q_);
    if (!p) throw std::runtime_error("qwen4 qsa extras: out of device memory");
    owned_.push_back(p);
    return p;
  }
  sycl::queue& q_;
  QsaConfig c_;
  Rope rope_;
  int64_t pages_ = 0, max_blocks_ = 0, stride_ = 0, score_cap_ = int64_t(4) << 20;  // floats of the scores buffer (16 MiB)
  std::vector<LayerState> layers_;
  std::map<int, int> layer_index_;
  std::vector<int32_t*> ptab_dev_;
  std::vector<std::vector<int32_t>> ptab_host_;
  std::vector<int32_t> free_, refs_;
  std::vector<int64_t> written_;  // per slot: positions whose K/V the pool holds
  std::vector<int64_t> mtp_written_;  // per slot: cells the MTP layer holds (its pairs: cell j is the pair of position j)
  int mtp_layer_ = -1, n_trunk_ = 0;
  std::vector<void*> owned_;
  float *kraw_, *qraw_, *qo_, *go_, *scores_;
  sycl::half* qb_;
  bool prof_ = std::getenv("EKLOW_QSA_PROF") != nullptr;
  std::chrono::steady_clock::time_point prof_t_ = std::chrono::steady_clock::now();
  std::map<std::string, double> prof_map_, prof_max_;
  std::map<std::string, long> prof_n_;
  std::chrono::steady_clock::time_point hs_t_ = std::chrono::steady_clock::now();
  std::map<std::string, double> hs_map_;
  bool host_time_ = std::getenv("EKLOW_QSA_HOSTTIME") != nullptr;
  struct HostStat { long calls = 0, kernels = 0; double us = 0; } host_stats_[10];
  int32_t *sel_, *nsel_, *ts_, *tc_, *slots_, *tslot_, *miss_;
  uint8_t* stage_;
  // the overlapped staging (EKLOW_QSA_OVERLAP=1 or QsaConfig::overlap_stage): a second stage buffer and queue; layer L + 1's K/V come in while layer L's other work runs
  bool overlap_ = false;
  std::unique_ptr<sycl::queue> q2_;
  uint8_t* bufs_[2] = {nullptr, nullptr};
  sycl::event free_ev_[2], ready_ev_;
  bool free_valid_[2] = {false, false};
  int cur_buf_ = 0, pf_buf_ = 0, pf_layer_ = -1, pf_slot_ = -1;
  int64_t pf_before_ = -1;
  int64_t stage_blocks_ = 0;
  int32_t *sel_all_ = nullptr, *nsel_all_ = nullptr, *ts_all_ = nullptr, *tc_all_ = nullptr;
  float *cm_ = nullptr, *cl_ = nullptr;
  AttnScratch asx_;
  xmx::Activations act_;
};

}  // namespace

std::unique_ptr<Extras> make_qsa(sycl::queue& q, const model::Qwen4Model& m, const QsaConfig& c) { return std::make_unique<Qsa>(q, m, c); }

}  // namespace eklow::engine::qwen4
