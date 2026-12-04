#include "engine/extras_qwen4.hpp"
#include "rt/device.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace eklow::engine::qwen4 {

namespace {
const gguf::Tensor& need(const model::Qwen4Model& m, const std::string& n) {
  const gguf::Tensor* t = m.tensor(n);
  if (!t) throw std::runtime_error(m.gguf().path() + ": missing tensor " + n);
  return *t;
}

// Float to half, round to nearest even (Q8_0's block scales).
uint16_t f2h(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  const uint32_t sign = (b >> 16) & 0x8000u;
  const int32_t e = int32_t((b >> 23) & 0xff) - 127 + 15;
  const uint32_t mant = b & 0x7fffffu;
  if (e <= 0) {
    if (e < -10) return uint16_t(sign);
    const uint32_t m2 = mant | 0x800000u, sh = uint32_t(14 - e);
    uint32_t h = m2 >> sh;
    const uint32_t rem = m2 & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return uint16_t(sign | h);
  }
  if (e >= 31) return uint16_t(sign | 0x7c00u);
  uint32_t h = (uint32_t(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
  return uint16_t(sign | h);
}

// A quantized tensor as Q8_0 bytes (hc::make_mixer takes Q8_0): the MTP block's mixer weights are Q5_K in the file. Dequantized, then each
// block of 32 takes the scale max|x| / 127 (a 5-bit grid at 8 bits: the added error is a fourth of the grid's).
std::vector<uint8_t> as_q8_0(const gguf::Tensor& t) {
  const int64_t k = int64_t(t.ne[0]), rows = int64_t(t.ne[1]);
  if (k % 32) throw std::runtime_error(t.name + ": rows not a multiple of 32");
  const uint64_t rb = model::row_bytes(t.type, k);
  std::vector<uint8_t> out(size_t(rows * (k / 32) * 34));
  std::vector<float> row(static_cast<size_t>(k));
  size_t o = 0;
  for (int64_t r = 0; r < rows; ++r) {
    model::dequantize_row(t.type, t.data + uint64_t(r) * rb, k, row.data());
    for (int64_t b = 0; b < k / 32; ++b) {
      float amax = 0;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(row[size_t(b * 32 + i)]));
      const float d = amax / 127.0f, id = d != 0 ? 1.0f / d : 0.0f;
      const uint16_t h = f2h(d);
      std::memcpy(&out[o], &h, 2);
      for (int i = 0; i < 32; ++i) out[o + 2 + size_t(i)] = uint8_t(int8_t(std::nearbyint(row[size_t(b * 32 + i)] * id)));
      o += 34;
    }
  }
  return out;
}
}  // namespace

KernelExtras::KernelExtras(sycl::queue& q, const model::Qwen4Model& m, int n_slots, int64_t max_rows, const std::string& table_shard,
                           int ple_threads, std::unique_ptr<Extras> qsa, bool with_mtp)
    : q_(q), m_(m), qsa_(std::move(qsa)) {
  const model::Qwen4Config& c = m.config();
  if (with_mtp) {
    // the MTP block (layer n_layer): its mixers and its head's mix are Q5_K in the file
    const std::string b = "blk." + std::to_string(c.n_layer) + ".";
    auto q8 = [&](const std::string& n) -> const uint8_t* {
      q8_keep_.push_back(as_q8_0(need(m, n)));
      return q8_keep_.back().data();
    };
    auto f32 = [&](const std::string& n) { return reinterpret_cast<const float*>(need(m, n).data); };
    mtp_attn_ = hc::make_mixer(q, q8(b + "hc_attn_down_inject.weight"), q8(b + "hc_attn_up.weight"), f32(b + "hc_attn_norm.weight"), false);
    mtp_ffn_ = hc::make_mixer(q, q8(b + "hc_ffn_down_inject.weight"), q8(b + "hc_ffn_up.weight"), f32(b + "hc_ffn_norm.weight"), false);
    mtp_head_ = hc::make_mixer(q, q8(b + "nextn.hc_head_down.weight"), q8(b + "nextn.hc_head_up.weight"), f32(b + "nextn.hc_head_norm.weight"), true);
    mtp_ = true;
    n_trunk_ = c.n_layer;
  }
  rt::log_free(q.get_device(), "the QSA extras and the MTP block's mixers");
  for (int l = 0; l < c.n_layer; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    attn_.push_back(hc::make_mixer(q, need(m, b + "hc_attn_down_inject.weight").data, need(m, b + "hc_attn_up.weight").data,
                                   reinterpret_cast<const float*>(need(m, b + "hc_attn_norm.weight").data), false));
    ffn_.push_back(hc::make_mixer(q, need(m, b + "hc_ffn_down_inject.weight").data, need(m, b + "hc_ffn_up.weight").data,
                                  reinterpret_cast<const float*>(need(m, b + "hc_ffn_norm.weight").data), false));
  }
  head_ = hc::make_mixer(q, need(m, "output_hc_down.weight").data, need(m, "output_hc_up.weight").data,
                         reinterpret_cast<const float*>(need(m, "output_hc_norm.weight").data), true);
  rt::log_free(q.get_device(), "the 80 trunk hyper-connection mixers and the head's");
  hcs_ = hc::alloc_scratch(q, max_rows, true);
  rt::log_free(q.get_device(), "the hyper-connection prefill scratch");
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
    toks_.assign(size_t(n_slots), {});
    vstart_.assign(size_t(n_slots), 0);
    vn_.assign(size_t(n_slots), 0);
    auto dev = [&](int64_t floats) {
      float* p = sycl::malloc_device<float>(size_t(floats), q);
      if (!p) throw std::runtime_error("qwen4 extras: out of device memory");
      return p;
    };
    for (int s = 0; s < n_slots; ++s) vprev_.push_back(dev(int64_t(ple::kHist) * 8192)), vnorm_.push_back(dev(int64_t(kMaxVerify) * 8192));
    vcat_ = dev(int64_t(ple::kHist + kMaxVerify) * 8192);
    table_ = std::make_unique<model::PleTable>(m, table_shard, ple_threads);
    emb_host_ = sycl::malloc_host<float>(size_t(max_rows) * ple::kInDim, q);
    emb_dev_ = sycl::malloc_device<float>(size_t(max_rows) * ple::kInDim, q);
    if (!emb_host_ || !emb_dev_) throw std::runtime_error("qwen4 extras: out of memory for the n-gram rows");
  }
  rt::log_free(q.get_device(), "the n-gram embedding's weights, state and scratch");
  q.wait();
}

KernelExtras::~KernelExtras() {
  q_.wait();
  for (auto& x : attn_) hc::free_mixer(q_, x);
  for (auto& x : ffn_) hc::free_mixer(q_, x);
  hc::free_mixer(q_, head_);
  if (mtp_) hc::free_mixer(q_, mtp_attn_), hc::free_mixer(q_, mtp_ffn_), hc::free_mixer(q_, mtp_head_);
  hc::free_scratch(q_, hcs_);
  if (ple_layer_ >= 0) {
    ple::free_weights(q_, pw_);
    for (auto& s : pstate_) ple::free_state(q_, s);
    ple::free_scratch(q_, pscratch_);
    for (float* p : vprev_) sycl::free(p, q_);
    for (float* p : vnorm_) sycl::free(p, q_);
    sycl::free(vcat_, q_);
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
    auto& tk = toks_[size_t(c.slot)];
    tk.resize(size_t(c.start_pos), -1);  // (a test's skip() leaves holes)
    if (c.verify) {
      if (c.n > kMaxVerify) throw std::runtime_error("qwen4 extras: a verify block of more than 16 rows");
      q.memcpy(vprev_[size_t(c.slot)], pstate_[size_t(c.slot)].hist(), size_t(ple::kHist) * 8192 * 4);
    }
    std::vector<int64_t> ids(size_t(c.n * pp_.n_heads));
    model::ple_rows(pp_, rows.token.data() + c.row0, c.n, hist.data(), ids.data());
    table_->gather(ids.data(), int64_t(ids.size()), emb_host_ + c.row0 * ple::kInDim);
    q.memcpy(emb_dev_ + c.row0 * ple::kInDim, emb_host_ + c.row0 * ple::kInDim, size_t(c.n) * ple::kInDim * sizeof(float));
    ple::forward(q, pw_, pstate_[size_t(c.slot)], emb_dev_ + c.row0 * ple::kInDim, x + c.row0 * ple::kDim, c.n, pscratch_);
    if (c.verify) {
      q.memcpy(vnorm_[size_t(c.slot)], pscratch_.normed, size_t(c.n) * 8192 * 4);
      vstart_[size_t(c.slot)] = c.start_pos;
      vn_[size_t(c.slot)] = c.n;
    } else {
      vn_[size_t(c.slot)] = 0;
    }
    tk.insert(tk.end(), rows.token.begin() + c.row0, rows.token.begin() + c.row0 + c.n);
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
  if (mtp_ && layer == n_trunk_) hc::mix(q, ffn ? mtp_ffn_ : mtp_attn_, x, nullptr, n, hcs_, cur, inject);
  else hc::mix(q, (ffn ? ffn_ : attn_)[size_t(layer)], x, nullptr, n, hcs_, cur, inject);
}

void KernelExtras::hc_combine(sycl::queue& q, const float* block, const float* inject, int64_t n, float* x) {
  hc::combine(q, x, block, inject, n, x);
}

void KernelExtras::hc_mix_fused(sycl::queue& q, int layer, bool ffn, const float* x_in, float* x_out, const float* block, const float* inject_prev, int64_t n,
                                float* cur, float* inject) {
  const hc::Pre pre{block, inject_prev, x_out};
  if (mtp_ && layer == n_trunk_) hc::mix(q, ffn ? mtp_ffn_ : mtp_attn_, x_in, &pre, n, hcs_, cur, inject);
  else hc::mix(q, (ffn ? ffn_ : attn_)[size_t(layer)], x_in, &pre, n, hcs_, cur, inject);
}

void KernelExtras::hc_combine_to(sycl::queue& q, const float* x_in, const float* block, const float* inject, int64_t n, float* x_out) {
  hc::combine(q, x_in, block, inject, n, x_out);
}

void KernelExtras::hc_head(sycl::queue& q, const float* x, int64_t n, float* cur) { hc::mix(q, head_, x, nullptr, n, hcs_, cur, nullptr); }

void KernelExtras::attention(sycl::queue& q, int layer, const Rows& rows, const float* cur, const float* qkv, float* att) {
  if (!qsa_) throw std::runtime_error("qwen4 extras: the QSA attention is not wired: it is a kernel of branch qwen4/kernels (src/kernels/qsa.*), not yet in this tree");
  qsa_->attention(q, layer, rows, cur, qkv, att);
}

void KernelExtras::release(int slot) {
  if (ple_layer_ >= 0) {
    std::fill(last_[size_t(slot)].begin(), last_[size_t(slot)].end(), -1);
    ple::reset_state(q_, pstate_[size_t(slot)]);
    toks_[size_t(slot)].clear();
    vn_[size_t(slot)] = 0;
  }
  if (qsa_) qsa_->release(slot);
}

void KernelExtras::reserve(const std::vector<Rows::Span>& chunks) {
  if (qsa_) qsa_->reserve(chunks);
}

int64_t KernelExtras::free_positions() const { return qsa_ ? qsa_->free_positions() : INT64_MAX; }

// A slot's state in host memory: the n-gram embedding's conv history and tokens, and QSA's state.
struct KernelExtras::KState final : Extras::State {
  std::vector<float> hist;
  std::vector<int32_t> last, toks;
  std::unique_ptr<Extras::State> qsa;
  uint64_t host_bytes() const override { return hist.size() * 4 + last.size() * 4 + toks.size() * 4 + (qsa ? qsa->host_bytes() : 0); }
};

std::unique_ptr<Extras::State> KernelExtras::snapshot(int slot, int64_t pos) {
  auto s = std::make_unique<KState>();
  if (ple_layer_ >= 0) {
    s->hist.resize(size_t(ple::kHist) * 8192);
    q_.memcpy(s->hist.data(), pstate_[size_t(slot)].hist(), s->hist.size() * 4).wait();
    s->last = last_[size_t(slot)];
    s->toks = toks_[size_t(slot)];
  }
  if (qsa_) s->qsa = qsa_->snapshot(slot, pos);
  return s;
}

void KernelExtras::restore(int slot, const State* st, int64_t pos) {
  auto* s = static_cast<const KState*>(st);
  if (ple_layer_ >= 0) {
    q_.memcpy(pstate_[size_t(slot)].hist(), s->hist.data(), s->hist.size() * 4).wait();
    last_[size_t(slot)] = s->last;
    toks_[size_t(slot)] = s->toks;
    vn_[size_t(slot)] = 0;
  }
  if (qsa_) qsa_->restore(slot, s->qsa.get(), pos);
}

void KernelExtras::truncate(int slot, int64_t pos) {
  if (ple_layer_ >= 0) {
    auto& tk = toks_[size_t(slot)];
    if (pos > int64_t(tk.size())) throw std::runtime_error("qwen4 extras: truncate past the slot's length");
    if (pos < int64_t(tk.size())) {
      const int64_t a = pos - vstart_[size_t(slot)];
      if (vn_[size_t(slot)] == 0 || a < 0 || int64_t(tk.size()) != vstart_[size_t(slot)] + vn_[size_t(slot)])
        throw std::runtime_error("qwen4 extras: only the last verify block can be rolled back");
      // the history after the block's first a rows: the last 9 of (the history before the block, its first a normed rows)
      q_.memcpy(vcat_, vprev_[size_t(slot)], size_t(ple::kHist) * 8192 * 4);
      if (a > 0) q_.memcpy(vcat_ + int64_t(ple::kHist) * 8192, vnorm_[size_t(slot)], size_t(a) * 8192 * 4);
      q_.memcpy(pstate_[size_t(slot)].hist(), vcat_ + a * 8192, size_t(ple::kHist) * 8192 * 4);
      tk.resize(size_t(pos));
      auto& last = last_[size_t(slot)];
      for (size_t i = 0; i < last.size(); ++i) last[i] = pos - 1 - int64_t(i) >= 0 ? tk[size_t(pos - 1 - int64_t(i))] : -1;
      vn_[size_t(slot)] = 0;
    }
  }
  if (qsa_) qsa_->truncate(slot, pos);
}

}  // namespace eklow::engine::qwen4

namespace eklow::engine::qwen4 {

void KernelExtras::hc_head_mtp(sycl::queue& q, const float* x, int64_t n, float* cur) {
  if (!mtp_) throw std::runtime_error("qwen4 extras: no MTP block loaded");
  hc::mix(q, mtp_head_, x, nullptr, n, hcs_, cur, nullptr);
}

void KernelExtras::truncate_layer(int layer, int slot, int64_t cells) {
  if (qsa_) qsa_->truncate_layer(layer, slot, cells);
}

}  // namespace eklow::engine::qwen4
