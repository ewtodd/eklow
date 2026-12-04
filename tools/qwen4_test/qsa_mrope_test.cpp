// eklow-qsa-mrope-test: Qwen 4's QSA kernels with M-RoPE positions (qsa::RPos, for image tokens) against a CPU reference, and the
// text path against itself.
//   A prompt of 40 tokens: 6 text tokens, a 4 x 3 image (12 rows, 4 positions), 22 text tokens, in chunks (7, 16, then single decode-like
//   tokens, then 9) so that blocks complete across chunks (the indexer's ring remembers the first member's position), checked:
//   q (norm, rope by the position's components), the indexer's pooled keys (rope at the first member's position) and its scores.
//   With RPos set to (pos, pos, pos) everything equals the null path bit for bit.
#include "common.hpp"

#include <algorithm>
#include <numeric>

#include "kernels/qsa.hpp"
#include "rt/device.hpp"

using namespace q4t;
using namespace eklow;
using namespace eklow::qsa;

namespace {

constexpr float kThetaBase = 1e7f;
float theta_scale() { return std::pow(kThetaBase, -2.0f / 64.0f); }

// The first 64 dims, pairs (i, i + 32); pair ic turns by component ic % 3 of the position, llama.cpp's float recurrence per chain.
void rope3(float* v, const int p[3]) {
  const float ts = theta_scale();
  float th[3] = {float(p[0]), float(p[1]), float(p[2])};
  for (int ic = 0; ic < 32; ++ic) {
    const float c = std::cos(th[ic % 3]), s = std::sin(th[ic % 3]);
    const float x0 = v[ic], x1 = v[ic + 32];
    v[ic] = x0 * c - x1 * s;
    v[ic + 32] = x0 * s + x1 * c;
    for (float& t : th) t *= ts;
  }
}
void rms_ref(float* v, const float* w, int n) {
  float ss = 0;
  for (int i = 0; i < n; ++i) ss += v[i] * v[i];
  const float inv = 1.0f / std::sqrt(ss / float(n) + kEps);
  for (int i = 0; i < n; ++i) v[i] = v[i] * inv * w[i];
}

struct Out {
  std::vector<float> q, scores, pooled;  // q [T][4096] (for the chunk rows), scores [T][stride], pooled [pages][128]
};

constexpr int kT = 40, kStride = 16;

// The prompt's rotary positions: [3][kT]
std::vector<int32_t> prompt_positions(bool text_only) {
  std::vector<int32_t> p(size_t(3 * kT));
  int delta = 0;
  for (int s = 0; s < kT; ++s) {
    int t, y, x;
    if (!text_only && s >= 6 && s < 18) {
      const int i = s - 6;
      t = 6, y = 6 + i / 4, x = 6 + i % 4;
      if (i == 11) delta = 12 - 4;
    } else {
      t = y = x = s - delta;
    }
    p[size_t(s)] = t, p[size_t(kT + s)] = y, p[size_t(2 * kT + s)] = x;
  }
  return p;
}

}  // namespace

int main() {
  sycl::queue q(rt::pick_device(), sycl::property_list{sycl::property::queue::in_order{}});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  const auto qn = [&] { auto v = randn(256, 1, 0.3f); for (auto& e : v) e += 1.f; return v; }();
  const auto kn = [&] { auto v = randn(256, 2, 0.3f); for (auto& e : v) e += 1.f; return v; }();
  const auto iqn = [&] { auto v = randn(128, 3, 0.3f); for (auto& e : v) e += 1.f; return v; }();
  const auto ikn = [&] { auto v = randn(128, 4, 0.3f); for (auto& e : v) e += 1.f; return v; }();
  const auto qfull = randn(size_t(kT) * 16 * 512, 11), kk = randn(size_t(kT) * 512, 12), vv = randn(size_t(kT) * 512, 13);
  const auto kraw = randn(size_t(kT) * 128, 14), qraw = randn(size_t(kT) * 512, 15);
  Weights w;
  w.q_norm = dev_copy(q, qn), w.k_norm = dev_copy(q, kn), w.idx_q_norm = dev_copy(q, iqn), w.idx_k_norm = dev_copy(q, ikn);
  float *d_qfull = dev_copy(q, qfull), *d_k = dev_copy(q, kk), *d_v = dev_copy(q, vv), *d_kraw = dev_copy(q, kraw), *d_qraw = dev_copy(q, qraw);
  const Rope rope = make_rope(kThetaBase);
  const int pages = kT / 4 + 2;
  std::vector<int32_t> ptab(static_cast<size_t>(pages));
  std::iota(ptab.begin(), ptab.end(), 0);
  std::reverse(ptab.begin(), ptab.end());
  int32_t* d_ptab = dev_copy(q, ptab);
  float* d_qo = sycl::malloc_device<float>(size_t(kT) * 4096, q);
  float* d_go = sycl::malloc_device<float>(size_t(kT) * 4096, q);
  float* d_sc = sycl::malloc_device<float>(size_t(kT) * kStride, q);

  // chunks: (start, n)
  const std::vector<std::pair<int, int>> chunks = {{0, 7}, {7, 16}, {23, 1}, {24, 1}, {25, 1}, {26, 1}, {27, 1}, {28, 1}, {29, 1}, {30, 1}, {31, 9}};
  auto run = [&](const std::vector<int32_t>* rp, Out& out) {
    HostPool host = alloc_host_pool(q, pages);
    std::memset(host.data, 0, size_t(pages) * kPageBytes);
    sycl::half* pooled = sycl::malloc_device<sycl::half>(size_t(pages) * 128, q);
    q.memset(pooled, 0, size_t(pages) * 128 * 2).wait();
    Indexer idx = alloc_indexer(q, pooled);
    int32_t* d_rp = rp ? dev_copy(q, *rp) : nullptr;
    out.q.assign(size_t(kT) * 4096, 0.f);
    out.scores.assign(size_t(kT) * kStride, -1.f);
    for (auto [s, n] : chunks) {
      const RPos r{d_rp ? d_rp + s : nullptr, kT};
      prep(q, w, rope, d_qfull + size_t(s) * 8192, d_k + size_t(s) * 512, d_v + size_t(s) * 512, s, n, d_ptab, host, Mirror{nullptr, nullptr}, d_qo + size_t(s) * 4096,
           d_go + size_t(s) * 4096, r);
      idx_pool(q, w, rope, d_kraw + size_t(s) * 128, s, n, d_ptab, idx, r);
      idx_scores(q, w, rope, d_qraw + size_t(s) * 512, s, n, d_ptab, idx, d_sc + size_t(s) * kStride, kStride, r);
      q.wait();
    }
    q.memcpy(out.q.data(), d_qo, out.q.size() * 4).wait();
    // the scores of query s are at row (s) of d_sc (offset s * kStride, then r * stride within the chunk)
    std::vector<float> sc(size_t(kT) * kStride);
    q.memcpy(sc.data(), d_sc, sc.size() * 4).wait();
    out.pooled.resize(size_t(pages) * 128);
    {
      std::vector<sycl::half> ph(out.pooled.size());
      q.memcpy(ph.data(), pooled, ph.size() * 2).wait();
      for (size_t i = 0; i < ph.size(); ++i) out.pooled[i] = float(ph[i]);
    }
    // scores per chunk were written chunk-relative: row r of chunk (s, n) is at (s + r) * kStride
    out.scores = sc;
    if (d_rp) sycl::free(d_rp, q);
    free_indexer(q, idx);
    sycl::free(pooled, q);
    free_host_pool(q, host);
  };

  bool ok = true;
  // 1. M-RoPE against the reference
  const auto P = prompt_positions(false);
  Out got;
  run(&P, got);
  double qe = 0, qr = 0, pe = 0, pr = 0, se = 0, sr = 0;
  const int ptab_inv = 0;
  (void)ptab_inv;
  for (int s = 0; s < kT; ++s) {
    const int p3[3] = {P[size_t(s)], P[size_t(kT + s)], P[size_t(2 * kT + s)]};
    for (int h = 0; h < 16; ++h) {
      float x[256];
      std::memcpy(x, &qfull[(size_t(s) * 16 + h) * 512], 1024);
      rms_ref(x, qn.data(), 256);
      rope3(x, p3);
      for (int d = 0; d < 256; ++d) {
        const double e = double(got.q[size_t(s) * 4096 + h * 256 + d]) - x[d];
        qe += e * e, qr += double(x[d]) * x[d];
      }
    }
  }
  // pooled keys: block b's first member is token 4b
  std::vector<float> ref_pooled(size_t(kT / 4) * 128);
  for (int b = 0; b < kT / 4; ++b) {
    float m[128];
    for (int i = 0; i < 128; ++i) m[i] = ((kraw[size_t(4 * b) * 128 + i] + kraw[size_t(4 * b + 1) * 128 + i]) + kraw[size_t(4 * b + 2) * 128 + i] + kraw[size_t(4 * b + 3) * 128 + i]) * 0.25f;
    rms_ref(m, ikn.data(), 128);
    const int p3[3] = {P[size_t(4 * b)], P[size_t(kT + 4 * b)], P[size_t(2 * kT + 4 * b)]};
    rope3(m, p3);
    std::memcpy(&ref_pooled[size_t(b) * 128], m, 512);
    for (int i = 0; i < 128; ++i) {
      const double e = double(got.pooled[size_t(ptab[size_t(b)]) * 128 + i]) - m[i];
      pe += e * e, pr += double(m[i]) * m[i];
    }
  }
  // scores: query s sees blocks 0 .. (s + 1) / 4 - 1
  size_t n_sc = 0;
  for (int s = 0; s < kT; ++s) {
    const int p3[3] = {P[size_t(s)], P[size_t(kT + s)], P[size_t(2 * kT + s)]};
    float qq[512];
    std::memcpy(qq, &qraw[size_t(s) * 512], 2048);
    for (int h = 0; h < 4; ++h) {
      rms_ref(&qq[h * 128], iqn.data(), 128);
      rope3(&qq[h * 128], p3);
    }
    for (int b = 0; b < (s + 1) / 4; ++b) {
      float sc = 0;
      for (int h = 0; h < 4; ++h) {
        double d = 0;
        for (int i = 0; i < 128; ++i) d += double(qq[h * 128 + i]) * ref_pooled[size_t(b) * 128 + i];
        sc += std::max(float(d), 0.f) * (1.0f / std::sqrt(128.0f));
      }
      const double e = double(got.scores[size_t(s) * kStride + b]) - sc;
      se += e * e, sr += double(sc) * sc;
      ++n_sc;
    }
  }
  std::printf("M-RoPE q (norm, rope)        rms err/rms ref %.2e\n", std::sqrt(qe / qr));
  std::printf("M-RoPE pooled keys           rms err/rms ref %.2e\n", std::sqrt(pe / pr));
  std::printf("M-RoPE indexer scores (%zu)  rms err/rms ref %.2e\n", n_sc, std::sqrt(se / sr));
  ok &= std::sqrt(qe / qr) < 1e-5 && std::sqrt(pe / pr) < 1e-3 && std::sqrt(se / sr) < 2e-3;

  // 2. the text path: RPos all equal to the sequence position against no RPos, bit for bit
  const auto T0 = prompt_positions(true);
  Out a, b;
  run(&T0, a);
  run(nullptr, b);
  const bool same = a.q == b.q && a.scores == b.scores && a.pooled == b.pooled;
  std::printf("text positions as RPos vs null: %s\n", same ? "identical" : "DIFFERENT");
  ok &= same;
  // and that the images changed something (the test would pass with the positions ignored otherwise)
  Out txt;
  run(nullptr, txt);
  const bool differs = txt.q != got.q && txt.pooled != got.pooled && txt.scores != got.scores;
  std::printf("image positions differ from text ones: %s\n", differs ? "yes" : "NO");
  ok &= differs;
  std::printf("%s\n", ok ? "qsa mrope: all within tolerance" : "qsa mrope: FAILED");
  return ok ? 0 : 1;
}
