// eklow-qsa-test: Qwen 4's sparse attention kernels (src/kernels/qsa.*) against a CPU reference.
//   prefill  a chunk of R queries at pos0: prep (norm, rope, int8 K/V into the host pool and a stage), the indexer's pooled keys and
//            scores, the top-512 selection, attention over the picks
//   decode   steps after it with the card cache: resolve, gather, attend; the cache's contents checked page by page
// on random inputs and, with the file, on the real norm weights of layer 3 (and projections of real-ish scale), then timings at
// depths up to 300k positions.
//   eklow-qsa-test [--depth N ...] [--no-real] [--bench-only]
#include "common.hpp"

#include <numeric>

#include "kernels/qsa.hpp"
#include "rt/device.hpp"

using namespace q4t;
using namespace eklow;
using namespace eklow::qsa;

namespace {

constexpr float kThetaBase = 1e7f;

float theta_scale() { return std::pow(kThetaBase, -2.0f / 64.0f); }

void rope_ref(float* v, double pos) {  // the first 64 dims, pairs (i, i + 32), llama.cpp's float recurrence
  const float ts = theta_scale();
  float th = float(pos);
  for (int ic = 0; ic < 32; ++ic) {
    const float c = std::cos(th), s = std::sin(th);
    const float x0 = v[ic], x1 = v[ic + 32];
    v[ic] = x0 * c - x1 * s;
    v[ic + 32] = x0 * s + x1 * c;
    th *= ts;
  }
}
void rms_ref(float* v, const float* w, int n) {
  float ss = 0;
  for (int i = 0; i < n; ++i) ss += v[i] * v[i];
  const float inv = 1.0f / std::sqrt(ss / float(n) + kEps);
  for (int i = 0; i < n; ++i) v[i] = v[i] * inv * w[i];
}

struct Layer {
  std::vector<float> qn, kn, iqn, ikn;
};

struct Seq {
  int T;
  std::vector<float> qfull, k, v, kraw, qraw;  // [T][16*512], [T][2*256], [T][2*256], [T][128], [T][512]
};

Seq make_seq(int T, uint64_t seed) {
  Seq s;
  s.T = T;
  s.qfull = randn(size_t(T) * 16 * 512, seed + 1, 1.0f);
  s.k = randn(size_t(T) * 2 * 256, seed + 2, 1.0f);
  s.v = randn(size_t(T) * 2 * 256, seed + 3, 1.0f);
  s.kraw = randn(size_t(T) * 128, seed + 4, 1.0f);
  s.qraw = randn(size_t(T) * 512, seed + 5, 1.0f);
  // keys with a few strongly shared directions, so that some blocks score far above others, as real ones do
  std::mt19937_64 g(seed + 9);
  std::vector<float> dir(128);
  for (auto& d : dir) d = float(std::normal_distribution<double>(0, 1)(g));
  for (int t = 0; t < T; ++t) {
    const float amp = float(std::normal_distribution<double>(0, 1)(g));
    for (int i = 0; i < 128; ++i) s.kraw[size_t(t) * 128 + i] += 1.5f * amp * dir[i];
  }
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < 4; ++h)
      for (int i = 0; i < 128; ++i) s.qraw[size_t(t) * 512 + h * 128 + i] += 0.8f * dir[i];
  return s;
}

// The page formats (qsa.hpp kKvMode): where a cell of K (isv 0) or V (isv 1) of a kv head lies, and whether it is fp16.
constexpr bool f16_of(int isv) { return isv ? kVf16 : kKf16; }
constexpr int cell_off(int kvh, int isv, int cell) { return kvh * (kKb + kVb) + isv * kKb + cell * (f16_of(isv) ? 512 : 256); }
constexpr int cell_bytes(int isv) { return f16_of(isv) ? 512 : 256; }

// llama.cpp's rotation (kHadamard): n-point Hadamard on blocks of n, normalized
void hadamard_ref(float* x, int n) {
  for (int b = 0; b < 256; b += n) {
    for (int h = 1; h < n; h <<= 1)
      for (int i = 0; i < n; ++i)
        if (!(i & h)) {
          const float a = x[b + i], c = x[b + i + h];
          x[b + i] = a + c, x[b + i + h] = a - c;
        }
    for (int i = 0; i < n; ++i) x[b + i] /= std::sqrt(float(n));
  }
}

void dequant_page_cell(const uint8_t* page, int kvh, int isv, int cell, float* out) {
  if (f16_of(isv)) {
    const uint16_t* d = reinterpret_cast<const uint16_t*>(page + cell_off(kvh, isv, cell));
    for (int i = 0; i < 256; ++i) out[i] = half_bits_to_float(d[i]);
    return;
  }
  const int8_t* d = reinterpret_cast<const int8_t*>(page + cell_off(kvh, isv, cell));
  const uint16_t* sc = reinterpret_cast<const uint16_t*>(page + kScaleOffset) + ((kvh * 2 + isv) * 4 + cell) * 4;
  for (int i = 0; i < 256; ++i) out[i] = float(d[i]) * half_bits_to_float(sc[i / 64]);
}

// attention in double over `blocks` (+ the tail) reading pages through ptab from `host`
void attend_ref(const uint8_t* host, const std::vector<int32_t>& ptab, const std::vector<int32_t>& blocks, int64_t pos, const float* q, const float* gate,
                std::vector<double>& out) {
  std::vector<std::pair<int64_t, int>> cells;  // (block, cell)
  for (int32_t b : blocks)
    for (int c = 0; c < 4; ++c) cells.push_back({b, c});
  const int ntail = int((pos + 1) % 4);
  for (int c = 0; c < ntail; ++c) cells.push_back({pos / 4, c});
  out.assign(size_t(16) * 256, 0.0);
  std::vector<float> kd(256), vd(256);
  for (int h = 0; h < 16; ++h) {
    const int kvh = h / 8;
    std::vector<double> s(cells.size());
    for (size_t i = 0; i < cells.size(); ++i) {
      dequant_page_cell(host + size_t(ptab[size_t(cells[i].first)]) * kPageBytes, kvh, 0, cells[i].second, kd.data());
      double a = 0;
      for (int d = 0; d < 256; ++d) a += double(q[h * 256 + d]) * kd[d];
      s[i] = a / 16.0;
    }
    const double m = *std::max_element(s.begin(), s.end());
    double l = 0;
    for (auto& x : s) l += (x = std::exp(x - m));
    for (size_t i = 0; i < cells.size(); ++i) {
      dequant_page_cell(host + size_t(ptab[size_t(cells[i].first)]) * kPageBytes, kvh, 1, cells[i].second, vd.data());
      for (int d = 0; d < 256; ++d) out[size_t(h) * 256 + d] += s[i] / l * vd[d];
    }
    if (kHadamard) {  // the output side of the V rotation
      std::vector<float> o(256);
      for (int d = 0; d < 256; ++d) o[size_t(d)] = float(out[size_t(h) * 256 + d]);
      hadamard_ref(o.data(), 64);
      for (int d = 0; d < 256; ++d) out[size_t(h) * 256 + d] = o[size_t(d)];
    }
    for (int d = 0; d < 256; ++d) out[size_t(h) * 256 + d] *= sigmoid(gate[h * 256 + d]);
  }
}

struct Rig {
  sycl::queue& q;
  Layer L;
  Weights w;
  Rope rope = make_rope(kThetaBase);
  int pages = 0;
  HostPool host;
  std::vector<int32_t> ptab;
  int32_t* d_ptab = nullptr;
  sycl::half* pooled = nullptr;
  Indexer idx;
  Rig(sycl::queue& q_, const Layer& l, int pages_, uint64_t seed) : q(q_), L(l), pages(pages_) {
    w.q_norm = dev_copy(q, L.qn);
    w.k_norm = dev_copy(q, L.kn);
    w.idx_q_norm = dev_copy(q, L.iqn);
    w.idx_k_norm = dev_copy(q, L.ikn);
    host = alloc_host_pool(q, pages);
    std::memset(host.data, 0, size_t(pages) * kPageBytes);
    ptab.resize(size_t(pages));
    std::iota(ptab.begin(), ptab.end(), 0);
    std::mt19937_64 g(seed);
    std::shuffle(ptab.begin(), ptab.end(), g);  // a sequence's logical block b is some page
    d_ptab = dev_copy(q, ptab);
    pooled = sycl::malloc_device<sycl::half>(size_t(pages) * 128, q);
    q.memset(pooled, 0, size_t(pages) * 128 * 2).wait();
    idx = alloc_indexer(q, pooled);
  }
};

void report_times(const char* what, std::vector<sycl::event>& ev, const char* names) {
  std::printf("  %-28s kernels (us):", what);
  double tot = 0;
  for (auto& e : ev) {
    const double us = double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0;
    tot += us;
    std::printf(" %.1f", us);
  }
  std::printf("   (sum %.1f; %s)\n", tot, names);
}

// the selection alone: random scores (with ties and zeros) at the depths of a decode step, against std::nth_element
bool select_test(sycl::queue& q) {
  bool ok = true;
  std::printf("select: top 512 of n blocks\n");
  for (int n : {513, 700, 1500, 4096, 16384, 75000}) {
    const int64_t pos0 = int64_t(n) * 4 - 1;  // one query, n_vis = n
    const int64_t stride = n + 8;
    std::mt19937_64 g(n);
    std::vector<float> sc(size_t(stride), 0.f);
    for (int i = 0; i < n; ++i) {
      const double u = std::normal_distribution<double>(0, 1)(g);
      sc[size_t(i)] = u > 0 ? float(u * u) : 0.0f;  // many exact zeros, as relu'd scores are
      if (i % 7 == 0) sc[size_t(i)] = std::floor(sc[size_t(i)] * 4) / 4;  // ties
    }
    float* d_sc = dev_copy(q, sc);
    int32_t *d_sel = sycl::malloc_device<int32_t>(kTop, q), *d_n = sycl::malloc_device<int32_t>(1, q);
    select(q, d_sc, stride, pos0, 1, d_sel, d_n);
    q.wait();
    auto sel = host_copy(q, d_sel, kTop);
    std::vector<float> sorted(sc.begin(), sc.begin() + n);
    std::nth_element(sorted.begin(), sorted.begin() + (kTop - 1), sorted.end(), std::greater<float>());
    const float kth = sorted[kTop - 1];
    size_t bad = 0, dup = 0;
    std::vector<char> in((size_t)n, 0);
    for (int j = 0; j < kTop; ++j) {
      const int32_t b = sel[size_t(j)];
      if (b < 0 || b >= n) { ++bad; continue; }
      if (in[size_t(b)]) ++dup;
      in[size_t(b)] = 1;
      if (sc[size_t(b)] < kth) ++bad;
    }
    size_t missed = 0;
    for (int b = 0; b < n; ++b) if (!in[size_t(b)] && sc[size_t(b)] > kth) ++missed;
    std::vector<sycl::event> ev;
    g_event_log = &ev;
    for (int i = 0; i < 20; ++i) select(q, d_sc, stride, pos0, 1, d_sel, d_n);
    q.wait();
    g_event_log = nullptr;
    double us = 0;
    for (auto& e : ev) us += double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0;
    double us1 = 0;
    {  // the same through the single work-group select
      std::vector<sycl::event> ev1;
      g_event_log = &ev1;
      g_select_single = true;
      for (int i = 0; i < 20; ++i) select(q, d_sc, stride, pos0, 1, d_sel, d_n);
      q.wait();
      g_select_single = false, g_event_log = nullptr;
      for (auto& e : ev1) us1 += double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0;
    }
    std::printf("  n %6d: %zu wrong, %zu duplicate, %zu above the k-th score missed; %.1f us a call (a single work-group: %.1f)\n", n, bad, dup, missed, us / 20, us1 / 20);
    ok &= bad == 0 && dup == 0 && missed == 0;
    sycl::free(d_sc, q); sycl::free(d_sel, q); sycl::free(d_n, q);
  }
  return ok;
}

 // A decode step at depth: random K/V pages and pooled keys for `depth` positions, queries that drift from step to step (so the
// picks persist as they do in a real conversation), the cache at `slots`. Times each kernel of the step and the step as a whole.
void bench_depth(sycl::queue& q, int64_t depth, int slots, int steps) {
  const int64_t n_blocks = depth / 4 + 16;
  Layer L;
  L.qn.assign(256, 1.f), L.kn.assign(256, 1.f), L.iqn.assign(128, 1.f), L.ikn.assign(128, 1.f);
  Rig rig(q, L, int(n_blocks), 5);
  std::mt19937_64 g(depth);
  {  // pages: random int8 with plausible scales; pooled keys: shared direction + noise
    uint8_t* h = rig.host.data;
    for (int64_t p = 0; p < n_blocks; ++p) {
      uint8_t* pg = h + size_t(p) * kPageBytes;
      for (int kvh = 0; kvh < 2; ++kvh)
        for (int isv = 0; isv < 2; ++isv)
          for (int c = 0; c < 4; ++c) {
            uint8_t* cell = pg + cell_off(kvh, isv, c);
            if (f16_of(isv)) {
              for (int i = 0; i < 256; ++i) reinterpret_cast<uint16_t*>(cell)[i] = float_to_half_bits(0.5f * float(int(g() % 255) - 127) / 127.0f);
            } else {
              for (int i = 0; i < 256; ++i) cell[i] = uint8_t(int8_t(int(g() % 255) - 127));
            }
          }
      if (kKf16 && kVf16) continue;
      uint16_t* sc = reinterpret_cast<uint16_t*>(pg + kScaleOffset);
      for (int i = 0; i < 64; ++i) sc[i] = float_to_half_bits(0.02f);  // (unused where both are fp16)
    }
    std::vector<float> pk(size_t(n_blocks) * 128);
    std::vector<float> dir = randn(128, 3, 1.f);
    std::normal_distribution<float> nd(0, 1);
    for (int64_t b = 0; b < n_blocks; ++b) {
      const float amp = nd(g);
      for (int i = 0; i < 128; ++i) pk[size_t(rig.ptab[size_t(b)]) * 128 + size_t(i)] = nd(g) + 1.5f * amp * dir[size_t(i)];
    }
    std::vector<uint16_t> pkh(pk.size());
    for (size_t i = 0; i < pk.size(); ++i) pkh[i] = float_to_half_bits(pk[i]);
    q.memcpy(rig.pooled, pkh.data(), pkh.size() * 2).wait();
  }
  const int64_t pos0 = depth;
  const int total = steps + 5;
  std::vector<float> qraw(size_t(total) * 512), kraw = randn(size_t(total) * 128, 7, 1.f), qfull = randn(size_t(total) * 16 * 512, 8, 1.f),
                                                  kk = randn(size_t(total) * 512, 9, 1.f), vv = randn(size_t(total) * 512, 10, 1.f);
  {
    std::vector<float> base = randn(512, 11, 1.f), dir = randn(128, 3, 1.f);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> cur = base;
    for (int t = 0; t < total; ++t) {
      for (int i = 0; i < 512; ++i) cur[size_t(i)] = 0.97f * cur[size_t(i)] + 0.03f * (base[size_t(i)] + 0.8f * nd(g));
      for (int h = 0; h < 4; ++h)
        for (int i = 0; i < 128; ++i) qraw[size_t(t) * 512 + size_t(h * 128 + i)] = cur[size_t(h * 128 + i)] + 0.8f * dir[size_t(i)];
    }
  }
  float *d_qfull = dev_copy(q, qfull), *d_k = dev_copy(q, kk), *d_v = dev_copy(q, vv), *d_kraw = dev_copy(q, kraw), *d_qraw = dev_copy(q, qraw);
  const int64_t stride = n_blocks + 8;
  float *d_sc = sycl::malloc_device<float>(size_t(stride), q), *d_q1 = sycl::malloc_device<float>(4096, q), *d_g1 = sycl::malloc_device<float>(4096, q),
        *d_a1 = sycl::malloc_device<float>(4096, q);
  int32_t *d_sel = sycl::malloc_device<int32_t>(kTop, q), *d_n = sycl::malloc_device<int32_t>(1, q), *d_slots = sycl::malloc_device<int32_t>(kEntries, q),
          *d_miss = sycl::malloc_device<int32_t>(2 * kEntries, q), *d_tc = sycl::malloc_device<int32_t>(1, q);
  Cache cache = alloc_cache(q, slots, int(n_blocks) + 8);
  sycl::half* d_qb1 = sycl::malloc_device<sycl::half>(2 * 16 * 128, q);
  AttnScratch as1 = alloc_attn_scratch(q, 1);
  std::vector<std::vector<double>> per;  // [step][kernel]
  double wall = 0;
  size_t misses = 0;
  int32_t step = 0;
  auto one = [&](int t, bool timed) {
    const int64_t pos = pos0 + t;
    std::vector<sycl::event> ev;
    g_event_log = &ev;
    const double a = now_us();
    prep(q, rig.w, rig.rope, d_qfull + size_t(t) * 8192, d_k + size_t(t) * 512, d_v + size_t(t) * 512, pos, 1, rig.d_ptab, rig.host, Mirror{cache.data, cache.map}, d_q1, d_g1, RPos{}, d_qb1);
    idx_pool(q, rig.w, rig.rope, d_kraw + size_t(t) * 128, pos, 1, rig.d_ptab, rig.idx);
    idx_scores(q, rig.w, rig.rope, d_qraw + size_t(t) * 512, pos, 1, rig.d_ptab, rig.idx, d_sc, stride);
    select(q, d_sc, stride, pos, 1, d_sel, d_n);
    resolve(q, cache, d_sel, d_n, pos, ++step, d_slots, d_tc, d_miss);
    gather(q, cache, d_miss, rig.d_ptab, rig.host);
    Picks p1{d_slots, kEntries, d_n, d_slots + kTop, d_tc};
    attend(q, cache.data, d_q1, d_g1, p1, 1, as1, d_a1, d_qb1);
    q.wait();
    const double b = now_us();
    g_event_log = nullptr;
    int32_t m;
    q.memcpy(&m, cache.ctl, 4).wait();
    if (timed) {
      wall += b - a;
      misses += size_t(m);
      std::vector<double> t_us;
      for (auto& e : ev) t_us.push_back(double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0);
      per.push_back(t_us);
    }
  };
  for (int t = 0; t < 5; ++t) one(t, false);
  for (int t = 5; t < total; ++t) one(t, true);
  std::printf("depth %lld (%lld blocks), cache %d slots: step %.0f us wall; %.1f blocks missed a step\n", (long long)depth, (long long)(depth / 4), slots,
              wall / steps, double(misses) / steps);
  std::printf("  kernels, mean us:");
  const char* names[] = {"prep", "pool", "scores", "select", "resolve", "gather", "attend", "merge"};
  double tot = 0;
  for (size_t k = 0; k < per[0].size(); ++k) {
    double m = 0;
    for (auto& v : per) m += v[k];
    m /= double(per.size());
    tot += m;
    std::printf(" %s %.1f", k < 8 ? names[k] : "?", m);
  }
  std::printf("  (sum %.0f)\n", tot);
  {  // a verify block: nr consecutive rows through one resolve_rows and one attend, against nr single steps
    constexpr int kG = kResolveRows;
    float *g_q = sycl::malloc_device<float>(size_t(kG) * 4096, q), *g_g = sycl::malloc_device<float>(size_t(kG) * 4096, q), *g_a = sycl::malloc_device<float>(size_t(kG) * 4096, q),
          *g_sc = sycl::malloc_device<float>(size_t(kG) * size_t(stride), q);
    int32_t *g_sel = sycl::malloc_device<int32_t>(size_t(kG) * kTop, q), *g_n = sycl::malloc_device<int32_t>(kG, q), *g_slots = sycl::malloc_device<int32_t>(size_t(kG) * kEntries, q),
            *g_ts = sycl::malloc_device<int32_t>(kG, q), *g_tc = sycl::malloc_device<int32_t>(kG, q), *g_miss = sycl::malloc_device<int32_t>(size_t(2) * kG * kEntries, q);
    sycl::half* g_qb = sycl::malloc_device<sycl::half>(size_t(kG) * 2 * 16 * 128, q);
    AttnScratch asg = alloc_attn_scratch(q, kG);
    int32_t gstep = 1000;
    std::printf("  a verify block of nr rows (one resolve, one attend), kernel times summed, against nr single steps:\n");
    for (int nr = 1; nr <= kG; ++nr) {
      double us_sum = 0, wall_sum = 0;
      const int reps = 12;
      for (int rep = 0; rep < reps + 2; ++rep) {
        const int64_t p0 = pos0 + 8 + int64_t(rep) * nr;
        const size_t t0 = size_t(8 + rep * nr);
        std::vector<sycl::event> ev;
        g_event_log = &ev;
        const double a = now_us();
        prep(q, rig.w, rig.rope, d_qfull + t0 * 8192, d_k + t0 * 512, d_v + t0 * 512, p0, nr, rig.d_ptab, rig.host, Mirror{cache.data, cache.map}, g_q, g_g, RPos{}, g_qb);
        idx_pool(q, rig.w, rig.rope, d_kraw + t0 * 128, p0, nr, rig.d_ptab, rig.idx);
        idx_scores(q, rig.w, rig.rope, d_qraw + t0 * 512, p0, nr, rig.d_ptab, rig.idx, g_sc, stride);
        select(q, g_sc, stride, p0, nr, g_sel, g_n);
        ++gstep;
        if (nr == 1) resolve(q, cache, g_sel, g_n, p0, gstep, g_slots, g_tc, g_miss);
        else resolve_rows(q, cache, g_sel, g_n, p0, nr, gstep, g_slots, g_ts, g_tc, g_miss);
        gather(q, cache, g_miss, rig.d_ptab, rig.host, nr * kEntries);
        Picks pg{g_slots, kEntries, g_n, nr == 1 ? g_slots + kTop : g_ts, g_tc};
        attend(q, cache.data, g_q, g_g, pg, nr, asg, g_a, g_qb, int(std::min<int64_t>(kTop, (p0 + nr) / 4)));
        q.wait();
        const double b = now_us();
        g_event_log = nullptr;
        if (rep < 2) continue;
        double us = 0;
        for (auto& e : ev) us += double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0;
        us_sum += us, wall_sum += b - a;
      }
      std::printf("    %d rows: %.0f us of kernels, %.0f us wall (%.0f us a row)\n", nr, us_sum / reps, wall_sum / reps, wall_sum / reps / nr);
    }
    for (void* p : {static_cast<void*>(g_q), static_cast<void*>(g_g), static_cast<void*>(g_a), static_cast<void*>(g_sc), static_cast<void*>(g_sel), static_cast<void*>(g_n),
                    static_cast<void*>(g_slots), static_cast<void*>(g_ts), static_cast<void*>(g_tc), static_cast<void*>(g_miss), static_cast<void*>(g_qb)})
      sycl::free(p, q);
    free_attn_scratch(q, asg);
  }
  {  // a cold cache: every pick misses
    reset_cache(q, cache);
    per.clear();
    misses = 0;
    wall = 0;
    one(total - 1, true);
    std::printf("  cold cache: %.0f us wall, %zu misses; resolve %.1f us, gather %.1f us\n", wall, misses, per[0][4], per[0][5]);
  }
  {  // staging the whole layer for a prefill chunk
    uint8_t* st = sycl::malloc_device<uint8_t>(size_t(depth / 4) * kPageBytes, q);
    std::vector<sycl::event> ev;
    g_event_log = &ev;
    for (int i = 0; i < 4; ++i) stage_from_host(q, st, rig.d_ptab, depth / 4, rig.host);
    q.wait();
    g_event_log = nullptr;
    double us = 0;
    for (size_t i = 1; i < ev.size(); ++i)
      us += double(ev[i].get_profiling_info<sycl::info::event_profiling::command_end>() - ev[i].get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0;
    us /= double(ev.size() - 1);
    std::printf("  stage_from_host of %lld blocks (%.0f MiB): %.0f us (%.1f GB/s)\n", (long long)(depth / 4), double(depth / 4) * kPageBytes / 1048576.0, us,
                double(depth / 4) * kPageBytes / us / 1e3);
    sycl::free(st, q);
  }
  free_cache(q, cache);
  free_attn_scratch(q, as1);
}


// attend alone over a stage of `depth` positions of random pages: R queries with 512 picks each drawn from a slowly moving window of 1,200 blocks
// (neighbouring queries share most of them, as real ones do), the matrix-unit kernel's ablations (qsa::g_attx_dbg) one after the other.
void bench_attend(sycl::queue& q, int64_t depth, int R) {
  const int n_blocks = int(depth / 4) + 16;
  std::mt19937_64 g(depth + 11);
  uint8_t* stage = sycl::malloc_device<uint8_t>(size_t(n_blocks) * kPageBytes, q);
  {
    std::vector<uint8_t> h(size_t(n_blocks) * kPageBytes);
    for (int64_t p = 0; p < n_blocks; ++p) {
      uint8_t* pg = h.data() + size_t(p) * kPageBytes;
      for (int kvh = 0; kvh < 2; ++kvh)
        for (int isv = 0; isv < 2; ++isv)
          for (int c = 0; c < 4; ++c) {
            uint8_t* cell = pg + cell_off(kvh, isv, c);
            if (f16_of(isv)) for (int i = 0; i < 256; ++i) reinterpret_cast<uint16_t*>(cell)[i] = float_to_half_bits(0.5f * float(int(g() % 255) - 127) / 127.0f);
            else for (int i = 0; i < 256; ++i) cell[i] = uint8_t(int8_t(int(g() % 255) - 127));
          }
      if (!(kKf16 && kVf16)) { uint16_t* sc = reinterpret_cast<uint16_t*>(pg + kScaleOffset); for (int i = 0; i < 64; ++i) sc[i] = float_to_half_bits(0.02f); }
    }
    q.memcpy(stage, h.data(), h.size()).wait();
  }
  std::vector<int32_t> hot(static_cast<size_t>(n_blocks)), sel(static_cast<size_t>(R) * kTop), nsel(static_cast<size_t>(R), kTop), ts(static_cast<size_t>(R)), tc(static_cast<size_t>(R), 1);
  std::iota(hot.begin(), hot.end(), 0);
  std::shuffle(hot.begin(), hot.end(), g);
  for (int i = 0; i < R; ++i) {
    const int win = std::min(1200, n_blocks - 2), start = int((int64_t(i) * 3) % std::max(1, n_blocks - win));
    std::vector<int32_t> w(hot.begin() + start, hot.begin() + start + win);
    std::shuffle(w.begin(), w.end(), g);
    for (int e = 0; e < kTop; ++e) sel[size_t(i) * kTop + size_t(e)] = w[size_t(e % win)];
    ts[size_t(i)] = hot[size_t(start)];
  }
  int32_t *d_sel = dev_copy(q, sel), *d_n = dev_copy(q, nsel), *d_ts = dev_copy(q, ts), *d_tc = dev_copy(q, tc);
  std::vector<sycl::half> qbh(size_t(R) * 2 * 16 * 128);
  for (auto& x : qbh) x = sycl::half(0.2f * float(int(g() % 255) - 127) / 127.0f);
  sycl::half* d_qb = sycl::malloc_device<sycl::half>(qbh.size(), q);
  q.memcpy(d_qb, qbh.data(), qbh.size() * 2);
  std::vector<float> gh = randn(size_t(R) * 4096, 5, 1.f);
  float *d_gate = dev_copy(q, gh), *d_att = sycl::malloc_device<float>(size_t(R) * 4096, q);
  AttnScratch as = alloc_attn_scratch(q, R);
  Picks pk{d_sel, kTop, d_n, d_ts, d_tc};
  std::printf("attend alone, %d queries, 512 picks each, a stage of %lld positions (%d blocks):\n", R, (long long)depth, n_blocks);
  for (int var : {0, 8, 16, 33, 65})  // (the split count; 0: the most the rows allow)
  for (int dbg : {0}) {
    g_attx_var = 0;
    g_attx_splits = var;
    g_attx_dbg = dbg;
    std::vector<double> t;
    for (int rep = 0; rep < 6; ++rep) {
      std::vector<sycl::event> ev;
      g_event_log = &ev;
      attend(q, stage, nullptr, d_gate, pk, R, as, d_att, d_qb);
      q.wait();
      g_event_log = nullptr;
      double us = 0;
      for (auto& e : ev) us += double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0;
      if (rep) t.push_back(us);
    }
    std::sort(t.begin(), t.end());
    std::printf("  splits %d: median %.0f us for %d queries (%.1f us a query)\n", var, t[t.size() / 2], R, t[t.size() / 2] / R);
  }
  g_attx_dbg = 0, g_attx_splits = 0;
  sycl::free(stage, q);
}
 bool run_prefill_decode(sycl::queue& q, const Layer& L, const char* name, int pos0, int R, int decode_steps) {
  std::printf("%s: chunk of %d at %d, then %d decode steps\n", name, R, pos0, decode_steps);
  const int T = pos0 + R + decode_steps;
  Seq S = make_seq(T, 1234 + R);
  const int n_blocks_total = T / 4 + 2;
  Rig rig(q, L, n_blocks_total, 77);
  bool ok = true;
  // the part before the chunk is filled by an earlier chunk of the same kernels (pos0 tokens), so state carries
  float *d_qfull = dev_copy(q, S.qfull), *d_k = dev_copy(q, S.k), *d_v = dev_copy(q, S.v), *d_kraw = dev_copy(q, S.kraw), *d_qraw = dev_copy(q, S.qraw);
  const int64_t stride = n_blocks_total + 8;
  float* d_scores = sycl::malloc_device<float>(size_t(std::max(R, 1)) * stride, q);
  int32_t *d_sel = sycl::malloc_device<int32_t>(size_t(std::max(R, 1)) * kTop, q), *d_nsel = sycl::malloc_device<int32_t>(std::max(R, 1), q);
  float *d_qo = sycl::malloc_device<float>(size_t(std::max(R, 1)) * 16 * 256, q), *d_go = sycl::malloc_device<float>(size_t(std::max(R, 1)) * 16 * 256, q),
        *d_att = sycl::malloc_device<float>(size_t(std::max(R, 1)) * 16 * 256, q);
  uint8_t* stage = sycl::malloc_device<uint8_t>(size_t(n_blocks_total) * kPageBytes, q);
  q.memset(stage, 0, size_t(n_blocks_total) * kPageBytes).wait();
  AttnScratch asx = alloc_attn_scratch(q, R);
  sycl::half* d_qb = sycl::malloc_device<sycl::half>(size_t(std::max(R, 1)) * 2 * 16 * 128, q);
  std::vector<sycl::event> ev;
  g_event_log = &ev;

  // ---- history: tokens 0 .. pos0 - 1 in chunks of 1000 (just the indexer's pooled keys and the stored K/V)
  {
    float *hq = sycl::malloc_device<float>(size_t(1000) * 16 * 256, q), *hg = sycl::malloc_device<float>(size_t(1000) * 16 * 256, q);
    for (int p = 0; p < pos0; p += 1000) {
      const int n = std::min(1000, pos0 - p);
      prep(q, rig.w, rig.rope, d_qfull + size_t(p) * 16 * 512, d_k + size_t(p) * 512, d_v + size_t(p) * 512, p, n, rig.d_ptab, rig.host,
           Mirror{stage, nullptr}, hq, hg);
      idx_pool(q, rig.w, rig.rope, d_kraw + size_t(p) * 128, p, n, rig.d_ptab, rig.idx);
    }
    q.wait();
    sycl::free(hq, q);
    sycl::free(hg, q);
  }
  ev.clear();
  // ---- the chunk
  prep(q, rig.w, rig.rope, d_qfull + size_t(pos0) * 16 * 512, d_k + size_t(pos0) * 512, d_v + size_t(pos0) * 512, pos0, R, rig.d_ptab, rig.host,
       Mirror{stage, nullptr}, d_qo, d_go, RPos{}, d_qb);
  idx_pool(q, rig.w, rig.rope, d_kraw + size_t(pos0) * 128, pos0, R, rig.d_ptab, rig.idx);
  idx_scores(q, rig.w, rig.rope, d_qraw + size_t(pos0) * 512, pos0, R, rig.d_ptab, rig.idx, d_scores, stride);
  select(q, d_scores, stride, pos0, R, d_sel, d_nsel);
  std::vector<int32_t> tail_slot((size_t)R), tail_cells((size_t)R);
  for (int i = 0; i < R; ++i) tail_slot[size_t(i)] = int32_t((pos0 + i) / 4), tail_cells[size_t(i)] = int32_t((pos0 + i + 1) % 4);
  int32_t *d_ts = dev_copy(q, tail_slot), *d_tc = dev_copy(q, tail_cells);
  // the picks' slots are the logical blocks (identity stage), at stride kTop
  Picks pk{d_sel, kTop, d_nsel, d_ts, d_tc};
  attend(q, stage, d_qo, d_go, pk, R, asx, d_att, d_qb);
  q.wait();
  report_times("prefill chunk", ev, "prep, pool, ring, scores, select, attend, merge");
  ev.clear();
  if (kKvMode == 4) {  // the same attention through a stage of a third of the blocks, a window at a time (carry between them)
    const int total_blocks = (pos0 + R + 3) / 4, nw = 3, wsz = (total_blocks + nw - 1) / nw;
    uint8_t* st2 = sycl::malloc_device<uint8_t>(size_t(wsz) * kPageBytes, q);
    float *cm = sycl::malloc_device<float>(size_t(R) * 16, q), *cl = sycl::malloc_device<float>(size_t(R) * 16, q),
          *d_att2 = sycl::malloc_device<float>(size_t(R) * 4096, q);
    for (int w = 0; w < nw; ++w) {
      const int w0 = w * wsz, wn = std::min(wsz, total_blocks - w0);
      stage_from_host(q, st2, rig.d_ptab + w0, wn, rig.host);
      AttnWindow win;
      win.w0 = w0, win.wn = wn, win.carry_in = w > 0, win.carry_out = w + 1 < nw, win.cm = cm, win.cl = cl;
      attend(q, st2, d_qo, d_go, pk, R, asx, d_att2, d_qb, kTop, 4096, 256, &win);
    }
    q.wait();
    auto a1 = host_copy(q, d_att, size_t(R) * 4096), a2 = host_copy(q, d_att2, size_t(R) * 4096);
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < a1.size(); ++i) e2 += double(a1[i] - a2[i]) * (a1[i] - a2[i]), r2 += double(a1[i]) * a1[i];
    std::printf("  windowed attention (%d windows of %d blocks) against the whole stage: rms err/rms ref %.2e\n", nw, wsz, std::sqrt(e2 / std::max(r2, 1e-30)));
    ok &= std::sqrt(e2 / std::max(r2, 1e-30)) < 1e-3;
    sycl::free(st2, q), sycl::free(cm, q), sycl::free(cl, q), sycl::free(d_att2, q);
  }

  // ---- checks. the K/V pages in the host pool and the stage must be identical, and match the reference quantization
  auto sel = host_copy(q, d_sel, size_t(R) * kTop);
  auto nsel = host_copy(q, d_nsel, size_t(R));
  auto scores = host_copy(q, d_scores, size_t(R) * stride);
  auto att = host_copy(q, d_att, size_t(R) * 16 * 256);
  auto qo = host_copy(q, d_qo, size_t(R) * 16 * 256);
  auto go = host_copy(q, d_go, size_t(R) * 16 * 256);
  auto stage_h = host_copy(q, stage, size_t(n_blocks_total) * kPageBytes);
  {
    size_t bad_bytes = 0, off_by_one = 0, total = 0, bad_scale = 0;
    double max_dq_err = 0, sum_sq = 0, sum_ref = 0;
    for (int p = pos0; p < pos0 + R; p += std::max(1, R / 200)) {  // a spread of tokens
      const uint8_t* hp = rig.host.data + size_t(rig.ptab[size_t(p / 4)]) * kPageBytes;
      const uint8_t* sp = stage_h.data() + size_t(p / 4) * kPageBytes;
      for (int kvh = 0; kvh < 2; ++kvh)
        for (int isv = 0; isv < 2; ++isv) {
          float x[256];
          std::memcpy(x, &(isv ? S.v : S.k)[size_t(p) * 512 + kvh * 256], 1024);
          if (!isv) { rms_ref(x, L.kn.data(), 256); rope_ref(x, p); }
          if (kHadamard) hadamard_ref(x, isv ? 64 : 256);
          if (f16_of(isv)) {  // fp16 cells: the value rounded to half
            const uint16_t* got = reinterpret_cast<const uint16_t*>(hp + cell_off(kvh, isv, p % 4));
            for (int i = 0; i < 256; ++i) {
              const uint16_t want = float_to_half_bits(x[i]);
              ++total;
              if (got[i] != want) (std::abs(int(got[i]) - int(want)) == 1 ? ++off_by_one : ++bad_bytes);
              const double dq = half_bits_to_float(got[i]);
              max_dq_err = std::max(max_dq_err, std::fabs(dq - x[i]));
              sum_sq += (dq - x[i]) * (dq - x[i]);
              sum_ref += double(x[i]) * x[i];
            }
            continue;
          }
          for (int g = 0; g < 4; ++g) {
            float am = 0;
            for (int i = 0; i < 64; ++i) am = std::max(am, std::fabs(x[g * 64 + i]));
            const float sc = half_bits_to_float(float_to_half_bits(am / 127.0f));
            const uint16_t* dsc = reinterpret_cast<const uint16_t*>(hp + kScaleOffset) + ((kvh * 2 + isv) * 4 + p % 4) * 4;
            if (half_bits_to_float(dsc[g]) != sc) ++bad_scale;
            for (int i = 0; i < 64; ++i) {
              const int8_t want = sc > 0 ? int8_t(std::max(-127.f, std::min(127.f, std::round(x[g * 64 + i] / sc)))) : 0;
              const int8_t got = reinterpret_cast<const int8_t*>(hp + cell_off(kvh, isv, p % 4))[g * 64 + i];
              ++total;
              if (got != want) (std::abs(int(got) - int(want)) == 1 ? ++off_by_one : ++bad_bytes);
              const double dq = double(got) * half_bits_to_float(dsc[g]);
              max_dq_err = std::max(max_dq_err, std::fabs(dq - x[g * 64 + i]));
              sum_sq += (dq - x[g * 64 + i]) * (dq - x[g * 64 + i]);
              sum_ref += double(x[g * 64 + i]) * x[g * 64 + i];
            }
          }
        }
      if (std::memcmp(hp, sp, kPageBytes) != 0 && p % 4 == 3) { std::printf("  host page and stage differ at block %d\n", p / 4); ok = false; }
    }
    std::printf("  K/V store: %zu values, %zu differ by 1 (rounding), %zu by more, %zu scales wrong; K/V error against the unrounded value rms/rms %.2e, max %.2e\n", total, off_by_one,
                bad_bytes, bad_scale, std::sqrt(sum_sq / sum_ref), max_dq_err);
    ok &= bad_bytes == 0 && bad_scale * 500 < total / 64 && off_by_one * 1000 < total;
  }
  // the host and the stage agree for every completed block of the chunk
  {
    size_t diff = 0;
    for (int b = pos0 / 4; b < (pos0 + R) / 4; ++b)
      if (std::memcmp(rig.host.data + size_t(rig.ptab[size_t(b)]) * kPageBytes, stage_h.data() + size_t(b) * kPageBytes, kPageBytes) != 0) ++diff;
    std::printf("  host pages vs stage: %zu of %d blocks differ\n", diff, (pos0 + R) / 4 - pos0 / 4);
    ok &= diff == 0;
  }
  // q and gate
  {
    double se = 0, sr = 0;
    for (int p = pos0; p < pos0 + R; p += std::max(1, R / 50))
      for (int h = 0; h < 16; ++h) {
        float x[256];
        std::memcpy(x, &S.qfull[size_t(p) * 16 * 512 + h * 512], 1024);
        rms_ref(x, L.qn.data(), 256);
        rope_ref(x, p);
        if (kHadamard) hadamard_ref(x, 256);
        for (int d = 0; d < 256; ++d) {
          const double e = double(qo[size_t(p - pos0) * 4096 + h * 256 + d]) - x[d];
          se += e * e, sr += double(x[d]) * x[d];
          const double ge = go[size_t(p - pos0) * 4096 + h * 256 + d] - S.qfull[size_t(p) * 16 * 512 + h * 512 + 256 + d];
          if (ge != 0) { ok = false; }
        }
      }
    std::printf("  q (norm, rope): rms err/rms ref %.2e\n", std::sqrt(se / sr));
    ok &= std::sqrt(se / sr) < 1e-5;
  }
  // pooled keys
  auto pooled_bits = host_copy(q, reinterpret_cast<const uint16_t*>(rig.pooled), size_t(rig.pages) * 128);
  std::vector<float> pooled_h(pooled_bits.size());
  for (size_t i = 0; i < pooled_bits.size(); ++i) pooled_h[i] = half_bits_to_float(pooled_bits[i]);
  std::vector<float> ref_pooled(size_t((pos0 + R + decode_steps) / 4 + 1) * 128, 0.f);
  const int nb_filled = (pos0 + R) / 4;
  {
    double se = 0, sr = 0;
    for (int b = 0; b < nb_filled; ++b) {
      float m[128];
      for (int i = 0; i < 128; ++i) {
        float s = S.kraw[size_t(4 * b) * 128 + i];
        s += S.kraw[size_t(4 * b + 1) * 128 + i];
        s += S.kraw[size_t(4 * b + 2) * 128 + i];
        s += S.kraw[size_t(4 * b + 3) * 128 + i];
        m[i] = s * 0.25f;
      }
      rms_ref(m, L.ikn.data(), 128);
      rope_ref(m, 4.0 * b);
      for (int i = 0; i < 128; ++i) ref_pooled[size_t(b) * 128 + i] = pooled_h[size_t(rig.ptab[size_t(b)]) * 128 + i];  // the kernel's fp16 key: the scores are held to it
      for (int i = 0; i < 128; ++i) {
        const double e = double(pooled_h[size_t(rig.ptab[size_t(b)]) * 128 + i]) - m[i];
        se += e * e, sr += double(m[i]) * m[i];
      }
    }
    std::printf("  pooled keys (%d blocks): rms err/rms ref %.2e\n", nb_filled, std::sqrt(se / sr));
    ok &= std::sqrt(se / sr) < 1e-3;
  }
  // scores and the selection, for a spread of queries
  {
    double worst_rel = 0;
    size_t sel_bad = 0, sel_n = 0, tie_swaps = 0;
    std::vector<float> qq(512);
    for (int p = pos0; p < pos0 + R; p += std::max(1, R / 60)) {
      const int n = (p + 1) / 4;
      std::memcpy(qq.data(), &S.qraw[size_t(p) * 512], 2048);
      for (int h = 0; h < 4; ++h) {
        rms_ref(&qq[h * 128], L.iqn.data(), 128);
        rope_ref(&qq[h * 128], p);
      }
      std::vector<double> sc((size_t)n);
      for (int b = 0; b < n; ++b) {
        float s = 0;
        for (int h = 0; h < 4; ++h) {
          double d = 0;
          for (int i = 0; i < 128; ++i) d += double(qq[h * 128 + i]) * ref_pooled[size_t(b) * 128 + i];
          s += std::max(float(d), 0.f) * (1.0f / std::sqrt(128.0f));
        }
        sc[size_t(b)] = s;
        const double got = scores[size_t(p - pos0) * stride + b];
        worst_rel = std::max(worst_rel, std::fabs(got - s) / std::max(1e-3, std::fabs(double(s))));
      }
      const int k = std::min(n, kTop);
      ok &= nsel[size_t(p - pos0)] == k;
      // the selection: every block scoring above the k-th best score must be in, every pick must score at least the k-th best (up to float noise)
      std::vector<double> sorted(sc);
      std::sort(sorted.begin(), sorted.end(), std::greater<double>());
      const double kth = sorted[size_t(k - 1)];
      std::vector<char> in((size_t)n, 0);
      for (int j = 0; j < k; ++j) {
        const int32_t b = sel[size_t(p - pos0) * kTop + j];
        if (b < 0 || b >= n || in[size_t(b)]) { ++sel_bad; continue; }
        in[size_t(b)] = 1;
        if (sc[size_t(b)] < kth - 1e-4 * std::max(1.0, kth)) ++sel_bad;
        if (sc[size_t(b)] <= kth + 1e-6) ++tie_swaps;
      }
      for (int b = 0; b < n; ++b)
        if (!in[size_t(b)] && sc[size_t(b)] > kth + 1e-4 * std::max(1.0, kth)) ++sel_bad;
      sel_n += size_t(k);
    }
    std::printf("  indexer scores: worst relative error %.2e; selection: %zu wrong picks of %zu (%zu at the boundary score)\n", worst_rel, sel_bad, sel_n, tie_swaps);
    ok &= worst_rel < 1e-3 && sel_bad == 0;
  }
  // the attention over the device's own picks, from the pages in the host pool
  {
    double se = 0, sr = 0, worst = 0;
    for (int p = pos0; p < pos0 + R; p += std::max(1, R / 12)) {
      std::vector<int32_t> blocks(sel.begin() + size_t(p - pos0) * kTop, sel.begin() + size_t(p - pos0) * kTop + nsel[size_t(p - pos0)]);
      std::vector<double> ref;
      attend_ref(rig.host.data, rig.ptab, blocks, p, &qo[size_t(p - pos0) * 4096], &go[size_t(p - pos0) * 4096], ref);
      for (size_t i = 0; i < ref.size(); ++i) {
        const double e = double(att[size_t(p - pos0) * 4096 + i]) - ref[i];
        se += e * e, sr += ref[i] * ref[i];
        worst = std::max(worst, std::fabs(e));
      }
    }
    std::printf("  attention (device picks, dequantized pages as reference): rms err/rms ref %.2e, max %.2e\n", std::sqrt(se / sr), worst);
    ok &= std::sqrt(se / sr) < (kKvMode == 4 ? 3e-3 : 1e-4);
  }

  // stage_from_host: the blocks before the chunk, from the host pool into a cleared stage
  {
    const int nb = (pos0 + R) / 4;
    q.memset(stage, 0, size_t(n_blocks_total) * kPageBytes).wait();
    stage_from_host(q, stage, rig.d_ptab, nb, rig.host);
    q.wait();
    auto sh = host_copy(q, stage, size_t(nb) * kPageBytes);
    size_t diff = 0;
    for (int b = 0; b < nb; ++b)
      if (std::memcmp(&sh[size_t(b) * kPageBytes], rig.host.data + size_t(rig.ptab[size_t(b)]) * kPageBytes, kPageBytes) != 0) ++diff;
    std::printf("  stage_from_host: %zu of %d blocks differ from the host pool\n", diff, nb);
    ok &= diff == 0;
  }

  // ---- decode steps with the cache, in groups of 1, 2 and 3 rows (a verify block's rows go through resolve_rows)
  Cache cache = alloc_cache(q, 1024, n_blocks_total + 8);
  constexpr int kG = kResolveRows;
  int32_t *d_slots = sycl::malloc_device<int32_t>(size_t(kG) * kEntries, q), *d_miss = sycl::malloc_device<int32_t>(size_t(2) * kG * kEntries, q),
          *d_tcell = sycl::malloc_device<int32_t>(kG, q), *d_tslot = sycl::malloc_device<int32_t>(kG, q);
  int32_t* d_ncur = sycl::malloc_device<int32_t>(kG, q);
  float *d_q1 = sycl::malloc_device<float>(size_t(kG) * 4096, q), *d_g1 = sycl::malloc_device<float>(size_t(kG) * 4096, q),
        *d_a1 = sycl::malloc_device<float>(size_t(kG) * 4096, q), *d_sc1 = sycl::malloc_device<float>(size_t(kG) * (size_t(n_blocks_total) + 8), q);
  AttnScratch as1 = alloc_attn_scratch(q, kG);
  sycl::half* d_qb1 = sycl::malloc_device<sycl::half>(size_t(kG) * 2 * 16 * 128, q);
  int32_t step = 0;
  size_t tot_miss = 0, nstep = 0;
  double se = 0, sr = 0, worst_dec = 0;
  for (int i = 0, gi = 0; i < decode_steps; ++gi) {
    const int nr = std::min(decode_steps - i, 1 + gi % kG);
    const int64_t pos0g = int64_t(pos0) + R + i;
    ev.clear();
    const int64_t sstride = n_blocks_total + 8;
    prep(q, rig.w, rig.rope, d_qfull + size_t(pos0g) * 16 * 512, d_k + size_t(pos0g) * 512, d_v + size_t(pos0g) * 512, pos0g, nr, rig.d_ptab, rig.host,
         Mirror{cache.data, cache.map}, d_q1, d_g1, RPos{}, d_qb1);
    idx_pool(q, rig.w, rig.rope, d_kraw + size_t(pos0g) * 128, pos0g, nr, rig.d_ptab, rig.idx);
    idx_scores(q, rig.w, rig.rope, d_qraw + size_t(pos0g) * 512, pos0g, nr, rig.d_ptab, rig.idx, d_sc1, sstride);
    select(q, d_sc1, sstride, pos0g, nr, d_sel, d_ncur);
    ++step;
    if (nr == 1) {
      resolve(q, cache, d_sel, d_ncur, pos0g, step, d_slots, d_tcell, d_miss);
      gather(q, cache, d_miss, rig.d_ptab, rig.host);
    } else {
      resolve_rows(q, cache, d_sel, d_ncur, pos0g, nr, step, d_slots, d_tslot, d_tcell, d_miss);
      gather(q, cache, d_miss, rig.d_ptab, rig.host, nr * kEntries);
    }
    Picks p1{d_slots, kEntries, d_ncur, nr == 1 ? d_slots + kTop : d_tslot, d_tcell};
    attend(q, cache.data, d_q1, d_g1, p1, nr, as1, d_a1, d_qb1, int(std::min<int64_t>(kTop, (pos0g + nr) / 4)));
    q.wait();
    if (i + nr >= decode_steps) report_times("decode step (last)", ev, "prep, pool, ring, scores, select, resolve, gather, attend, merge");
    auto sl = host_copy(q, d_slots, size_t(kG) * kEntries);
    auto ctl = host_copy(q, cache.ctl, 4);
    auto sel1 = host_copy(q, d_sel, size_t(nr) * kTop);
    auto n1 = host_copy(q, d_ncur, size_t(nr));
    auto a1 = host_copy(q, d_a1, size_t(nr) * 4096);
    auto q1 = host_copy(q, d_q1, size_t(nr) * 4096);
    auto g1 = host_copy(q, d_g1, size_t(nr) * 4096);
    tot_miss += size_t(ctl[0]);
    ++nstep;
    auto cdata = host_copy(q, cache.data, size_t(cache.slots) * kPageBytes);
    std::vector<int32_t> seen_all;  // the slots every entry of the group points at, to be distinct per block
    for (int j = 0; j < nr; ++j) {
      const int64_t pos = pos0g + j;
      const int32_t* slj = &sl[size_t(j) * kEntries];
      const bool tail = (pos + 1) % 4 != 0;
      std::vector<int32_t> blocks(sel1.begin() + ptrdiff_t(j) * kTop, sel1.begin() + ptrdiff_t(j) * kTop + n1[size_t(j)]);
      std::vector<std::pair<int64_t, int32_t>> need;
      for (int e = 0; e < n1[size_t(j)]; ++e) need.push_back({blocks[size_t(e)], slj[e]});
      if (tail) need.push_back({pos / 4, slj[kTop]});
      // each pick's slot holds that block's page exactly
      for (auto& [b, s] : need) {
        if (s < 0 || s >= cache.slots) { ok = false; std::printf("  step %d: block %lld has slot %d\n", i + j, (long long)b, s); break; }
        const uint8_t* hp = rig.host.data + size_t(rig.ptab[size_t(b)]) * kPageBytes;
        // the partial tail block's cells beyond pos are not meaningful: compare the whole page for a complete block, else the valid cells
        if (b == pos / 4 && tail) {
          for (int kvh = 0; kvh < 2; ++kvh)
            for (int isv = 0; isv < 2; ++isv)
              for (int c = 0; c <= int(pos % 4); ++c)
                if (std::memcmp(hp + cell_off(kvh, isv, c), &cdata[size_t(s) * kPageBytes + size_t(cell_off(kvh, isv, c))], size_t(cell_bytes(isv))) != 0) { ok = false; std::printf("  step %d: tail slot differs\n", i + j); }
        } else if (std::memcmp(hp, &cdata[size_t(s) * kPageBytes], kPageBytes) != 0) {
          ok = false;
          std::printf("  step %d: slot %d does not hold block %lld\n", i + j, s, (long long)b);
        }
      }
      // within a row no two entries share a slot
      std::vector<int32_t> seen_slot;
      for (auto& [b, s] : need) seen_slot.push_back(s);
      std::sort(seen_slot.begin(), seen_slot.end());
      if (std::adjacent_find(seen_slot.begin(), seen_slot.end()) != seen_slot.end()) { ok = false; std::printf("  step %d: two entries share a slot\n", i + j); }
      // the attention against the reference over the same blocks
      std::vector<double> ref;
      attend_ref(rig.host.data, rig.ptab, blocks, pos, &q1[size_t(j) * 4096], &g1[size_t(j) * 4096], ref);
      for (size_t k = 0; k < ref.size(); ++k) {
        const double e = double(a1[size_t(j) * 4096 + k]) - ref[k];
        se += e * e, sr += ref[k] * ref[k];
        worst_dec = std::max(worst_dec, std::fabs(e));
      }
    }
    i += nr;
  }
  std::printf("  decode: attention rms err/rms ref %.2e (max %.2e); %.1f blocks missed a step on average over %zu steps (cache %d slots)\n",
              std::sqrt(se / std::max(sr, 1e-30)), worst_dec, double(tot_miss) / double(std::max<size_t>(nstep, 1)), nstep, cache.slots);
  ok &= std::sqrt(se / std::max(sr, 1e-30)) < (kKvMode == 4 ? 3e-3 : 1e-4);
  g_event_log = nullptr;
  free_cache(q, cache);
  free_attn_scratch(q, as1);
  free_attn_scratch(q, asx);
  std::printf("  => %s\n", ok ? "ok" : "FAILED");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  bool real = true;
  std::vector<int64_t> depths;
  bool bench_only = false;
  int64_t bench_attend_depth = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--no-real") real = false;
    else if (a == "--bench-only") bench_only = true;
    else if (a == "--scalar-scores") g_score_scalar = true;
    else if (a == "--bench-attend" && i + 1 < argc) { bench_attend_depth = std::atoll(argv[++i]); }
    else if (a == "--depth" && i + 1 < argc) depths.push_back(std::atoll(argv[++i]));
  }
  sycl::queue q(rt::pick_device(), sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  bool ok = true;
  if (bench_attend_depth > 0) {
    for (int R : {256, 3, 1}) bench_attend(q, bench_attend_depth, R);
    return 0;
  }
  if (!depths.empty()) {
    for (int64_t d : depths) for (int slots : {1024, 2048}) bench_depth(q, d, slots, 40);
    if (bench_only) return 0;
  }
  ok &= select_test(q);
  Layer L;
  L.qn = randn(256, 1, 0.3f), L.kn = randn(256, 2, 0.3f), L.iqn = randn(128, 3, 0.3f), L.ikn = randn(128, 4, 0.3f);
  for (auto* v : {&L.qn, &L.kn, &L.iqn, &L.ikn}) for (auto& e : *v) e += 1.f;
  ok &= run_prefill_decode(q, L, "random norms", 0, 2000, 40);
  ok &= run_prefill_decode(q, L, "random norms", 3001, 2999, 30);
  ok &= run_prefill_decode(q, L, "random norms, short", 5, 40, 6);
  if (real) {
    std::unique_ptr<model::Qwen4Model> m(open_model());
    if (m) {
      auto vec = [&](const char* n, int len) {
        const gguf::Tensor* t = m->tensor(n);
        std::vector<float> v((size_t)len);
        if (!t) { std::printf("missing %s\n", n); return v; }
        model::dequantize_row(t->type, t->data, len, v.data());
        return v;
      };
      Layer R;
      R.qn = vec("blk.3.attn_q_norm.weight", 256), R.kn = vec("blk.3.attn_k_norm.weight", 256);
      R.iqn = vec("blk.3.indexer.q_norm.weight", 128), R.ikn = vec("blk.3.indexer.k_norm.weight", 128);
      ok &= run_prefill_decode(q, R, "real norms, layer 3", 1000, 4096, 40);
    }
  }
  std::printf("%s\n", ok ? "qsa: all within tolerance" : "qsa: FAILED");
  return ok ? 0 : 1;
}
