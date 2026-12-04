#include "kernels/qsa.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <type_traits>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

namespace esimd = sycl::ext::intel::esimd;
namespace xmxd = sycl::ext::intel::esimd::xmx;

namespace eklow::qsa {

std::vector<sycl::event>* g_event_log = nullptr;
int g_attx_dbg = 0, g_attx_var = 0, g_attx_splits = 0;
long g_launches = 0;
bool g_select_single = false, g_score_scalar = false;

namespace {

inline void note(sycl::event e) {
  ++g_launches;
  if (g_event_log) g_event_log->push_back(e);
}
inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float h2f(uint32_t bits) { return float(sycl::bit_cast<sycl::half>(uint16_t(bits & 0xffff))); }

template <class T>
inline T* dev_alloc(sycl::queue& q, size_t n) {
  T* p = sycl::malloc_device<T>(std::max<size_t>(n, 1), q);
  if (!p) throw std::runtime_error("qsa: out of device memory");
  return p;
}

// IMRoPE's angle of pair i at position pos: pos * theta_scale^i by repeated float multiplication (llama.cpp's rope).
inline void cos_sin(float pos, float theta_scale, int ic, float& c, float& s) {
  float th = pos;
  for (int j = 0; j < ic; ++j) th *= theta_scale;
  c = sycl::cos(th);
  s = sycl::sin(th);
}

// ---- prep: q, k norm + rope, K/V quantization and store ----------------------------------------------------------------------
// A work-group (256 lanes, a lane a dim) a (token, head): 16 q heads, 2 K heads, 2 V heads.
sycl::event prep_kernel(sycl::queue& q, const Weights& w, float theta_scale, const float* qfull, const float* k, const float* v, int64_t pos0,
                        int R, const int32_t* ptab, uint8_t* host, uint8_t* mdata, const int32_t* mmap, bool midentity, float* q_out,
                        float* gate_out, const int32_t* rp, int64_t rs, sycl::half* qb_out, int64_t qs, int64_t kvs) {
  constexpr int kWg = 256, kKinds = kHeads + 2 * kKvHeads;
  const float *qn = w.q_norm, *kn = w.k_norm;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> xs(sycl::range<1>(kWg), h);
    sycl::local_accessor<float, 1> red(sycl::range<1>(kWg / 16), h);
    sycl::local_accessor<int8_t, 1> q8(sycl::range<1>(kWg), h);
    sycl::local_accessor<float, 1> scl(sycl::range<1>(4), h);
    h.parallel_for(sycl::nd_range<1>(size_t(R) * kKinds * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const auto grp = it.get_group();
      const auto sg = it.get_sub_group();
      const int g = int(it.get_group(0)), r = g / kKinds, kind = g % kKinds, i = int(it.get_local_id(0));
      const int64_t pos = pos0 + r;
      float x;
      if (kind < kHeads) {
        x = qfull[int64_t(r) * qs + kind * 512 + i];
        if (gate_out) gate_out[(int64_t(r) * kHeads + kind) * kDim + i] = qfull[int64_t(r) * qs + kind * 512 + kDim + i];
      } else if (kind < kHeads + kKvHeads) {
        x = k[int64_t(r) * kvs + (kind - kHeads) * kDim + i];
      } else {
        x = v[int64_t(r) * kvs + (kind - kHeads - kKvHeads) * kDim + i];
      }
      if (kind < kHeads + kKvHeads) {
        const float ss = sycl::reduce_over_group(grp, x * x, sycl::plus<float>());
        x = x * sycl::rsqrt(ss / float(kDim) + kEps) * (kind < kHeads ? qn[i] : kn[i]);
        xs[i] = x;
        sycl::group_barrier(grp);
        if (i < kRot) {
          float c, s;
          const int ic = i & 31;
          const float pc = rp ? float(rp[(ic % 3) * rs + r]) : float(pos);
          cos_sin(pc, theta_scale, ic, c, s);
          if (i < 32) x = xs[i] * c - xs[i + 32] * s;
          else x = xs[i - 32] * s + xs[i] * c;
        }
      }
      if constexpr (kHadamard) {
        // llama.cpp's rotation before a quantized cache: q and k by a 256-point Hadamard, v by blocks of 64 (the output undoes it)
        const int n = kind < kHeads + kKvHeads ? 256 : 64;
        for (int hs = 1; hs < n; hs <<= 1) {
          sycl::group_barrier(grp);
          xs[i] = x;
          sycl::group_barrier(grp);
          const float o = xs[i ^ hs];
          x = (i & hs) ? o - x : x + o;
        }
        x *= n == 256 ? 0.0625f : 0.125f;
        sycl::group_barrier(grp);
      }
      if (kind < kHeads) {
        if (q_out) q_out[(int64_t(r) * kHeads + kind) * kDim + i] = x;
        // the B tile of the scores' dpas: [r][kv head][k step of 16 dims][(dim pair) * 16 + head * 2 + dim % 2], q / 16 (an exact scaling) as fp16
        if (qb_out)
          qb_out[((int64_t(r) * kKvHeads + kind / kGroup) * 16 + i / 16) * 128 + ((i % 16) / 2) * 16 + (kind % kGroup) * 2 + (i % 2)] = sycl::half(x * 0.0625f);
        return;
      }
      if (isv_f16(kind >= kHeads + kKvHeads)) {
        const int kvh = (kind - kHeads) % kKvHeads;
        const int isv = kind >= kHeads + kKvHeads ? 1 : 0;
        const int64_t blk = pos / kBlock;
        const int cell = int(pos % kBlock);
        const sycl::half hx = sycl::half(x);
        reinterpret_cast<sycl::half*>(host + int64_t(ptab[blk]) * kPageBytes + kvh * (kKb + kVb) + isv * kKb + cell * 512)[i] = hx;
        if (mdata) {
          const int32_t slot = midentity ? int32_t(blk) : mmap[blk];
          if (slot >= 0) reinterpret_cast<sycl::half*>(mdata + int64_t(slot) * kPageBytes + kvh * (kKb + kVb) + isv * kKb + cell * 512)[i] = hx;
        }
        return;
      }
      // quantize: a scale a group of 64 lanes, fp16
      const int kvh = (kind - kHeads) % kKvHeads;
      const int isv = kind >= kHeads + kKvHeads ? 1 : 0;
      float am = sycl::reduce_over_group(sg, sycl::fabs(x), sycl::maximum<float>());
      if (sg.get_local_id()[0] == 0) red[i / 16] = am;
      sycl::group_barrier(grp);
      const int gi = i / kScaleGroup;
      am = sycl::fmax(sycl::fmax(red[gi * 4], red[gi * 4 + 1]), sycl::fmax(red[gi * 4 + 2], red[gi * 4 + 3]));
      const sycl::half sh = sycl::half(am / 127.0f);
      const float sc = float(sh);
      float qf = sc > 0.0f ? sycl::round(x / sc) : 0.0f;
      qf = sycl::fmin(sycl::fmax(qf, -127.0f), 127.0f);
      q8[i] = int8_t(qf);
      if (i % kScaleGroup == 0) scl[gi] = sc;
      sycl::group_barrier(grp);
      const int64_t blk = pos / kBlock;
      const int cell = int(pos % kBlock);
      auto store = [&](uint8_t* page) {
        uint8_t* dst = page + kvh * (kKb + kVb) + isv * kKb + cell * 256;
        if (i < 16) reinterpret_cast<sycl::uint4*>(dst)[i] = reinterpret_cast<const sycl::uint4*>(&q8[0])[i];
        if (i == 16) {
          sycl::half hv[4] = {sycl::half(scl[0]), sycl::half(scl[1]), sycl::half(scl[2]), sycl::half(scl[3])};
          *reinterpret_cast<sycl::uint2*>(page + kScaleOffset + (((kvh * 2 + isv) * kBlock + cell) * 4) * 2) = *reinterpret_cast<sycl::uint2*>(hv);
        }
      };
      store(host + int64_t(ptab[blk]) * kPageBytes);
      if (mdata) {
        const int32_t slot = midentity ? int32_t(blk) : mmap[blk];
        if (slot >= 0) store(mdata + int64_t(slot) * kPageBytes);
      }
    });
  });
}

// ---- the indexer's pooled keys --------------------------------------------------------------------------------------------------
// One block's pooled key from its four raw keys (member j at m[j]): mean, rmsnorm with weight, rope at the first member's position.
// A work-group of 128 lanes.
inline float pooled_value(sycl::nd_item<1>& it, const sycl::local_accessor<float, 1>& xs, const float (&m)[4], const float* kn, float theta_scale,
                          const float (&pf)[3]) {
  const int i = int(it.get_local_id(0));
  float mean = m[0];
  mean += m[1];
  mean += m[2];
  mean += m[3];
  mean *= 0.25f;
  const float ss = sycl::reduce_over_group(it.get_group(), mean * mean, sycl::plus<float>());
  float x = mean * sycl::rsqrt(ss / float(kIdxDim) + kEps) * kn[i];
  xs[i] = x;
  sycl::group_barrier(it.get_group());
  if (i < kRot) {
    float c, s;
    cos_sin(pf[(i & 31) % 3], theta_scale, i & 31, c, s);
    if (i < 32) x = xs[i] * c - xs[i + 32] * s;
    else x = xs[i - 32] * s + xs[i] * c;
  }
  return x;
}

sycl::event pool_fused(sycl::queue& q, const float* kn, float theta_scale, const float* kraw, int64_t pos, const int32_t* ptab, float* ring,
                       sycl::half* pooled, const int32_t* rp, int64_t rs, int32_t* ring_pos) {
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> xs(sycl::range<1>(kIdxDim), h);
    h.parallel_for(sycl::nd_range<1>(kIdxDim, kIdxDim), [=](sycl::nd_item<1> it) {
      const int i = int(it.get_local_id(0));
      const int slot = int(pos & 3);
      const float cur = kraw[i];
      if (slot == 3) {
        const float m[4] = {ring[i], ring[kIdxDim + i], ring[2 * kIdxDim + i], cur};
        const float pf[3] = {rp ? float(ring_pos[0]) : float(pos - 3), rp ? float(ring_pos[1]) : float(pos - 3), rp ? float(ring_pos[2]) : float(pos - 3)};
        const float x = pooled_value(it, xs, m, kn, theta_scale, pf);
        pooled[int64_t(ptab[pos / 4]) * kIdxDim + i] = sycl::half(x);
      }
      ring[slot * kIdxDim + i] = cur;
      if (rp && slot == 0 && i < 3) ring_pos[i] = rp[i * rs];
    });
  });
}

sycl::event pool_blocks(sycl::queue& q, const float* kn, float theta_scale, const float* kraw, int64_t pos0, int64_t b_lo, int n_blocks,
                        const int32_t* ptab, const float* ring, sycl::half* pooled, const int32_t* rp, int64_t rs, const int32_t* ring_pos) {
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> xs(sycl::range<1>(kIdxDim), h);
    h.parallel_for(sycl::nd_range<1>(size_t(n_blocks) * kIdxDim, kIdxDim), [=](sycl::nd_item<1> it) {
      const int i = int(it.get_local_id(0));
      const int64_t b = b_lo + int64_t(it.get_group(0));
      float m[4];
      for (int j = 0; j < 4; ++j) {
        const int64_t p = 4 * b + j;
        m[j] = p >= pos0 ? kraw[(p - pos0) * kIdxDim + i] : ring[j * kIdxDim + i];
      }
      float pf[3] = {float(4 * b), float(4 * b), float(4 * b)};
      if (rp) {
        for (int c = 0; c < 3; ++c) pf[c] = float(4 * b >= pos0 ? rp[c * rs + (4 * b - pos0)] : ring_pos[c]);
      }
      const float x = pooled_value(it, xs, m, kn, theta_scale, pf);
      pooled[int64_t(ptab[b]) * kIdxDim + i] = sycl::half(x);
    });
  });
}

sycl::event ring_update(sycl::queue& q, const float* kraw, int64_t pos0, int R, float* ring, const int32_t* rp, int64_t rs, int32_t* ring_pos) {
  const int n = std::min(R, 4);
  return q.parallel_for(sycl::range<2>(size_t(n), size_t(kIdxDim)), [=](sycl::id<2> id) {
    const int64_t p = pos0 + R - n + int64_t(id[0]);
    ring[(p & 3) * kIdxDim + int64_t(id[1])] = kraw[(p - pos0) * kIdxDim + int64_t(id[1])];
    if (rp && (p & 3) == 0 && id[1] < 3) ring_pos[id[1]] = rp[int64_t(id[1]) * rs + (p - pos0)];
  });
}

// ---- the indexer's scores ---------------------------------------------------------------------------------------------------------
// A work-group of 4 sub-groups (a block each at a time) for a (query, chunk of kChunk blocks). Lane l of a sub-group holds dims
// 8 l .. 8 l + 7 of a block's pooled key and of the four heads' queries (normed and roped in the prologue, the rope's partner dim
// in the lane 4 away).
// A work-group takes 32 blocks of a query (each work-group redoes the query's norm and rope, so with many of them it takes 128).

sycl::event score_kernel(sycl::queue& q, const float* qn, float theta_scale, const float* qraw, int64_t pos0, int R, const int32_t* ptab,
                         const sycl::half* pooled, float* scores, int64_t stride, int64_t n_vis_max, const int32_t* rp, int64_t rs) {
  const int64_t chunk_sz = int64_t(R) * ((n_vis_max + 31) / 32) <= 1536 ? 32 : 128;
  const int64_t chunks = (n_vis_max + chunk_sz - 1) / chunk_sz;
  return q.parallel_for(sycl::nd_range<1>(size_t(R) * size_t(chunks) * 64, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const auto sg = it.get_sub_group();
    const int64_t g = int64_t(it.get_group(0));
    const int r = int(g / chunks);
    const int64_t chunk = g % chunks;
    const int64_t pos = pos0 + r;
    const int64_t n_vis = (pos + 1) / kBlock;
    const int64_t lb0 = chunk * chunk_sz;
    if (lb0 >= n_vis) return;
    const int l = int(sg.get_local_id()[0]), sgi = int(sg.get_group_id()[0]);
    // the query: 4 heads x 8 dims
    float qv[kIdxHeads][8];
    {
      float cs[8], sn[8];
      {  // pair ic = 8 (l & 3) + j for the lanes holding dims 0..63; one chain of products
        // one chain of products a component (t, row, column); pair ic takes component ic % 3 (all equal for text)
        float th[3] = {rp ? float(rp[r]) : float(pos), rp ? float(rp[rs + r]) : float(pos), rp ? float(rp[2 * rs + r]) : float(pos)};
        for (int j = 0; j < 8 * (l & 3); ++j) {
          th[0] *= theta_scale;
          th[1] *= theta_scale;
          th[2] *= theta_scale;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float t = th[(8 * (l & 3) + j) % 3];
          cs[j] = sycl::cos(t);
          sn[j] = sycl::sin(t);
          th[0] *= theta_scale;
          th[1] *= theta_scale;
          th[2] *= theta_scale;
        }
      }
#pragma unroll
      for (int h = 0; h < kIdxHeads; ++h) {
        const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(qraw + (int64_t(r) * kIdxHeads + h) * kIdxDim + 8 * l);
        const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(qraw + (int64_t(r) * kIdxHeads + h) * kIdxDim + 8 * l + 4);
        float x[8] = {a.x(), a.y(), a.z(), a.w(), b.x(), b.y(), b.z(), b.w()};
        float ss = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss += x[j] * x[j];
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        const float inv = sycl::rsqrt(ss / float(kIdxDim) + kEps);
        float y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          x[j] = x[j] * inv * qn[8 * l + j];
          y[j] = sycl::permute_group_by_xor(sg, x[j], 4);
        }
        const bool lo = l < 4, hi = l >= 4 && l < 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float rl = x[j] * cs[j] - y[j] * sn[j], rh = y[j] * sn[j] + x[j] * cs[j];
          qv[h][j] = lo ? rl : (hi ? rh : x[j]);
        }
      }
    }
    const float wgt = 1.0f / sycl::sqrt(float(kIdxDim));
    const int64_t lb_end = std::min<int64_t>(n_vis, lb0 + chunk_sz);
    for (int64_t lb4 = lb0 + sgi; lb4 < lb_end; lb4 += 16) {  // four blocks of this sub-group at a time, loads first
      sycl::uint4 wk[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int64_t lb = lb4 + 4 * u;
        if (lb < lb_end) wk[u] = *reinterpret_cast<const sycl::uint4*>(pooled + int64_t(ptab[lb]) * kIdxDim + 8 * l);  // 8 halves
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int64_t lb = lb4 + 4 * u;
        const uint32_t d4[4] = {wk[u].x(), wk[u].y(), wk[u].z(), wk[u].w()};
        float kk[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) kk[2 * j] = h2f(d4[j]), kk[2 * j + 1] = h2f(d4[j] >> 16);
        float score = 0;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
          float d = 0;
#pragma unroll
          for (int j = 0; j < 8; ++j) d += qv[h][j] * kk[j];
          d += sycl::permute_group_by_xor(sg, d, 1);
          d += sycl::permute_group_by_xor(sg, d, 2);
          d += sycl::permute_group_by_xor(sg, d, 4);
          d += sycl::permute_group_by_xor(sg, d, 8);
          score += sycl::fmax(d, 0.0f) * wgt;
        }
        if (l == 0 && lb < lb_end) scores[int64_t(r) * stride + lb] = score;
      }
    }
  });
}

// ---- the indexer's scores on the matrix units ---------------------------------------------------------------------------------------
// qtile_kernel: a work-group of 128 lanes a (query, head): the query's rmsnorm and rope, as score_kernel's prologue does them, to fp16 as a
// high part and a low part (q - high), laid out as the B operand of a dpas: [hi | lo][pair of queries][k step of 16 dims][(dim pair) * 16 +
// (query of the pair * 4 + head) * 2 + dim % 2]. Two parts keep the scores at fp32's accuracy (the picks are compared to the reference's).
sycl::event qtile_kernel(sycl::queue& q, const float* qn, float theta_scale, const float* qraw, int64_t pos0, int R, int pairs, sycl::half* qt, const int32_t* rp, int64_t rs) {
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> xs(sycl::range<1>(kIdxDim), h);
    h.parallel_for(sycl::nd_range<1>(size_t(R) * kIdxHeads * kIdxDim, kIdxDim), [=](sycl::nd_item<1> it) {
      const auto grp = it.get_group();
      const int g = int(it.get_group(0)), r = g / kIdxHeads, hd = g % kIdxHeads, i = int(it.get_local_id(0));
      float x = qraw[int64_t(g) * kIdxDim + i];
      const float ss = sycl::reduce_over_group(grp, x * x, sycl::plus<float>());
      x = x * sycl::rsqrt(ss / float(kIdxDim) + kEps) * qn[i];
      xs[i] = x;
      sycl::group_barrier(grp);
      if (i < kRot) {
        float c, s;
        const int ic = i & 31;
        cos_sin(rp ? float(rp[(ic % 3) * rs + r]) : float(pos0 + r), theta_scale, ic, c, s);
        if (i < 32) x = xs[i] * c - xs[i + 32] * s;
        else x = xs[i - 32] * s + xs[i] * c;
      }
      const sycl::half hi = sycl::half(x), lo = sycl::half(x - float(hi));
      const int64_t off = ((int64_t(r >> 1) * 8 + (i >> 4)) * 128) + ((i & 15) >> 1) * 16 + ((r & 1) * 4 + hd) * 2 + (i & 1);
      qt[off] = hi;
      qt[int64_t(pairs) * 1024 + off] = lo;
    });
  });
}

// ScoreX: a thread a (group of 16 queries, tile of 8 blocks). The tile's pooled keys (8 rows of 128 fp16) are the A operand (blocks as rows,
// loaded once), the queries' tiles the B: C[block][query of the pair * 4 + head] over 8 k steps, high and low parts. relu, the sum over a query's
// four heads and the 1 / sqrt(128) give two queries' scores of the 8 blocks.
struct ScoreX {
  const sycl::half* pooled;
  const int32_t* ptab;
  const sycl::half* qt;
  float* scores;
  int64_t stride, n_max;
  int32_t R, pairs, npp, tiles;
  void operator()(sycl::id<1> id) const SYCL_ESIMD_KERNEL {
    using esimd::simd;
    const int64_t t = int64_t(id[0]);
    const int qg = int(t / tiles), tile = int(t % tiles);
    const int64_t b0 = int64_t(tile) * 8;
    simd<sycl::half, 128> A[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const int64_t b = std::min<int64_t>(b0 + m, n_max - 1);
      simd<sycl::half, 128> K = esimd::block_load<sycl::half, 128>(pooled + int64_t(ptab[b]) * kIdxDim);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) A[ks].select<16, 1>(m * 16) = K.select<16, 1>(ks * 16);
    }
    const float wgt = 0.08838834764831845f;  // 1 / sqrt(128)
    simd<uint32_t, 16> offs;
#pragma unroll
    for (int k = 0; k < 16; ++k) offs[k] = uint32_t(((k & 1) * stride + (k >> 1)) * 4);
    simd<int32_t, 16> mrow, jq;
#pragma unroll
    for (int k = 0; k < 16; ++k) mrow[k] = k >> 1, jq[k] = k & 1;
    for (int pp = 0; pp < npp; ++pp) {
      const int pair = std::min(qg * 8 + pp, pairs - 1);
      simd<float, 64> C = 0;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const simd<sycl::half, 128> Bh = esimd::block_load<sycl::half, 128>(qt + (int64_t(pair) * 8 + ks) * 128);
        const simd<sycl::half, 128> Bl = esimd::block_load<sycl::half, 128>(qt + (int64_t(pairs) * 8 + int64_t(pair) * 8 + ks) * 128);
        C = xmxd::dpas<8, 8, float>(C, Bh, A[ks]);
        C = xmxd::dpas<8, 8, float>(C, Bl, A[ks]);
      }
      simd<float, 64> rl = esimd::max(C, simd<float, 64>(0.0f));
      simd<float, 32> u = simd<float, 32>(rl.select<32, 2>(0)) + simd<float, 32>(rl.select<32, 2>(1));
      simd<float, 16> v = simd<float, 16>(u.select<16, 2>(0)) + simd<float, 16>(u.select<16, 2>(1));
      v *= wgt;
      const int64_t q0 = int64_t(pair) * 2;
      const int32_t qi0 = (qg * 8 + pp) < pairs ? int32_t(q0) : R;
      esimd::simd_mask<16> ok = ((jq + qi0) < R) & ((mrow + int32_t(b0)) < int32_t(n_max));
      esimd::scatter<float, 16>(scores + q0 * stride + b0, offs, v, ok);
    }
  }
};

sycl::event score_xmx(sycl::queue& q, const float* qn, float theta_scale, const float* qraw, int64_t pos0, int R, const int32_t* ptab, const sycl::half* pooled,
                      float* scores, int64_t stride, int64_t n_max, const int32_t* rp, int64_t rs) {
  static sycl::half* qt = nullptr;
  static size_t cap = 0;
  const int pairs = (R + 1) / 2;
  const size_t need = size_t(pairs) * 2048;  // halves: [hi | lo][pairs][1,024]
  if (need > cap) {  // grows to the largest call (a batch of 256 rows: 256 KiB)
    qt = dev_alloc<sycl::half>(q, need);
    cap = need;
  }
  note(qtile_kernel(q, qn, theta_scale, qraw, pos0, R, pairs, qt, rp, rs));
  const int tiles = int((n_max + 7) / 8), groups = (pairs + 7) / 8;
  return q.parallel_for(sycl::range<1>(size_t(tiles) * groups), ScoreX{pooled, ptab, qt, scores, stride, n_max, R, pairs, std::min(8, pairs), tiles});
}

// ---- a radix select inside one work-group ------------------------------------------------------------------------------------------
// The k largest of n unsigned keys, found by four 8-bit histogram passes for the k-th key and a compaction. emit(j, i) is called
// for each chosen element i with a distinct j in [0, k); ties at the k-th key go to whoever gets there first. `sm` is local memory of
// at least 264 words. Every lane of the group must call it.
template <int WG, class Acc, class KeyFn, class Emit>
inline void radix_topk(const sycl::group<1>& grp, int lid, const Acc& sm, KeyFn key, int n, int k, Emit emit) {
  using aref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
  if (lid == 0) {
    sm[256] = 0;
    sm[257] = uint32_t(k);
    sm[258] = 0;
    sm[259] = 0;
  }
  sycl::group_barrier(grp);
#pragma unroll 1
  for (int p = 0; p < 4; ++p) {
    const int shift = 24 - 8 * p;
    if (lid < 256) sm[lid] = 0;
    sycl::group_barrier(grp);
    const uint32_t prefix = sm[256];
    const uint32_t need = sm[257];
    for (int i = lid; i < n; i += WG) {
      const uint32_t kk = key(i);
      const bool match = p == 0 ? true : ((kk >> (shift + 8)) == prefix);
      if (match) aref(sm[(kk >> shift) & 255]).fetch_add(1u);
    }
    sycl::group_barrier(grp);
    // bin b = 255 - lid holds hb keys; the inclusive scan gives the keys in the bins at and above b
    const uint32_t hb = lid < 256 ? uint32_t(sm[255 - lid]) : 0u;
    const uint32_t incl = sycl::inclusive_scan_over_group(grp, hb, sycl::plus<uint32_t>());
    sycl::group_barrier(grp);
    if (lid < 256 && incl - hb < need && incl >= need) {
      sm[256] = (prefix << 8) | uint32_t(255 - lid);
      sm[257] = need - (incl - hb);
    }
    sycl::group_barrier(grp);
  }
  const uint32_t T = sm[256], need_eq = sm[257], cnt_gt = uint32_t(k) - need_eq;
  for (int i = lid; i < n; i += WG) {
    const uint32_t kk = key(i);
    if (kk > T) {
      emit(int(aref(sm[258]).fetch_add(1u)), i);
    } else if (kk == T) {
      const uint32_t j = aref(sm[259]).fetch_add(1u);
      if (j < need_eq) emit(int(cnt_gt + j), i);
    }
  }
}

// The top 512 of each query's scores. Up to kSampleMin blocks: one radix select over all of them. Above: the 1,024 evenly spread scores
// give a threshold at about 1,280 expected picks; one pass keeps what reaches it (into local memory), a radix select over those
// takes the 512 best. Too few or too many candidates (rare: a score distribution the sample misjudges) fall back to the full select.
sycl::event select_kernel(sycl::queue& q, const float* scores, int64_t stride, int64_t pos0, int R, int32_t* sel, int32_t* n_sel) {
  constexpr int kWg = 512, kSampleMin = 8192, kNs = 1024, kCap = 4096;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> sm(sycl::range<1>(264), h);
    sycl::local_accessor<uint32_t, 1> ckey(sycl::range<1>(kCap), h), cid(sycl::range<1>(kCap), h), cnt(sycl::range<1>(1), h);
    h.parallel_for(sycl::nd_range<1>(size_t(R) * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const auto grp = it.get_group();
      const int lid = int(it.get_local_id(0));
      using aref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
      const int r = int(it.get_group(0));
      const int n = int((pos0 + r + 1) / kBlock);
      const int k = std::min(n, kTop);
      const float* row = scores + int64_t(r) * stride;
      int32_t* out = sel + int64_t(r) * kTop;
      if (lid == 0) n_sel[r] = k;
      if (n <= kTop) {
        for (int i = lid; i < n; i += kWg) out[i] = i;
        return;
      }
      auto full = [&] {
        radix_topk<kWg>(
            grp, lid, sm, [&](int i) { return sycl::bit_cast<uint32_t>(row[i]); }, n, k, [&](int j, int i) { out[j] = i; });
      };
      if (n <= kSampleMin) {
        full();
        return;
      }
      for (int j = lid; j < kNs; j += kWg) ckey[j] = sycl::bit_cast<uint32_t>(row[(int64_t(j) * n) / kNs]);
      sycl::group_barrier(grp);
      const int r0 = std::max(2, int((1280LL * kNs) / n));
      radix_topk<kWg>(
          grp, lid, sm, [&](int j) { return uint32_t(ckey[j]); }, kNs, r0, [&](int, int) {});
      sycl::group_barrier(grp);
      const uint32_t t0 = sm[256];
      if (lid == 0) cnt[0] = 0;
      sycl::group_barrier(grp);
      for (int i = lid; i < n; i += kWg) {
        const uint32_t kk = sycl::bit_cast<uint32_t>(row[i]);
        if (kk >= t0) {
          const uint32_t j = aref(cnt[0]).fetch_add(1u);
          if (j < kCap) {
            ckey[j] = kk;
            cid[j] = uint32_t(i);
          }
        }
      }
      sycl::group_barrier(grp);
      const uint32_t c = cnt[0];
      sycl::group_barrier(grp);
      if (c < uint32_t(k) || c > uint32_t(kCap)) {
        full();
        return;
      }
      radix_topk<kWg>(
          grp, lid, sm, [&](int j) { return uint32_t(ckey[j]); }, int(c), k, [&](int j, int i) { out[j] = int32_t(cid[i]); });
    });
  });
}

// ---- select over several work-groups (a few long rows: decode and verify rows at depth) -------------------------------------------------
// Pass A, a work-group a (row, slice of 4,096 scores): the 1,024 evenly spread scores give the threshold at about 1,280 expected picks (as
// select_kernel does), the slice's scores that reach it are appended to a candidate list of the row (global atomics). Pass B, a work-group a
// row: a radix select over the candidates (or, when they are too few or too many, over the whole row), then the counter goes back to zero.
constexpr int kSlice = 4096, kCapG = 4096, kNsG = 1024, kMaxSelRows = 4;
struct SelScratch {
  uint32_t* cnt = nullptr;   // [kMaxSelRows]
  uint32_t* ckey = nullptr;  // [kMaxSelRows][kCapG]
  uint32_t* cid = nullptr;
};
SelScratch& sel_scratch(sycl::queue& q) {
  static SelScratch s;
  if (!s.cnt) {
    s.cnt = dev_alloc<uint32_t>(q, kMaxSelRows);
    s.ckey = dev_alloc<uint32_t>(q, size_t(kMaxSelRows) * kCapG);
    s.cid = dev_alloc<uint32_t>(q, size_t(kMaxSelRows) * kCapG);
    q.memset(s.cnt, 0, kMaxSelRows * 4).wait();
  }
  return s;
}

void select_multi(sycl::queue& q, const float* scores, int64_t stride, int64_t pos0, int R, int32_t* sel, int32_t* n_sel) {
  SelScratch s = sel_scratch(q);
  const int64_t n_max = (pos0 + R) / kBlock;
  const int G = int((n_max + kSlice - 1) / kSlice);
  constexpr int kWg = 512;
  note(q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> sm(sycl::range<1>(264), h);
    sycl::local_accessor<uint32_t, 1> samp(sycl::range<1>(kNsG), h);
    h.parallel_for(sycl::nd_range<1>(size_t(R) * G * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const auto grp = it.get_group();
      const int lid = int(it.get_local_id(0));
      using aref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>;
      const int r = int(it.get_group(0)) / G, g = int(it.get_group(0)) % G;
      const int n = int((pos0 + r + 1) / kBlock);
      const float* row = scores + int64_t(r) * stride;
      for (int j = lid; j < kNsG; j += kWg) samp[j] = sycl::bit_cast<uint32_t>(row[(int64_t(j) * n) / kNsG]);
      sycl::group_barrier(grp);
      const int r0 = std::max(2, int((1280LL * kNsG) / n));
      radix_topk<kWg>(
          grp, lid, sm, [&](int j) { return uint32_t(samp[j]); }, kNsG, r0, [&](int, int) {});
      sycl::group_barrier(grp);
      const uint32_t t0 = sm[256];
      const int lo = g * kSlice, hi = std::min(n, lo + kSlice);
      for (int i = lo + lid; i < hi; i += kWg) {
        const uint32_t kk = sycl::bit_cast<uint32_t>(row[i]);
        if (kk >= t0) {
          const uint32_t j = aref(s.cnt[r]).fetch_add(1u);
          if (j < kCapG) s.ckey[r * kCapG + j] = kk, s.cid[r * kCapG + j] = uint32_t(i);
        }
      }
    });
  }));
  note(q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> sm(sycl::range<1>(264), h);
    h.parallel_for(sycl::nd_range<1>(size_t(R) * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const auto grp = it.get_group();
      const int lid = int(it.get_local_id(0));
      const int r = int(it.get_group(0));
      const int n = int((pos0 + r + 1) / kBlock), k = std::min(n, kTop);
      const float* row = scores + int64_t(r) * stride;
      int32_t* out = sel + int64_t(r) * kTop;
      if (lid == 0) n_sel[r] = k;
      const uint32_t c = s.cnt[r];
      sycl::group_barrier(grp);
      if (lid == 0) s.cnt[r] = 0;
      if (c >= uint32_t(k) && c <= uint32_t(kCapG)) {
        const uint32_t* ck = s.ckey + r * kCapG;
        const uint32_t* ci = s.cid + r * kCapG;
        radix_topk<kWg>(
            grp, lid, sm, [&](int j) { return ck[j]; }, int(c), k, [&](int j, int i) { out[j] = int32_t(ci[i]); });
      } else {
        radix_topk<kWg>(
            grp, lid, sm, [&](int i) { return sycl::bit_cast<uint32_t>(row[i]); }, n, k, [&](int j, int i) { out[j] = i; });
      }
    });
  }));
}

// ---- resolve: the cache lookup, victims, bookkeeping ------------------------------------------------------------------------------
sycl::event resolve_kernel(sycl::queue& q, const Cache& c, const int32_t* sel, const int32_t* n_sel, int64_t pos, int32_t step, int32_t* slots,
                           int32_t* tail_cells, int32_t* miss) {
  constexpr int kWg = 512;
  const int32_t* map_c = c.map;
  int32_t *map = c.map, *owner = c.owner, *stamp = c.stamp, *ctl = c.ctl;
  const int C = c.slots;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> sm(sycl::range<1>(264), h);
    sycl::local_accessor<uint32_t, 1> cnt(sycl::range<1>(1), h);
    sycl::local_accessor<int32_t, 1> vict(sycl::range<1>(kEntries), h), miss_e(sycl::range<1>(kEntries), h);
    h.parallel_for(sycl::nd_range<1>(kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int lid = int(it.get_local_id(0));
      const auto grp = it.get_group();
      using aref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
      const int n = n_sel[0];
      const bool tail = (pos + 1) % kBlock != 0;
      if (lid == 0) cnt[0] = 0;
      sycl::group_barrier(grp);
      for (int e = lid; e < kEntries; e += kWg) {
        int lb = -1;
        if (e < kTop) {
          if (e < n) lb = sel[e];
        } else if (tail) {
          lb = int(pos / kBlock);
        }
        if (lb < 0) {
          slots[e] = -1;
          continue;
        }
        const int s = map_c[lb];
        if (s >= 0) {
          stamp[s] = step;
          slots[e] = s;
        } else {
          const int j = int(aref(cnt[0]).fetch_add(1u));
          miss[2 * j] = lb;
          miss_e[j] = e;
        }
      }
      sycl::group_barrier(grp);
      const int M = int(cnt[0]);
      if (lid == 0) {
        ctl[0] = M;
        tail_cells[0] = tail ? int32_t((pos + 1) % kBlock) : 0;
      }
      if (M == 0) return;
      radix_topk<kWg>(
          grp, lid, sm, [&](int i) { return uint32_t(step - stamp[i]); }, C, M, [&](int j, int i) { vict[j] = i; });
      sycl::group_barrier(grp);
      for (int j = lid; j < M; j += kWg) {
        const int v = vict[j], old = owner[v], blk = miss[2 * j];
        if (old >= 0) map[old] = -1;
        owner[v] = blk;
        map[blk] = v;
        stamp[v] = step;
        slots[miss_e[j]] = v;
        miss[2 * j + 1] = v;
      }
    });
  });
}


// resolve for a verify block's R (<= kMaxRows) consecutive rows of one slot at once: one step for all of them. A block several rows pick
// is looked up once (the first lane to find it missing claims it by turning its map entry from -1 to -2), victims are the least recently
// used slots not used by this step, and every row's entries are filled from the map after the victims are in.

sycl::event resolve_rows_kernel(sycl::queue& q, const Cache& c, const int32_t* sel, const int32_t* n_sel, int64_t pos0, int R, int32_t step, int32_t* slots,
                                int32_t* tail_slot, int32_t* tail_cells, int32_t* miss) {
  constexpr int kWg = 512;
  int32_t *map = c.map, *owner = c.owner, *stamp = c.stamp, *ctl = c.ctl;
  const int C = c.slots;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> sm(sycl::range<1>(264), h);
    sycl::local_accessor<uint32_t, 1> cnt(sycl::range<1>(1), h);
    sycl::local_accessor<int32_t, 1> vict(sycl::range<1>(kResolveRows * kEntries), h);
    h.parallel_for(sycl::nd_range<1>(kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int lid = int(it.get_local_id(0));
      const auto grp = it.get_group();
      using aref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
      using gref = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>;
      const int total = R * kEntries;
      auto block_of = [&](int e) {
        const int row = e / kEntries, ei = e % kEntries;
        const int64_t pos = pos0 + row;
        if (ei < kTop) return ei < n_sel[row] ? sel[int64_t(row) * kTop + ei] : -1;
        return (pos + 1) % kBlock != 0 ? int(pos / kBlock) : -1;
      };
      if (lid == 0) cnt[0] = 0;
      sycl::group_barrier(grp);
      for (int e = lid; e < total; e += kWg) {
        const int lb = block_of(e);
        if (lb < 0) {
          slots[e] = -1;
          continue;
        }
        gref mr(map[lb]);
        const int s = mr.load();
        if (s >= 0) {
          stamp[s] = step;
          slots[e] = s;
        } else {
          int expect = -1;
          if (s == -1 && mr.compare_exchange_strong(expect, -2)) miss[2 * int(aref(cnt[0]).fetch_add(1u))] = lb;
          slots[e] = -2;  // filled in below
        }
      }
      sycl::group_barrier(grp);
      const int M = int(cnt[0]);
      if (lid == 0) ctl[0] = M;
      if (lid < R) {
        const int64_t pos = pos0 + lid;
        tail_cells[lid] = int32_t((pos + 1) % kBlock);
      }
      if (M > 0) {
        radix_topk<kWg>(
            grp, lid, sm, [&](int i) { return uint32_t(step - stamp[i]); }, C, M, [&](int j, int i) { vict[j] = i; });
        sycl::group_barrier(grp);
        for (int j = lid; j < M; j += kWg) {
          const int v = vict[j], old = owner[v], blk = miss[2 * j];
          if (old >= 0) map[old] = -1;
          owner[v] = blk;
          map[blk] = v;
          stamp[v] = step;
          miss[2 * j + 1] = v;
        }
        sycl::group_barrier(grp);
        for (int e = lid; e < total; e += kWg)
          if (slots[e] == -2) slots[e] = map[block_of(e)];
        sycl::group_barrier(grp);
      }
      if (lid < R) tail_slot[lid] = slots[lid * kEntries + kTop];
    });
  });
}
constexpr int kPageVecs = kPageBytes / 16;  // the uint4 of a page
constexpr int kCopyLanes = kPageVecs <= 272 ? (kPageVecs + 15) / 16 * 16 : 256;  // a work-group's lanes (272 at 4,224 B; 8,192 B loops)

sycl::event gather_kernel(sycl::queue& q, const Cache& c, const int32_t* miss, const int32_t* ptab, const uint8_t* host, int max_miss) {
  uint8_t* cdata = c.data;
  const int32_t* ctl = c.ctl;
  return q.parallel_for(sycl::nd_range<1>(size_t(max_miss) * kCopyLanes, kCopyLanes), [=](sycl::nd_item<1> it) {
    const int g = int(it.get_group(0)), lane = int(it.get_local_id(0));
    if (g >= ctl[0]) return;
    const uint8_t* src = host + int64_t(ptab[miss[2 * g]]) * kPageBytes;
    uint8_t* dst = cdata + int64_t(miss[2 * g + 1]) * kPageBytes;
    for (int l = lane; l < kPageVecs; l += kCopyLanes) reinterpret_cast<sycl::uint4*>(dst)[l] = reinterpret_cast<const sycl::uint4*>(src)[l];
  });
}

sycl::event stage_kernel(sycl::queue& q, uint8_t* stage, const int32_t* ptab, int64_t n_blocks, const uint8_t* host) {
  return q.parallel_for(sycl::nd_range<1>(size_t(n_blocks) * kCopyLanes, kCopyLanes), [=](sycl::nd_item<1> it) {
    const int64_t b = int64_t(it.get_group(0));
    const int lane = int(it.get_local_id(0));
    for (int l = lane; l < kPageVecs; l += kCopyLanes)
      reinterpret_cast<sycl::uint4*>(stage + b * kPageBytes)[l] = reinterpret_cast<const sycl::uint4*>(host + int64_t(ptab[b]) * kPageBytes)[l];
  });
}

// ---- attention over the picked cells ----------------------------------------------------------------------------------------------
// A work-group of 64 lanes a (query, KV head, split). Split s < 32 takes picks 16 s .. 16 s + 15 (64 cells, a lane a cell for the
// scores of the 8 query heads of the KV head), split 32 the tail block's valid cells. Then a lane a group of 4 dims for the
// weighted sum of V. Partials (m, l, o) per split are merged by merge_kernel.
inline float dot16(const sycl::uint4& w, const float* qh) {  // 16 int8 against 16 floats in local memory
  float a = 0;
  const uint32_t d[4] = {w.x(), w.y(), w.z(), w.w()};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const sycl::float4 x = *reinterpret_cast<const sycl::float4*>(qh + 4 * i);
    a += float(int8_t(d[i] & 0xff)) * x.x() + float(int8_t((d[i] >> 8) & 0xff)) * x.y() + float(int8_t((d[i] >> 16) & 0xff)) * x.z() +
         float(int8_t(d[i] >> 24)) * x.w();
  }
  return a;
}

inline float dot8h(const sycl::uint4& w, const float* qh) {  // 8 halves against 8 floats in local memory
  const uint32_t d[4] = {w.x(), w.y(), w.z(), w.w()};
  float a = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) a += h2f(d[i]) * qh[2 * i] + h2f(d[i] >> 16) * qh[2 * i + 1];
  return a;
}

// A work-group of 256 lanes a (query, KV head, split). Split s < 32 takes picks 16 s .. 16 s + 15 (64 cells), split 32 the tail
// block's valid cells. Scores: four lanes a cell (lane = 4 cell + g, g a group of 64 dims with its own scale), each the 8 query
// heads' dots over its 64 dims, summed over the four by shuffles. Then a lane a dim for the weighted sum of V. Partials (m, l, o)
// a split are merged by merge_kernel.
[[maybe_unused]] sycl::event attend_kernel(sycl::queue& q, const uint8_t* kv, const float* qv, const Picks& p, int R, float* pm, float* pl, float* po) {
  constexpr int kWg = 256, kCells = 64;
  const Picks pk = p;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> qs(sycl::range<1>(kGroup * kDim), h);
    sycl::local_accessor<float, 1> ps(sycl::range<1>(kGroup * kCells), h);
    sycl::local_accessor<float, 1> rm(sycl::range<1>(kWg / 16 * kGroup), h);
    sycl::local_accessor<float, 1> mh(sycl::range<1>(kGroup), h);
    sycl::local_accessor<int32_t, 1> cslot(sycl::range<1>(kCells), h);
    h.parallel_for(sycl::nd_range<1>(size_t(R) * kKvHeads * kSplits * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const auto grp = it.get_group();
      const auto sg = it.get_sub_group();
      const int g = int(it.get_group(0));
      const int sp = g % kSplits, kvh = (g / kSplits) % kKvHeads, r = g / (kSplits * kKvHeads);
      const int lane = int(it.get_local_id(0)), sgi = int(sg.get_group_id()[0]), sl = int(sg.get_local_id()[0]);
      const int n_full = pk.n_full[r];
      const bool is_tail = sp == kPickSplits;
      const int e0 = sp * 16;
      const int cells = is_tail ? pk.tail_cells[r] : std::max(0, std::min(16, n_full - e0)) * kBlock;
      const int64_t hq = int64_t(r) * kHeads + kvh * kGroup;  // the first query head
      if (cells == 0) {
        if (lane < kGroup) {
          pm[(hq + lane) * kSplits + sp] = -INFINITY;
          pl[(hq + lane) * kSplits + sp] = 0.0f;
        }
#pragma unroll
        for (int hh = 0; hh < kGroup; ++hh) po[((hq + hh) * kSplits + sp) * kDim + lane] = 0.0f;
        return;
      }
      for (int i = lane; i < kGroup * kDim / 4; i += kWg)
        *reinterpret_cast<sycl::float4*>(&qs[i * 4]) = *reinterpret_cast<const sycl::float4*>(qv + hq * kDim + i * 4);
      if (lane < kCells) {
        int slot = 0;
        if (lane < cells) slot = is_tail ? pk.tail_slot[r] : pk.slots[int64_t(r) * pk.stride + e0 + lane / kBlock];
        cslot[lane] = slot;
      }
      sycl::group_barrier(grp);
      // scores
      const int c = lane >> 2, gi = lane & 3;
      const bool valid = c < cells;
      const int cj = is_tail ? c : c % kBlock;
      float sc[kGroup];
#pragma unroll
      for (int hh = 0; hh < kGroup; ++hh) sc[hh] = 0;
      if (valid) {
        const uint8_t* page = kv + int64_t(cslot[c]) * kPageBytes;
        if constexpr (kKf16) {
          const sycl::uint4* krow = reinterpret_cast<const sycl::uint4*>(page + kvh * (kKb + kVb) + cj * 512 + gi * 128);
          sycl::uint4 w8[8];
#pragma unroll
          for (int u = 0; u < 8; ++u) w8[u] = krow[u];
#pragma unroll
          for (int hh = 0; hh < kGroup; ++hh) {
            float a = 0;
#pragma unroll
            for (int u = 0; u < 8; ++u) a += dot8h(w8[u], &qs[hh * kDim + gi * 64 + u * 8]);
            sc[hh] = a * 0.0625f;
          }
        } else {
          const sycl::uint4* krow = reinterpret_cast<const sycl::uint4*>(page + kvh * (kKb + kVb) + cj * kDim + gi * 64);
          sycl::uint4 w4[4];
#pragma unroll
          for (int u = 0; u < 4; ++u) w4[u] = krow[u];
          const float s = float(*reinterpret_cast<const sycl::half*>(page + kScaleOffset + (((kvh * 2) * kBlock + cj) * 4 + gi) * 2));
#pragma unroll
          for (int hh = 0; hh < kGroup; ++hh) {
            float a = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) a += dot16(w4[u], &qs[hh * kDim + gi * 64 + u * 16]);
            sc[hh] = a * s * 0.0625f;
          }
        }
      }
#pragma unroll
      for (int hh = 0; hh < kGroup; ++hh) {
        float v = sc[hh];
        v += sycl::permute_group_by_xor(sg, v, 1);
        v += sycl::permute_group_by_xor(sg, v, 2);
        sc[hh] = valid ? v : -INFINITY;
      }
      // max over the cells of this split
#pragma unroll
      for (int hh = 0; hh < kGroup; ++hh) {
        const float m = sycl::reduce_over_group(sg, sc[hh], sycl::maximum<float>());
        if (sl == 0) rm[sgi * kGroup + hh] = m;
      }
      sycl::group_barrier(grp);
      if (lane < kGroup) {
        float m = rm[lane];
#pragma unroll
        for (int s2 = 1; s2 < kWg / 16; ++s2) m = sycl::fmax(m, rm[s2 * kGroup + lane]);
        mh[lane] = m;
      }
      sycl::group_barrier(grp);
      if (gi == 0) {
#pragma unroll
        for (int hh = 0; hh < kGroup; ++hh) ps[hh * kCells + c] = valid ? sycl::exp(sc[hh] - mh[hh]) : 0.0f;
      }
      sycl::group_barrier(grp);
      if (lane < kGroup) {
        float l = 0;
        for (int i = 0; i < cells; ++i) l += ps[lane * kCells + i];
        pm[(hq + lane) * kSplits + sp] = mh[lane];
        pl[(hq + lane) * kSplits + sp] = l;
      }
      // the weighted V: a lane a dim
      float acc[kGroup];
#pragma unroll
      for (int hh = 0; hh < kGroup; ++hh) acc[hh] = 0;
      const int d = lane, vg = d / kScaleGroup;
      for (int cb = 0; cb < cells; cb += 8) {
        float vv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {  // the loads of 8 cells go out together
          const int cc = cb + u;
          vv[u] = 0.0f;
          if (cc < cells) {
            const uint8_t* page = kv + int64_t(cslot[cc]) * kPageBytes;
            const int cjj = is_tail ? cc : cc % kBlock;
            if constexpr (kVf16)
              vv[u] = float(reinterpret_cast<const sycl::half*>(page + kvh * (kKb + kVb) + kKb + cjj * 512)[d]);
            else
              vv[u] = float(int8_t(page[kvh * (kKb + kVb) + kKb + cjj * kDim + d])) *
                      float(*reinterpret_cast<const sycl::half*>(page + kScaleOffset + (((kvh * 2 + 1) * kBlock + cjj) * 4 + vg) * 2));
          }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u)
#pragma unroll
          for (int hh = 0; hh < kGroup; ++hh) acc[hh] += ps[hh * kCells + cb + u] * vv[u];
      }
#pragma unroll
      for (int hh = 0; hh < kGroup; ++hh) po[((hq + hh) * kSplits + sp) * kDim + d] = acc[hh];
    });
  });
}

}  // namespace

Rope make_rope(float freq_base) {
  Rope r;
  r.theta_scale = std::pow(freq_base, -2.0f / float(kRot));
  return r;
}

HostPool alloc_host_pool(sycl::queue& q, int64_t pages) {
  HostPool p;
  p.pages = pages;
  p.data = static_cast<uint8_t*>(sycl::malloc_host(size_t(pages) * kPageBytes, q));
  if (!p.data) throw std::runtime_error("qsa: out of pinned host memory");
  return p;
}
void free_host_pool(sycl::queue& q, HostPool& p) {
  if (p.data) sycl::free(p.data, q);
  p = HostPool{};
}

Cache alloc_cache(sycl::queue& q, int slots, int max_blocks) {
  Cache c;
  c.slots = slots;
  c.max_blocks = max_blocks;
  c.data = dev_alloc<uint8_t>(q, size_t(slots) * kPageBytes);
  c.map = dev_alloc<int32_t>(q, size_t(max_blocks));
  c.owner = dev_alloc<int32_t>(q, size_t(slots));
  c.stamp = dev_alloc<int32_t>(q, size_t(slots));
  c.ctl = dev_alloc<int32_t>(q, 4);
  reset_cache(q, c);
  return c;
}
void reset_cache(sycl::queue& q, Cache& c) {
  auto* map = c.map;
  auto* owner = c.owner;
  auto* stamp = c.stamp;
  auto* ctl = c.ctl;
  const int mb = c.max_blocks, sl = c.slots;
  q.parallel_for(sycl::range<1>(size_t(std::max(mb, sl))), [=](sycl::id<1> id) {
    const int i = int(id[0]);
    if (i < mb) map[i] = -1;
    if (i < sl) {
      owner[i] = -1;
      stamp[i] = -(1 << 29);
    }
    if (i < 4) ctl[i] = 0;
  });
  q.wait();
}
void free_cache(sycl::queue& q, Cache& c) {
  for (void* p : {static_cast<void*>(c.data), static_cast<void*>(c.map), static_cast<void*>(c.owner), static_cast<void*>(c.stamp), static_cast<void*>(c.ctl)})
    if (p) sycl::free(p, q);
  c = Cache{};
}

Indexer alloc_indexer(sycl::queue& q, sycl::half* pooled_shared) {
  Indexer i;
  i.ring = dev_alloc<float>(q, 4 * kIdxDim);
  q.memset(i.ring, 0, 4 * kIdxDim * 4).wait();
  i.ring_pos = dev_alloc<int32_t>(q, 3);
  q.memset(i.ring_pos, 0, 3 * 4).wait();
  i.pooled = pooled_shared;
  return i;
}
void free_indexer(sycl::queue& q, Indexer& i) {
  if (i.ring) sycl::free(i.ring, q);
  if (i.ring_pos) sycl::free(i.ring_pos, q);
  i = Indexer{};
}

void prep(sycl::queue& q, const Weights& w, const Rope& rope, const float* qfull, const float* k, const float* v, int64_t pos0, int R,
          const int32_t* ptab, const HostPool& host, const Mirror& mirror, float* q_out, float* gate_out, RPos rpos, sycl::half* qb_out, int64_t q_stride, int64_t kv_stride) {
  note(prep_kernel(q, w, rope.theta_scale, qfull, k, v, pos0, R, ptab, host.data, mirror.data, mirror.map, mirror.map == nullptr, q_out, gate_out,
                   rpos.p, rpos.stride, qb_out, q_stride, kv_stride));
}

void idx_pool(sycl::queue& q, const Weights& w, const Rope& rope, const float* kraw, int64_t pos0, int R, const int32_t* ptab, Indexer& idx,
              RPos rpos) {
  if (R == 1) {
    note(pool_fused(q, w.idx_k_norm, rope.theta_scale, kraw, pos0, ptab, idx.ring, idx.pooled, rpos.p, rpos.stride, idx.ring_pos));
    return;
  }
  const int64_t b_lo = pos0 / 4, b_hi = (pos0 + R) / 4 - 1;
  if (b_hi >= b_lo) note(pool_blocks(q, w.idx_k_norm, rope.theta_scale, kraw, pos0, b_lo, int(b_hi - b_lo + 1), ptab, idx.ring, idx.pooled, rpos.p, rpos.stride,
                     idx.ring_pos));
  note(ring_update(q, kraw, pos0, R, idx.ring, rpos.p, rpos.stride, idx.ring_pos));
}

void idx_scores(sycl::queue& q, const Weights& w, const Rope& rope, const float* qraw, int64_t pos0, int R, const int32_t* ptab,
                const Indexer& idx, float* scores, int64_t stride, RPos rpos) {
  const int64_t n_vis_max = (pos0 + R) / kBlock;
  if (n_vis_max < 1) return;
  if (n_vis_max > stride) throw std::runtime_error("qsa: score stride too small");
  // (a decode row's tiles are latency-bound: no gain over the vector kernel below 16 rows)
  if (R >= 16 && !g_score_scalar) note(score_xmx(q, w.idx_q_norm, rope.theta_scale, qraw, pos0, R, ptab, idx.pooled, scores, stride, n_vis_max, rpos.p, rpos.stride));
  else note(score_kernel(q, w.idx_q_norm, rope.theta_scale, qraw, pos0, R, ptab, idx.pooled, scores, stride, n_vis_max, rpos.p, rpos.stride));
}

void select(sycl::queue& q, const float* scores, int64_t stride, int64_t pos0, int R, int32_t* sel, int32_t* n_sel) {
  // a few rows far past the sample size: the several-work-group pass (its candidates may be fewer than 512 if every slice scored low: it then falls back to the whole row)
  if (R <= kMaxSelRows && pos0 / kBlock > 16384 && !g_select_single) select_multi(q, scores, stride, pos0, R, sel, n_sel);
  else note(select_kernel(q, scores, stride, pos0, R, sel, n_sel));
}

void resolve(sycl::queue& q, Cache& cache, const int32_t* sel, const int32_t* n_sel, int64_t pos, int32_t step, int32_t* slots,
             int32_t* tail_cells, int32_t* miss) {
  note(resolve_kernel(q, cache, sel, n_sel, pos, step, slots, tail_cells, miss));
}

void resolve_rows(sycl::queue& q, Cache& cache, const int32_t* sel, const int32_t* n_sel, int64_t pos0, int R, int32_t step, int32_t* slots, int32_t* tail_slot,
                  int32_t* tail_cells, int32_t* miss) {
  if (R < 1 || R > kResolveRows) throw std::runtime_error("qsa: resolve_rows takes 1 to kResolveRows rows");
  note(resolve_rows_kernel(q, cache, sel, n_sel, pos0, R, step, slots, tail_slot, tail_cells, miss));
}

void gather(sycl::queue& q, const Cache& cache, const int32_t* miss, const int32_t* ptab, const HostPool& host, int max_miss) {
  note(gather_kernel(q, cache, miss, ptab, host.data, max_miss));
}

void stage_from_host(sycl::queue& q, uint8_t* stage, const int32_t* ptab, int64_t n_blocks, const HostPool& host) {
  if (n_blocks > 0) note(stage_kernel(q, stage, ptab, n_blocks, host.data));
}

namespace {
constexpr int kAttnBatch = 1024;

[[maybe_unused]] sycl::event merge_kernel(sycl::queue& q, const float* gate, const float* pm, const float* pl, const float* po, int R, float* att) {
  return q.submit([&](sycl::handler& h) {
   sycl::local_accessor<float, 1> xs(sycl::range<1>(kDim), h);
   h.parallel_for(sycl::nd_range<1>(size_t(R) * kHeads * kDim, kDim), [=](sycl::nd_item<1> it) {
    const int64_t rh = int64_t(it.get_group(0));
    const int d = int(it.get_local_id(0));
    float ov[kSplits], mv[kSplits], lv[kSplits];
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {  // every load first
      ov[s] = po[(rh * kSplits + s) * kDim + d];
      mv[s] = pm[rh * kSplits + s];
      lv[s] = pl[rh * kSplits + s];
    }
    const float gt = gate[rh * kDim + d];
    float M = -INFINITY;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) M = sycl::fmax(M, mv[s]);
    float L = 0, o = 0;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      const float w = sycl::exp(mv[s] - M);
      L += w * lv[s];
      o += w * ov[s];
    }
    o /= L;
    if constexpr (kHadamard) {
      for (int hs = 1; hs < 64; hs <<= 1) {
        xs[d] = o;
        sycl::group_barrier(it.get_group());
        const float p = xs[d ^ hs];
        sycl::group_barrier(it.get_group());
        o = (d & hs) ? p - o : o + p;
      }
      o *= 0.125f;
    }
    att[rh * kDim + d] = o * sigmoidf(gt);
   });
  });
}

// ---- attention on the matrix units (K int8 / V fp16 pages, kKvMode 4) ----------------------------------------------------------------
// A work-group of 8 threads a (query, KV head, split); thread j takes dims 32 j .. 32 j + 31. The group's rows are the KV head's 8 query heads;
// the keys come in chunks of 16 cells (4 entries, each a block's page: a pick, or the tail block's valid cells at entry n_full), split s taking
// chunks s, s + S, ... For each chunk:
//   scores   S^T[key][head] = K Q^T over the thread's 32 dims (A: the pages' int8 rows converted to fp16, 8 keys x 16 dims; B: prep's qb tile),
//            a scale per key and group of 64 dims; the 8 threads' partial tiles are summed through shared local memory
//   softmax  the maximum and sums over keys are element-wise over the tile's rows (a head a column), the running output is rescaled by row;
//            every thread does it (the same numbers) so that only the partial scores cross threads, and one barrier a chunk
//   P^T -> P a dpas with the identity moves the transposed tile into the A layout of P.V (heads as rows, 16 keys)
//   P.V      O[head][dim] += P V for the thread's 32 dims (4 tiles), V's fp16 rows paired into the B operand's layout in registers
// With one split the group finishes the head: O / l times sigmoid(gate); with several it stores (m, l, O) for merge_x.
// No dpas sits under control flow on a loaded value (EU fusion): a chunk past the end or an entry that is not there is read from a page that is
// (the first pick's, or the tail's) and its keys masked to -inf.
struct AttnX {
  const uint8_t* kv;
  const sycl::half* qb;
  const float* gate;
  int64_t grs, ghs;  // the gate's row and head strides (floats)
  const int32_t *slots, *n_full, *tail_slot, *tail_cells;
  int64_t stride;
  float *pm, *pl, *po, *att;
  int32_t S, cpt;
  int32_t dbg;  // (bench only) bit 0: no K work, 1: no V work, 2: no transposition
  int32_t w0, wn, flags;  // a window of the stage: blocks w0 .. w0 + wn - 1 (an entry outside it is not there); flags 1 windowed, 2 carry in (S == 1: m, l from pm, pl, O from att), 4 carry out instead of the finish

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    using esimd::simd;
    esimd::slm_init<8192>();
    const int j = int(it.get_local_id(0));
    const int64_t grp = int64_t(it.get_group(0));
    const int kvh = int(grp & 1), s = int((grp >> 1) % S), r = int((grp >> 1) / S);
    const int nf = n_full[r], tc = tail_cells[r], ts = tail_slot[r];
    const int fb = (flags & 1) ? 0 : (nf > 0 ? slots[int64_t(r) * stride] : ts);
    const sycl::half* qbp = qb + int64_t(r * kKvHeads + kvh) * 16 * 128;
    const int64_t kvo = kvh * (kKb + kVb);
    const int g = j >> 1, hf = j & 1;  // the scale group and half of it the thread's K dims lie in

    simd<sycl::half, 128> eye = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) eye[i * 16 + i] = sycl::half(1.0f);
    simd<float, 64> O[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) O[d] = 0;
    simd<float, 8> m = -1e30f, l = 0;
    if (flags & 2) {  // the windows before this one's partial results (S == 1: [row][head], the output rows hold the unnormalized O)
      m = esimd::block_load<float, 8>(pm + int64_t(r) * kHeads + kvh * kGroup);
      l = esimd::block_load<float, 8>(pl + int64_t(r) * kHeads + kvh * kGroup);
#pragma unroll
      for (int d = 0; d < 4; ++d)
#pragma unroll
        for (int h = 0; h < 8; ++h)
          O[d].select<8, 1>(h * 8) = esimd::block_load<float, 8>(att + (int64_t(r) * kHeads + kvh * kGroup + h) * kDim + j * 32 + d * 8);
    }
    // the scale of key m (of 8) in the thread's group: halves [cell * 4 + g] of the page m / 4
    simd<uint16_t, 8> sidx;
#pragma unroll
    for (int mm = 0; mm < 8; ++mm) sidx[mm] = uint16_t((mm >> 2) * 16 + (mm & 3) * 4 + g);

    for (int ci = 0; ci < cpt; ++ci) {
      const int c = s + ci * S;
      simd<int32_t, 16> boff, cco;
      simd<int32_t, 4> nvv;
      simd<int32_t, 4> pgv;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const int e = 4 * c + jj;
        const int nv0 = e < nf ? 4 : (e == nf ? tc : 0);
        const int rel = (e < nf ? slots[int64_t(r) * stride + e] : ts) - w0;
        const int nv = unsigned(rel) < unsigned(wn) ? nv0 : 0;
        const int pg = nv > 0 ? rel : fb;
        nvv[jj] = nv;
        pgv[jj] = pg;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          boff[jj * 4 + cc] = pg * kPageBytes;
          cco[jj * 4 + cc] = cc < nv ? cc : 0;
        }
      }
      // the partial scores of the thread's 32 dims, to shared local memory
      const uint32_t buf = uint32_t(ci & 1) * 4096;
#pragma unroll
      for (int tl = 0; tl < 2; ++tl) {
        simd<float, 64> part = 0;
        if (!(dbg & 1)) {
          simd<sycl::half, 32> scv;  // the K scales of the tile's two pages: [page][cell][group]
#pragma unroll
          for (int e = 0; e < 2; ++e)
            scv.select<16, 1>(e * 16) = esimd::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half*>(kv + int64_t(pgv[tl * 2 + e]) * kPageBytes + kScaleOffset + kvh * 64));
          simd<int8_t, 256> raw;
#pragma unroll
          for (int mm = 0; mm < 8; ++mm)
            raw.select<32, 1>(mm * 32) =
                esimd::block_load<int8_t, 32>(reinterpret_cast<const int8_t*>(kv + int64_t(boff[tl * 8 + mm]) + kvo + cco[tl * 8 + mm] * kDim + g * 64 + hf * 32));
          simd<sycl::half, 256> rh = simd<sycl::half, 256>(raw);
          simd<float, 64> ag = 0;
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            simd<sycl::half, 128> A;
#pragma unroll
            for (int mm = 0; mm < 8; ++mm) A.select<16, 1>(mm * 16) = rh.select<16, 1>(mm * 32 + kk * 16);
            const simd<sycl::half, 128> B = esimd::block_load<sycl::half, 128>(qbp + (g * 4 + hf * 2 + kk) * 128);
            ag = xmxd::dpas<8, 8, float>(ag, B, A);
          }
          const simd<sycl::half, 8> sv = scv.iselect(sidx);
          const simd<float, 8> svf = sv;
          part = ag * svf.replicate_vs_w_hs<8, 1, 8, 0>(0);
        }
        esimd::slm_block_store<float, 64>(buf + uint32_t(j * 2 + tl) * 256, part);
      }
      esimd::barrier();
      simd<float, 64> St[2];
#pragma unroll
      for (int tl = 0; tl < 2; ++tl) {
        simd<float, 64> S0 = esimd::slm_block_load<float, 64>(buf + uint32_t(tl) * 256);
#pragma unroll
        for (int jj = 1; jj < 8; ++jj) S0 += esimd::slm_block_load<float, 64>(buf + uint32_t(jj * 2 + tl) * 256);
        // keys that are not there: -inf
        simd<int32_t, 8> ccv = simd<int32_t, 8>(0, 1) & 3, nv8;
        nv8.select<4, 1>(0) = int32_t(nvv[tl * 2]);
        nv8.select<4, 1>(4) = int32_t(nvv[tl * 2 + 1]);
        simd<int32_t, 8> bad8 = 0;
        bad8.merge(1, ccv >= nv8);
        const simd<int32_t, 64> bad64 = bad8.replicate_vs_w_hs<8, 1, 8, 0>(0);
        S0.merge(simd<float, 64>(-std::numeric_limits<float>::infinity()), bad64 != 0);
        St[tl] = S0;
      }
      // softmax over the chunk's 16 keys, per head (a column)
      simd<float, 32> a0 = esimd::max(simd<float, 32>(St[0].select<32, 1>(0)), simd<float, 32>(St[0].select<32, 1>(32)));
      simd<float, 32> a1 = esimd::max(simd<float, 32>(St[1].select<32, 1>(0)), simd<float, 32>(St[1].select<32, 1>(32)));
      simd<float, 32> a2 = esimd::max(a0, a1);
      simd<float, 16> a3 = esimd::max(simd<float, 16>(a2.select<16, 1>(0)), simd<float, 16>(a2.select<16, 1>(16)));
      const simd<float, 8> cm = esimd::max(simd<float, 8>(a3.select<8, 1>(0)), simd<float, 8>(a3.select<8, 1>(8)));
      const simd<float, 8> mn = esimd::max(m, cm);
      const simd<float, 8> alpha = esimd::exp(m - mn);
      m = mn;
      const simd<float, 64> mb = mn.replicate<8>();
      simd<float, 64> P[2];
      P[0] = esimd::exp(St[0] - mb);
      P[1] = esimd::exp(St[1] - mb);
      {
        simd<float, 64> ps = P[0] + P[1];
        simd<float, 32> b0 = simd<float, 32>(ps.select<32, 1>(0)) + simd<float, 32>(ps.select<32, 1>(32));
        simd<float, 16> b1 = simd<float, 16>(b0.select<16, 1>(0)) + simd<float, 16>(b0.select<16, 1>(16));
        l = l * alpha + (simd<float, 8>(b1.select<8, 1>(0)) + simd<float, 8>(b1.select<8, 1>(8)));
      }
      const simd<float, 64> ap = alpha.replicate_vs_w_hs<8, 1, 8, 0>(0);
#pragma unroll
      for (int d = 0; d < 4; ++d) O[d] *= ap;
      // P^T [key][head] -> P [head][key] as the A operand of P.V
      simd<sycl::half, 128> AP;
#pragma unroll
      for (int tl = 0; tl < 2; ++tl) {
        simd<sycl::half, 64> Ph = P[tl];
        auto Pu = Ph.bit_cast_view<uint32_t>();
        simd<sycl::half, 128> Tb = 0;
        auto Tbu = Tb.bit_cast_view<uint32_t>();
#pragma unroll
        for (int p = 0; p < 4; ++p) Tbu.select<8, 1>(p * 8) = Pu.select<8, 4>(p);
        simd<float, 64> Ct = (dbg & 4) ? simd<float, 64>(P[tl]) : xmxd::dpas<8, 8, float>(simd<float, 64>(0), Tb, eye);
#pragma unroll
        for (int h = 0; h < 8; ++h) AP.select<8, 1>(h * 16 + tl * 8) = simd<sycl::half, 8>(Ct.select<8, 1>(h * 8));
      }
      // P.V over the thread's 32 dims
#pragma unroll
      for (int rd = 0; rd < 2; ++rd) {
        if (dbg & 2) continue;
        simd<sycl::half, 256> Vr;
#pragma unroll
        for (int mm = 0; mm < 16; ++mm)
          Vr.select<16, 1>(mm * 16) = esimd::block_load<sycl::half, 16>(
              reinterpret_cast<const sycl::half*>(kv + int64_t(boff[mm]) + kvo + kKb + cco[mm] * 512) + j * 32 + rd * 16);
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
          simd<sycl::half, 128> Bv;
#pragma unroll
          for (int p = 0; p < 8; ++p) {
            Bv.select<8, 2>(p * 16) = Vr.select<8, 1>(2 * p * 16 + dh * 8);
            Bv.select<8, 2>(p * 16 + 1) = Vr.select<8, 1>((2 * p + 1) * 16 + dh * 8);
          }
          O[rd * 2 + dh] = xmxd::dpas<8, 8, float>(O[rd * 2 + dh], Bv, AP);
        }
      }
    }
    if (S == 1 && (flags & 4)) {  // a window that is not the last: m, l and the unnormalized O stay for the next one
      esimd::block_store<float, 8>(pm + int64_t(r) * kHeads + kvh * kGroup, m);
      esimd::block_store<float, 8>(pl + int64_t(r) * kHeads + kvh * kGroup, l);
#pragma unroll
      for (int d = 0; d < 4; ++d)
#pragma unroll
        for (int h = 0; h < 8; ++h)
          esimd::block_store<float, 8>(att + (int64_t(r) * kHeads + kvh * kGroup + h) * kDim + j * 32 + d * 8, O[d].select<8, 1>(h * 8));
      return;
    }
    // the head's rows: O [head][dim]
    if (S == 1) {
      const simd<float, 8> inv = simd<float, 8>(1.0f) / l;
      const simd<float, 64> invp = inv.replicate_vs_w_hs<8, 1, 8, 0>(0);
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        simd<float, 64> v = O[d] * invp;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          const int64_t at = (int64_t(r) * kHeads + kvh * kGroup + h) * kDim + j * 32 + d * 8;
          const simd<float, 8> gt = esimd::block_load<float, 8>(gate + int64_t(r) * grs + int64_t(kvh * kGroup + h) * ghs + j * 32 + d * 8);
          const simd<float, 8> sg = simd<float, 8>(1.0f) / (simd<float, 8>(1.0f) + esimd::exp(-gt));
          esimd::block_store<float, 8>(att + at, v.select<8, 1>(h * 8) * sg);
        }
      }
    } else {
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        const int64_t rh = int64_t(r) * kHeads + kvh * kGroup + h;
        if (j == 0) {
          pm[rh * S + s] = m[h];
          pl[rh * S + s] = l[h];
        }
#pragma unroll
        for (int d = 0; d < 4; ++d) esimd::block_store<float, 8>(po + (rh * S + s) * kDim + j * 32 + d * 8, O[d].select<8, 1>(h * 8));
      }
    }
  }
};

sycl::event merge_x(sycl::queue& q, const float* gate, int64_t grs, int64_t ghs, const float* pm, const float* pl, const float* po, int R, int S, float* att) {
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> wts(sycl::range<1>(kMaxSplits), h);
    sycl::local_accessor<float, 1> part(sycl::range<1>(4 * kDim), h);
    h.parallel_for(sycl::nd_range<1>(size_t(R) * kHeads * kDim, kDim), [=](sycl::nd_item<1> it) {
      const auto grp = it.get_group();
      const int64_t rh = int64_t(it.get_group(0));
      const int d = int(it.get_local_id(0));
      // the splits' weights, once a head: exp(m_s - M) with M the largest maximum; the sum of weights times l
      const float ms = d < S ? pm[rh * S + d] : -INFINITY;
      const float M = sycl::reduce_over_group(grp, ms, sycl::maximum<float>());
      const float w = d < S ? sycl::exp(ms - M) : 0.0f;
      if (d < S) wts[d] = w;
      const float L = sycl::reduce_over_group(grp, d < S ? w * pl[rh * S + d] : 0.0f, sycl::plus<float>());
      sycl::group_barrier(grp);
      // four lane groups each take every fourth split, 4 dims a lane (a 16-byte load)
      const int sg = d >> 6, dq = d & 63;
      sycl::float4 acc(0.0f);
#pragma unroll 4
      for (int s = sg; s < S; s += 4) acc += wts[s] * *reinterpret_cast<const sycl::float4*>(po + (rh * S + s) * kDim + 4 * dq);
      *reinterpret_cast<sycl::float4*>(&part[sg * kDim + 4 * dq]) = acc;
      sycl::group_barrier(grp);
      const float o = (part[d] + part[kDim + d]) + (part[2 * kDim + d] + part[3 * kDim + d]);
      att[rh * kDim + d] = o / L * sigmoidf(gate[(rh / kHeads) * grs + (rh % kHeads) * ghs + d]);
    });
  });
}
}  // namespace

AttnScratch alloc_attn_scratch(sycl::queue& q, int R) {
  AttnScratch s;
  const int rb = std::min(R, kAttnBatch);
  const size_t rows = kKvMode == 4 ? size_t(std::min(kMaxSplitRows, rb * kMaxSplits)) : size_t(rb) * kSplits;
  s.m = dev_alloc<float>(q, rows * kHeads);
  s.l = dev_alloc<float>(q, rows * kHeads);
  s.o = dev_alloc<float>(q, rows * kHeads * kDim);
  return s;
}
void free_attn_scratch(sycl::queue& q, AttnScratch& s) {
  for (float* p : {s.m, s.l, s.o})
    if (p) sycl::free(p, q);
  s = AttnScratch{};
}

void attend(sycl::queue& q, const uint8_t* kv, const float* qv, const float* gate, const Picks& p, int R, AttnScratch& s, float* att, const sycl::half* qb,
            int max_full, int64_t gate_rs, int64_t gate_hs, const AttnWindow* win) {
  for (int r0 = 0; r0 < R; r0 += kAttnBatch) {
    const int rb = std::min(kAttnBatch, R - r0);
    Picks pb{p.slots + int64_t(r0) * p.stride, p.stride, p.n_full + r0, p.tail_slot + r0, p.tail_cells + r0};
    if constexpr (kKvMode == 4) {
      if (!qb) throw std::runtime_error("qsa: attend needs prep's qb tiles");
      const int chunks = (std::min(max_full, kTop) + 1 + 3) / 4;  // the picks and the tail, four entries a chunk
      // (the split count depends on the rows of the call only, so that a row gives the same bits whatever it is batched with and however long the picks)
      const int S = win ? 1 : std::max(1, std::min({kMaxSplitRows / rb, g_attx_splits > 0 ? g_attx_splits : kMaxSplits}));
      const int cpt = (chunks + S - 1) / S;
      const int32_t flags = win ? 1 | (win->carry_in ? 2 : 0) | (win->carry_out ? 4 : 0) : 0;
      float *pm = win ? win->cm + int64_t(r0) * kHeads : s.m, *pl = win ? win->cl + int64_t(r0) * kHeads : s.l;
      note(q.parallel_for(sycl::nd_range<1>(size_t(rb) * 2 * S * 8, 8),
                          AttnX{kv, qb + int64_t(r0) * kKvHeads * 16 * 128, gate + int64_t(r0) * gate_rs, gate_rs, gate_hs, pb.slots, pb.n_full, pb.tail_slot, pb.tail_cells, pb.stride,
                                pm, pl, s.o, att + int64_t(r0) * kHeads * kDim, S, cpt, g_attx_dbg, win ? win->w0 : 0, win ? win->wn : INT32_MAX, flags}));
      if (S > 1) note(merge_x(q, gate + int64_t(r0) * gate_rs, gate_rs, gate_hs, s.m, s.l, s.o, rb, S, att + int64_t(r0) * kHeads * kDim));
    } else {
      note(attend_kernel(q, kv, qv + int64_t(r0) * kHeads * kDim, pb, rb, s.m, s.l, s.o));
      note(merge_kernel(q, gate + int64_t(r0) * kHeads * kDim, s.m, s.l, s.o, rb, att + int64_t(r0) * kHeads * kDim));
    }
  }
}

}  // namespace eklow::qsa
