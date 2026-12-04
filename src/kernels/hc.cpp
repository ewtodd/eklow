#include "kernels/hc.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace eklow::hc {

std::vector<sycl::event>* g_event_log = nullptr;
bool g_up4 = true;

namespace {

inline void note(sycl::event e) {
  if (g_event_log) g_event_log->push_back(e);
}

constexpr int kSplits = 16;      // K slices of the decode down kernel: 512 elements (16 tiles) each, always inside one stream
constexpr int kRmax = 2;  // rows a decode kernel takes; more rows (up to kDecodeRows) are further passes (a 4-row pass measured 111 us against 106 for two of 2: not better)
constexpr int kNdown = 264;      // the decode kernels' rows of down_inject: 33 groups of 8 (260 used)
constexpr int kSlice = kDim / kSplits;

inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float siluf(float x) { return x / (1.0f + sycl::exp(-x)); }

// int8 x4 of a dword times 4 floats
inline float dot4(uint32_t w, const sycl::float4& y) {
  return float(int8_t(w & 0xff)) * y.x() + float(int8_t((w >> 8) & 0xff)) * y.y() + float(int8_t((w >> 16) & 0xff)) * y.z() +
         float(int8_t(w >> 24)) * y.w();
}

inline float h2f(uint32_t bits) { return float(sycl::bit_cast<sycl::half>(uint16_t(bits & 0xffff))); }

// ---- decode, kernel 1: partial dots of down_inject and the squares --------------------------------------------------------
// A work-group of 4 sub-groups takes one K slice (512 elements, 16 tiles, in one stream) and 4 column groups of 8 rows. It
// stages the slice's activations once in local memory (the combine of the previous block, gamma, the squares); each
// sub-group then streams its column group's tiles. Q8_0I tile (256 B) = dword (k/4)*8 + n: lane l holds the dwords 4l..4l+3
// of every tile, i.e. k4 = l / 2 and the four columns 4 (l % 2) ..+3. The dots are of gamma * x (the stream's 1/rms is a
// factor of the whole slice, applied when the partials are summed in kernel 2). The weight loads of a batch of tiles go out
// together, before the first dot.
template <int R>
sycl::event down_kernel(sycl::queue& q, const uint8_t* tiles, const sycl::half* sc, int ng, const float* x_in, const float* blk,
                        const float* inj, const float* gamma, float* x_out, float* part, float* ssp, int rows) {
  constexpr int kWg = 64, kUn = R == 1 ? 4 : 2, kNt = kSlice / 32;
  const int ncb = (ng + 3) / 4;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> ys(sycl::range<1>(R * kSlice), h);
    h.parallel_for(sycl::nd_range<1>(size_t(ncb) * kSplits * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const auto sg = it.get_sub_group();
      const int g = int(it.get_group(0)), cb = g / kSplits, sp = g % kSplits;
      const int lid = int(it.get_local_id(0)), sgid = int(sg.get_group_id()[0]), l = int(sg.get_local_id()[0]);
      const int k4 = l >> 1, col4 = (l & 1) * 4;
      const int cg = cb * 4 + sgid;
      const bool live = cg < ng;
      const int k0 = sp * kSlice, s = k0 / kEmbd;
      const int tile0 = (live ? cg : 0) * (kDim / 32) + k0 / 32;
      sycl::uint4 wq[kUn];
      sycl::uint2 sq[kUn];
#pragma unroll
      for (int u = 0; u < kUn; ++u) {
        wq[u] = *reinterpret_cast<const sycl::uint4*>(tiles + size_t(tile0 + u) * 256 + l * 16);
        sq[u] = *reinterpret_cast<const sycl::uint2*>(sc + size_t(tile0 + u) * 8 + col4);
      }
      // stage: lane lid takes 8 elements of the slice
      {
        const int e = lid * 8, kk = k0 + e, i = kk - s * kEmbd;
        const sycl::float4 g0 = *reinterpret_cast<const sycl::float4*>(gamma + kk), g1 = *reinterpret_cast<const sycl::float4*>(gamma + kk + 4);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float ss = 0;
          if (r < rows) {
            sycl::float4 a = *reinterpret_cast<const sycl::float4*>(x_in + size_t(r) * kDim + kk);
            sycl::float4 b = *reinterpret_cast<const sycl::float4*>(x_in + size_t(r) * kDim + kk + 4);
            if (blk) {
              const float w = 2.0f * sigmoidf(inj[r * kStreams + s]);
              a += *reinterpret_cast<const sycl::float4*>(blk + size_t(r) * kEmbd + i) * w;
              b += *reinterpret_cast<const sycl::float4*>(blk + size_t(r) * kEmbd + i + 4) * w;
              if (cb == 0) {
                *reinterpret_cast<sycl::float4*>(x_out + size_t(r) * kDim + kk) = a;
                *reinterpret_cast<sycl::float4*>(x_out + size_t(r) * kDim + kk + 4) = b;
              }
            }
            ss = a.x() * a.x() + a.y() * a.y() + a.z() * a.z() + a.w() * a.w() + b.x() * b.x() + b.y() * b.y() + b.z() * b.z() +
                 b.w() * b.w();
            *reinterpret_cast<sycl::float4*>(&ys[r * kSlice + e]) = a * g0;
            *reinterpret_cast<sycl::float4*>(&ys[r * kSlice + e + 4]) = b * g1;
          }
          ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
          if (cb == 0 && lid == 0 && r < rows) ssp[sp * kRmax + r] = ss;
        }
      }
      sycl::group_barrier(it.get_group());
      float acc[4][R];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[c][r] = 0;
      for (int b = 0; b < kNt / kUn; ++b) {
        sycl::uint4 wn[kUn];
        sycl::uint2 sn[kUn];
        if (b + 1 < kNt / kUn) {
#pragma unroll
          for (int u = 0; u < kUn; ++u) {
            const int tl = tile0 + (b + 1) * kUn + u;
            wn[u] = *reinterpret_cast<const sycl::uint4*>(tiles + size_t(tl) * 256 + l * 16);
            sn[u] = *reinterpret_cast<const sycl::uint2*>(sc + size_t(tl) * 8 + col4);
          }
        }
#pragma unroll
        for (int u = 0; u < kUn; ++u) {
          const float d[4] = {h2f(sq[u].x()), h2f(sq[u].x() >> 16), h2f(sq[u].y()), h2f(sq[u].y() >> 16)};
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const sycl::float4 y = *reinterpret_cast<const sycl::float4*>(&ys[r * kSlice + (b * kUn + u) * 32 + k4 * 4]);
            acc[0][r] += d[0] * dot4(wq[u].x(), y);
            acc[1][r] += d[1] * dot4(wq[u].y(), y);
            acc[2][r] += d[2] * dot4(wq[u].z(), y);
            acc[3][r] += d[3] * dot4(wq[u].w(), y);
          }
        }
        if (b + 1 < kNt / kUn) {
#pragma unroll
          for (int u = 0; u < kUn; ++u) wq[u] = wn[u], sq[u] = sn[u];
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r >= rows) continue;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          float v = acc[c][r];
          v += sycl::permute_group_by_xor(sg, v, 2);
          v += sycl::permute_group_by_xor(sg, v, 4);
          v += sycl::permute_group_by_xor(sg, v, 8);
          if (l < 2 && live) part[(size_t(sp) * kRmax + r) * kNdown + cg * 8 + col4 + c] = v;
        }
      }
    });
  });
}

// ---- decode, kernel 2: sum the partials, silu, up, sigmoid gate, mean over the streams -----------------------------------
// A work-group of 4 sub-groups; a sub-group takes 8 features (i0 ..+7) of all four streams (4 column groups of up), so the
// mean over the streams stays in the lane's registers.
template <int R>
sycl::event up_kernel(sycl::queue& q, const uint8_t* tiles, const sycl::half* sc, const float* gamma, const float* x, const float* part,
               const float* ssp, float* mixed, float* inject, int rows, bool head) {
  constexpr int kWg = 64, kUn = R <= 2 ? 8 : 4;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> lo(sycl::range<1>(R * kRank), h);
    sycl::local_accessor<float, 1> inv(sycl::range<1>(R * kStreams), h);
    h.parallel_for(sycl::nd_range<1>(size_t(kEmbd / 8 / 4) * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const auto sg = it.get_sub_group();
      const int lid = int(it.get_local_id(0)), wg = int(it.get_group(0));
      const int sgid = int(sg.get_group_id()[0]), l = int(sg.get_local_id()[0]);
      constexpr int kPerStream = kSplits / kStreams;
      if (lid < R * kStreams) {
        const int r = lid / kStreams, s = lid % kStreams;
        float a = 0;
        if (r < rows)
          for (int j = 0; j < kPerStream; ++j) a += ssp[(s * kPerStream + j) * kRmax + r];
        inv[lid] = sycl::rsqrt(a / float(kEmbd) + kEps);
      }
      sycl::group_barrier(it.get_group());
      for (int idx = lid; idx < R * kRank; idx += kWg) {
        const int r = idx / kRank, j = idx % kRank;
        float v = 0;
        if (r < rows)
          for (int sp = 0; sp < kSplits; ++sp)
            v += part[(size_t(sp) * kRmax + r) * kNdown + j] * inv[r * kStreams + sp / kPerStream];
        lo[idx] = siluf(v * 0.25f);
      }
      if (wg == 0 && !head && lid < R * kStreams) {
        const int r = lid / kStreams, s = lid % kStreams;
        if (r < rows) {
          float v = 0;
          for (int sp = 0; sp < kSplits; ++sp) v += part[(size_t(sp) * kRmax + r) * kNdown + kRank + s] * inv[r * kStreams + sp / kPerStream];
          inject[r * kStreams + s] = v * 0.25f;
        }
      }
      sycl::group_barrier(it.get_group());

      const int i0 = (wg * 4 + sgid) * 8;
      const int k4 = l >> 1, col4 = (l & 1) * 4;
      float mx[4][R];
      #pragma unroll
      for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) mx[c][r] = 0;
      for (int s = 0; s < kStreams; ++s) {
        const int grp = (s * kEmbd + i0) / 8;
        float acc[4][R];
        #pragma unroll
        for (int r = 0; r < R; ++r)
          #pragma unroll
          for (int c = 0; c < 4; ++c) acc[c][r] = 0;
        // the loads of a batch of tiles go out together, then the dots
        for (int b = 0; b < kRank / 32 / kUn; ++b) {
          sycl::uint4 wq[kUn];
          sycl::uint2 sq[kUn];
#pragma unroll
          for (int u = 0; u < kUn; ++u) {
            const int tile = grp * (kRank / 32) + b * kUn + u;
            wq[u] = *reinterpret_cast<const sycl::uint4*>(tiles + size_t(tile) * 256 + l * 16);
            sq[u] = *reinterpret_cast<const sycl::uint2*>(sc + size_t(tile) * 8 + col4);
          }
#pragma unroll
          for (int u = 0; u < kUn; ++u) {
            const float d[4] = {h2f(sq[u].x()), h2f(sq[u].x() >> 16), h2f(sq[u].y()), h2f(sq[u].y() >> 16)};
#pragma unroll
            for (int r = 0; r < R; ++r) {
              const sycl::float4 y = *reinterpret_cast<const sycl::float4*>(&lo[r * kRank + (b * kUn + u) * 32 + k4 * 4]);
              acc[0][r] += d[0] * dot4(wq[u].x(), y);
              acc[1][r] += d[1] * dot4(wq[u].y(), y);
              acc[2][r] += d[2] * dot4(wq[u].z(), y);
              acc[3][r] += d[3] * dot4(wq[u].w(), y);
            }
          }
        }
        const sycl::float4 gm = *reinterpret_cast<const sycl::float4*>(gamma + s * kEmbd + i0 + col4);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
          if (r >= rows) continue;
          const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x + size_t(r) * kDim + s * kEmbd + i0 + col4);
          const float iv = inv[r * kStreams + s];
          const float xn[4] = {xv.x() * iv * gm.x(), xv.y() * iv * gm.y(), xv.z() * iv * gm.z(), xv.w() * iv * gm.w()};
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            float v = acc[c][r];
            v += sycl::permute_group_by_xor(sg, v, 2);
            v += sycl::permute_group_by_xor(sg, v, 4);
            v += sycl::permute_group_by_xor(sg, v, 8);
            mx[c][r] += xn[c] * sigmoidf(v);
          }
        }
      }
      if (l < 2)
        #pragma unroll
        for (int r = 0; r < R; ++r) {
          if (r >= rows) continue;
          *reinterpret_cast<sycl::float4*>(mixed + size_t(r) * kEmbd + i0 + col4) =
              sycl::float4(mx[0][r], mx[1][r], mx[2][r], mx[3][r]) * 0.25f;
        }
    });
  });
}


// ---- decode, kernel 2, version 2: a sub-group a stream ----------------------------------------------------------------------
// The same work as up_kernel, laid out for more parallel memory traffic: a work-group of 4 sub-groups takes 8 features, the sub-group
// s of them the stream s (the up-matrix tiles of its 8 features: 8 loads in flight at once, where up_kernel walks the four streams one
// after the other with its 4-tile-deep dependent chain), then the four streams' terms of the mean meet in shared local memory.
// 256 work-groups of 64 threads, against 64 of them in up_kernel; each repeats the prologue (the partial sums of down, silu), which the
// L2 serves.
template <int R>
sycl::event up_kernel4(sycl::queue& q, const uint8_t* tiles, const sycl::half* sc, const float* gamma, const float* x, const float* part,
                       const float* ssp, float* mixed, float* inject, int rows, bool head) {
  constexpr int kWg = 64, kUn = 8;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> lo(sycl::range<1>(R * kRank), h);
    sycl::local_accessor<float, 1> inv(sycl::range<1>(R * kStreams), h);
    sycl::local_accessor<float, 1> contrib(sycl::range<1>(kStreams * R * 8), h);
    h.parallel_for(sycl::nd_range<1>(size_t(kEmbd / 8) * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const auto sg = it.get_sub_group();
      const int lid = int(it.get_local_id(0)), wg = int(it.get_group(0));
      const int s = int(sg.get_group_id()[0]), l = int(sg.get_local_id()[0]);
      constexpr int kPerStream = kSplits / kStreams;
      const int i0 = wg * 8;
      // the weight tiles of this stream's 8 features go out before the prologue
      const int grp = (s * kEmbd + i0) / 8;
      sycl::uint4 wq[kUn];
      sycl::uint2 sq[kUn];
      const int k4 = l >> 1, col4 = (l & 1) * 4;
#pragma unroll
      for (int u = 0; u < kUn; ++u) {
        const int tile = grp * (kRank / 32) + u;
        wq[u] = *reinterpret_cast<const sycl::uint4*>(tiles + size_t(tile) * 256 + l * 16);
        sq[u] = *reinterpret_cast<const sycl::uint2*>(sc + size_t(tile) * 8 + col4);
      }
      if (lid < R * kStreams) {
        const int r = lid / kStreams, st = lid % kStreams;
        float a = 0;
        if (r < rows)
          for (int j = 0; j < kPerStream; ++j) a += ssp[(st * kPerStream + j) * kRmax + r];
        inv[lid] = sycl::rsqrt(a / float(kEmbd) + kEps);
      }
      sycl::group_barrier(it.get_group());
      for (int idx = lid; idx < R * kRank; idx += kWg) {
        const int r = idx / kRank, j = idx % kRank;
        float v = 0;
        if (r < rows)
          for (int sp = 0; sp < kSplits; ++sp)
            v += part[(size_t(sp) * kRmax + r) * kNdown + j] * inv[r * kStreams + sp / kPerStream];
        lo[idx] = siluf(v * 0.25f);
      }
      if (wg == 0 && !head && lid < R * kStreams) {
        const int r = lid / kStreams, st = lid % kStreams;
        if (r < rows) {
          float v = 0;
          for (int sp = 0; sp < kSplits; ++sp) v += part[(size_t(sp) * kRmax + r) * kNdown + kRank + st] * inv[r * kStreams + sp / kPerStream];
          inject[r * kStreams + st] = v * 0.25f;
        }
      }
      sycl::group_barrier(it.get_group());
      float acc[4][R];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[c][r] = 0;
#pragma unroll
      for (int u = 0; u < kUn; ++u) {
        const float d[4] = {h2f(sq[u].x()), h2f(sq[u].x() >> 16), h2f(sq[u].y()), h2f(sq[u].y() >> 16)};
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const sycl::float4 y = *reinterpret_cast<const sycl::float4*>(&lo[r * kRank + u * 32 + k4 * 4]);
          acc[0][r] += d[0] * dot4(wq[u].x(), y);
          acc[1][r] += d[1] * dot4(wq[u].y(), y);
          acc[2][r] += d[2] * dot4(wq[u].z(), y);
          acc[3][r] += d[3] * dot4(wq[u].w(), y);
        }
      }
      const sycl::float4 gm = *reinterpret_cast<const sycl::float4*>(gamma + s * kEmbd + i0 + col4);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r >= rows) continue;
        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x + size_t(r) * kDim + s * kEmbd + i0 + col4);
        const float iv = inv[r * kStreams + s];
        const float xn[4] = {xv.x() * iv * gm.x(), xv.y() * iv * gm.y(), xv.z() * iv * gm.z(), xv.w() * iv * gm.w()};
        float t[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          float v = acc[c][r];
          v += sycl::permute_group_by_xor(sg, v, 2);
          v += sycl::permute_group_by_xor(sg, v, 4);
          v += sycl::permute_group_by_xor(sg, v, 8);
          t[c] = xn[c] * sigmoidf(v);
        }
        if (l < 2) *reinterpret_cast<sycl::float4*>(&contrib[(s * R + r) * 8 + col4]) = sycl::float4(t[0], t[1], t[2], t[3]);
      }
      sycl::group_barrier(it.get_group());
      if (lid < R * 8) {
        const int r = lid / 8, j = lid % 8;
        if (r < rows) mixed[size_t(r) * kEmbd + i0 + j] = (contrib[(0 * R + r) * 8 + j] + contrib[(1 * R + r) * 8 + j] + contrib[(2 * R + r) * 8 + j] + contrib[(3 * R + r) * 8 + j]) * 0.25f;
      }
    });
  });
}

template <int R>
void mix_decode(sycl::queue& q, const Mixer& m, const float* x_in, const Pre* pre, int rows, Scratch& s, float* mixed, float* inject) {
  const int ng = m.head ? kRank / 8 : kNdown / 8;
  float* ssp = s.part + size_t(kSplits) * kRmax * kNdown;
  note(down_kernel<R>(q, m.down_inject.tiles, m.down_inject.scales, ng, x_in, pre ? pre->block : nullptr, pre ? pre->inject : nullptr,
                 m.gamma, pre ? pre->x_out : nullptr, s.part, ssp, rows));
  if (g_up4 && R <= 2) note(up_kernel4<R>(q, m.up.tiles, m.up.scales, m.gamma, pre ? pre->x_out : x_in, s.part, ssp, mixed, inject, rows, m.head));
  else note(up_kernel<R>(q, m.up.tiles, m.up.scales, m.gamma, pre ? pre->x_out : x_in, s.part, ssp, mixed, inject, rows, m.head));
}

// ---- prefill ----------------------------------------------------------------------------------------------------------------

// P1: a work-group a (row, stream): the combined stream, its 1/rms, xn as fp16 tiles for the GEMM of down_inject.
sycl::event pack_x(sycl::queue& q, const float* x_in, const Pre* pre, const float* gamma, int64_t rows, Scratch& s) {
  constexpr int kWg = 128;
  const float* blk = pre ? pre->block : nullptr;
  const float* inj = pre ? pre->inject : nullptr;
  float* x_out = pre ? pre->x_out : nullptr;
  float* inv = s.inv;
  sycl::half* ah = s.act_x.h;
  const int64_t kh = kDim / 16;
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * kStreams * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t r = int64_t(it.get_group(0)) / kStreams, st = int(it.get_group(0)) % kStreams;
    const int lid = int(it.get_local_id(0));
    const int e = lid * 16;  // 16 elements of the stream's 2,048
    float v[16];
    const float* xp = x_in + r * kDim + st * kEmbd + e;
    for (int j = 0; j < 16; j += 4) *reinterpret_cast<sycl::float4*>(&v[j]) = *reinterpret_cast<const sycl::float4*>(xp + j);
    if (blk) {
      const float w = 2.0f * sigmoidf(inj[r * kStreams + st]);
      const float* bp = blk + r * kEmbd + e;
      for (int j = 0; j < 16; ++j) v[j] += bp[j] * w;
      float* op = x_out + r * kDim + st * kEmbd + e;
      for (int j = 0; j < 16; j += 4) *reinterpret_cast<sycl::float4*>(op + j) = *reinterpret_cast<sycl::float4*>(&v[j]);
    }
    float ss = 0;
    for (int j = 0; j < 16; ++j) ss += v[j] * v[j];
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float iv = sycl::rsqrt(ss / float(kEmbd) + kEps);
    if (lid == 0) inv[r * kStreams + st] = iv;
    const int64_t k = int64_t(st) * kEmbd + e;
    sycl::half* dst = ah + ((r / 8) * kh + k / 16) * 128 + (r % 8) * 16;
    sycl::half hv[16];
    for (int j = 0; j < 16; ++j) hv[j] = sycl::half(v[j] * iv * gamma[k + j]);
    reinterpret_cast<sycl::uint4*>(dst)[0] = reinterpret_cast<const sycl::uint4*>(hv)[0];
    reinterpret_cast<sycl::uint4*>(dst)[1] = reinterpret_cast<const sycl::uint4*>(hv)[1];
  });
}

// P2: lo = silu(down / 4) as fp16 tiles (K 256), inject = the next four columns / 4.
sycl::event pack_lo(sycl::queue& q, const float* down_out, int64_t rows, bool head, Scratch& s, float* inject) {
  sycl::half* ah = s.act_lo.h;
  const int64_t kh = kRank / 16;
  return q.parallel_for(sycl::range<2>(size_t(rows), size_t(kRank / 16)), [=](sycl::id<2> id) {
    const int64_t r = int64_t(id[0]);
    const int c = int(id[1]);
    sycl::half* dst = ah + ((r / 8) * kh + c) * 128 + (r % 8) * 16;
    const float* src = down_out + r * kDownPad + c * 16;
    for (int j = 0; j < 16; ++j) dst[j] = sycl::half(siluf(src[j] * 0.25f));
    if (c == 0 && !head)
      for (int j = 0; j < kStreams; ++j) inject[r * kStreams + j] = down_out[r * kDownPad + kRank + j] * 0.25f;
  });
}

// P3: mixed[r][i] = mean over s of xn[s][i] sigmoid(gate[r][s][i])
sycl::event gate_mean(sycl::queue& q, const float* x, const float* gamma, const float* inv, const float* gate, int64_t rows, float* mixed) {
  return q.parallel_for(sycl::range<2>(size_t(rows), size_t(kEmbd / 4)), [=](sycl::id<2> id) {
    const int64_t r = int64_t(id[0]);
    const int i = int(id[1]) * 4;
    sycl::float4 a(0.f);
    for (int s = 0; s < kStreams; ++s) {
      const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x + r * kDim + s * kEmbd + i);
      const sycl::float4 gm = *reinterpret_cast<const sycl::float4*>(gamma + s * kEmbd + i);
      const sycl::float4 gt = *reinterpret_cast<const sycl::float4*>(gate + r * kDim + s * kEmbd + i);
      const float iv = inv[r * kStreams + s];
      a += xv * iv * gm * sycl::float4(sigmoidf(gt.x()), sigmoidf(gt.y()), sigmoidf(gt.z()), sigmoidf(gt.w()));
    }
    *reinterpret_cast<sycl::float4*>(mixed + r * kEmbd + i) = a * 0.25f;
  });
}

}  // namespace

Mixer make_mixer(sycl::queue& q, const uint8_t* down_inject_q8_0, const uint8_t* up_q8_0, const float* gamma, bool head) {
  Mixer m;
  m.head = head;
  const int64_t rows_in = head ? kRank : kDownRows;
  const uint64_t rb_down = uint64_t(kDim / 32) * 34, rb_up = uint64_t(kRank / 32) * 34;
  std::vector<uint8_t> pad(size_t(kDownPad) * rb_down, 0);
  std::memcpy(pad.data(), down_inject_q8_0, size_t(rows_in) * rb_down);
  auto* raw = sycl::malloc_device<uint8_t>(pad.size() + size_t(kDim) * rb_up, q);
  auto* gam = sycl::malloc_device<float>(kDim, q);
  if (!raw || !gam) throw std::runtime_error("hc: out of device memory");
  q.memcpy(raw, pad.data(), pad.size());
  q.memcpy(raw + pad.size(), up_q8_0, size_t(kDim) * rb_up);
  q.memcpy(gam, gamma, size_t(kDim) * 4).wait();
  m.gamma = gam;
  m.down_inject = xmx::repack_format(q, {gguf::Type::Q8_0, kDim, kDownPad, raw, rb_down}, xmx::WeightFormat::Q8_0I);
  m.up = xmx::repack_format(q, {gguf::Type::Q8_0, kRank, kDim, raw + pad.size(), rb_up}, xmx::WeightFormat::Q8_0I);
  sycl::free(raw, q);
  return m;
}

void free_mixer(sycl::queue& q, Mixer& m) {
  xmx::free_weight(q, m.down_inject);
  xmx::free_weight(q, m.up);
  if (m.gamma) sycl::free(m.gamma, q);
  m.gamma = nullptr;
}

Scratch alloc_scratch(sycl::queue& q, int64_t max_rows, bool prefill) {
  Scratch s;
  s.max_rows = max_rows;
  s.part = sycl::malloc_device<float>(size_t(kSplits) * kRmax * (kNdown + 1), q);
  if (!s.part) throw std::runtime_error("hc: out of device memory");
  if (prefill) {
    auto act = [&](xmx::Activations& a, int64_t k) {
      a.k = k;
      a.capacity = (max_rows + 255) / 256 * 256 * k;
      a.h = sycl::malloc_device<sycl::half>(size_t(a.capacity), q);
      if (!a.h) throw std::runtime_error("hc: out of device memory");
    };
    act(s.act_x, kDim);
    act(s.act_lo, kRank);
    s.inv = sycl::malloc_device<float>(size_t(max_rows) * kStreams, q);
    s.down_out = sycl::malloc_device<float>(size_t(max_rows) * kDownPad, q);
    s.gate = sycl::malloc_device<float>(size_t(max_rows) * kDim, q);
    if (!s.inv || !s.down_out || !s.gate) throw std::runtime_error("hc: out of device memory");
  }
  return s;
}

void free_scratch(sycl::queue& q, Scratch& s) {
  for (void* p : {static_cast<void*>(s.part), static_cast<void*>(s.inv), static_cast<void*>(s.act_x.h), static_cast<void*>(s.act_lo.h),
                  static_cast<void*>(s.down_out), static_cast<void*>(s.gate)})
    if (p) sycl::free(p, q);
  s = Scratch{};
}

void mix(sycl::queue& q, const Mixer& m, const float* x_in, const Pre* pre, int64_t rows, Scratch& s, float* mixed, float* inject) {
  if (rows < 1 || rows > s.max_rows) throw std::runtime_error("hc: rows beyond the scratch");
  if (rows <= kDecodeRows) {
    for (int64_t r0 = 0; r0 < rows; r0 += kRmax) {
      const int r = int(std::min<int64_t>(kRmax, rows - r0));
      Pre p;
      if (pre) p = Pre{pre->block + r0 * kEmbd, pre->inject + r0 * kStreams, pre->x_out + r0 * kDim};
      const float* xi = x_in + r0 * kDim;
      float* mo = mixed + r0 * kEmbd;
      float* ij = inject ? inject + r0 * kStreams : nullptr;
      if (r == 1) mix_decode<1>(q, m, xi, pre ? &p : nullptr, r, s, mo, ij);
      else mix_decode<2>(q, m, xi, pre ? &p : nullptr, r, s, mo, ij);
    }
    return;
  }
  if (!s.gate) throw std::runtime_error("hc: scratch has no prefill buffers");
  note(pack_x(q, x_in, pre, m.gamma, rows, s));
  xmx::set_rows(s.act_x, rows, kDim, true);
  xmx::matmul(q, s.act_x, m.down_inject, s.down_out);
  xmx::set_rows(s.act_lo, rows, kRank, true);
  note(pack_lo(q, s.down_out, rows, m.head, s, inject));
  static const bool epi = !std::getenv("EKLOW_HC_EPI") || std::atoi(std::getenv("EKLOW_HC_EPI")) != 0;  // the up GEMM's epilogue (xmx::matmul_hcmix), else the gate in memory and gate_mean
  if (epi) {
    xmx::matmul_hcmix(q, s.act_lo, m.up, xmx::HcMixArgs{pre ? pre->x_out : x_in, s.inv, m.gamma, mixed});
    return;
  }
  xmx::matmul(q, s.act_lo, m.up, s.gate);
  note(gate_mean(q, pre ? pre->x_out : x_in, m.gamma, s.inv, s.gate, rows, mixed));
}

void combine(sycl::queue& q, const float* x, const float* block, const float* inject, int64_t rows, float* x_out) {
  // a flat range with work-groups of 256 (measured at 4,096 rows: 704 us for 302 MB, the traffic; the 2-D range it replaced took 731 us in the step: the same)
  constexpr int kPerRow = kEmbd / 4, kWg = 256;
  const size_t items = size_t(rows) * kStreams * kPerRow;
  note(q.parallel_for(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) {
    const size_t g = it.get_global_id(0);
    if (g >= items) return;
    const int64_t rs = int64_t(g / kPerRow);
    const int64_t r = rs / kStreams;
    const int i = int(g % kPerRow) * 4;
    const float w = 2.0f * sigmoidf(inject[rs]);
    const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x + rs * kEmbd + i);
    const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(block + r * kEmbd + i);
    *reinterpret_cast<sycl::float4*>(x_out + rs * kEmbd + i) = xv + b * w;
  }));
}

void expand(sycl::queue& q, const float* e, int64_t rows, float* x) {
  q.parallel_for(sycl::range<2>(size_t(rows) * kStreams, size_t(kEmbd / 4)), [=](sycl::id<2> id) {
    const int64_t rs = int64_t(id[0]);
    const int i = int(id[1]) * 4;
    *reinterpret_cast<sycl::float4*>(x + rs * kEmbd + i) = *reinterpret_cast<const sycl::float4*>(e + (rs / kStreams) * kEmbd + i);
  });
}

}  // namespace eklow::hc
