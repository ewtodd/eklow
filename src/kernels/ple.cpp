#include "kernels/ple.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace eklow::ple {

std::vector<sycl::event>* g_event_log = nullptr;

namespace {

inline void note(sycl::event e) {
  if (g_event_log) g_event_log->push_back(e);
}
inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float siluf(float x) { return x / (1.0f + sycl::exp(-x)); }
inline float h2f(uint32_t bits) { return float(sycl::bit_cast<sycl::half>(uint16_t(bits & 0xffff))); }

constexpr int kKeyN = kDim, kValN = kEmbd, kColGroups = (kKeyN + kValN) / 8, kKeyGroups = kKeyN / 8, kTiles = kInDim / 32;

// ---- key and value: a GEMV over F16 tiles --------------------------------------------------------------------------------
// A sub-group a column group of 8 (of key's 8192 then value's 2048), all of K = 2048. The F16 B operand's half-tile of 16 K
// x 8 columns is 256 bytes, element (k, n) at (k / 2) * 16 + n * 2 + k % 2: lane l holds k = 2 (l / 2), +1 of columns
// 4 (l % 2) ..+3. A batch of loads goes out together before its dots.
template <int R>
sycl::event gemv_kernel(sycl::queue& q, const xmx::Weight& wk, const xmx::Weight& wv, const float* emb, float* key, float* value, int rows) {
  constexpr int kWg = 64, kUn = R >= 4 ? 4 : 8;
  const uint8_t* tk = wk.tiles;
  const uint8_t* tv = wv.tiles;
  return q.submit([&](sycl::handler& h) {
  sycl::local_accessor<float, 1> xs(sycl::range<1>(R * kInDim), h);
  h.parallel_for(sycl::nd_range<1>(size_t(kColGroups / 4) * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const auto sg = it.get_sub_group();
    for (int i = int(it.get_local_id(0)); i < R * kInDim / 4; i += kWg) {
      const int r = i / (kInDim / 4);
      *reinterpret_cast<sycl::float4*>(&xs[i * 4]) = r < rows ? *reinterpret_cast<const sycl::float4*>(emb + size_t(i) * 4) : sycl::float4(0.f);
    }
    sycl::group_barrier(it.get_group());
    const int cg = int(it.get_group(0)) * 4 + int(sg.get_group_id()[0]);
    const int l = int(sg.get_local_id()[0]);
    const int kp = l >> 1, col4 = (l & 1) * 4;
    const bool isk = cg < kKeyGroups;
    const uint8_t* base = (isk ? tk + size_t(cg) * kTiles * 512 : tv + size_t(cg - kKeyGroups) * kTiles * 512) + l * 16;
    float acc[4][R];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[c][r] = 0;
    for (int b = 0; b < kTiles * 2 / kUn; ++b) {
      sycl::uint4 w[kUn];
#pragma unroll
      for (int u = 0; u < kUn; ++u) w[u] = *reinterpret_cast<const sycl::uint4*>(base + size_t((b * kUn + u) * 256));
#pragma unroll
      for (int u = 0; u < kUn; ++u) {
        const int k = (b * kUn + u) * 16 + 2 * kp;  // tile (i / 2), half (i % 2): 32 (i / 2) + 16 (i % 2) = 16 i
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const sycl::float2 x = *reinterpret_cast<const sycl::float2*>(&xs[r * kInDim + k]);
          const uint32_t d[4] = {w[u].x(), w[u].y(), w[u].z(), w[u].w()};
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[c][r] += h2f(d[c]) * x.x() + h2f(d[c] >> 16) * x.y();
        }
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
        if (l < 2) {
          if (isk) key[size_t(r) * kKeyN + cg * 8 + col4 + c] = v;
          else value[size_t(r) * kValN + (cg - kKeyGroups) * 8 + col4 + c] = v;
        }
      }
    }
  });
  });
}

// ---- norms and the gate: a work-group a (row, stream) -------------------------------------------------------------------
sycl::event gate_kernel(sycl::queue& q, const float* key, const float* value, const float* x, const float* nk, const float* nq,
                        const float* nc, float* normed, float* gate, int64_t rows) {
  constexpr int kWg = 256, kPer = kEmbd / kWg;
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * kStreams * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t r = int64_t(it.get_group(0)) / kStreams;
    const int s = int(it.get_group(0)) % kStreams, lid = int(it.get_local_id(0));
    const auto grp = it.get_group();
    float kv[kPer], xv[kPer], vv[kPer];
    float ssk = 0, ssx = 0, ssv = 0;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int i = lid + j * kWg;
      kv[j] = key[r * kKeyN + s * kEmbd + i];
      xv[j] = x[r * kDim + s * kEmbd + i];
      vv[j] = value[r * kValN + i];
      ssk += kv[j] * kv[j];
      ssx += xv[j] * xv[j];
      ssv += vv[j] * vv[j];
    }
    ssk = sycl::reduce_over_group(grp, ssk, sycl::plus<float>());
    ssx = sycl::reduce_over_group(grp, ssx, sycl::plus<float>());
    ssv = sycl::reduce_over_group(grp, ssv, sycl::plus<float>());
    const float ik = sycl::rsqrt(ssk / float(kEmbd) + kEps), ix = sycl::rsqrt(ssx / float(kEmbd) + kEps);
    float dot = 0;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int i = lid + j * kWg;
      dot += (kv[j] * ik * nk[s * kEmbd + i]) * (xv[j] * ix * nq[s * kEmbd + i]);
    }
    dot = sycl::reduce_over_group(grp, dot, sycl::plus<float>());
    const float sc = dot * (1.0f / sycl::sqrt(float(kEmbd)));
    const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(sc), 1e-6f));
    const float sgn = sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f);
    const float g = sigmoidf(sgn * mag);
    const float ic = sycl::rsqrt(g * g * ssv / float(kEmbd) + kEps);
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int i = lid + j * kWg;
      normed[r * kDim + s * kEmbd + i] = vv[j] * g * ic * nc[s * kEmbd + i];
    }
    if (lid == 0) gate[r * kStreams + s] = g;
  });
}

// ---- the conv, the residual and the next history ---------------------------------------------------------------------------
// Row t < rows: x += gated + silu(conv). Row rows + j (j < 9): history row j of the next state.
sycl::event conv_kernel(sycl::queue& q, const float* normed, const float* hist, float* hist_next, const float* value, const float* gate,
                        const float* w, float* x, int64_t rows) {
  return q.parallel_for(sycl::range<2>(size_t(rows + kHist), size_t(kDim / 4)), [=](sycl::id<2> id) {
    const int64_t t = int64_t(id[0]);
    const int c = int(id[1]) * 4;
    if (t >= rows) {
      const int j = int(t - rows);
      const sycl::float4 v = j + rows < kHist ? *reinterpret_cast<const sycl::float4*>(hist + int64_t(j + rows) * kDim + c)
                                              : *reinterpret_cast<const sycl::float4*>(normed + (j + rows - kHist) * kDim + c);
      *reinterpret_cast<sycl::float4*>(hist_next + int64_t(j) * kDim + c) = v;
      return;
    }
    sycl::float4 acc(0.f);
    for (int k = 0; k < kKernel; ++k) {
      const int64_t src = t - (kKernel - 1 - k) * kDil;
      const sycl::float4 v = src >= 0 ? *reinterpret_cast<const sycl::float4*>(normed + src * kDim + c)
                                      : *reinterpret_cast<const sycl::float4*>(hist + (kHist + src) * kDim + c);
      const sycl::float4 wk(w[(c + 0) * kKernel + k], w[(c + 1) * kKernel + k], w[(c + 2) * kKernel + k], w[(c + 3) * kKernel + k]);
      const sycl::float4 term = v * wk;
      acc = k == 0 ? term : acc + term;
    }
    const int s = c / kEmbd, i = c % kEmbd;
    const float g = gate[t * kStreams + s];
    const sycl::float4 val = *reinterpret_cast<const sycl::float4*>(value + t * kValN + i);
    const sycl::float4 gated = val * g;
    const sycl::float4 conv(siluf(acc.x()), siluf(acc.y()), siluf(acc.z()), siluf(acc.w()));
    sycl::float4* xp = reinterpret_cast<sycl::float4*>(x + t * kDim + c);
    *xp = *xp + (gated + conv);
  });
}

}  // namespace

Weights make_weights(sycl::queue& q, const uint8_t* key_bf16, const uint8_t* value_bf16, const float* norm_key, const float* norm_query,
                     const float* norm_conv, const uint8_t* conv1d_f16) {
  Weights w;
  const size_t kb = size_t(kKeyN) * kInDim * 2, vb = size_t(kValN) * kInDim * 2;
  auto* raw = sycl::malloc_device<uint8_t>(kb, q);
  if (!raw) throw std::runtime_error("ple: out of device memory");
  q.memcpy(raw, key_bf16, kb).wait();
  w.key = xmx::repack(q, {gguf::Type::BF16, kInDim, kKeyN, raw, uint64_t(kInDim) * 2});
  sycl::free(raw, q);
  raw = sycl::malloc_device<uint8_t>(vb, q);
  if (!raw) throw std::runtime_error("ple: out of device memory");
  q.memcpy(raw, value_bf16, vb).wait();
  w.value = xmx::repack(q, {gguf::Type::BF16, kInDim, kValN, raw, uint64_t(kInDim) * 2});
  sycl::free(raw, q);
  auto up = [&](const float* p) {
    auto* d = sycl::malloc_device<float>(kDim, q);
    if (!d) throw std::runtime_error("ple: out of device memory");
    q.memcpy(d, p, kDim * 4).wait();
    return d;
  };
  w.norm_key = up(norm_key);
  w.norm_query = up(norm_query);
  w.norm_conv = up(norm_conv);
  std::vector<float> cw(size_t(kDim) * kKernel);
  for (size_t i = 0; i < cw.size(); ++i) {
    uint16_t b;
    std::memcpy(&b, conv1d_f16 + 2 * i, 2);
    sycl::half h = sycl::bit_cast<sycl::half>(b);
    cw[i] = float(h);
  }
  w.conv1d = sycl::malloc_device<float>(cw.size(), q);
  q.memcpy(w.conv1d, cw.data(), cw.size() * 4).wait();
  return w;
}

void free_weights(sycl::queue& q, Weights& w) {
  xmx::free_weight(q, w.key);
  xmx::free_weight(q, w.value);
  for (float* p : {w.norm_key, w.norm_query, w.norm_conv, w.conv1d})
    if (p) sycl::free(p, q);
  w = Weights{};
}

State make_state(sycl::queue& q) {
  State s;
  for (auto& b : s.buf) {
    b = sycl::malloc_device<float>(size_t(kHist) * kDim, q);
    if (!b) throw std::runtime_error("ple: out of device memory");
  }
  reset_state(q, s);
  return s;
}
void reset_state(sycl::queue& q, State& s) {
  s.cur = 0;
  for (auto b : s.buf) q.memset(b, 0, size_t(kHist) * kDim * 4);
  q.wait();
}
void free_state(sycl::queue& q, State& s) {
  for (auto& b : s.buf)
    if (b) sycl::free(b, q);
  s = State{};
}

Scratch alloc_scratch(sycl::queue& q, int64_t max_rows) {
  Scratch s;
  s.max_rows = max_rows;
  s.key = sycl::malloc_device<float>(size_t(max_rows) * kKeyN, q);
  s.value = sycl::malloc_device<float>(size_t(max_rows) * kValN, q);
  s.normed = sycl::malloc_device<float>(size_t(max_rows) * kDim, q);
  s.gate = sycl::malloc_device<float>(size_t(max_rows) * kStreams, q);
  s.act.k = kInDim;
  s.act.capacity = (max_rows + 255) / 256 * 256 * kInDim;
  s.act.h = sycl::malloc_device<sycl::half>(size_t(s.act.capacity), q);
  if (!s.key || !s.value || !s.normed || !s.gate || !s.act.h) throw std::runtime_error("ple: out of device memory");
  return s;
}
void free_scratch(sycl::queue& q, Scratch& s) {
  for (void* p : {static_cast<void*>(s.key), static_cast<void*>(s.value), static_cast<void*>(s.normed), static_cast<void*>(s.gate),
                  static_cast<void*>(s.act.h)})
    if (p) sycl::free(p, q);
  s = Scratch{};
}

void forward(sycl::queue& q, const Weights& w, State& st, const float* emb, float* x, int64_t rows, Scratch& s) {
  if (rows < 1 || rows > s.max_rows) throw std::runtime_error("ple: rows beyond the scratch");
  if (rows <= kGemvRows) {
    for (int64_t r0 = 0; r0 < rows; r0 += 4) {
      const int r = int(std::min<int64_t>(4, rows - r0));
      const float* e = emb + r0 * kInDim;
      float* k = s.key + r0 * kKeyN;
      float* v = s.value + r0 * kValN;
      if (r == 1) note(gemv_kernel<1>(q, w.key, w.value, e, k, v, r));
      else if (r == 2) note(gemv_kernel<2>(q, w.key, w.value, e, k, v, r));
      else note(gemv_kernel<4>(q, w.key, w.value, e, k, v, r));
    }
  } else {
    xmx::quantize(q, emb, rows, s.act, true);
    xmx::matmul(q, s.act, w.key, s.key);
    xmx::matmul(q, s.act, w.value, s.value);
  }
  note(gate_kernel(q, s.key, s.value, x, w.norm_key, w.norm_query, w.norm_conv, s.normed, s.gate, rows));
  note(conv_kernel(q, s.normed, st.buf[st.cur], st.buf[st.cur ^ 1], s.value, s.gate, w.conv1d, x, rows));
  st.cur ^= 1;
}

}  // namespace eklow::ple
