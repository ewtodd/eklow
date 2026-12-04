#include "kernels/qwen4_fast.hpp"

#include <stdexcept>

namespace eklow::qwen4 {

namespace {

constexpr int kLanes = 32;

// A value another work-group of the same launch has just written (after its release fence and the counter): read with an atomic load, not through a cache line
// this group might hold.
inline float load_fresh(const float* p) {
  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> a(*const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(p)));
  return sycl::bit_cast<float>(a.load());
}

// One token's routing by one sub-group of 32 lanes: lane l holds experts l, l + 32, ..., every reduction is a shuffle (from the removed Qwen3.6
// engine's moe_route). The selection loop is unrolled to 16 with the chosen (id, weight) kept in registers, and lane l takes its own by compare, so
// that nothing is indexed at run time (private memory). Writes ids and weights, and the same to the host copies when given.
inline void route_token(sycl::sub_group sg, int32_t t, int32_t l, const float* logits, int32_t NE, int32_t NU, int32_t* ids, float* weights, int32_t* hids,
                        float* hw, bool fresh = false) {
  const float* lg = logits + int64_t(t) * NE;
  float p[8];
  float mx = -1e30f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    p[i] = i * kLanes < NE ? (fresh ? load_fresh(lg + i * kLanes + l) : lg[i * kLanes + l]) : -1e30f;
    mx = sycl::fmax(mx, p[i]);
  }
  mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    p[i] = i * kLanes < NE ? sycl::exp(p[i] - mx) : 0.0f;
    sum += p[i];
  }
  sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
#pragma unroll
  for (int i = 0; i < 8; ++i) p[i] /= sum;
  float wsum = 0, my_w = 0;
  int32_t my_id = 0;
  uint32_t taken = 0;  // bit i: this lane's expert i * 32 + l is chosen
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (j < NU) {
      float best = -1.0f;
      int32_t bi = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i * kLanes < NE && !(taken >> i & 1) && p[i] > best) best = p[i], bi = i * kLanes + l;
      const float gbest = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
      const int32_t gi = sycl::reduce_over_group(sg, best == gbest ? bi : 0x7fffffff, sycl::minimum<int32_t>());
      if (gi % kLanes == l) taken |= 1u << (gi / kLanes);
      if (l == j) my_id = gi, my_w = gbest;
      wsum += gbest;
    }
  }
  const float denom = sycl::fmax(wsum, 6.103515625e-5f);
  if (l < NU) {
    ids[t * NU + l] = my_id;
    weights[t * NU + l] = my_w / denom;
    if (hids) hids[t * NU + l] = my_id, hw[t * NU + l] = my_w / denom;
  }
}

}  // namespace

void route(sycl::queue& q, const float* logits, int64_t n_tok, int64_t n_expert, int64_t n_used, int32_t* ids, float* weights) {
  if (n_expert % kLanes || n_expert / kLanes > 8) throw std::runtime_error("qwen4::route: unsupported expert count");
  if (n_used > 16) throw std::runtime_error("qwen4::route: more than 16 experts used");
  const int32_t NE = int32_t(n_expert), NU = int32_t(n_used);
  q.parallel_for(sycl::nd_range<1>(size_t(n_tok * kLanes), kLanes), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kLanes)]] {
    route_token(it.get_sub_group(), int32_t(it.get_group(0)), int32_t(it.get_local_id(0)), logits, NE, NU, ids, weights, nullptr, nullptr);
  });
}

sycl::event route_pack(sycl::queue& q, const float* logits, int64_t n_tok, int64_t n_expert, int64_t n_used, int32_t* ids, float* weights, const float* x,
                       int64_t n_embd, int32_t* hids, float* hw, float* hx) {
  constexpr int kPerGroup = 256;  // a copy group moves 256 floats, 8 a lane
  if (n_expert % kLanes || n_expert / kLanes > 8) throw std::runtime_error("qwen4::route_pack: unsupported expert count");
  if (n_used > 16 || n_embd % kPerGroup) throw std::runtime_error("qwen4::route_pack: unsupported shape");
  const int32_t NE = int32_t(n_expert), NU = int32_t(n_used);
  const int64_t copies = n_tok * (n_embd / kPerGroup);
  return q.parallel_for(sycl::nd_range<1>(size_t(n_tok + copies) * kLanes, kLanes), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kLanes)]] {
    const int64_t g = int64_t(it.get_group(0));
    const int32_t l = int32_t(it.get_local_id(0));
    if (g < n_tok) {
      route_token(it.get_sub_group(), int32_t(g), l, logits, NE, NU, ids, weights, hids, hw);
    } else {
      const int64_t c = g - n_tok;
      const float* src = x + c * kPerGroup + l * 8;
      float* dst = hx + c * kPerGroup + l * 8;
      *reinterpret_cast<sycl::float4*>(dst) = *reinterpret_cast<const sycl::float4*>(src);
      *reinterpret_cast<sycl::float4*>(dst + 4) = *reinterpret_cast<const sycl::float4*>(src + 4);
    }
  });
}

sycl::event router_pack(sycl::queue& q, const float* w, const float* x, int64_t n_tok, int64_t n_expert, int64_t k, int64_t n_used, float* logits, int32_t* ids,
                        float* weights, int32_t* hids, float* hw, float* hx, int32_t* counter) {
  constexpr int kPerGroup = 256;
  if (n_expert % kLanes || n_expert / kLanes > 8 || n_used > 16 || k % 128 || k % kPerGroup || n_tok > 16) throw std::runtime_error("qwen4::router_pack: unsupported shape");
  const int32_t NE = int32_t(n_expert), NU = int32_t(n_used), NT = int32_t(n_tok), K = int32_t(k);
  const int64_t copies = n_tok * (k / kPerGroup);
  return q.parallel_for(sycl::nd_range<1>(size_t(n_expert + copies) * kLanes, kLanes), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kLanes)]] {
    const int64_t g = int64_t(it.get_group(0));
    const int32_t l = int32_t(it.get_local_id(0));
    auto sg = it.get_sub_group();
    if (g >= NE) {  // the cold path's copy of the input rows
      const int64_t c = g - NE;
      const float* src = x + c * kPerGroup + l * 8;
      float* dst = hx + c * kPerGroup + l * 8;
      *reinterpret_cast<sycl::float4*>(dst) = *reinterpret_cast<const sycl::float4*>(src);
      *reinterpret_cast<sycl::float4*>(dst + 4) = *reinterpret_cast<const sycl::float4*>(src + 4);
      return;
    }
    // logit g of every token: this group reads the weight row once, a lane a strided float4 of it
    const float* wr = w + int64_t(g) * K;
    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0;
    for (int i = l * 4; i < K; i += kLanes * 4) {
      const sycl::float4 wv = *reinterpret_cast<const sycl::float4*>(wr + i);
#pragma unroll
      for (int t = 0; t < 16; ++t)
        if (t < NT) {
          const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x + int64_t(t) * K + i);
          acc[t] += wv.x() * xv.x() + wv.y() * xv.y() + wv.z() * xv.z() + wv.w() * xv.w();
        }
    }
#pragma unroll
    for (int t = 0; t < 16; ++t)
      if (t < NT) {
        const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l == 0) {
          sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> a(
              *reinterpret_cast<uint32_t*>(logits + int64_t(t) * NE + g));
          a.store(sycl::bit_cast<uint32_t>(v));
        }
      }
    // the last group to finish routes every token (the logits it reads were stored before the others' counter increments)
    int32_t last = 0;
    if (l == 0) {
      sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
      sycl::atomic_ref<int32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device, sycl::access::address_space::global_space> cnt(*counter);
      last = cnt.fetch_add(1) == NE - 1 ? 1 : 0;
    }
    last = sycl::group_broadcast(sg, last, 0);
    if (!last) return;
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    if (l == 0) {
      sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> cnt(*counter);
      cnt.store(0);
    }
    for (int32_t t = 0; t < NT; ++t) route_token(sg, t, l, logits, NE, NU, ids, weights, hids, hw, true);
  });
}

void replicate_streams(sycl::queue& q, const float* e, int64_t n_tok, int64_t n_embd, int64_t n_stream, float* x) {
  q.parallel_for(sycl::range<2>(size_t(n_tok * n_stream), size_t(n_embd)), [=](sycl::id<2> id) {
    const int64_t r = int64_t(id[0]), c = int64_t(id[1]);
    x[r * n_embd + c] = e[(r / n_stream) * n_embd + c];
  });
}

void add_gated(sycl::queue& q, const float* moe, const float* shared, const float* gate, int64_t n_tok, int64_t n_embd, float* f, float* gated) {
  q.parallel_for(sycl::range<2>(size_t(n_tok), size_t(n_embd)), [=](sycl::id<2> id) {
    const int64_t t = int64_t(id[0]), c = int64_t(id[1]);
    const float g = shared[t * n_embd + c] * (1.0f / (1.0f + sycl::exp(-gate[t])));
    if (gated) gated[t * n_embd + c] = g;
    f[t * n_embd + c] = moe[t * n_embd + c] + g;
  });
}

void copy_cols(sycl::queue& q, const float* x, int64_t ld, int64_t rows, int64_t n, float* out) {
  q.parallel_for(sycl::range<2>(size_t(rows), size_t(n)), [=](sycl::id<2> id) { out[int64_t(id[0]) * n + int64_t(id[1])] = x[int64_t(id[0]) * ld + int64_t(id[1])]; });
}

}  // namespace eklow::qwen4
