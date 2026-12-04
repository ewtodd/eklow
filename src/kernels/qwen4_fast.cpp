#include "kernels/qwen4_fast.hpp"

#include <stdexcept>

namespace eklow::qwen4 {

void route(sycl::queue& q, const float* logits, int64_t n_tok, int64_t n_expert, int64_t n_used, int32_t* ids, float* weights) {
  constexpr int kLanes = 32;
  if (n_expert % kLanes || n_expert / kLanes > 8) throw std::runtime_error("qwen4::route: unsupported expert count");
  if (n_used > 16) throw std::runtime_error("qwen4::route: more than 16 experts used");
  const int32_t NE = int32_t(n_expert), NU = int32_t(n_used);
  // Lane l holds experts l, l + 32, ...: every reduction is a shuffle. (From the removed Qwen3.6 engine's moe_route.)
  q.parallel_for(sycl::nd_range<1>(size_t(n_tok * kLanes), kLanes), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kLanes)]] {
    const int32_t t = int32_t(it.get_group(0)), l = int32_t(it.get_local_id(0));
    auto sg = it.get_sub_group();
    const float* lg = logits + int64_t(t) * NE;
    float p[8];
    float mx = -1e30f;
    for (int i = 0; i < 8; ++i) {
      p[i] = i * kLanes < NE ? lg[i * kLanes + l] : -1e30f;
      mx = sycl::fmax(mx, p[i]);
    }
    mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
    float sum = 0;
    for (int i = 0; i < 8; ++i) {
      p[i] = i * kLanes < NE ? sycl::exp(p[i] - mx) : 0.0f;
      sum += p[i];
    }
    sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
    for (int i = 0; i < 8; ++i) p[i] /= sum;
    float wsum = 0, wsel[16];
    int32_t sel[16];
    uint32_t taken = 0;  // bit i: this lane's expert i * 32 + l is chosen
    for (int j = 0; j < NU; ++j) {
      float best = -1.0f;
      int32_t bi = 0;
      for (int i = 0; i < 8; ++i)
        if (i * kLanes < NE && !(taken >> i & 1) && p[i] > best) best = p[i], bi = i * kLanes + l;
      const float gbest = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
      const int32_t gi = sycl::reduce_over_group(sg, best == gbest ? bi : 0x7fffffff, sycl::minimum<int32_t>());
      if (gi % kLanes == l) taken |= 1u << (gi / kLanes);
      sel[j] = gi;
      wsel[j] = gbest;
      wsum += gbest;
    }
    const float denom = sycl::fmax(wsum, 6.103515625e-5f);
    if (l < NU) {
      ids[t * NU + l] = sel[l];
      weights[t * NU + l] = wsel[l] / denom;
    }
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
