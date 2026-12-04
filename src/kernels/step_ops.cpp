#include "kernels/step_ops.hpp"

namespace eklow::step {

void gate(sycl::queue& q, float* att, const float* g, int64_t ld_g, int64_t T, int64_t n) {
  q.parallel_for(sycl::range<2>(size_t(T), size_t(n)), [=](sycl::id<2> id) {
    const int64_t t = int64_t(id[0]), i = int64_t(id[1]);
    att[t * n + i] *= 1.0f / (1.0f + sycl::exp(-g[t * ld_g + i]));
  });
}

void matmul_f32(sycl::queue& q, const float* w, int64_t n, int64_t k, const float* x, int64_t ld_x, int64_t T, float* out,
                int64_t ld_out) {
  // Few outputs over long rows (the controllers' 4,608-wide down projection, the router, the sinks, the dynamic taps at a
  // decode step): a sub-group an output left the card nearly idle while each walked its row 16 floats at a time (80-180 us
  // a call). A work-group an output splits the row 256 ways and reduces once.
  if (k >= 1024 && T * n <= 8192) {
    constexpr int kWgRow = 256;
    q.parallel_for(sycl::nd_range<1>(size_t(T * n * kWgRow), kWgRow), [=](sycl::nd_item<1> it) {
      const int64_t o = int64_t(it.get_group(0)), t = o / n, j = o % n;
      const int lid = int(it.get_local_id(0));
      const float* wr = w + j * k;
      const float* xr = x + t * ld_x;
      float acc = 0;
      for (int64_t i = lid; i < k; i += kWgRow) acc += wr[i] * xr[i];
      acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
      if (lid == 0) out[t * ld_out + j] = acc;
    });
    return;
  }
  constexpr int kSg = 16, kWg = 128;
  const int64_t outs = T * n, groups = (outs * kSg + kWg - 1) / kWg;
  q.parallel_for(sycl::nd_range<1>(size_t(groups * kWg), kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
    const int64_t o = int64_t(it.get_global_id(0)) / kSg;
    const int lane = int(it.get_sub_group().get_local_id()[0]);
    const bool live = o < outs;
    const int64_t t = live ? o / n : 0, j = live ? o % n : 0;
    float acc = 0;
    if (live)
      for (int64_t i = lane; i < k; i += kSg) acc += w[j * k + i] * x[t * ld_x + i];
    acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
    if (live && lane == 0) out[t * ld_out + j] = acc;
  });
}

void gather_rows(sycl::queue& q, const float* x, const int32_t* idx, int64_t rows, int64_t n, float* out) {
  q.parallel_for(sycl::range<2>(size_t(rows), size_t(n)), [=](sycl::id<2> id) {
    out[int64_t(id[0]) * n + int64_t(id[1])] = x[int64_t(idx[id[0]]) * n + int64_t(id[1])];
  });
}

sycl::event pack_host(sycl::queue& q, const int32_t* ids, const float* w, const float* x, int64_t T, int64_t n_used, int64_t n_embd,
                      int32_t* hids, float* hw, float* hx) {
  return q.parallel_for(sycl::range<2>(size_t(T), size_t(n_embd)), [=](sycl::id<2> id) {
    const int64_t t = int64_t(id[0]), e = int64_t(id[1]);
    hx[t * n_embd + e] = x[t * n_embd + e];
    if (e < n_used) {
      hids[t * n_used + e] = ids[t * n_used + e];
      hw[t * n_used + e] = w[t * n_used + e];
    }
  });
}

}  // namespace eklow::step
