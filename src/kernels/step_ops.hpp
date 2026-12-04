// Small kernels of Qwen 4's serving engine (engine/engine_qwen4, engine/mtp_qwen4) that the shared ones (kernels/fast.hpp,
// kernels/xmx.hpp, kernels/moe.hpp) do not cover. They only enqueue, on an in-order queue.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace eklow::step {

// att[t * n + i] *= sigmoid(g[t * ld_g + i]), i < n.
void gate(sycl::queue& q, float* att, const float* g, int64_t ld_g, int64_t T, int64_t n);

// out[t * ld_out + j] = w[j] . x[t * ld_x + :] for fp32 w [n][k]: one sub-group per output (a work-group per output for few
// outputs over long rows).
void matmul_f32(sycl::queue& q, const float* w, int64_t n, int64_t k, const float* x, int64_t ld_x, int64_t T, float* out,
                int64_t ld_out);

// out[r][:] = x[idx[r]][:] for r < rows, n columns.
void gather_rows(sycl::queue& q, const float* x, const int32_t* idx, int64_t rows, int64_t n, float* out);

// The step's routing and expert inputs into host memory (USM host allocations), for the cold experts: ids and w
// [T][n_used], x [T][n_embd]. Returns the kernel's event (the host waits on it alone).
sycl::event pack_host(sycl::queue& q, const int32_t* ids, const float* w, const float* x, int64_t T, int64_t n_used, int64_t n_embd,
                      int32_t* hids, float* hw, float* hx);

}  // namespace eklow::step
