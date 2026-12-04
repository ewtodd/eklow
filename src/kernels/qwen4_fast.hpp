// Qwen 4 35B-A3B's own small serving kernels (engine/engine_qwen4), beside the shared ones (kernels/fast.hpp), the matmuls
// (kernels/xmx.hpp), the experts (kernels/moe.hpp) and the DeltaNet layers (kernels/gdn.hpp). They only enqueue, on an in-order queue.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace eklow::qwen4 {

// The router, per token, as llama.cpp's build_moe_ffn: softmax of logits[t][n_expert], the n_used most probable experts
// (descending probability, ties to the lowest id), their probabilities divided by their sum (floored at the smallest normal fp16,
// 2^-14). ids[t][n_used] int32 and weights[t][n_used] fp32. One sub-group a token; n_expert a multiple of 32, at most 256.
void route(sycl::queue& q, const float* logits, int64_t n_tok, int64_t n_expert, int64_t n_used, int32_t* ids, float* weights);

// route() and the cold path's host copies in one launch (the engine's pack_host: ids, weights and the token's input row x [t][n_embd] into pinned host
// memory): the first n_tok work-groups route (writing ids and weights to the card's arrays and the host's), the rest copy x. Returns the event the host
// waits on.
sycl::event route_pack(sycl::queue& q, const float* logits, int64_t n_tok, int64_t n_expert, int64_t n_used, int32_t* ids, float* weights, const float* x,
                       int64_t n_embd, int32_t* hids, float* hw, float* hx);

// The router matmul, the routing and the cold path's host copies in ONE launch (qwen4/opt-decode): a work-group a logit (fp32 weight row [n_expert][k] against up to 16
// token rows x [n_tok][k]), a counter in device memory (zeroed once, left zero) that the last group to finish reads to route every token, and copy groups as route_pack's.
// `logits` [n_tok][n_expert] are kept. Returns the event the host waits on.
sycl::event router_pack(sycl::queue& q, const float* w, const float* x, int64_t n_tok, int64_t n_expert, int64_t k, int64_t n_used, float* logits, int32_t* ids,
                        float* weights, int32_t* hids, float* hw, float* hx, int32_t* counter);

// x[t][s][:] = e[t][:] for the hc streams s < n_stream (the embedding, repeated into the residual streams).
void replicate_streams(sycl::queue& q, const float* e, int64_t n_tok, int64_t n_embd, int64_t n_stream, float* x);

// f[t][:] = moe[t][:] + sigmoid(gate[t]) * shared[t][:] (llama.cpp's shared expert under its one-row gate); with `gated` given the
// product alone also goes to it (dump: ffn_shexp_gated).
void add_gated(sycl::queue& q, const float* moe, const float* shared, const float* gate, int64_t n_tok, int64_t n_embd, float* f,
               float* gated = nullptr);

// out[r][:] = x[r * ld + :] for the first n columns of rows of ld (a view as a copy).
void copy_cols(sycl::queue& q, const float* x, int64_t ld, int64_t rows, int64_t n, float* out);

}  // namespace eklow::qwen4
