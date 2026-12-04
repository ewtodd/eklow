// Qwen 4's n-gram embedding on the card (qwen4exp.cpp build_ple), run once, at the start of layer 1 (`ple.layers`):
//   key   = emb Wk          [rows][8192]   (emb [rows][2048]: the 16 decoded table rows of the token, src/model/ple.hpp)
//   value = emb Wv          [rows][2048]
//   keyn  = rmsnorm per stream (4 x 2048) * norm_key;  query = the same of the residual x * norm_query
//   gate[s] = sigmoid(sgn(d) sqrt(max(|d|, 1e-6)))  with d = (keyn[s] . query[s]) / sqrt(2048)
//   gated[s] = value * gate[s];  normed = rmsnorm per stream(gated) * norm_conv
//   conv[t][c] = silu(sum_k w[c][k] normed[t - (3 - k) 3][c])   (depthwise, causal, dilation 3, zeros before the sequence)
//   x[s] += gated[s] + conv                                                   (x [rows][4][2048], in place)
// The conv reads the 9 normed rows before the chunk: that history (9 x 8192 fp32 = 288 KiB) is the sequence's state, in
// State, and is part of what a snapshot or a rollback of the sequence must keep.
//
// Launches: rows <= kGemvRows: key/value GEMV, norms and gate, conv and residual (3); more rows: the same with the fp16 GEMMs
// of kernels/xmx.hpp in place of the GEMV (the activations quantized to fp16 first: 5). Only enqueues, in-order queue.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

#include "kernels/xmx.hpp"

namespace eklow::ple {

constexpr int kStreams = 4, kEmbd = 2048, kDim = kStreams * kEmbd, kInDim = 2048, kKernel = 4, kDil = 3, kHist = (kKernel - 1) * kDil;
constexpr int kGemvRows = 8;
constexpr float kEps = 1e-6f;

struct Weights {
  xmx::Weight key;    // F16 tiles, K 2048, N 8192 (from the file's BF16)
  xmx::Weight value;  // K 2048, N 2048
  float *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr;  // [8192] each, as the file
  float* conv1d = nullptr;                                                   // [8192][4] fp32 (the file's F16)
};
// From the file's bytes in host memory: key/value BF16 [N rows][2048], the norms F32 [8192], conv1d F16 [8192][4].
Weights make_weights(sycl::queue& q, const uint8_t* key_bf16, const uint8_t* value_bf16, const float* norm_key, const float* norm_query,
                     const float* norm_conv, const uint8_t* conv1d_f16);
void free_weights(sycl::queue& q, Weights& w);

// A sequence's conv history, oldest row first; two buffers, as a call writes the next state beside the current.
struct State {
  float* buf[2] = {nullptr, nullptr};
  int cur = 0;
  float* hist() const { return buf[cur]; }  // [kHist][8192]: what the next call reads
};
State make_state(sycl::queue& q);  // zeroed: a new sequence
void reset_state(sycl::queue& q, State& s);
void free_state(sycl::queue& q, State& s);

struct Scratch {
  int64_t max_rows = 0;
  float *key = nullptr, *value = nullptr, *normed = nullptr, *gate = nullptr;  // [rows][8192], [rows][2048], [rows][8192], [rows][4]
  xmx::Activations act;                                                         // fp16 emb tiles for the GEMMs (only `h`)
};
Scratch alloc_scratch(sycl::queue& q, int64_t max_rows);
void free_scratch(sycl::queue& q, Scratch& s);

// x [rows][4][2048] += the n-gram embedding's contribution; emb [rows][2048] fp32. Advances `st` (the history after this chunk).
void forward(sycl::queue& q, const Weights& w, State& st, const float* emb, float* x, int64_t rows, Scratch& s);

// A measuring hook as hc's.
extern std::vector<sycl::event>* g_event_log;

}  // namespace eklow::ple
