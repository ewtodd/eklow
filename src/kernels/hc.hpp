// Qwen 4's hyper-connections on the card: four residual streams of 2,048 (x: [rows][4][2048] fp32), a rank-256 mixer
// before the attention, before the FFN and at the output (qwen4exp.cpp build_hc_mix, build_hc_combine).
//
//   mix:      xn = rmsnorm(x[s]) * gamma[s]   (per stream, gamma [4][2048] as the file)
//             lo = silu(down(xn) / 4), inject = inject(xn) / 4, gate = up(lo)
//             mixed[i] = mean over s of xn[s][i] * sigmoid(gate[s][i])           -> the block's input
//   combine:  x[s] += block_out * 2 sigmoid(inject[s])
//
// The weights keep the file's Q8_0 values in the engine's own Q8_0I tile layout (kernels/xmx.hpp), so that one copy
// serves the decode kernels below and the GEMM of a prefill chunk. `down_inject` is the file's merged matrix (K = 8192,
// 256 rows of `down`, then 4 of `inject`; the output mixer has the 256 only) padded with zero rows to 384, `up` is
// [8192][256].
//
// Launches. One call, `mix`, runs a whole mix and the combine that precedes it:
//   decode (rows <= kDecodeRows): 2 kernels   (1: the partial dots of down_inject and the squares, 2: the sum of the
//                                              partials, silu, up, sigmoid gate, mean over the streams)
//   prefill (more rows):          4 launches  (pack the normed streams as fp16 tiles, the GEMM of down_inject, silu and
//                                              the inject, the GEMM of up with the gate and mean as its epilogue)
// With `pre` set the call first applies the previous block's combine, x_out = x_in + block * 2 sigmoid(inject_prev),
// reading x_in once and writing x_out (a different buffer from x_in), so a layer's combine costs no launch of its own.
// `combine` is the combine alone (the end of the trunk when the MTP head wants the stream, or a test).
// All of them only enqueue on an in-order queue.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

#include "kernels/xmx.hpp"

namespace eklow::hc {

// A measuring hook: when set, every kernel launched here appends its event (a prefill mix's two GEMMs are xmx's, logged there).
extern std::vector<sycl::event>* g_event_log;

// Decode mix, second kernel: the stream-parallel version (up_kernel4) when true; false keeps the first (for A/B runs).
extern bool g_up4;

constexpr int kStreams = 4, kEmbd = 2048, kDim = kStreams * kEmbd, kRank = 256;
constexpr int kDownRows = kRank + kStreams;  // the merged down|inject matrix
constexpr int kDownPad = 384;                // padded to what the fp16 GEMM takes (a multiple of 128)
constexpr int kDecodeRows = 16;              // rows the decode kernels take (in passes of 2); more go the prefill way
constexpr float kEps = 1e-6f;

struct Mixer {
  xmx::Weight down_inject;  // K 8192, N 384 (rows 0..255 down, 256..259 inject, zeros after); Q8_0I
  xmx::Weight up;           // K 256, N 8192; Q8_0I
  float* gamma = nullptr;   // [4][2048]
  bool head = false;        // the output mixer: no inject rows (and no inject output)
};

// From the file's bytes in host memory: `down_inject` ggml Q8_0 [260 rows][8192] (the head's `output_hc_down` is 256
// rows), `up` Q8_0 [8192 rows][256], `gamma` fp32 [8192]. Allocates on the card and waits.
Mixer make_mixer(sycl::queue& q, const uint8_t* down_inject_q8_0, const uint8_t* up_q8_0, const float* gamma, bool head);
void free_mixer(sycl::queue& q, Mixer& m);

// Buffers for up to `max_rows` rows. Decode needs only a few KiB; prefill (rows > kDecodeRows) needs about
// max_rows * (16 KiB fp16 tiles + 0.5 KiB + 1.5 KiB down output); `prefill` false allocates the decode part only.
struct Scratch {
  int64_t max_rows = 0;
  float* part = nullptr;  // decode: [kSplits][kRowsMax][kDownPad] partial dots; [kSplits][kRowsMax] squares follow
  float* inv = nullptr;   // prefill: [max_rows][4] 1/rms per stream
  xmx::Activations act_x, act_lo;  // prefill: fp16 tiles of xn (K 8192) and lo (K 256); only `h` is allocated
  float* down_out = nullptr;       // prefill: [max_rows][kDownPad]
};
Scratch alloc_scratch(sycl::queue& q, int64_t max_rows, bool prefill);
void free_scratch(sycl::queue& q, Scratch& s);

// What a mix reads from the previous block (null `pre` when x_in already holds the combined stream).
struct Pre {
  const float* block;   // [rows][2048] the block's output
  const float* inject;  // [rows][4] the previous mix's inject
  float* x_out;         // [rows][4][2048], not x_in
};

// mixed [rows][2048] (the block's input) and inject [rows][4] (null for the head). x is x_in, or pre->x_out when pre is set.
void mix(sycl::queue& q, const Mixer& m, const float* x_in, const Pre* pre, int64_t rows, Scratch& s, float* mixed, float* inject);

// x_out[r][s][:] = x[r][s][:] + block[r][:] * 2 sigmoid(inject[r][s]); x_out may be x.
void combine(sycl::queue& q, const float* x, const float* block, const float* inject, int64_t rows, float* x_out);

// The mix's up GEMM with its epilogue (prefill rows): mixed[r][i] = mean over streams s of x[r][s][i] inv[r][s] gamma[s][i] sigmoid(gate[r][s][i]),
// gate = up(lo) with `a` the fp16 tiles of lo (K 256); the gate is not written. x is the combined stream [rows][4][2048].
void up_mix(sycl::queue& q, const xmx::Activations& a, const xmx::Weight& up, const float* x, const float* gamma, const float* inv, float* mixed);

// The first layer's input: the embedding of each token repeated into the four streams, x[r][s][:] = e[r][:].
void expand(sycl::queue& q, const float* e, int64_t rows, float* x);

}  // namespace eklow::hc
