// eklow-decode-bench: the one-row kernels of Qwen 4's decode on the card, alone and back to back (qwen4/opt-decode).
//   eklow-decode-bench gemv   Q8_0 matrices of the decode shapes at several thread targets (xmx::fmt::detail::g_gemv_threads1)
//   eklow-decode-bench hc     the hyper-connection mix (with and without the folded combine)
// Times are host-timed batches of N dependent launches (an in-order queue), so a launch's gap is in them, as in the engine.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/hc.hpp"
#include "kernels/xmx.hpp"
#include "kernels/xmx_fmt_gemv.hpp"
#include "rt/device.hpp"

using namespace eklow;

namespace {

template <class F>
double us_per(sycl::queue& q, int n, F&& f) {
  for (int i = 0; i < 5; ++i) f();
  q.wait();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) f();
  q.wait();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
}

void bench_gemv(sycl::queue& q) {
  struct Shape {
    const char* name;
    int64_t k, n;
  };
  const Shape shapes[] = {{"qkvz 2048->12288", 2048, 12288}, {"ssm_out 4096->2048", 4096, 2048}, {"attn qkv 2048->9216", 2048, 9216},
                          {"attn o 4096->2048", 4096, 2048}, {"shexp gate|up 2048->1024", 2048, 1024}, {"shexp down 512->2048", 512, 2048},
                          {"head 2048->248320", 2048, 248320}};
  const int64_t targets[] = {0, 2048, 4096, 8192, 16384, 32768, 65536};
  std::mt19937 rng(1);
  for (const Shape& s : shapes) {
    const uint64_t rb = uint64_t(s.k / 32) * 34;
    std::vector<uint8_t> host(rb * size_t(s.n));
    for (auto& b : host) b = uint8_t(rng());
    // sane fp16 scales (the first two bytes of every 34-byte block)
    for (size_t o = 0; o < host.size(); o += 34) host[o] = 0x00, host[o + 1] = 0x20;
    auto* raw = sycl::malloc_device<uint8_t>(host.size(), q);
    q.memcpy(raw, host.data(), host.size()).wait();
    // copies of the matrix totalling over 96 MB, used in turn: the card's L2 (16 MB) holds none of them, as in the engine (a layer's weights are read once a token)
    const int copies = std::max<int>(1, int((96u << 20) / host.size()) + 1);
    std::vector<xmx::Weight> ws;
    for (int c = 0; c < copies; ++c) ws.push_back(xmx::repack_format(q, {gguf::Type::Q8_0, s.k, s.n, raw, rb}, xmx::WeightFormat::Q8_0I));
    q.wait();
    sycl::free(raw, q);
    xmx::Activations act = xmx::alloc_activations(q, 32, s.k);
    const char* rows_env = std::getenv("ROWS");
    const int rows = rows_env ? std::atoi(rows_env) : 1;
    std::vector<float> xh(size_t(s.k));
    for (auto& v : xh) v = float(rng() % 2000) / 1000.0f - 1.0f;
    auto* x = sycl::malloc_device<float>(size_t(s.k), q);
    auto* out = sycl::malloc_device<float>(size_t(s.n) * 32, q);
    q.memcpy(x, xh.data(), xh.size() * 4).wait();
    act.k = s.k;
    std::vector<float> xr(size_t(rows) * size_t(s.k));
    for (int r = 0; r < rows; ++r) std::copy(xh.begin(), xh.end(), xr.begin() + size_t(r) * size_t(s.k));
    auto* xd = sycl::malloc_device<float>(xr.size(), q);
    q.memcpy(xd, xr.data(), xr.size() * 4).wait();
    xmx::quantize(q, xd, rows, act);
    q.wait();
    const double mb = double(rb) * double(s.n) / 1e6;
    std::printf("%-26s %7.1f MB:", s.name, mb);
    for (int64_t t : targets) {
      xmx::fmt::detail::g_gemv_threads1 = xmx::fmt::detail::g_gemv_threadsN = t;
      int ci = 0;
      const double us = us_per(q, 200, [&] { xmx::matmul(q, act, ws[size_t(ci++ % copies)], out); });
      std::printf("  %s%lld %6.1f us (%3.0f GB/s)", t ? "T" : "default ", (long long)t, us, mb / us * 1e3);
    }
    std::printf("\n");
    xmx::fmt::detail::g_gemv_threads1 = xmx::fmt::detail::g_gemv_threadsN = 0;
    for (auto& w : ws) xmx::free_weight(q, w);
    xmx::free_activations(q, act);
    sycl::free(x, q);
    sycl::free(out, q);
  }
}

void bench_hc(sycl::queue& q) {
  std::mt19937 rng(2);
  const uint64_t rb_down = uint64_t(hc::kDim / 32) * 34, rb_up = uint64_t(hc::kRank / 32) * 34;
  std::vector<uint8_t> down(rb_down * hc::kDownRows), up(rb_up * hc::kDim);
  for (auto& b : down) b = uint8_t(rng());
  for (auto& b : up) b = uint8_t(rng());
  for (size_t o = 0; o < down.size(); o += 34) down[o] = 0x00, down[o + 1] = 0x10;
  for (size_t o = 0; o < up.size(); o += 34) up[o] = 0x00, up[o + 1] = 0x10;
  std::vector<float> gamma(hc::kDim, 1.0f);
  std::vector<hc::Mixer> ms;  // 24 mixers used in turn (4.4 MB each: more than the L2 holds)
  for (int i = 0; i < 24; ++i) ms.push_back(hc::make_mixer(q, down.data(), up.data(), gamma.data(), false));
  for (int rows : {1, 2}) {
    hc::Scratch s = hc::alloc_scratch(q, 16, false);
    auto* x = sycl::malloc_device<float>(size_t(16) * hc::kDim, q);
    auto* xo = sycl::malloc_device<float>(size_t(16) * hc::kDim, q);
    auto* blk = sycl::malloc_device<float>(size_t(16) * hc::kEmbd, q);
    auto* inj = sycl::malloc_device<float>(size_t(16) * hc::kStreams, q);
    auto* mixed = sycl::malloc_device<float>(size_t(16) * hc::kEmbd, q);
    std::vector<float> xh(size_t(16) * hc::kDim);
    for (auto& v : xh) v = float(rng() % 2000) / 1000.0f - 1.0f;
    q.memcpy(x, xh.data(), xh.size() * 4).wait();
    q.memcpy(blk, xh.data(), size_t(16) * hc::kEmbd * 4).wait();
    q.memset(inj, 0, size_t(16) * 16).wait();
    int mi = 0;
    const double plain = us_per(q, 300, [&] { hc::mix(q, ms[size_t(mi++ % 24)], x, nullptr, rows, s, mixed, inj); });
    hc::Pre pre{blk, inj, xo};
    const double fused = us_per(q, 300, [&] { hc::mix(q, ms[size_t(mi++ % 24)], x, &pre, rows, s, mixed, inj); });
    std::printf("hc mix, %d row(s): %.1f us alone, %.1f us with the combine folded in\n", rows, plain, fused);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (!std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2")) setenv("SYCL_UR_USE_LEVEL_ZERO_V2", "1", 1);
  const std::string what = argc > 1 ? argv[1] : "gemv";
  sycl::queue q(rt::pick_device(), sycl::property::queue::in_order());
  if (what == "gemv") bench_gemv(q);
  else if (what == "hc") bench_hc(q);
  else std::fprintf(stderr, "usage: eklow-decode-bench gemv|hc\n");
  return 0;
}
