// eklow-gdn-test: DeltaNet's chunkwise scan (src/kernels/gdn_chunk.cpp, matrix units) against the sequential scan on random inputs:
// the scan's outputs o and the state after, for slot steps of several lengths, with timings.
//   eklow-gdn-test [--iters N] [--rows N]
#include <cstdlib>
#include "common.hpp"

#include "kernels/gdn.hpp"
#include "rt/device.hpp"

using namespace q4t;
using namespace eklow;

namespace {

struct Stats {
  double rms = 0, max = 0, ref_rms = 0;
};
Stats compare(const std::vector<float>& a, const std::vector<float>& b) {
  double s = 0, r = 0, m = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = double(a[i]) - double(b[i]);
    s += d * d, r += double(b[i]) * double(b[i]);
    m = std::max(m, std::fabs(d));
  }
  return {std::sqrt(s / a.size()), m, std::sqrt(r / a.size())};
}

bool run(sycl::queue& q, const std::vector<int>& ns, int iters, double tol) {
  using namespace gdn;
  int rows = 0;
  for (int n : ns) rows += n;
  Cache c = alloc_cache(q, 1, int(ns.size()), 0);
  Scratch s = alloc_scratch(q, std::max(rows, 4096));
  std::vector<SlotStep> slots;
  int t0 = 0;
  for (size_t i = 0; i < ns.size(); ++i) slots.push_back(SlotStep{int32_t(i), t0, ns[i], 0, ns[i], 0, {0, 0}}), t0 += ns[i];
  Plan p = make_plan(q, slots);
  // inputs: q (scaled), k normalized per head, v, exp(g) | beta
  std::mt19937 g(5);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0, 1);
  std::vector<float> in(size_t(rows) * kChannels), gb(size_t(rows) * 64);
  for (int r = 0; r < rows; ++r) {
    float* x = in.data() + size_t(r) * kChannels;
    for (int hd = 0; hd < 2 * kKeyHeads; ++hd) {
      double ss = 0;
      for (int i = 0; i < kHead; ++i) x[hd * kHead + i] = nd(g), ss += double(x[hd * kHead + i]) * x[hd * kHead + i];
      const float sc = float(1.0 / std::sqrt(ss + 1e-6)) * (hd < kKeyHeads ? float(1.0 / std::sqrt(128.0)) : 1.0f);
      for (int i = 0; i < kHead; ++i) x[hd * kHead + i] *= sc;
    }
    for (int i = 2 * kQk; i < kChannels; ++i) x[i] = nd(g);
    for (int h = 0; h < 32; ++h) {
      // exp(g) of real layers sits mostly in 0.9-1 with a tail of fast decays
      const float u = ud(g);
      gb[size_t(r) * 64 + h] = u < 0.1f ? 0.3f + 0.4f * ud(g) : 0.9f + 0.1f * ud(g);
      gb[size_t(r) * 64 + 32 + h] = 0.05f + 0.9f * ud(g);
    }
  }
  q.memcpy(s.in, in.data(), in.size() * 4);
  q.memcpy(s.gb, gb.data(), gb.size() * 4);
  const size_t st_floats = size_t(ns.size()) * c.ssm_floats_per_layer();
  std::vector<float> st0(st_floats);
  for (auto& x : st0) x = 0.3f * nd(g);
  q.wait();
  auto run_one = [&](bool chunked, std::vector<float>& o, std::vector<float>& st) {
    q.memcpy(c.ssm, st0.data(), st_floats * 4).wait();
    q.memset(s.o, 0, size_t(rows) * kInner * 4).wait();
    sycl::event ev = chunked ? scan_chunked(q, c, 0, p, s) : scan_seq(q, c, 0, p, s);
    q.wait();
    o.resize(size_t(rows) * kInner), st.resize(st_floats);
    q.memcpy(o.data(), s.o, o.size() * 4).wait();
    q.memcpy(st.data(), c.ssm, st.size() * 4).wait();
  };
  std::vector<float> o_ref, st_ref, o_c, st_c;
  run_one(false, o_ref, st_ref);
  run_one(true, o_c, st_c);
  const Stats so = compare(o_c, o_ref), ss = compare(st_c, st_ref);
  bool bad = false;
  for (float x : o_c) bad |= !std::isfinite(x);
  for (float x : st_c) bad |= !std::isfinite(x);
  auto time = [&](bool chunked, int stages = 3) {
    for (int i = 0; i < 3; ++i) chunked ? scan_chunked(q, c, 0, p, s, stages) : scan_seq(q, c, 0, p, s);
    q.wait();
    const double t = now_us();
    for (int i = 0; i < iters; ++i) chunked ? scan_chunked(q, c, 0, p, s, stages) : scan_seq(q, c, 0, p, s);
    q.wait();
    return (now_us() - t) / iters;
  };
  const double us_seq = time(false), us_chunk = time(true), us_prep = time(true, 1), us_scan = time(true, 2);
  std::string desc;
  for (int n : ns) desc += std::to_string(n) + " ";
  const bool ok = !bad && so.rms <= tol * so.ref_rms && ss.rms <= tol * ss.ref_rms;
  std::printf("n = [ %s]: o rms err %.3g (ref rms %.3g, max err %.3g)  state rms err %.3g (ref %.3g, max %.3g)  seq %.0f us, chunked %.0f us (prep %.0f, scan %.0f)  %s\n", desc.c_str(),
              so.rms, so.ref_rms, so.max, ss.rms, ss.ref_rms, ss.max, us_seq, us_chunk, us_prep, us_scan, ok ? "ok" : "FAIL");
  free_plan(q, p);
  free_scratch(q, s);
  free_cache(q, c);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  // The chunkwise scan is opt-in (EKLOW_GDN_SCAN=chunk, read when the scratch is made): this test checks it, so it turns it on.
  setenv("EKLOW_GDN_SCAN", "chunk", 0);
  int iters = 20, rows = 4096;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
  }
  sycl::queue q(rt::pick_device(), sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  bool ok = true;
  const double tol = 3e-3;
  for (const std::vector<int>& ns : std::vector<std::vector<int>>{{64 * 2}, {130}, {1000}, {rows}, {300, 2500}, {777, 64, 4000}})
    ok &= run(q, ns, iters, tol);
  std::printf(ok ? "all ok\n" : "FAILED\n");
  return ok ? 0 : 1;
}
