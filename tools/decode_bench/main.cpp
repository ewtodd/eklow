// eklow-decode-bench: the one-row kernels of Qwen 4's decode on the card, alone and back to back (qwen4/opt-decode).
//   eklow-decode-bench gemv   Q8_0 matrices of the decode shapes at several thread targets (xmx::fmt::detail::g_gemv_threads1)
//   eklow-decode-bench hc     the hyper-connection mix (with and without the folded combine)
// Times are host-timed batches of N dependent launches (an in-order queue), so a launch's gap is in them, as in the engine.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/dflash.hpp"
#include "kernels/hc.hpp"
#include "kernels/xmx.hpp"
#include "kernels/xmx_fmt_gemv.hpp"
#include "rt/device.hpp"
#include "serve/sampler.hpp"
#include "serve/tool_grammar_qwen4.hpp"
#include "model/gguf.hpp"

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
  for (int rows : {1, 2, 3, 4}) {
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
    {  // the two second kernels agree
      std::vector<float> a(size_t(rows) * hc::kEmbd), b(a.size()), ia(size_t(rows) * 4), ib(ia.size());
      for (int up4 = 0; up4 < 2; ++up4) {
        hc::g_up4 = up4 != 0;
        hc::mix(q, ms[0], x, nullptr, rows, s, mixed, inj);
        q.wait();
        q.memcpy((up4 ? b : a).data(), mixed, a.size() * 4).wait();
        q.memcpy((up4 ? ib : ia).data(), inj, ia.size() * 4).wait();
      }
      double md = 0, mx2 = 0;
      for (size_t i = 0; i < a.size(); ++i) md = std::max(md, double(std::fabs(a[i] - b[i]))), mx2 = std::max(mx2, double(std::fabs(a[i])));
      double mi2 = 0;
      for (size_t i = 0; i < ia.size(); ++i) mi2 = std::max(mi2, double(std::fabs(ia[i] - ib[i])));
      std::printf("hc mix, %d row(s): the two second kernels differ by at most %.3g (outputs up to %.3g), injects by %.3g\n", rows, md, mx2, mi2);
    }
    int mi = 0;
    for (int up4 = 0; up4 < 2; ++up4) {
    hc::g_up4 = up4 != 0;
    const double plain = us_per(q, 300, [&] { hc::mix(q, ms[size_t(mi++ % 24)], x, nullptr, rows, s, mixed, inj); });
    hc::Pre pre{blk, inj, xo};
    const double fused = us_per(q, 300, [&] { hc::mix(q, ms[size_t(mi++ % 24)], x, &pre, rows, s, mixed, inj); });
    std::printf("hc mix, %d row(s), %s: %.1f us alone, %.1f us with the combine folded in\n", rows, up4 ? "stream-parallel second kernel" : "first version", plain, fused);
    }
  }
}

// The hyper-connection mix and combine at prefill rows (4,096 a chunk): each kernel's device time from the events (profiling queue), as hc::mix logs them
// and xmx::matmul does (the two GEMMs).
void bench_hc_prefill() {
  sycl::queue q(rt::pick_device(), sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
  std::mt19937 rng(5);
  const uint64_t rb_down = uint64_t(hc::kDim / 32) * 34, rb_up = uint64_t(hc::kRank / 32) * 34;
  std::vector<uint8_t> down(rb_down * hc::kDownRows), up(rb_up * hc::kDim);
  for (auto& b : down) b = uint8_t(rng());
  for (auto& b : up) b = uint8_t(rng());
  for (size_t o = 0; o < down.size(); o += 34) down[o] = 0x00, down[o + 1] = 0x10;
  for (size_t o = 0; o < up.size(); o += 34) up[o] = 0x00, up[o + 1] = 0x10;
  std::vector<float> gamma(hc::kDim, 1.0f);
  hc::Mixer m = hc::make_mixer(q, down.data(), up.data(), gamma.data(), false);
  const int64_t rows = 4096;
  hc::Scratch s = hc::alloc_scratch(q, rows, true);
  auto* x = sycl::malloc_device<float>(size_t(rows) * hc::kDim, q);
  auto* xo = sycl::malloc_device<float>(size_t(rows) * hc::kDim, q);
  auto* blk = sycl::malloc_device<float>(size_t(rows) * hc::kEmbd, q);
  auto* inj = sycl::malloc_device<float>(size_t(rows) * hc::kStreams, q);
  auto* mixed = sycl::malloc_device<float>(size_t(rows) * hc::kEmbd, q);
  std::vector<float> xh(size_t(rows) * hc::kDim);
  for (auto& v : xh) v = float(rng() % 2000) / 1000.0f - 1.0f;
  q.memcpy(x, xh.data(), xh.size() * 4).wait();
  q.memcpy(blk, xh.data(), size_t(rows) * hc::kEmbd * 4).wait();
  q.memset(inj, 0, size_t(rows) * 16).wait();
  auto dt = [](const sycl::event& e) {
    return double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0;
  };
  auto run = [&](const char* what, auto&& f) {
    f();
    q.wait();
    std::vector<sycl::event> ev;
    hc::g_event_log = &ev;
    xmx::g_event_log = &ev;
    const auto t0 = std::chrono::steady_clock::now();
    f();
    q.wait();
    const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    hc::g_event_log = nullptr;
    xmx::g_event_log = nullptr;
    std::printf("%-34s %7.0f us wall; kernels (us):", what, wall);
    double sum = 0;
    for (auto& e : ev) std::printf(" %.0f", dt(e)), sum += dt(e);
    std::printf("  (sum %.0f)\n", sum);
  };
  run("mix, no combine folded", [&] { hc::mix(q, m, x, nullptr, rows, s, mixed, inj); });
  hc::Pre pre{blk, inj, xo};
  run("mix with the combine folded in", [&] { hc::mix(q, m, x, &pre, rows, s, mixed, inj); });
  std::vector<sycl::event> evc;
  hc::g_event_log = &evc;
  hc::combine(q, x, blk, inj, rows, x);
  q.wait();
  evc.clear();
  hc::combine(q, x, blk, inj, rows, x);
  q.wait();
  hc::g_event_log = nullptr;
  std::printf("%-34s kernel %.0f us (traffic %.0f MB)\n", "combine alone", evc.empty() ? -1.0 : dt(evc[0]), double(rows) * (hc::kDim * 8 + hc::kEmbd * 4) / 1e6);
}

// The sampler on a verify row: production's chain (top_k 20, top_p 0.95, temperature 1, penalties over the last 64) over 248,320 logits, with no grammar,
// with a grammar that allows nearly the whole vocabulary (a free-text value) and with one that allows 50 tokens. No card.
void bench_sample() {
  const int V = 248320;
  std::mt19937 rng(3);
  std::vector<float> lg(static_cast<size_t>(V));
  for (auto& v : lg) v = float(rng() % 20000) / 1000.0f - 10.0f;
  serve::SamplingParams p;
  p.temperature = 1.0f, p.top_k = 20, p.top_p = 0.95f, p.min_p = 0.0f;
  serve::Sampler s(p);
  std::vector<int32_t> hist;
  for (int i = 0; i < 64; ++i) hist.push_back(int32_t(rng() % V));
  s.accept(std::span<const int32_t>(hist));
  std::vector<int32_t> most, few;
  for (int i = 0; i < V; ++i)
    if (i % 25 != 0) most.push_back(i);
  for (int i = 0; i < 50; ++i) few.push_back(i * 997);
  const std::vector<int32_t>* sets[] = {nullptr, &most, &few};
  const char* names[] = {"no grammar", "grammar allowing 96% of the vocabulary", "grammar allowing 50 tokens"};
  for (int k = 0; k < 3; ++k) {
    std::vector<std::pair<int32_t, double>> out;
    for (int i = 0; i < 3; ++i) s.distribution(lg, sets[k], nullptr, {}, out);
    const auto t0 = std::chrono::steady_clock::now();
    const int n = 20;
    for (int i = 0; i < n; ++i) s.distribution(lg, sets[k], nullptr, {}, out);
    std::printf("sampler.distribution, %s: %.2f ms (%zu candidates left)\n", names[k], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n, out.size());
  }
}

// A cold allowed set of the tool grammar machinery: the first pass over the vocabulary in a state (free text, then one inside a JSON object). No card.
void bench_grammar(const std::string& model) {
  auto f = gguf::File::open(model);
  const auto tok = text::QwenTokenizer::from_gguf(f);
  auto vocab = std::make_shared<const serve::Qwen4GrammarVocab>(tok);
  for (const char* gbnf : {"root ::= [^\"\\\\]*", "root ::= \"{\" ([a-z\" :,0-9]|\"}\")* \"}\""}) {
    auto prog = serve::Qwen4ToolGrammar::program(gbnf, vocab);
    serve::Qwen4ToolGrammar g(vocab, prog);
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<int32_t> a = g.allowed();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    uint64_t h = 1469598103934665603ull;
    for (int32_t id : a) h = (h ^ uint64_t(id)) * 1099511628211ull;
    std::printf("cold allowed set of %s: %.1f ms, %zu tokens, hash %016llx\n", gbnf, ms, a.size(), (unsigned long long)h);
  }
}

// Random walks through grammars: the fast cold pass against the old one at every step (each on its own program so that the caches do not mix).
void bench_grammar_eq(const std::string& model) {
  auto f = gguf::File::open(model);
  const auto tok = text::QwenTokenizer::from_gguf(f);
  auto vocab = std::make_shared<const serve::Qwen4GrammarVocab>(tok);
  const char* gs[] = {"root ::= [^\"\\\\]*", "root ::= \"{\" ([a-z\" :,0-9]|\"}\")* \"}\"",
                      "root ::= \"{\" ws \"\\\"name\\\"\" ws \":\" ws str ws \"}\"\nws ::= [ \\t\\n]*\nstr ::= \"\\\"\" ([^\"\\\\] | \"\\\\\" [\"\\\\/bfnrt])* \"\\\"\""};
  std::mt19937 rng(7);
  long steps = 0, diffs = 0;
  for (const char* g : gs)
    for (int walk = 0; walk < 4; ++walk) {
      serve::Qwen4ToolGrammar a(vocab, serve::Qwen4ToolGrammar::program(g, vocab)), b(vocab, serve::Qwen4ToolGrammar::program(g, vocab));
      for (int i = 0; i < 60; ++i) {
        serve::g_grammar_old_pass = false;
        const std::vector<int32_t> x = a.allowed();
        serve::g_grammar_old_pass = true;
        const std::vector<int32_t> y = b.allowed();
        ++steps;
        if (x != y) ++diffs, std::printf("DIFFERENT at step %d of walk %d of %s: %zu against %zu tokens\n", i, walk, g, x.size(), y.size());
        if (x.empty() || a.ended()) break;
        const int32_t t = x[rng() % x.size()];
        if (!a.accept(t) || !b.accept(t)) break;
      }
    }
  serve::g_grammar_old_pass = false;
  std::printf("grammar equivalence: %ld allowed sets compared, %ld differ\n", steps, diffs);
}

// The logits' trip to the host: 1 and 2 rows of 248,320 floats into a pageable vector (as Engine::step does) and into pinned memory, and the top-16 kernel over them.
void bench_logits(sycl::queue& q) {
  const int64_t V = 248320;
  auto* d = sycl::malloc_device<float>(size_t(4 * V), q);
  q.memset(d, 0, size_t(4 * V) * 4).wait();
  auto* pin = sycl::malloc_host<float>(size_t(4 * V), q);
  auto* sid = sycl::malloc_device<int32_t>(size_t(4 * 4096 * 16), q);
  auto* sv = sycl::malloc_device<float>(size_t(4 * 4096 * 16), q);
  auto* ids = sycl::malloc_device<int32_t>(64, q);
  auto* vals = sycl::malloc_device<float>(64, q);
  for (int rows : {1, 2}) {
    std::vector<float> pageable(size_t(rows * V));
    const double a = us_per(q, 100, [&] { q.memcpy(pageable.data(), d, pageable.size() * 4).wait(); });
    const double b = us_per(q, 100, [&] { q.memcpy(pin, d, size_t(rows * V) * 4).wait(); });
    const double c = us_per(q, 100, [&] { dflash::topk16(q, d, rows, V, sid, sv, ids, vals); q.wait(); });
    std::printf("logits, %d row(s): copy to a pageable vector %.0f us, to pinned memory %.0f us; top-16 kernels %.0f us (with a wait)\n", rows, a, b, c);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (!std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2")) setenv("SYCL_UR_USE_LEVEL_ZERO_V2", "1", 1);
  const std::string what = argc > 1 ? argv[1] : "gemv";
  if (what == "sample") return bench_sample(), 0;
  if (what == "grammar") return bench_grammar(argc > 2 ? argv[2] : ""), 0;
  if (what == "logits") { sycl::queue q2(rt::pick_device(), sycl::property::queue::in_order()); return bench_logits(q2), 0; }
  if (what == "hc-prefill") return bench_hc_prefill(), 0;
  if (what == "grammar-eq") return bench_grammar_eq(argc > 2 ? argv[2] : ""), 0;
  sycl::queue q(rt::pick_device(), sycl::property::queue::in_order());
  if (what == "gemv") bench_gemv(q);
  else if (what == "hc") bench_hc(q);
  else std::fprintf(stderr, "usage: eklow-decode-bench gemv|hc\n");
  return 0;
}
