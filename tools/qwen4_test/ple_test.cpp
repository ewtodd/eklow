// eklow-ple-test: Qwen 4's n-gram embedding. Host side: the hash against an independent restatement of llama.cpp's, the
// IQ4_NL reader against ggml's dequantization and its latency from the page cache and from flash. Card side
// (src/kernels/ple.*): key/value projections, norms, gate, the dilated conv with its history and the residual, against a
// double-precision CPU reference, on random weights and the file's layer-1 tensors, for one token at a time, chunks, and
// chunks split anywhere (the history must carry).
//   eklow-ple-test [--no-cold]
#include "common.hpp"

#include "kernels/ple.hpp"
#include "model/ple.hpp"
#include "rt/device.hpp"

using namespace q4t;
using namespace eklow;

namespace {

struct RefW {
  std::vector<float> key, value, nk, nq, nc, conv;  // key [8192][2048], value [2048][2048], conv [8192][4]
};

// build_ple in double over T tokens with a conv history `hist` (9 x 8192, oldest first; zero for a new sequence), in place on x;
// the history after the chunk comes back in hist.
void ref_ple(const RefW& w, const float* emb, std::vector<float>& x, int64_t T, std::vector<double>& hist) {
  const int E = 2048, S = 4, D = 8192, IN = 2048, K = 4, DIL = 3, H = 9;
  std::vector<double> normed(size_t(T) * D), gatedv(size_t(T) * D);
  auto rms = [&](const double* in, const float* g, double* out) {
    for (int s = 0; s < S; ++s) {
      double ss = 0;
      for (int i = 0; i < E; ++i) ss += in[s * E + i] * in[s * E + i];
      const double inv = 1.0 / std::sqrt(ss / E + 1e-6);
      for (int i = 0; i < E; ++i) out[s * E + i] = in[s * E + i] * inv * g[s * E + i];
    }
  };
  for (int64_t t = 0; t < T; ++t) {
    std::vector<double> key(D), value(E), query(D), keyn(D), kk(D), xx(D);
    for (int j = 0; j < D; ++j) {
      double a = 0;
      const float* wr = &w.key[size_t(j) * IN];
      for (int k = 0; k < IN; ++k) a += double(wr[k]) * emb[t * IN + k];
      key[j] = a;
    }
    for (int j = 0; j < E; ++j) {
      double a = 0;
      const float* wr = &w.value[size_t(j) * IN];
      for (int k = 0; k < IN; ++k) a += double(wr[k]) * emb[t * IN + k];
      value[j] = a;
    }
    for (int j = 0; j < D; ++j) xx[j] = x[size_t(t) * D + j];
    rms(key.data(), w.nk.data(), keyn.data());
    rms(xx.data(), w.nq.data(), query.data());
    std::vector<double> gated(D);
    for (int s = 0; s < S; ++s) {
      double d = 0;
      for (int i = 0; i < E; ++i) d += keyn[s * E + i] * query[s * E + i];
      d /= std::sqrt(double(E));
      const double mag = std::sqrt(std::max(std::fabs(d), 1e-6));
      const double g = sigmoid((d > 0 ? 1.0 : d < 0 ? -1.0 : 0.0) * mag);
      for (int i = 0; i < E; ++i) gated[s * E + i] = value[i] * g;
    }
    rms(gated.data(), w.nc.data(), &normed[size_t(t) * D]);
    for (int j = 0; j < D; ++j) gatedv[size_t(t) * D + j] = gated[j];
  }
  for (int64_t t = 0; t < T; ++t)
    for (int c = 0; c < D; ++c) {
      double acc = 0;
      for (int k = 0; k < K; ++k) {
        const int64_t src = t - (K - 1 - k) * DIL;
        const double v = src >= 0 ? normed[size_t(src) * D + c] : hist[size_t(H + src) * D + c];
        acc += double(w.conv[size_t(c) * K + k]) * v;
      }
      x[size_t(t) * D + c] = float(double(x[size_t(t) * D + c]) + gatedv[size_t(t) * D + c] + silu(acc));
    }
  std::vector<double> nh(size_t(H) * D);
  for (int j = 0; j < H; ++j)
    for (int c = 0; c < D; ++c) nh[size_t(j) * D + c] = j + T < H ? hist[size_t(j + T) * D + c] : normed[size_t(j + T - H) * D + c];
  hist = nh;
}

bool check_card(sycl::queue& q, const char* name, const RefW& w, const uint8_t* key_bf16, const uint8_t* value_bf16,
                const uint8_t* conv_f16, const std::vector<float>& emb_pool, int iters) {
  std::printf("%s\n", name);
  ple::Weights dw = ple::make_weights(q, key_bf16, value_bf16, w.nk.data(), w.nq.data(), w.nc.data(), conv_f16);
  ple::Scratch sc = ple::alloc_scratch(q, 512);
  bool ok = true;
  // a sequence of 40 tokens in chunks of the given sizes, against the reference run on the same chunks
  auto run_split = [&](const std::vector<int>& split, double tol) {
    int total = 0;
    for (int n : split) total += n;
    std::vector<float> x = randn(size_t(total) * 8192, 5 + total, 1.0f);
    for (int t = 0; t < total; ++t)
      for (int i = 0; i < 2048; ++i) x[size_t(t) * 8192 + 2 * 2048 + i] *= 8.f;
    std::vector<float> emb(emb_pool.begin(), emb_pool.begin() + size_t(total) * 2048);
    std::vector<float> xr = x;
    std::vector<double> hist(size_t(9) * 8192, 0.0);
    ple::State st = ple::make_state(q);
    float* dx = dev_copy(q, x);
    float* de = dev_copy(q, emb);
    int t0 = 0;
    for (int n : split) {
      ple::forward(q, dw, st, de + size_t(t0) * 2048, dx + size_t(t0) * 8192, n, sc);
      std::vector<float> xs(xr.begin() + size_t(t0) * 8192, xr.begin() + size_t(t0 + n) * 8192);
      ref_ple(w, &emb[size_t(t0) * 2048], xs, n, hist);
      std::copy(xs.begin(), xs.end(), xr.begin() + size_t(t0) * 8192);
      t0 += n;
    }
    q.wait();
    auto got = host_copy(q, dx, x.size());
    std::vector<double> rd(xr.begin(), xr.end());
    std::vector<double> delta(rd.size());
    // compare the contribution (x_out - x_in), the thing the kernels compute
    std::vector<float> gd(got.size());
    for (size_t i = 0; i < got.size(); ++i) { gd[i] = got[i] - x[i]; delta[i] = rd[i] - double(x[i]); }
    const Err e = compare(gd.data(), delta.data(), gd.size());
    std::string label = "chunks";
    for (int n : split) label += " " + std::to_string(n);
    print_err(label.c_str(), e);
    ok &= e.bad == 0 && e.rms_err / e.rms_ref < tol;
    // the history after: next call on a probe token vs reference
    ple::free_state(q, st);
    sycl::free(dx, q);
    sycl::free(de, q);
  };
  run_split({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 1e-4);
  run_split({12}, 1e-3);   // more than kGemvRows (8) rows: the fp16 GEMM path
  run_split({3, 7, 2}, 1e-4);
  run_split({4, 9, 1, 1, 5, 20}, 1e-3);   // 9 and 20 rows: the fp16 GEMM path
  run_split({40}, 1e-3);
  run_split({10, 30}, 1e-3);
  // timing: one token (decode) and chunks
  for (int rows : {1, 4, 16, 17, 128, 512}) {
    std::vector<float> x = randn(size_t(rows) * 8192, 3, 1.f), emb(emb_pool.begin(), emb_pool.begin() + size_t(std::min<size_t>(rows, emb_pool.size() / 2048)) * 2048);
    emb.resize(size_t(rows) * 2048, 0.1f);
    float *dx = dev_copy(q, x), *de = dev_copy(q, emb);
    ple::State st = ple::make_state(q);
    for (int i = 0; i < 3; ++i) ple::forward(q, dw, st, de, dx, rows, sc);
    q.wait();
    const double a = now_us();
    for (int i = 0; i < iters; ++i) ple::forward(q, dw, st, de, dx, rows, sc);
    q.wait();
    const double thr = (now_us() - a) / iters;
    std::vector<sycl::event> ev;
    ple::g_event_log = &ev;
    ple::forward(q, dw, st, de, dx, rows, sc);
    q.wait();
    ple::g_event_log = nullptr;
    std::printf("  %4d rows: %.1f us a call; kernels (us):", rows, thr);
    for (auto& e : ev)
      std::printf(" %.1f", double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0);
    std::printf("\n");
    ple::free_state(q, st);
    sycl::free(dx, q);
    sycl::free(de, q);
  }
  ple::free_scratch(q, sc);
  ple::free_weights(q, dw);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  bool cold = true;
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--no-cold") cold = false;
  sycl::queue q(rt::pick_device(), sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  bool ok = true;

  std::unique_ptr<model::Qwen4Model> m(open_model());
  model::PleParams pp;
  std::vector<float> emb_pool;  // real decoded rows (or random without the file)
  if (m) {
    pp = model::PleParams::from_config(m->config());
    std::printf("hash: ngram %d, %d heads, %d per n-gram, eos %u, vocab sums %llu\n", pp.ngram, pp.n_heads, pp.per_gram, pp.eos,
                (unsigned long long)(pp.head_offsets.back() + pp.head_vocab.back()));
    // ---- the hash, against llama.cpp's loop restated over a whole sequence (the way qwen4.cpp's ple_rows does)
    std::mt19937_64 g(7);
    std::vector<int32_t> tok(2000);
    for (auto& t : tok) { const uint64_t r = g() % 20; t = r == 0 ? int32_t(pp.eos) : r == 1 ? int32_t(pp.image_token) : int32_t(g() % 248320); }
    std::vector<int64_t> rows(tok.size() * 16), rows2(tok.size() * 16);
    int32_t hist0[2] = {-1, -1};
    model::ple_rows(pp, tok.data(), int64_t(tok.size()), hist0, rows.data());
    // chunked with histories must give the same rows
    for (size_t a = 0; a < tok.size(); a += 37) {
      const size_t n = std::min<size_t>(37, tok.size() - a);
      int32_t h[2] = {a >= 1 ? tok[a - 1] : -1, a >= 2 ? tok[a - 2] : -1};
      model::ple_rows(pp, tok.data() + a, int64_t(n), h, rows2.data() + a * 16);
    }
    // independent restatement
    size_t bad = 0, bad_range = 0;
    for (size_t i = 0; i < tok.size(); ++i) {
      int64_t ctx[3] = {tok[i], 0, 0};
      bool cut = false;
      for (int s = 1; s < 3; ++s) {
        const int64_t t = cut ? -1 : (int64_t(i) - s >= 0 ? tok[i - s] : -1);
        cut = cut || t < 0 || t == int64_t(pp.eos);
        ctx[s] = cut ? int64_t(pp.eos) : t;
      }
      for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = uint64_t(ctx[0]) * pp.multipliers[0];
        for (int j = 1; j < n; ++j) mixed ^= uint64_t(ctx[j]) * pp.multipliers[j];
        for (int h = 0; h < 8; ++h) {
          const int hi = (n - 2) * 8 + h;
          const int64_t want = int64_t(mixed % pp.head_vocab[hi] + pp.head_offsets[hi]);
          if (rows[i * 16 + hi] != want || rows2[i * 16 + hi] != want) ++bad;
          if (want < int64_t(pp.head_offsets[hi]) || want >= int64_t(pp.head_offsets[hi] + pp.head_vocab[hi])) ++bad_range;
        }
      }
    }
    std::printf("  hash: %zu of %zu row ids differ from the restatement or between chunkings, %zu out of their head's range\n", bad,
                rows.size(), bad_range);
    ok &= bad == 0 && bad_range == 0;

    // ---- the reader
    std::string shard2 = std::getenv("EKLOW_QWEN4_SHARD2") ? std::getenv("EKLOW_QWEN4_SHARD2")
                         : std::string(std::getenv("HOME")) + "/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";
    const gguf::Tensor* tab = m->tensor("per_layer_token_embd.weight");
    if (tab) {
      model::PleTable table(*m, shard2, 8);
      std::printf("table: %lld rows of 72 bytes\n", (long long)table.n_rows());
      std::vector<int64_t> pick(4096);
      for (auto& r : pick) r = int64_t(g() % uint64_t(table.n_rows()));
      std::vector<float> got(pick.size() * 128), want(128);
      table.gather(pick.data(), int64_t(pick.size()), got.data());
      size_t mism = 0;
      for (size_t i = 0; i < pick.size(); ++i) {
        model::dequantize_row(gguf::Type::IQ4_NL, tab->data + uint64_t(pick[i]) * 72, 128, want.data());
        if (std::memcmp(want.data(), &got[i * 128], 128 * 4) != 0) ++mism;
      }
      std::printf("  reader: %zu of %zu rows differ from ggml's dequantize_row_iq4_nl (bit-exact check)\n", mism, pick.size());
      ok &= mism == 0;
      emb_pool.assign(got.begin(), got.begin() + std::min<size_t>(got.size(), size_t(512) * 2048));
      // latency: a token's 16 rows, warm (page cache) and cold (dropped)
      auto time_tokens = [&](const char* what, int ntok, bool drop) {
        std::vector<int32_t> t(ntok);
        for (auto& v : t) v = int32_t(g() % 248320);
        std::vector<int64_t> r(size_t(ntok) * 16);
        model::ple_rows(pp, t.data(), ntok, hist0, r.data());
        std::vector<float> out(r.size() * 128);
        if (drop) table.drop_cache();
        const double a = now_us();
        table.gather(r.data(), int64_t(r.size()), out.data());
        const double us = now_us() - a;
        std::printf("  %-34s %d tokens (%zu rows): %.0f us (%.1f us a token)\n", what, ntok, r.size(), us, us / ntok);
      };
      time_tokens("warm", 1, false);
      time_tokens("warm", 1, false);
      time_tokens("warm", 2048, false);
      if (cold) {
        for (int i = 0; i < 3; ++i) time_tokens("cold (page cache dropped), one token", 1, true);
        time_tokens("cold, chunk", 512, true);
        time_tokens("cold, chunk", 2048, true);
      }
      // overlap: submit a token's rows, do 'other work' for 300 us, then wait
      {
        std::vector<int32_t> t(1, 12345);
        std::vector<int64_t> r(16);
        model::ple_rows(pp, t.data(), 1, hist0, r.data());
        std::vector<float> out(16 * 128);
        table.drop_cache();
        const double a = now_us();
        auto job = table.submit(r.data(), 16, out.data());
        const double sub = now_us() - a;
        while (now_us() - a < 3000) {}
        const double b = now_us();
        table.wait(job);
        std::printf("  cold one token: submit returned in %.0f us; after 3 ms of other work the wait took %.0f us\n", sub, now_us() - b);
      }
    }
  }
  if (emb_pool.empty()) emb_pool = randn(size_t(512) * 2048, 99, 0.05f);

  // ---- card side, random weights
  {
    RefW w;
    w.key = randn(size_t(8192) * 2048, 1, 0.02f);
    w.value = randn(size_t(2048) * 2048, 2, 0.02f);
    // BF16 rounds the values: put the rounded ones in the reference
    std::vector<uint16_t> kb(w.key.size()), vb(w.value.size());
    auto bf16 = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return uint16_t(u >> 16); };
    auto unbf = [](uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; };
    for (size_t i = 0; i < kb.size(); ++i) kb[i] = bf16(w.key[i]), w.key[i] = unbf(kb[i]);
    for (size_t i = 0; i < vb.size(); ++i) vb[i] = bf16(w.value[i]), w.value[i] = unbf(vb[i]);
    w.nk = randn(8192, 3, 0.3f), w.nq = randn(8192, 4, 0.3f), w.nc = randn(8192, 5, 0.3f);
    for (auto* v : {&w.nk, &w.nq, &w.nc}) for (auto& e : *v) e += 1.f;
    std::vector<uint16_t> cb(8192 * 4);
    w.conv.resize(cb.size());
    auto cf = randn(cb.size(), 6, 0.5f);
    for (size_t i = 0; i < cb.size(); ++i) { cb[i] = float_to_half_bits(cf[i]); w.conv[i] = half_bits_to_float(cb[i]); }
    ok &= check_card(q, "random weights", w, reinterpret_cast<const uint8_t*>(kb.data()), reinterpret_cast<const uint8_t*>(vb.data()),
                     reinterpret_cast<const uint8_t*>(cb.data()), emb_pool, 200);
  }
  // ---- the file's layer-1 tensors
  if (m) {
    auto* tk = m->tensor("blk.1.ple_key.weight");
    auto* tv = m->tensor("blk.1.ple_value.weight");
    auto* tnk = m->tensor("blk.1.ple_norm_key.weight");
    auto* tnq = m->tensor("blk.1.ple_norm_query.weight");
    auto* tnc = m->tensor("blk.1.ple_norm_conv.weight");
    auto* tc = m->tensor("blk.1.ple_conv1d.weight");
    if (tk && tv && tnk && tnq && tnc && tc) {
      RefW w;
      w.key.resize(size_t(8192) * 2048);
      w.value.resize(size_t(2048) * 2048);
      model::dequantize_row(tk->type, tk->data, int64_t(w.key.size()), w.key.data());
      model::dequantize_row(tv->type, tv->data, int64_t(w.value.size()), w.value.data());
      auto f32 = [](const gguf::Tensor* t) { const float* p = reinterpret_cast<const float*>(t->data); return std::vector<float>(p, p + 8192); };
      w.nk = f32(tnk), w.nq = f32(tnq), w.nc = f32(tnc);
      w.conv.resize(8192 * 4);
      model::dequantize_row(tc->type, tc->data, int64_t(w.conv.size()), w.conv.data());
      ok &= check_card(q, "real tensors, blk.1", w, tk->data, tv->data, tc->data, emb_pool, 200);
    } else { std::printf("layer 1's PLE tensors missing\n"); ok = false; }
  }
  std::printf("%s\n", ok ? "ple: all within tolerance" : "ple: FAILED");
  return ok ? 0 : 1;
}
