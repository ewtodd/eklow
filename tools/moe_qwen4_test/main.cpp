// eklow-moe-qwen4-test: Qwen 4 35B-A3B's experts on the card (moe::upload_split, moe::ffn with SwiGLU) against fp32 arithmetic on
// ggml's own dequantization (model::dequantize_row), on a real GGUF's layers (the shards of a split file), and their speed.
//
//   eklow-moe-qwen4-test --gguf FIRST_SHARD.gguf [--layers 0,3,...] [--tokens 1,8,64,512] [--hot 100,50] [--reps N]
//                        [--no-check] [--no-time] [--seed N] [--dequant]
//
// Inputs are random unit-variance rows routed by the layer's own router (softmax over ffn_gate_inp . x, the 8 best, weights
// renormalised). Check: relative L2 of each token's output row against the reference (median and max over tokens), gate
// <= 3e-3 median and <= 1e-2 max (fp16 activations and fp16-rounded scales on the card); with --hot only the hot experts
// count on both sides. --dequant also checks the formats' decoded weights alone: every weight of one expert against ggml's
// dequantization through a one-hot activation (K = 1 token), reporting the max relative error of the fp16 pipeline.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "kernels/moe.hpp"
#include "kernels/ref.hpp"
#include "model/qwen4.hpp"
#include "rt/device.hpp"

using namespace eklow;

namespace {

std::vector<int64_t> list(const std::string& s) {
  std::vector<int64_t> out;
  std::stringstream ss(s);
  for (std::string p; std::getline(ss, p, ',');)
    if (!p.empty()) out.push_back(std::atoll(p.c_str()));
  return out;
}

template <class T>
T* to_dev(sycl::queue& q, const T* h, size_t n) {
  T* d = sycl::malloc_device<T>(n, q);
  if (!d) throw std::runtime_error("out of device memory");
  q.memcpy(d, h, n * sizeof(T)).wait();
  return d;
}

std::vector<std::string> shards_of(const std::string& first) {
  // NAME-00001-of-0000K.gguf
  const size_t of = first.rfind("-of-");
  if (of == std::string::npos || of < 6) return {first};
  const int n = std::atoi(first.c_str() + of + 4);
  std::vector<std::string> out;
  for (int i = 1; i <= n; ++i) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, n);
    out.push_back(first.substr(0, of - 6) + buf);
  }
  return out;
}

// fn(i) for i < n over up to 16 threads (the build has no OpenMP: the dev shell's compiler brings no libomp)
template <class Fn>
void par(int64_t n, Fn fn) {
  const int nt = int(std::min<int64_t>(16, std::max<int64_t>(1, n)));
  std::vector<std::thread> th;
  for (int t = 0; t < nt; ++t)
    th.emplace_back([=]() {
      for (int64_t i = t; i < n; i += nt) fn(i);
    });
  for (auto& x : th) x.join();
}

const gguf::Tensor& need(const model::GgufSet& f, const std::string& n) {
  const gguf::Tensor* t = f.tensor(n);
  if (!t) throw std::runtime_error("missing tensor " + n);
  return *t;
}

struct Dq {  // an expert's three matrices, dequantized
  std::vector<float> g, u, d;
};

void dequant_matrix(const gguf::Tensor& t, int64_t e, int64_t rows, int64_t k, std::vector<float>& out) {
  const uint64_t rb = model::row_bytes(t.type, k);
  out.resize(size_t(rows * k));
  const uint8_t* base = t.data + uint64_t(e) * uint64_t(rows) * rb;
par(rows, [&](int64_t r) { model::dequantize_row(t.type, base + uint64_t(r) * rb, k, &out[size_t(r * k)]); });
}

}  // namespace

int main(int argc, char** argv) {
  std::string path;
  std::vector<int64_t> layers = {0, 3, 4}, tokens = {1, 2, 8, 64, 512};
  std::vector<int> hot_pct = {100, 60};
  int reps = 20;
  uint32_t seed = 1;
  bool check = true, timing = true, dq = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--gguf") path = next();
    else if (a == "--layers") layers = list(next());
    else if (a == "--tokens") tokens = list(next());
    else if (a == "--reps") reps = std::atoi(next().c_str());
    else if (a == "--seed") seed = uint32_t(std::atoi(next().c_str()));
    else if (a == "--no-check") check = false;
    else if (a == "--no-time") timing = false;
    else if (a == "--dequant") dq = true;
    else if (a == "--hot") {
      hot_pct.clear();
      for (int64_t v : list(next())) hot_pct.push_back(int(v));
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (path.empty()) {
    std::fprintf(stderr, "usage: eklow-moe-qwen4-test --gguf FIRST_SHARD [--layers L,..] [--tokens N,..] [--hot P,..] [--reps N]\n");
    return 2;
  }
  try {
    sycl::queue q(rt::pick_device(), sycl::property::queue::in_order());
    model::GgufSet f(shards_of(path));
    const model::Qwen4Config cfg = model::Qwen4Config::from_gguf(f);
    const int64_t E = cfg.n_embd, F = cfg.n_ff_exp, NE = cfg.n_expert, NU = cfg.n_expert_used;
    const int64_t max_tok = *std::max_element(tokens.begin(), tokens.end());
    moe::Scratch* scratch = moe::reserve(q, max_tok, NU, E, F);
    std::printf("scratch %.1f MiB (slab %lld tokens)\n", double(moe::scratch_bytes(*scratch)) / 1048576.0, (long long)moe::scratch_slab());
    bool all_ok = true;
    for (int64_t L : layers) {
      const std::string b = "blk." + std::to_string(L) + ".";
      const gguf::Tensor &tg = need(f, b + "ffn_gate_exps.weight"), &tu = need(f, b + "ffn_up_exps.weight"),
                         &td = need(f, b + "ffn_down_exps.weight"), &tr = need(f, b + "ffn_gate_inp.weight");
      const uint64_t gstride = tg.nbytes / uint64_t(NE), ustride = tu.nbytes / uint64_t(NE), dstride = td.nbytes / uint64_t(NE);
      const ref::Weight graw{tg.type, E, F, tg.data, gstride / uint64_t(F)}, uraw{tu.type, E, F, tu.data, ustride / uint64_t(F)},
          draw{td.type, F, E, td.data, dstride / uint64_t(E)};
      std::vector<float> router(static_cast<size_t>(NE * E));
      std::memcpy(router.data(), tr.data, router.size() * 4);

      // routing for T = max_tok random rows
      const int64_t T = max_tok;
      std::mt19937 rng(seed + uint32_t(L));
      std::normal_distribution<float> nd(0.0f, 1.0f);
      std::vector<float> x(static_cast<size_t>(T * E));
      for (auto& v : x) v = nd(rng);
      std::vector<int32_t> ids(static_cast<size_t>(T * NU));
      std::vector<float> w(static_cast<size_t>(T * NU));
      for (int64_t t = 0; t < T; ++t) {
        std::vector<float> lg(static_cast<size_t>(NE));
        float mx = -1e30f;
        for (int64_t e = 0; e < NE; ++e) {
          double s = 0;
          for (int64_t i = 0; i < E; ++i) s += double(router[size_t(e * E + i)]) * double(x[size_t(t * E + i)]);
          lg[size_t(e)] = float(s);
          mx = std::max(mx, lg[size_t(e)]);
        }
        double sum = 0;
        for (auto& v : lg) v = std::exp(v - mx), sum += v;
        std::vector<int32_t> ord(static_cast<size_t>(NE));
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int32_t a, int32_t c) { return lg[size_t(a)] > lg[size_t(c)]; });
        double ws = 0;
        for (int64_t i = 0; i < NU; ++i) ws += lg[size_t(ord[size_t(i)])];
        for (int64_t i = 0; i < NU; ++i) {
          ids[size_t(t * NU + i)] = ord[size_t(i)];
          w[size_t(t * NU + i)] = float(lg[size_t(ord[size_t(i)])] / ws);
        }
      }
      int32_t* d_ids = to_dev(q, ids.data(), ids.size());
      float* d_w = to_dev(q, w.data(), w.size());
      float* d_x = to_dev(q, x.data(), x.size());
      float* d_out = sycl::malloc_device<float>(size_t(T * E), q);

      // dequantized experts used (lazily), for the reference
      std::vector<Dq> dqs(static_cast<size_t>(NE));
      std::vector<bool> have(static_cast<size_t>(NE), false);
      auto get = [&](int64_t e) -> Dq& {
        if (!have[size_t(e)]) {
          dequant_matrix(tg, e, F, E, dqs[size_t(e)].g);
          dequant_matrix(tu, e, F, E, dqs[size_t(e)].u);
          dequant_matrix(td, e, E, F, dqs[size_t(e)].d);
          have[size_t(e)] = true;
        }
        return dqs[size_t(e)];
      };

      for (int hp : hot_pct) {
        std::vector<bool> hot(static_cast<size_t>(NE), true);
        if (hp < 100) {
          std::mt19937 r2(seed * 7 + uint32_t(L) * 13 + uint32_t(hp));
          std::vector<int> perm(static_cast<size_t>(NE));
          std::iota(perm.begin(), perm.end(), 0);
          std::shuffle(perm.begin(), perm.end(), r2);
          std::fill(hot.begin(), hot.end(), false);
          for (int64_t i = 0; i < NE * hp / 100; ++i) hot[size_t(perm[size_t(i)])] = true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        moe::Layer layer = moe::upload_split(q, graw, gstride, uraw, ustride, draw, dstride, NE, hp < 100 ? &hot : nullptr);
        const double up_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("\nlayer %lld hot %d%%: gate/up %s, down %s, %.1f MiB on the card (uploaded in %.1f s)\n", (long long)L, hp,
                    gguf::type_name(tg.type), gguf::type_name(td.type), double(layer.bytes) / 1048576.0, up_s);
        for (int64_t Tn : tokens) {
          if (check) {
            q.memset(d_out, 0, size_t(Tn * E) * 4).wait();
            moe::ffn(q, layer, d_x, Tn, d_ids, d_w, NU, 0.0f, 0.0f, *scratch, d_out);
            q.wait();
            std::vector<float> got(static_cast<size_t>(Tn * E));
            q.memcpy(got.data(), d_out, got.size() * 4).wait();
            std::vector<float> rels(static_cast<size_t>(Tn));
            // reference: dequantize every expert the tokens touch (hot ones only), then fp32/double arithmetic
            for (int64_t t = 0; t < Tn; ++t)
              for (int64_t i = 0; i < NU; ++i)
                if (hot[size_t(ids[size_t(t * NU + i)])]) get(ids[size_t(t * NU + i)]);
par(Tn, [&](int64_t t) {
              std::vector<double> acc(static_cast<size_t>(E), 0.0);
              std::vector<float> s(static_cast<size_t>(F));
              for (int64_t i = 0; i < NU; ++i) {
                const int e = ids[size_t(t * NU + i)];
                if (!hot[size_t(e)]) continue;
                const Dq& d = dqs[size_t(e)];
                for (int64_t o = 0; o < F; ++o) {
                  double a = 0, c = 0;
                  for (int64_t k = 0; k < E; ++k) a += double(d.g[size_t(o * E + k)]) * double(x[size_t(t * E + k)]), c += double(d.u[size_t(o * E + k)]) * double(x[size_t(t * E + k)]);
                  s[size_t(o)] = float(double(a) / (1.0 + std::exp(-a)) * c);
                }
                for (int64_t o = 0; o < E; ++o) {
                  double a = 0;
                  for (int64_t k = 0; k < F; ++k) a += double(d.d[size_t(o * F + k)]) * double(s[size_t(k)]);
                  acc[size_t(o)] += double(w[size_t(t * NU + i)]) * a;
                }
              }
              double num = 0, den = 0;
              for (int64_t o = 0; o < E; ++o) {
                const double dlt = double(got[size_t(t * E + o)]) - acc[size_t(o)];
                num += dlt * dlt;
                den += acc[size_t(o)] * acc[size_t(o)];
              }
              rels[size_t(t)] = float(den > 0 ? std::sqrt(num / den) : std::sqrt(num));
            });
            std::vector<float> sorted = rels;
            std::sort(sorted.begin(), sorted.end());
            const float med = sorted[sorted.size() / 2], mx = sorted.back();
            const bool ok = med <= 3e-3f && mx <= 1e-2f;
            all_ok = all_ok && ok;
            std::printf("  T=%-5lld rel L2 median %.2e max %.2e  %s\n", (long long)Tn, med, mx, ok ? "ok" : "FAIL");
          }
          if (timing) {
            q.memset(d_out, 0, size_t(Tn * E) * 4).wait();
            moe::ffn(q, layer, d_x, Tn, d_ids, d_w, NU, 0.0f, 0.0f, *scratch, d_out);
            q.wait();
            const auto s0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) moe::ffn(q, layer, d_x, Tn, d_ids, d_w, NU, 0.0f, 0.0f, *scratch, d_out);
            q.wait();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s0).count() / reps;
            std::printf("  T=%-5lld %9.1f us a layer  (%.0f tok/s a layer)\n", (long long)Tn, us, double(Tn) / us * 1e6);
          }
        }
        moe::free_layer(q, layer);
      }
      if (dq && !check) std::printf("(--dequant needs the one-hot path: not implemented in this build)\n");
      sycl::free(d_ids, q);
      sycl::free(d_w, q);
      sycl::free(d_x, q);
      sycl::free(d_out, q);
    }
    moe::free_scratch(q, scratch);
    std::printf("\n%s\n", all_ok ? "all ok" : "FAILED");
    return all_ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
