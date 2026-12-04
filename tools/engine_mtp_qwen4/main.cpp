// eklow-engine-mtp-qwen4: Qwen 4's MTP draft in the engine (src/engine/mtp_qwen4.cpp), DECISIONS 2026-12-04.
//
//   eklow-engine-mtp-qwen4 check  --model SHARD1 --tokens DIR --pool N [--experts P] [--q0h FILE]
//       the engine's MTP block on a short prompt against model::qwen4_mtp_forward (the host reference, fp32) fed the engine's own final
//       residuals, and (--q0h: Q0's l_last-39 of the same rows) against the reference on llama.cpp's residuals: logits per pair
//   eklow-engine-mtp-qwen4 accept --model SHARD1 --ids FILE[,FILE...] [--k N] [--max N] [--temp 0] [--pool N] [--experts P]
//       greedy speculative decoding of each prompt (token ids one line per file): tokens per verify and the step times
//   eklow-engine-mtp-qwen4 rows   --model SHARD1 --ids FILE [--ctx N] [--reps N]
//       the time of a verify block of 1..8 rows (and a plain decode step) at ~ctx positions of context
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "core/json.hpp"
#include "core/json_value.hpp"
#include "engine/engine_qwen4.hpp"
#include "engine/extras_qwen4.hpp"
#include "engine/qsa_extras.hpp"
#include "model/qwen4.hpp"
#include "rt/device.hpp"

using namespace eklow;
using engine::qwen4::Chunk;
using engine::qwen4::Engine;

namespace {

std::vector<std::string> shards_of(const std::string& first) {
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

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<int32_t> read_json_ids(const std::string& dir) {
  std::ifstream in(dir + "/tokens.json");
  if (!in) throw std::runtime_error("cannot read " + dir + "/tokens.json");
  const json::Value v = json::parse(std::string((std::istreambuf_iterator<char>(in)), {}));
  std::vector<int32_t> out;
  for (const auto& t : v.find("ids")->items()) out.push_back(int32_t(std::atoll(t.int_digits().c_str())));
  return out;
}

std::vector<int32_t> read_ids(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::vector<int32_t> t;
  long long x;
  while (in >> x) t.push_back(int32_t(x));
  return t;
}

std::vector<float> read_f32(const std::string& path, size_t n) {
  std::ifstream in(path, std::ios::binary);
  std::vector<float> v(n);
  in.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4));
  if (!in) throw std::runtime_error("short read of " + path);
  return v;
}

struct Rig {
  sycl::queue q{rt::pick_device(), sycl::property::queue::in_order()};
  std::unique_ptr<model::Qwen4Model> model;
  std::unique_ptr<Engine> eng;
  int64_t V = 0;
  void build(const std::string& path, int64_t pool, const std::string& profile, int slots, int cpu_threads) {
    model = std::make_unique<model::Qwen4Model>(shards_of(path));
    engine::qwen4::Config cfg;
    cfg.n_slots = slots;
    cfg.max_batch = 1024;
    cfg.max_chunk = 512;
    cfg.expert_profile = profile;
    cfg.cpu_threads = cpu_threads;
    cfg.max_logits = 64;
    cfg.mtp = true;
    engine::qwen4::QsaConfig qc;
    qc.n_slots = slots;
    qc.pool_positions = pool;
    qc.max_rows = cfg.max_batch;
    qc.mtp = true;
    auto qsa = engine::qwen4::make_qsa(q, *model, qc);
    auto extras = std::make_unique<engine::qwen4::KernelExtras>(q, *model, slots, cfg.max_batch, shards_of(path).back(), 8, std::move(qsa), true);
    eng = std::make_unique<Engine>(q, *model, cfg, std::move(extras));
    V = model->config().n_vocab;
  }
};

int argmax(const float* p, int64_t n) { return int(std::max_element(p, p + n) - p); }

double rel_l2(const float* a, const float* b, int64_t n) {
  double num = 0, den = 0;
  for (int64_t i = 0; i < n; ++i) {
    const double d = double(a[i]) - double(b[i]);
    num += d * d, den += double(b[i]) * double(b[i]);
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: eklow-engine-mtp-qwen4 check|accept|rows ...\n");
    return 2;
  }
  const std::string cmd = argv[1];
  std::string model_path, tokens_dir, profile, ids_arg, q0h;
  int64_t pool = 120000, ctx = 4096, kmax = 3, maxnew = 512, reps = 20, chunk = 512;
  int cpu_threads = 8;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--model") model_path = next();
    else if (a == "--tokens") tokens_dir = next();
    else if (a == "--experts") profile = next();
    else if (a == "--pool") pool = std::atoll(next().c_str());
    else if (a == "--ids") ids_arg = next();
    else if (a == "--k") kmax = std::atoll(next().c_str());
    else if (a == "--max") maxnew = std::atoll(next().c_str());
    else if (a == "--ctx") ctx = std::atoll(next().c_str());
    else if (a == "--reps") reps = std::atoll(next().c_str());
    else if (a == "--chunk") chunk = std::atoll(next().c_str());
    else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
    else if (a == "--q0h") q0h = next();
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  try {
    Rig rig;
    const double t0 = now();
    rig.build(model_path, pool, profile, 2, cpu_threads);
    Engine& eng = *rig.eng;
    const int64_t V = rig.V;
    std::printf("engine up in %.1f s (%lld hot experts, %lld cold)\n", now() - t0, (long long)eng.hot_experts(), (long long)eng.cold_experts());

    if (cmd == "check") {
      const std::vector<int32_t> tok = read_json_ids(tokens_dir);
      const int64_t T = int64_t(tok.size()) - 1;  // pairs (h_t, tok[t + 1]), t < T
      // one-chunk run for the reference's h: re-run with the dump on
      eng.release(0);
      std::vector<float> lg, hh;
      eng.set_mtp_dump(&lg, &hh);
      std::vector<float> trunk_h;
      if (T <= chunk) {
        eng.step({Chunk{0, 0, std::vector<int32_t>(tok.begin(), tok.begin() + T), 0}});
        trunk_h = eng.final_streams(T);
        eng.mtp_draft({{0, T, tok[size_t(T)], 0}}, [](int, int, const int32_t*, const float*) { return 0; });
      } else {
        throw std::runtime_error("check: the prompt must fit one chunk (--chunk)");
      }
      eng.set_mtp_dump(nullptr, nullptr);
      std::vector<int32_t> nxt(tok.begin() + 1, tok.begin() + T + 1);
      std::printf("[reference] host fp32 MTP block on the engine's residuals (%lld pairs)\n", (long long)T);
      std::vector<float> ref_h;
      const std::vector<float> ref = model::qwen4_mtp_forward(*rig.model, trunk_h, nxt, T, &ref_h);
      int top1 = 0;
      double worst = 0, sum = 0;
      for (int64_t t = 0; t < T; ++t) {
        const double r = rel_l2(&lg[size_t(t * V)], &ref[size_t(t * V)], V);
        worst = std::max(worst, r), sum += r;
        top1 += argmax(&lg[size_t(t * V)], V) == argmax(&ref[size_t(t * V)], V);
      }
      std::printf("  engine vs reference logits: worst rel %.3e, mean %.3e, top1 %d/%lld\n", worst, sum / double(T), top1, (long long)T);
      std::printf("  per pair rel (logits):");
      for (int64_t t = 0; t < T; ++t) std::printf(" %.0e", rel_l2(&lg[size_t(t * V)], &ref[size_t(t * V)], V));
      std::printf("\n");
      {
        std::printf("  per pair rel (output streams):");
        const int64_t W = 4 * 2048;
        for (int64_t t = 0; t < T; ++t) std::printf(" %.0e", rel_l2(&hh[size_t(t * W)], &ref_h[size_t(t * W)], W));
        std::printf("\n");
      }
      if (!q0h.empty()) {
        const std::vector<float> qh = read_f32(q0h, size_t(T * 4 * 2048));
        const std::vector<float> ref2 = model::qwen4_mtp_forward(*rig.model, qh, nxt, T);
        int t1 = 0, t2 = 0;
        double w2 = 0;
        for (int64_t t = 0; t < T; ++t) {
          w2 = std::max(w2, rel_l2(&lg[size_t(t * V)], &ref2[size_t(t * V)], V));
          t1 += argmax(&lg[size_t(t * V)], V) == argmax(&ref2[size_t(t * V)], V);
          t2 += argmax(&ref[size_t(t * V)], V) == argmax(&ref2[size_t(t * V)], V);
        }
        std::printf("  engine vs reference on llama.cpp's residuals (Q0 l_last-39): worst rel %.3e, top1 %d/%lld; the two references' top1 %d/%lld\n", w2, t1,
                    (long long)T, t2, (long long)T);
      }
      // draft quality on the text itself: how often the MTP's argmax is the text's next-next token
      int hit = 0;
      for (int64_t t = 0; t + 1 < T; ++t) hit += argmax(&lg[size_t(t * V)], V) == tok[size_t(t + 2)];
      std::printf("  the MTP's argmax is the text's token after next: %d/%lld\n", hit, (long long)(T - 1));
      return 0;
    }

    if (cmd == "accept" || cmd == "rows") {
      std::vector<std::string> files;
      {
        std::stringstream ss(ids_arg);
        for (std::string s; std::getline(ss, s, ',');) files.push_back(s);
      }
      if (cmd == "accept") {
        double tot_tok = 0, tot_steps = 0, tot_t = 0, tot_dt = 0, tot_tokens_plain = 0;
        for (const auto& file : files) {
          const std::vector<int32_t> prompt = read_ids(file);
          eng.release(0);
          const int64_t P = int64_t(prompt.size());
          std::vector<float> lg;
          const double ts = now();
          for (int64_t p = 0; p < P; p += chunk) {
            const int64_t n = std::min<int64_t>(chunk, P - p);
            const bool last = p + n == P;
            lg = eng.step({Chunk{0, p, std::vector<int32_t>(prompt.begin() + p, prompt.begin() + p + n), last ? 1 : 0}});
            if (!last) eng.mtp_draft({{0, n, -1, 0}}, nullptr);
          }
          int32_t s = int32_t(argmax(lg.data(), V));
          std::vector<int32_t> gen{s};
          const double tpre = now() - ts;
          // the first feed: the final chunk's rows with the sampled token
          const int64_t lastn = P - ((P - 1) / chunk) * chunk;
          auto pick = [](int, int, const int32_t*, const float*) { return 0; };
          auto dr = eng.mtp_draft({{0, lastn, s, int(kmax)}}, pick)[0];
          int64_t steps = 0;
          const double tg = now();
          bool done = false;
          while (!done && int64_t(gen.size()) < maxnew) {
            // verify block: the anchor (the last token, not yet run) and the drafts
            Chunk vc{0, P + int64_t(gen.size()) - 1, {gen.back()}, 0};
            vc.tokens.insert(vc.tokens.end(), dr.tokens.begin(), dr.tokens.end());
            vc.logits_rows = int64_t(vc.tokens.size());
            vc.verify = true;
            const auto l = eng.step({vc});
            ++steps;
            int a = 1;  // the anchor's row is always kept
            for (size_t i = 0; i < dr.tokens.size(); ++i) {
              if (argmax(&l[i * size_t(V)], V) == dr.tokens[i]) ++a;
              else break;
            }
            const int32_t nxt = int32_t(argmax(&l[size_t(a - 1) * size_t(V)], V));
            for (int i = 1; i < a; ++i) gen.push_back(vc.tokens[size_t(i)]);
            gen.push_back(nxt);
            eng.accept(0, a);
            for (size_t i = gen.size() - size_t(a); i < gen.size(); ++i)
              if (gen[i] == 248046 || gen[i] == 248044) done = true;
            if (done) break;
            dr = eng.mtp_draft({{0, a, nxt, int(kmax)}}, pick)[0];
          }
          const double dt = now() - tg;
          std::printf("%s: prompt %lld, prefill %.1f s, %lld tokens in %lld verify steps = %.2f a step, %.1f ms a step, %.2f tok/s\n", file.c_str(), (long long)P, tpre,
                      (long long)gen.size() - 1, (long long)steps, double(gen.size() - 1) / double(std::max<int64_t>(steps, 1)),
                      1000.0 * dt / double(std::max<int64_t>(steps, 1)), double(gen.size() - 1) / dt);
          tot_tok += double(gen.size() - 1), tot_steps += double(steps), tot_dt += dt;
        }
        (void)tot_t;
        (void)tot_tokens_plain;
        std::printf("TOTAL: %.0f tokens in %.0f steps = %.3f tokens a verify (k=%lld), %.2f tok/s\n", tot_tok, tot_steps, tot_tok / std::max(tot_steps, 1.0), (long long)kmax,
                    tot_tok / std::max(tot_dt, 1e-9));
        return 0;
      }
      // rows: the verify block time by rows
      const std::vector<int32_t> prompt = read_ids(files[0]);
      const int64_t P = std::min<int64_t>(ctx, int64_t(prompt.size()));
      eng.release(0);
      for (int64_t p = 0; p < P; p += chunk) {
        const int64_t n = std::min<int64_t>(chunk, P - p);
        eng.step({Chunk{0, p, std::vector<int32_t>(prompt.begin() + p, prompt.begin() + p + n), 0}});
        eng.mtp_draft({{0, n, -1, 0}}, nullptr);
      }
      // tokens to feed: the prompt's own continuation is unavailable, so the prompt's tokens again (a real text: routing as natural)
      int64_t pos = P;
      auto token_at = [&](int64_t i) { return prompt[size_t(i % int64_t(prompt.size()))]; };
      std::printf("rows: context %lld, %lld reps (median ms; verify block of r rows, accepted whole)\n", (long long)P, (long long)reps);
      for (int r = 1; r <= 8; ++r) {
        std::vector<double> ms;
        for (int rep = 0; rep < reps + 2; ++rep) {
          Chunk c{0, pos, {}, r};
          for (int i = 0; i < r; ++i) c.tokens.push_back(token_at(pos + i));
          c.verify = true;
          const double t = now();
          eng.step({c});
          const double dt = now() - t;
          eng.accept(0, r);
          pos += r;
          if (rep >= 2) ms.push_back(dt * 1000);
          eng.mtp_draft({{0, r, token_at(pos), 0}}, nullptr);  // keeps the draft's cells in step (not timed)
        }
        std::sort(ms.begin(), ms.end());
        std::printf("  verify %d rows: %.1f ms (min %.1f, max %.1f)\n", r, ms[ms.size() / 2], ms.front(), ms.back());
      }
      std::vector<double> ms;
      for (int rep = 0; rep < reps + 2; ++rep) {
        const double t = now();
        eng.step({Chunk{0, pos, {token_at(pos)}, 1}});
        const double dt = now() - t;
        ++pos;
        if (rep >= 2) ms.push_back(dt * 1000);
        eng.mtp_draft({{0, 1, token_at(pos), 0}}, nullptr);
      }
      std::sort(ms.begin(), ms.end());
      std::printf("  plain decode (1 row, not a verify): %.1f ms (min %.1f, max %.1f)\n", ms[ms.size() / 2], ms.front(), ms.back());
      // the MTP chain's cost: feed + k drafts
      for (int k : {1, 2, 3}) {
        std::vector<double> d;
        for (int rep = 0; rep < reps + 2; ++rep) {
          eng.step({Chunk{0, pos, {token_at(pos)}, 1}});
          const double t = now();
          eng.mtp_draft({{0, 1, token_at(pos + 1), k}}, [](int, int, const int32_t*, const float*) { return 0; });
          const double dt = now() - t;
          ++pos;
          if (rep >= 2) d.push_back(dt * 1000);
        }
        std::sort(d.begin(), d.end());
        std::printf("  MTP feed 1 row + %d drafts: %.1f ms (min %.1f, max %.1f)\n", k, d[d.size() / 2], d.front(), d.back());
      }
      return 0;
    }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eklow-engine-mtp-qwen4: %s\n", e.what());
    return 1;
  }
}
