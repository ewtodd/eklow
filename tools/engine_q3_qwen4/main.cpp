// eklow-engine-q3-qwen4: Qwen 4's engine with two slots on one K/V pool, snapshots, rewind and verify blocks (Q3), each checked
// against a straight run of the same tokens through the same engine.
//
//   eklow-engine-q3-qwen4 --model FIRST_SHARD.gguf --q0 Q0_DIR [--pool N] [--experts PROFILE.json] [--tests a,b,c,...] [--seed N]
//
// Q0_DIR holds Q0's cases (short, tools, long, deep: tokens.json each); the sequences are their tokens. Tests:
//   straight   a slot alone: prefill in chunks, then decode the next tokens one a step; run twice (is the engine deterministic?)
//   two        two slots at once: interleaved prefill chunks, one slot prefilling while the other decodes; each slot's logits against
//              its straight run; then release of one slot, its reuse by another sequence
//   snapshot   restore at several positions (a multiple of 4 or not) into the same and the other slot, continue: logits against the
//              straight run, exactly and in rounding; rewind; snapshots dropped return their pages to the pool
//   verify     rounds of verify blocks of 8 with oracle drafts (perfect, random cut, garbage after the cut), accept a prefix, continue:
//              the accepted rows' logits and the decodes after them against the straight run; with a second slot decoding beside
//   pool       (use --pool 4096) a slot grows until the pool is short: PoolFull with nothing changed, the other slot unharmed
// "rel" is the logits' relative L2 distance to the straight run's (per row; the worst row is printed), "top1" the rows whose argmax is the
// straight run's, "exact" the rows equal bit for bit.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <set>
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

std::vector<int32_t> read_tokens(const std::string& dir) {
  std::ifstream in(dir + "/tokens.json");
  if (!in) throw std::runtime_error("cannot read " + dir + "/tokens.json");
  const json::Value v = json::parse(std::string((std::istreambuf_iterator<char>(in)), {}));
  std::vector<int32_t> out;
  for (const auto& t : v.find("ids")->items()) out.push_back(int32_t(std::atoll(t.int_digits().c_str())));
  return out;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int g_fail = 0;
void check(bool ok, const std::string& what) {
  std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

struct Cmp {
  double worst_rel = 0;
  int64_t rows = 0, top1 = 0, exact = 0;
  void add(const float* a, const float* b, int64_t V) {
    double num = 0, den = 0;
    int64_t ia = 0, ib = 0;
    bool same = true;
    for (int64_t i = 0; i < V; ++i) {
      const double d = double(a[i]) - double(b[i]);
      num += d * d, den += double(b[i]) * double(b[i]);
      same &= a[i] == b[i];
      if (a[i] > a[ia]) ia = i;
      if (b[i] > b[ib]) ib = i;
    }
    worst_rel = std::max(worst_rel, std::sqrt(num / std::max(den, 1e-30)));
    ++rows;
    top1 += ia == ib;
    exact += same;
  }
  std::string str() const {
    char b[160];
    std::snprintf(b, sizeof b, "%lld rows: worst rel %.3e, top1 %lld/%lld, exact %lld/%lld", (long long)rows, worst_rel, (long long)top1, (long long)rows, (long long)exact, (long long)rows);
    return b;
  }
};

struct Ctx {
  Engine* eng;
  int64_t V;
  std::vector<int32_t> A, B;  // the two sequences (tools' tokens, long's tokens)
  int64_t chunk = 256;

  // Prefill tokens seq[from, to) of a slot in chunks of `chunk` (logits of the last row of each; `last` gets the final one).
  void prefill(int slot, const std::vector<int32_t>& seq, int64_t from, int64_t to) {
    for (int64_t p = from; p < to; p += chunk) {
      const int64_t n = std::min<int64_t>(chunk, to - p);
      eng->step({Chunk{slot, p, std::vector<int32_t>(seq.begin() + p, seq.begin() + p + n), 0}});
    }
  }
  // Decode seq[from, to) one token a step: the logits after each, [to - from][V].
  std::vector<float> decode(int slot, const std::vector<int32_t>& seq, int64_t from, int64_t to) {
    std::vector<float> out;
    for (int64_t p = from; p < to; ++p) {
      auto l = eng->step({Chunk{slot, p, {seq[size_t(p)]}, 1}});
      out.insert(out.end(), l.begin(), l.end());
    }
    return out;
  }
  Cmp compare(const std::vector<float>& a, const std::vector<float>& b) {
    Cmp c;
    if (a.size() != b.size()) throw std::runtime_error("logits of different sizes");
    for (size_t r = 0; r + size_t(V) <= a.size(); r += size_t(V)) c.add(&a[r], &b[r], V);
    return c;
  }
  // The straight run of seq: prefill [0, P), decode [P, P + K).
  std::vector<float> straight(int slot, const std::vector<int32_t>& seq, int64_t P, int64_t K) {
    eng->release(slot);
    prefill(slot, seq, 0, P);
    return decode(slot, seq, P, P + K);
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, q0_dir, profile, tests = "straight,two,snapshot,verify";
  int64_t pool = 300000, seed = 1, P = 1001, K = 96;
  int cpu_threads = 8;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--model") model_path = next();
    else if (a == "--q0") q0_dir = next();
    else if (a == "--pool") pool = std::atoll(next().c_str());
    else if (a == "--experts") profile = next();
    else if (a == "--tests") tests = next();
    else if (a == "--seed") seed = std::atoll(next().c_str());
    else if (a == "--p") P = std::atoll(next().c_str());
    else if (a == "--k") K = std::atoll(next().c_str());
    else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (model_path.empty() || q0_dir.empty()) {
    std::fprintf(stderr, "usage: eklow-engine-q3-qwen4 --model FIRST_SHARD --q0 Q0_DIR [--pool N] [--experts PROFILE] [--tests a,b] [--seed N]\n");
    return 2;
  }
  std::set<std::string> want;
  {
    std::stringstream ss(tests);
    for (std::string t; std::getline(ss, t, ',');) want.insert(t);
  }
  try {
    sycl::queue q(rt::pick_device(), sycl::property::queue::in_order());
    model::Qwen4Model model(shards_of(model_path));
    engine::qwen4::Config cfg;
    cfg.n_slots = 2;
    cfg.max_batch = 1024;
    cfg.max_chunk = 512;
    cfg.expert_profile = profile;
    cfg.cpu_threads = cpu_threads;
    cfg.max_logits = 64;
    const double t0 = now();
    engine::qwen4::QsaConfig qc;
    qc.n_slots = cfg.n_slots;
    qc.pool_positions = pool;
    qc.max_rows = cfg.max_batch;
    auto qsa = engine::qwen4::make_qsa(q, model, qc);
    auto extras = std::make_unique<engine::qwen4::KernelExtras>(q, model, cfg.n_slots, cfg.max_batch, shards_of(model_path).back(), 8, std::move(qsa));
    Engine eng(q, model, cfg, std::move(extras));
    std::printf("engine up in %.1f s, pool %lld positions (free %lld)\n", now() - t0, (long long)pool, (long long)eng.free_positions());

    Ctx c;
    c.eng = &eng;
    c.V = model.config().n_vocab;
    c.A = read_tokens(q0_dir + "/tools");
    c.B = read_tokens(q0_dir + "/long");
    const int64_t V = c.V;
    const int64_t free0 = eng.free_positions();
    std::mt19937_64 rng{uint64_t(seed)};

    // ---- straight: the reference runs, and whether the engine repeats itself
    std::vector<float> refA, refB;
    {
      std::printf("[straight] A: prefill %lld, decode %lld; B the same\n", (long long)P, (long long)K);
      double t = now();
      refA = c.straight(0, c.A, P, K);
      std::printf("  A took %.1f s\n", now() - t);
      refB = c.straight(1, c.B, P, K);
      auto again = c.straight(0, c.A, P, K);
      Cmp r = c.compare(again, refA);
      std::printf("  A again vs A: %s\n", r.str().c_str());
      check(r.worst_rel < 1e-3, "the straight run repeats (rounding of the cold experts' threads aside)");
      c.eng->release(0);
      c.eng->release(1);
      check(eng.free_positions() == free0, "released slots return every page to the pool");
    }

    if (want.count("two")) {
      std::printf("[two] slots 0 (A) and 1 (B) interleaved\n");
      // 1. both prefill together, chunk after chunk of both in one step; then both decode in the same step
      {
        const int64_t n = std::min<int64_t>(c.chunk, P);
        std::vector<float> la, lb;
        for (int64_t p = 0; p < P; p += n) {
          const int64_t m = std::min<int64_t>(n, P - p);
          eng.step({Chunk{0, p, std::vector<int32_t>(c.A.begin() + p, c.A.begin() + p + m), 0}, Chunk{1, p, std::vector<int32_t>(c.B.begin() + p, c.B.begin() + p + m), 0}});
        }
        for (int64_t p = P; p < P + K; ++p) {
          auto l = eng.step({Chunk{0, p, {c.A[size_t(p)]}, 1}, Chunk{1, p, {c.B[size_t(p)]}, 1}});
          la.insert(la.end(), l.begin(), l.begin() + V);
          lb.insert(lb.end(), l.begin() + V, l.end());
        }
        Cmp ra = c.compare(la, refA), rb = c.compare(lb, refB);
        std::printf("  both in each step: A %s\n                     B %s\n", ra.str().c_str(), rb.str().c_str());
        check(ra.worst_rel < 5e-2 && rb.worst_rel < 5e-2 && ra.top1 >= ra.rows - 2 && rb.top1 >= rb.rows - 2, "two slots in one step: logits equal the straight runs (batch rounding)");
      }
      // 2. B decodes while A prefills (one slot prefilling while the other decodes)
      {
        eng.release(0);
        eng.release(1);
        c.prefill(1, c.B, 0, P);
        std::vector<float> lb;
        int64_t pb = P, pa = 0;
        const int64_t n = 128;
        while (pb < P + K) {
          std::vector<Chunk> ch;
          if (pa < P) {
            const int64_t m = std::min<int64_t>(n, P - pa);
            ch.push_back(Chunk{0, pa, std::vector<int32_t>(c.A.begin() + pa, c.A.begin() + pa + m), 0});
            pa += m;
          }
          ch.push_back(Chunk{1, pb, {c.B[size_t(pb)]}, 1});
          auto l = eng.step(ch);
          lb.insert(lb.end(), l.begin(), l.end());
          ++pb;
        }
        auto la = c.decode(0, c.A, P, P + K);
        Cmp ra = c.compare(la, refA), rb = c.compare(lb, refB);
        std::printf("  A prefills while B decodes: A %s\n                              B %s\n", ra.str().c_str(), rb.str().c_str());
        check(ra.worst_rel < 5e-2 && rb.worst_rel < 5e-2 && ra.top1 >= ra.rows - 2 && rb.top1 >= rb.rows - 2, "prefill beside decode: logits equal the straight runs");
      }
      // 3. release and reuse: slot 0 takes B's sequence after A's
      {
        const int64_t before = eng.free_positions();
        eng.release(0);
        check(eng.free_positions() > before, "a released slot's pages come back");
        auto lb2 = c.straight(0, c.B, P, K);
        Cmp r = c.compare(lb2, refB);
        std::printf("  B in the slot A left: %s\n", r.str().c_str());
        check(r.worst_rel < 1e-3, "a slot reused by another sequence matches its straight run");
      }
      eng.release(0);
      eng.release(1);
      check(eng.free_positions() == free0, "pool whole again");
    }

    if (want.count("snapshot")) {
      std::printf("[snapshot] restore at P and continue, same and other slot, rewind\n");
      // snapshots at several positions of A on slot 0 (prefill straight through), each continued from the restore
      const std::vector<int64_t> at = {P, P - 1, P - 2, P - 3, 64, 4, 0};  // 1001 % 4 == 1, then 0 (1000), 3, 2 ... and short ones
      for (int64_t pos : at) {
        eng.release(0);
        eng.release(1);
        const int64_t Kc = 24;
        c.prefill(0, c.A, 0, pos);
        const double t1 = now();
        auto id = eng.snapshot(0);
        const double t2 = now();
        const int64_t used = free0 - eng.free_positions();
        // the straight continuation on slot 0: prefill A[pos, pos+200) in chunks then decode Kc
        auto contin = [&](int slot) {
          const int64_t m = std::min<int64_t>(200, int64_t(c.A.size()) - pos - Kc);
          std::vector<float> out;
          if (m > 0) {
            auto l = eng.step({Chunk{slot, pos, std::vector<int32_t>(c.A.begin() + pos, c.A.begin() + pos + m), 1}});
            out.insert(out.end(), l.begin(), l.end());
          }
          auto d = c.decode(slot, c.A, pos + std::max<int64_t>(m, 0), pos + std::max<int64_t>(m, 0) + Kc);
          out.insert(out.end(), d.begin(), d.end());
          return out;
        };
        auto ref = contin(0);  // straight (the snapshot does not disturb it)
        const double t3 = now();
        eng.restore(1, id);  // into the other slot
        const double t4 = now();
        auto other = contin(1);
        Cmp r1 = c.compare(other, ref);
        eng.rewind(0, id);  // back in its own slot
        auto again = contin(0);
        Cmp r2 = c.compare(again, ref);
        std::printf("  at %lld (%%4 = %lld): snapshot %.0f ms (%.1f MB host, %lld pages held), restore %.0f ms\n", (long long)pos, (long long)(pos % 4), (t2 - t1) * 1e3,
                    double(eng.snapshot_host_bytes(id)) / 1e6, (long long)((free0 - eng.free_positions() - used) / 4), (t4 - t3) * 1e3);
        std::printf("    other slot: %s\n    rewind:     %s\n", r1.str().c_str(), r2.str().c_str());
        check(r1.exact == r1.rows && r2.exact == r2.rows, "restore (other slot) and rewind continue bit for bit as the straight run");
        eng.drop(id);
        eng.release(0);
        eng.release(1);
        check(eng.free_positions() == free0, "after drop and release the pool is whole");
      }
      // many snapshots of one growing slot, dropped in a shuffled order
      {
        eng.release(0);
        std::vector<Engine::SnapshotId> ids;
        for (int64_t p = 0; p < 960; p += 192) {
          c.prefill(0, c.A, p, p + 192);
          ids.push_back(eng.snapshot(0));
        }
        std::printf("  5 snapshots of a growing slot: %.1f MB host each; free %lld of %lld positions\n", double(eng.snapshot_host_bytes(ids.back())) / 1e6,
                    (long long)eng.free_positions(), (long long)free0);
        eng.release(0);
        std::shuffle(ids.begin(), ids.end(), rng);
        const int64_t held = free0 - eng.free_positions();
        check(held > 0, "snapshots alone keep their pages after the slot is released");
        for (auto id : ids) eng.drop(id);
        check(eng.free_positions() == free0 && eng.snapshots() == 0, "dropping them all returns the pool");
      }
    }

    if (want.count("verify")) {
      std::printf("[verify] rounds of 8-row verify blocks against the straight decode of A (slot 0), slot 1 decoding B beside\n");
      const int64_t W = 8;
      const int64_t Kv = std::max<int64_t>(K, 160);
      auto refA2 = c.straight(0, c.A, P, Kv);  // the reference logits per position
      auto refB2 = c.straight(1, c.B, P, Kv);
      for (int mode = 0; mode < 3; ++mode) {  // 0 perfect drafts, 1 random cut then garbage, 2 cut at 0 or 1 (mostly rejected)
        eng.release(0);
        eng.release(1);
        c.prefill(0, c.A, 0, P);
        c.prefill(1, c.B, 0, P);
        int64_t p = P, pb = P, rounds = 0, acc_total = 0, flushes = 0;
        Cmp cv, cb;
        const double t0v = now();
        while (p + W < P + Kv && pb < P + Kv - 1) {
          int64_t m = W - 1;  // correct drafts after the anchor
          if (mode == 1) m = int64_t(rng() % uint64_t(W));
          if (mode == 2) m = int64_t(rng() % 2);
          std::vector<int32_t> toks(c.A.begin() + p, c.A.begin() + p + W);
          for (int64_t i = m + 1; i < W; ++i) toks[size_t(i)] = int32_t(rng() % uint64_t(V));  // garbage after the cut
          Chunk vc{0, p, toks, W};
          vc.verify = true;
          std::vector<Chunk> step = {vc, Chunk{1, pb, {c.B[size_t(pb)]}, 1}};
          auto l = eng.step(step);
          for (int64_t i = 0; i <= m; ++i) cv.add(&l[size_t(i * V)], &refA2[size_t((p - P + i) * V)], V);
          cb.add(&l[size_t(W * V)], &refB2[size_t((pb - P) * V)], V);
          ++pb;
          eng.accept(0, m + 1);
          p += m + 1;
          acc_total += m + 1;
          ++rounds;
          // now and then: a snapshot of the slot with accepted rows still to apply (it flushes them), restored into the other slot's place
          if (rounds % 5 == 0) {
            auto id = eng.snapshot(0);
            ++flushes;
            // continue slot 0 one decode token, then rewind to the snapshot and decode the same token again: equal bit for bit
            auto d1 = eng.step({Chunk{0, p, {c.A[size_t(p)]}, 1}});
            eng.rewind(0, id);
            auto d2 = eng.step({Chunk{0, p, {c.A[size_t(p)]}, 1}});
            Cmp cr;
            cr.add(d1.data(), d2.data(), V);
            if (cr.exact != 1) check(false, "snapshot after a verify, decode, rewind, decode: bit for bit");
            cv.add(d2.data(), &refA2[size_t((p - P) * V)], V);
            ++p;
            eng.drop(id);
          }
        }
        std::printf("  mode %d (%s): %lld rounds, %.2f tokens a round, %.1f s\n    A rows: %s\n    B beside: %s\n", mode, mode == 0 ? "perfect drafts" : mode == 1 ? "random cut" : "cut at 0-1",
                    (long long)rounds, double(acc_total) / double(rounds), now() - t0v, cv.str().c_str(), cb.str().c_str());
        // continue with plain decodes after the last accept: equal to the straight decodes
        const int64_t tail = std::min<int64_t>(8, P + Kv - p);
        auto dl = c.decode(0, c.A, p, p + tail);
        std::vector<float> rl(refA2.begin() + (p - P) * V, refA2.begin() + (p - P + tail) * V);
        Cmp ct = c.compare(dl, rl);
        std::printf("    decode after the rounds: %s\n", ct.str().c_str());
        check(cv.worst_rel < 5e-2 && cv.top1 >= cv.rows - 2 && cb.worst_rel < 5e-2 && ct.worst_rel < 5e-2, "verify rows, accepted prefixes and the decodes after them equal the straight run");
        (void)flushes;
      }
      eng.release(0);
      eng.release(1);
      check(eng.free_positions() == free0, "pool whole again");
    }

    if (want.count("pool")) {
      std::printf("[pool] growing slot 0 until the pool is short (pool %lld)\n", (long long)pool);
      eng.release(0);
      eng.release(1);
      c.prefill(1, c.B, 0, 300);
      auto ref1 = c.decode(1, c.B, 300, 308);
      eng.release(1);
      c.prefill(1, c.B, 0, 300);
      int64_t len = 0, steps = 0;
      bool full = false;
      const int64_t n = 128;
      std::vector<int32_t> filler(static_cast<size_t>(n));
      while (!full) {
        for (int64_t i = 0; i < n; ++i) filler[size_t(i)] = c.A[size_t((len + i) % int64_t(c.A.size()))];
        const int64_t before_free = eng.free_positions();
        try {
          eng.step({Chunk{0, len, filler, 0}});
          len += n;
          ++steps;
        } catch (const engine::qwen4::PoolFull& e) {
          full = true;
          std::printf("  PoolFull at %lld positions (%s), free %lld\n", (long long)len, e.what(), (long long)eng.free_positions());
          check(eng.free_positions() == before_free && eng.length(0) == len, "the failed step changed nothing");
        }
      }
      // slot 1 goes on, equal to its straight run
      auto l1 = c.decode(1, c.B, 300, 308);
      Cmp r = c.compare(l1, ref1);
      std::printf("  slot 1 beside the full pool: %s\n", r.str().c_str());
      check(r.worst_rel < 5e-2, "the other slot is unharmed by the full pool");
      // one more decode row fits until the very last page; then growth stops
      int64_t extra = 0;
      try {
        for (;; ++extra) eng.step({Chunk{0, len + extra, {c.A[size_t(extra)]}, 0}});
      } catch (const engine::qwen4::PoolFull&) {
      }
      std::printf("  %lld more single tokens fitted in the last page(s)\n", (long long)extra);
      eng.release(0);
      eng.release(1);
      check(eng.free_positions() == free0, "pool whole again");
    }
    std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "all passed", g_fail);
    return g_fail ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
