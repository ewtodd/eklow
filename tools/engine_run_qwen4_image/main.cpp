// eklow-engine-run-qwen4-image: Qwen 4 35B-A3B's engine (engine/engine_qwen4, QSA wired) on a prompt with images against llama.cpp's
// own run of it (eklow-oracle --mmproj ... --image ... --prompt-file ..., case directory CASE: tokens.json with -1 for an image's
// rows and each image's first sequence index, rotary start, grid; image_K.f32, the oracle's rows; logits.f32 for the last
// --logits-last positions; index.json).
//
//   eklow-engine-run-qwen4-image --model FIRST_SHARD.gguf --case CASE [--rows DIR] [--chunk N] [--logits N] [--gen N] [--kv-pool N]
//                                [--experts PROFILE.json] [--experts-per-layer N] [--cpu-threads N]
//
// --rows DIR: eklow-vision-qwen's rows (image_K.f32 and images.json, --out DIR) instead of the oracle's. The prompt runs in chunks cut
// at image boundaries (an image is never split; --chunk must hold the largest). Reports the last positions' logits against llama.cpp's
// (top-1 agreement, mean KL), then --gen greedy tokens (ids) fed back with the rope_delta the images left.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "core/json.hpp"
#include "core/json_value.hpp"
#include "engine/engine_qwen4.hpp"
#include "engine/extras_qwen4.hpp"
#include "engine/qsa_extras.hpp"
#include "model/image_rows.hpp"
#include "model/qwen4.hpp"
#include "rt/device.hpp"

using namespace eklow;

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

json::Value read_json(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  return json::parse(std::string((std::istreambuf_iterator<char>(in)), {}));
}
int64_t num(const json::Value& v, const char* k) { return std::atoll(v.find(k)->int_digits().c_str()); }

std::vector<float> read_f32(const std::string& path, int64_t n) {
  std::vector<float> v(static_cast<size_t>(n));
  std::ifstream in(path, std::ios::binary);
  in.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4));
  if (!in) throw std::runtime_error("short read of " + path);
  return v;
}

void compare_logits(const float* ref, const float* got, int64_t V, bool& agree, double& kl) {
  int64_t ia = 0, ib = 0;
  double ma = ref[0], mb = got[0];
  for (int64_t v = 1; v < V; ++v) {
    if (ref[v] > ma) ma = ref[v], ia = v;
    if (got[v] > mb) mb = got[v], ib = v;
  }
  agree = ia == ib;
  double za = 0, zb = 0;
  for (int64_t v = 0; v < V; ++v) za += std::exp(double(ref[v]) - ma), zb += std::exp(double(got[v]) - mb);
  kl = 0;
  for (int64_t v = 0; v < V; ++v) {
    const double pa = std::exp(double(ref[v]) - ma) / za, lpb = double(got[v]) - mb - std::log(zb);
    if (pa > 1e-12) kl += pa * (std::log(pa) - lpb);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, case_dir, rows_dir, profile;
  int64_t chunk = 512, logits = 16, gen = 0, kv_pool = 4096, epl = -1;
  bool verbose = false;
  std::string ref_logits;  // another run's case directory whose logits.f32 is the reference (the CUDA run, where --case is the CPU run)
  bool band_only = false;  // compare --case's logits with --ref-logits's and stop (llama.cpp's own CPU / CUDA spread)
  int sabotage = 0;  // test: 1 the grid as one row (nx = n, ny = 1), 2 the grid transposed (nx, ny swapped)
  int cpu_threads = 8;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--model") model_path = next();
    else if (a == "--case") case_dir = next();
    else if (a == "--rows") rows_dir = next();
    else if (a == "--chunk") chunk = std::atoll(next().c_str());
    else if (a == "--logits") logits = std::atoll(next().c_str());
    else if (a == "--verbose") verbose = true;
    else if (a == "--ref-logits") ref_logits = next();
    else if (a == "--band-only") band_only = true;
    else if (a == "--sabotage") sabotage = std::atoi(next().c_str());
    else if (a == "--gen") gen = std::atoll(next().c_str());
    else if (a == "--kv-pool") kv_pool = std::atoll(next().c_str());
    else if (a == "--experts") profile = next();
    else if (a == "--experts-per-layer") epl = std::atoll(next().c_str());
    else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (model_path.empty() || case_dir.empty()) {
    std::fprintf(stderr, "usage: eklow-engine-run-qwen4-image --model FIRST_SHARD --case CASE [--rows DIR] [--chunk N] [--logits N] [--gen N]\n");
    return 2;
  }
  try {
    const json::Value tk = read_json(case_dir + "/tokens.json"), ix = read_json(case_dir + "/index.json");
    std::vector<int32_t> ids;
    for (const auto& v : tk.find("ids")->items()) ids.push_back(int32_t(std::atoll(v.int_digits().c_str())));
    const int64_t N = int64_t(ids.size()), V = num(ix, "n_vocab"), n_logit_rows = num(ix, "logits_rows");
    const int64_t R = std::min(logits, n_logit_rows);
    constexpr int32_t kPad = 248056;
    // the images: spans, rows
    std::vector<model::ImageRows> spans;
    std::vector<std::vector<float>> rows;
    const model::Qwen4Config* mcp = nullptr;
    (void)mcp;
    int64_t k = 0;
    for (const auto& im : tk.find("images")->items()) {
      model::ImageRows s;
      s.offset = num(im, "pos"), s.n = num(im, "n"), s.nx = num(im, "nx"), s.ny = num(im, "ny");
      for (int64_t j = 0; j < s.n; ++j) {
        if (ids[size_t(s.offset + j)] != -1) throw std::runtime_error("an image's rows are not -1 in tokens.json");
        ids[size_t(s.offset + j)] = kPad;
      }
      rows.push_back(read_f32((rows_dir.empty() ? case_dir : rows_dir) + "/image_" + std::to_string(k) + ".f32", s.n * 2048));
      spans.push_back(s);
      ++k;
    }
    for (size_t i = 0; i < spans.size(); ++i) spans[i].rows = rows[i].data();
    for (int32_t t : ids)
      if (t < 0) throw std::runtime_error("negative ids left (an image row not covered by images)");
    std::printf("prompt: %lld tokens, %zu images\n", (long long)N, spans.size());

    if (band_only) {
      auto load = [&](const std::string& d) {
        std::vector<float> v(static_cast<size_t>(n_logit_rows * V));
        std::ifstream in(d + "/logits.f32", std::ios::binary);
        in.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
        if (!in) throw std::runtime_error("short read of " + d + "/logits.f32");
        return v;
      };
      const auto a = load(ref_logits.empty() ? case_dir : ref_logits), b = load(case_dir);
      int64_t agree = 0;
      double klsum = 0, klmax = 0;
      for (int64_t r = R > 0 ? n_logit_rows - R : 0; r < n_logit_rows; ++r) {
        bool ag;
        double kl;
        compare_logits(&a[size_t(r * V)], &b[size_t(r * V)], V, ag, kl);
        agree += ag, klsum += kl, klmax = std::max(klmax, kl);
        if (verbose) std::printf("  position %lld: top-1 %s, KL %.3e\n", (long long)(N - n_logit_rows + r), ag ? "agrees" : "differs", kl);
      }
      std::printf("%s against %s: last %lld positions, top-1 agrees at %lld, mean KL %.3e, worst %.3e\n", case_dir.c_str(), ref_logits.c_str(), (long long)R, (long long)agree,
                  klsum / double(std::max<int64_t>(R, 1)), klmax);
      return 0;
    }
    sycl::queue q(rt::pick_device(), sycl::property::queue::in_order());
    model::Qwen4Model model(shards_of(model_path));
    const model::Qwen4Config& mc = model.config();
    engine::qwen4::Config cfg;
    cfg.n_slots = 1;
    cfg.max_batch = cfg.max_chunk = chunk;
    cfg.expert_profile = profile;
    cfg.experts_per_layer = epl;
    cfg.cpu_threads = cpu_threads;
    cfg.max_logits = std::max<int64_t>(64, R);
    engine::qwen4::QsaConfig qc;
    qc.n_slots = cfg.n_slots;
    qc.pool_positions = std::max<int64_t>(kv_pool, N + gen + 64);
    qc.max_rows = cfg.max_batch;
    auto qsa = engine::qwen4::make_qsa(q, model, qc);
    auto extras = std::make_unique<engine::qwen4::KernelExtras>(q, model, cfg.n_slots, cfg.max_batch, shards_of(model_path).back(), 8, std::move(qsa));
    engine::qwen4::Engine eng(q, model, cfg, std::move(extras));
    std::printf("engine up: %lld experts on the card, %lld on the CPU\n", (long long)eng.hot_experts(), (long long)eng.cold_experts());

    // prefill in chunks cut at image boundaries
    std::vector<float> last;
    int64_t delta = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t s = 0; s < N;) {
      int64_t n = std::min<int64_t>(chunk, N - s);
      std::vector<model::ImageRows> cs;
      for (const auto& im : spans) {
        if (im.offset + im.n <= s) continue;
        if (im.offset >= s + n) break;
        if (im.offset > s) {
          n = im.offset - s;  // the chunk ends where the image starts
          break;
        }
        if (im.offset + im.n > s + n) throw std::runtime_error("an image is larger than --chunk");
        model::ImageRows c = im;
        c.offset -= s;
        cs.push_back(c);
      }
      // (a chunk cut before an image ends before it: recompute the spans inside the shortened chunk)
      cs.clear();
      for (const auto& im : spans)
        if (im.offset >= s && im.offset + im.n <= s + n) {
          model::ImageRows c = im;
          c.offset -= s;
          cs.push_back(c);
        }
      if (sabotage == 1) for (auto& m : cs) m.nx = m.n, m.ny = 1;
      if (sabotage == 2) for (auto& m : cs) std::swap(m.nx, m.ny);
      engine::qwen4::Chunk c;
      c.slot = 0;
      c.start_pos = s;
      c.tokens.assign(ids.begin() + s, ids.begin() + s + n);
      c.images = cs;
      c.rope_delta = delta;
      if (sabotage == 2 || sabotage == 3) c.rope_delta = 0;
      if (sabotage == 3) for (auto& m : c.images) m.nx = 1, m.ny = m.n;
      c.logits_rows = s + n >= N ? std::min<int64_t>(R, n) : 0;
      auto lg = eng.step({c});
      delta = model::rope_delta_after(delta, cs);
      if (!lg.empty()) last = std::move(lg);
      s += n;
    }
    std::printf("prefill: %.2f s, rope_delta %lld (next rotary position %lld)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                (long long)delta, (long long)(N - delta));
    // llama.cpp's logits of the last positions
    std::vector<float> ref(static_cast<size_t>(n_logit_rows * V));
    {
      std::ifstream in((ref_logits.empty() ? case_dir : ref_logits) + "/logits.f32", std::ios::binary);
      in.read(reinterpret_cast<char*>(ref.data()), std::streamsize(ref.size() * 4));
      if (!in) throw std::runtime_error("short read of logits.f32");
    }
    const int64_t have = int64_t(last.size()) / V;
    int64_t agree = 0;
    double klsum = 0, klmax = 0;
    for (int64_t r = 0; r < have; ++r) {
      bool a;
      double kl;
      compare_logits(&ref[size_t(n_logit_rows - have + r) * size_t(V)], &last[size_t(r * V)], V, a, kl);
      agree += a;
      if (verbose) std::printf("  row %lld (position %lld): top-1 %s, KL %.3e\n", (long long)r, (long long)(N - have + r), a ? "agrees" : "differs", kl);
      klsum += kl;
      klmax = std::max(klmax, kl);
    }
    std::printf("logits of the last %lld positions: top-1 agrees at %lld, mean KL(llama.cpp || eklow) %.3e, worst %.3e\n", (long long)have, (long long)agree,
                klsum / double(std::max<int64_t>(have, 1)), klmax);
    // greedy tokens
    if (gen > 0 && have > 0) {
      auto argmax = [&](const float* p) { return int32_t(std::max_element(p, p + V) - p); };
      std::printf("greedy ids:");
      const int32_t t0g = argmax(&last[size_t((have - 1) * V)]);
      // gen steps from the prefill's end: rope_delta given explicitly (as the caller of a slot that has none tracked would), or -1 (the engine's)
      auto run_gen = [&](int64_t rd, std::vector<float>& logits) {
        std::vector<int32_t> out;
        int32_t t = t0g;
        for (int64_t g = 0; g < gen; ++g) {
          out.push_back(t);
          engine::qwen4::Chunk c;
          c.slot = 0;
          c.start_pos = N + g;
          c.tokens = {t};
          c.rope_delta = rd;
          c.logits_rows = 1;
          const auto lg = eng.step({c});
          logits.insert(logits.end(), lg.begin(), lg.end());
          t = argmax(lg.data());
        }
        return out;
      };
      if (sabotage == 0 && eng.rope_delta(0) != delta) std::printf("\nMISMATCH: the engine tracks rope_delta %lld, the driver %lld\n", (long long)eng.rope_delta(0), (long long)delta);
      auto snap = eng.snapshot(0);
      std::vector<float> l1, l2;
      const auto ids1 = run_gen(delta, l1);
      for (int32_t t : ids1) std::printf(" %d", t);
      eng.rewind(0, snap);
      const bool carried = eng.rope_delta(0) == (sabotage == 0 ? delta : eng.rope_delta(0)) && eng.length(0) == N;
      const auto ids2 = run_gen(-1, l2);  // the engine's own rope_delta, restored by the snapshot
      std::printf("\nsnapshot after the prefill, rewind, the same greedy steps with the slot's own rope_delta (%lld): ids %s, logits %s%s\n", (long long)eng.rope_delta(0),
                  ids1 == ids2 ? "identical" : "DIFFER", l1 == l2 ? "bit for bit equal" : "DIFFER", carried ? "" : " (length or delta not restored)");
      eng.drop(snap);
      std::printf("\n");
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
