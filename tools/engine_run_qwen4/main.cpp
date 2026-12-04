// eklow-engine-run-qwen4: Qwen 4 35B-A3B's serving engine (engine/engine_qwen4) over one of Q0's prompts (llama.cpp 59b71652's
// dumps, ~/Software/eklow-data/qwen4/q0/fwd/CASE), with every module held to llama.cpp's tensors.
//
//   eklow-engine-run-qwen4 --model FIRST_SHARD.gguf --q0 DIR [--teacher] [--chunk N] [--layers 0,3,...] [--experts-per-layer N]
//                          [--experts PROFILE.json] [--band CPU_DIR] [--cpu-threads N] [--decode-bench N] [--logits N] [--out DIR] [--verbose]
//
// DIR is a case's dump directory (index.json, tokens.json, the .f32 tensors). The prompt is prefilled in chunks of --chunk tokens.
// --teacher: each stage that the hyper-connections, the n-gram embedding and the QSA attention would compute (the kernels of
// branch qwen4/kernels, not wired into this tree yet) is replaced by llama.cpp's tensor (hc_mixed, hc_inject, hc_combine,
// attn_output and l_last), so the Gated DeltaNet layers, the experts (hot and cold), the shared expert, the router and the
// attention's heads are each run on llama.cpp's own inputs. Without --teacher the Extras must exist (they do not yet: the run says so).
// The report: per tensor kind, the relative L2 error against Q0 over all positions (the worst layer and the median layer), and the
// router's top-8 agreement per layer. --decode-bench N then steps N single decode tokens on the teacher's rows (positions continue
// past the prompt, the teacher's rows repeat) and reports the time a token takes, with the placement used.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "core/json.hpp"
#include "core/json_value.hpp"
#include "engine/engine_qwen4.hpp"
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

std::vector<int64_t> list(const std::string& s) {
  std::vector<int64_t> out;
  std::stringstream ss(s);
  for (std::string p; std::getline(ss, p, ',');)
    if (!p.empty()) out.push_back(std::atoll(p.c_str()));
  return out;
}

struct Entry {
  std::string file;
  std::vector<int64_t> ne;
  std::string type;
};

// Q0's dump directory: index.json names each tensor's file and ggml shape; tensors are read by slices of rows (the last dimension).
struct Q0 {
  std::filesystem::path dir;
  std::map<std::string, Entry> idx;
  std::vector<int32_t> tokens;
  int64_t n_tokens = 0, first_position = 0;  // the dumps hold positions first_position .. n_tokens - 1 (llama.cpp's --dump-last)

  explicit Q0(const std::string& d) : dir(d) {
    auto read = [&](const char* name) {
      std::ifstream in(dir / name);
      if (!in) throw std::runtime_error("cannot read " + (dir / name).string());
      return json::parse(std::string((std::istreambuf_iterator<char>(in)), {}));
    };
    const json::Value ix = read("index.json");
    n_tokens = std::atoll(ix.find("n_tokens")->int_digits().c_str());
    if (const json::Value* fp = ix.find("first_position")) first_position = std::atoll(fp->int_digits().c_str());
    for (const auto& t : ix.find("tensors")->items()) {
      Entry e;
      e.file = t.find("file")->as_string();
      e.type = t.find("type")->as_string();
      for (const auto& v : t.find("ne")->items()) e.ne.push_back(std::atoll(v.int_digits().c_str()));
      idx[t.find("name")->as_string()] = e;
    }
    const json::Value tk = read("tokens.json");
    for (const auto& v : tk.find("ids")->items()) tokens.push_back(int32_t(std::atoll(v.int_digits().c_str())));
  }
  bool has(const std::string& n) const { return idx.count(n) != 0; }
  // elements per row: all dimensions but the last non-1 (the tokens)
  int64_t row_width(const std::string& n) const {
    const auto& ne = idx.at(n).ne;
    int64_t last = 3;
    while (last > 0 && ne[size_t(last)] == 1) --last;
    int64_t w = 1;
    for (int64_t i = 0; i < last; ++i) w *= ne[size_t(i)];
    return w;
  }
  std::vector<float> rows(const std::string& n, int64_t first, int64_t count) const {
    const int64_t w = row_width(n);
    first -= first_position;
    std::vector<float> v(size_t(w * count));
    std::ifstream in(dir / idx.at(n).file, std::ios::binary);
    in.seekg(std::streamoff(first * w * 4));
    in.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
    if (!in) throw std::runtime_error("short read of " + n);
    return v;
  }
  std::vector<int32_t> rows_i32(const std::string& n, int64_t first, int64_t count, int64_t w) const {
    first -= first_position;
    std::vector<int32_t> v(size_t(w * count));
    std::ifstream in(dir / idx.at(n).file, std::ios::binary);
    in.seekg(std::streamoff(first * w * 4));
    in.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
    if (!in) throw std::runtime_error("short read of " + n);
    return v;
  }
};

struct Stat {
  double num = 0, den = 0, maxabs = 0, refmax = 0;
};

std::string kind_of(const std::string& name) {  // "linear_attn_out-12" -> "linear_attn_out", with the FFN side's "#1" kept
  const size_t d = name.rfind('-');
  std::string k = name.substr(0, d);
  if (name.size() > 2 && name.compare(name.size() - 2, 2, "#1") == 0) k += "#1";
  return k;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, q0_dir, profile, out_dir, band_dir;
  bool teacher_on = false, verbose = false;
  int64_t chunk = 512, decode_bench = 0, logits = 0, epl = -1;
  int cpu_threads = 8;
  std::vector<int64_t> layers;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--model") model_path = next();
    else if (a == "--q0") q0_dir = next();
    else if (a == "--teacher") teacher_on = true;
    else if (a == "--chunk") chunk = std::atoll(next().c_str());
    else if (a == "--layers") layers = list(next());
    else if (a == "--experts-per-layer") epl = std::atoll(next().c_str());
    else if (a == "--experts") profile = next();
    else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
    else if (a == "--decode-bench") decode_bench = std::atoll(next().c_str());
    else if (a == "--logits") logits = std::atoll(next().c_str());
    else if (a == "--out") out_dir = next();
    else if (a == "--verbose") verbose = true;
    else if (a == "--band") band_dir = next();
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (model_path.empty() || q0_dir.empty()) {
    std::fprintf(stderr, "usage: eklow-engine-run-qwen4 --model FIRST_SHARD --q0 DIR [--teacher] [--chunk N] [--experts-per-layer N] ...\n");
    return 2;
  }
  try {
    Q0 q0(q0_dir);
    sycl::queue q(rt::pick_device(), sycl::property::queue::in_order());
    model::Qwen4Model model(shards_of(model_path));
    const model::Qwen4Config& mc = model.config();
    engine::qwen4::Config cfg;
    cfg.n_slots = 1;
    cfg.max_batch = cfg.max_chunk = chunk;
    cfg.expert_profile = profile;
    cfg.experts_per_layer = epl;
    cfg.cpu_threads = cpu_threads;
    const auto t0 = std::chrono::steady_clock::now();
    engine::qwen4::Engine eng(q, model, cfg);
    std::printf("engine up in %.1f s: %lld experts on the card, %lld on the CPU (%.1f GiB of host memory), %.2f GiB of weights on the card, %.0f MB free at placement\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), (long long)eng.hot_experts(), (long long)eng.cold_experts(),
                double(eng.host_expert_bytes()) / 1073741824.0, double(eng.weight_bytes()) / 1073741824.0, double(eng.free_at_placement()) / 1e6);

    const int64_t N = int64_t(q0.tokens.size());
    std::printf("prompt: %lld tokens (Q0 has %lld)\n", (long long)N, (long long)q0.n_tokens);
    std::map<std::string, Stat> stats;  // by tensor name
    std::map<int, std::pair<int64_t, int64_t>> route;  // layer -> (tokens whose top-8 set matches, tokens)
    std::set<std::string> want;
    auto layer_ok = [&](int il) { return layers.empty() || std::find(layers.begin(), layers.end(), il) != layers.end(); };
    const char* kinds[] = {"z", "alpha", "beta", "attn_output", "linear_attn_out", "Qcur", "Kcur#1", "Vcur", "ffn_moe_logits", "ffn_moe_weights_norm",
                           "ffn_moe_out", "ffn_shexp_gated", "ffn_out", "l_last", "hc_combine", "hc_mixed", "hc_mixed#1"};
    for (int il = 0; il < mc.n_layer; ++il)
      if (layer_ok(il))
        for (const char* k : kinds) {
          std::string base = k;
          const bool ffn = base.size() > 2 && base.compare(base.size() - 2, 2, "#1") == 0;
          if (ffn) base = base.substr(0, base.size() - 2);
          const std::string n = base + "-" + std::to_string(il) + (ffn ? "#1" : "");
          if (q0.has(n)) want.insert(n);
        }

    if (!band_dir.empty()) {
      // llama.cpp's own noise: its CPU run's dumps (free-running, so errors accumulate along the layers) against the CUDA run's (Q0)
      Q0 cpu(band_dir);
      std::map<std::string, std::vector<std::pair<double, int>>> bk;
      for (const auto& n : want) {
        if (!cpu.has(n)) continue;
        const std::vector<float> a = q0.rows(n, q0.first_position, q0.n_tokens - q0.first_position), b = cpu.rows(n, q0.first_position, q0.n_tokens - q0.first_position);
        double num = 0, den = 0;
        for (size_t i = 0; i < a.size(); ++i) num += (double(a[i]) - double(b[i])) * (double(a[i]) - double(b[i])), den += double(a[i]) * double(a[i]);
        bk[kind_of(n)].push_back({den > 0 ? std::sqrt(num / den) : std::sqrt(num), std::atoi(n.c_str() + n.rfind('-') + 1)});
      }
      std::printf("llama.cpp CPU against CUDA (Q0), free-running, relative L2 over all positions\n%-24s %8s %12s %12s %12s\n", "tensor", "layers", "median", "worst", "worst layer");
      for (auto& [k, v] : bk) {
        std::sort(v.begin(), v.end());
        std::printf("%-24s %8zu %12.3e %12.3e %12d\n", k.c_str(), v.size(), v[v.size() / 2].first, v.back().first, v.back().second);
      }
      return 0;
    }
    int64_t cur_start = 0, cur_n = 0;
    model::DumpSink sink;
    sink.wants = [&](const std::string& n) {
      if (n.compare(0, 14, "ffn_moe_topk-") == 0) return layer_ok(std::atoi(n.c_str() + 13));
      return want.count(n) != 0;
    };
    sink.put = [&](const std::string& n, const std::vector<float>& data, const std::vector<int64_t>&) {
      if (n.compare(0, 14, "ffn_moe_topk-") == 0) {
        const int il = std::atoi(n.c_str() + 13);
        const std::string an = "ffn_moe_argsort-" + std::to_string(il);
        if (!q0.has(an)) return;
        const auto ref = q0.rows_i32(an, cur_start, cur_n, mc.n_expert);
        auto& r = route[il];
        for (int64_t t = 0; t < cur_n; ++t) {
          std::set<int> a, b;
          for (int i = 0; i < mc.n_expert_used; ++i) a.insert(int(data[size_t(t * mc.n_expert_used + i)])), b.insert(ref[size_t(t * mc.n_expert + i)]);
          r.first += a == b;
          r.second += 1;
        }
        return;
      }
      const std::vector<float> ref = q0.rows(n, cur_start, cur_n);
      if (ref.size() != data.size()) {
        std::fprintf(stderr, "%s: %zu values, Q0 has %zu\n", n.c_str(), data.size(), ref.size());
        return;
      }
      Stat& s = stats[n];
      for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(data[i]) - double(ref[i]);
        s.num += d * d;
        s.den += double(ref[i]) * double(ref[i]);
        s.maxabs = std::max(s.maxabs, std::fabs(d));
        s.refmax = std::max(s.refmax, double(std::fabs(ref[i])));
      }
    };
    // llama.cpp's tensors as the stages' replacements (for the chunk being run); in the decode bench the rows repeat past the prompt
    bool bench = false;
    int64_t bench_row = 0;
    engine::qwen4::Teacher teacher = [&](const std::string& name, std::vector<float>& out) {
      static const std::set<std::string> kinds_forced = {"hc_mixed", "hc_inject", "hc_combine", "attn_output", "l_last", "hc_mixed#1", "hc_inject#1"};
      if (!kinds_forced.count(kind_of(name))) return false;
      if (!q0.has(name)) return false;
      if (kind_of(name) == "attn_output") {
        // GDN layers have a scan output of that name (not a stage result): only the attention layers' o-projection output is replaced
        const int il = std::atoi(name.c_str() + name.rfind('-') + 1);
        if (mc.recurrent[size_t(il)]) return false;
      }
      out = bench ? q0.rows(name, q0.first_position + bench_row % (N - q0.first_position), 1) : q0.rows(name, cur_start, cur_n);
      return true;
    };

    // prefill in chunks
    const auto tp0 = std::chrono::steady_clock::now();
    if (q0.first_position > 0) {
      std::printf("Q0's dumps start at position %lld: the earlier positions are not run (the DeltaNet state of the rest starts from zero, so the DeltaNet layers' numbers below are not meaningful; everything else is per position)\n", (long long)q0.first_position);
      eng.skip(0, q0.first_position);
    }
    for (int64_t s = q0.first_position; s < N; s += chunk) {
      cur_start = s;
      cur_n = std::min<int64_t>(chunk, N - s);
      engine::qwen4::Chunk c;
      c.slot = 0;
      c.start_pos = s;
      c.tokens.assign(q0.tokens.begin() + s, q0.tokens.begin() + s + cur_n);
      c.logits_rows = logits;
      const auto ts = std::chrono::steady_clock::now();
      eng.step({c}, &sink, teacher_on ? &teacher : nullptr);
      if (verbose) std::printf("chunk %lld..%lld: %.2f s\n", (long long)s, (long long)(s + cur_n), std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count());
    }
    const double pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    std::printf("prefill of %lld tokens with dumps: %.2f s\n", (long long)N, pf);

    // the report: by kind, the worst layer and the median layer
    std::map<std::string, std::vector<std::pair<double, int>>> by_kind;
    for (const auto& [n, s] : stats) {
      const double rel = s.den > 0 ? std::sqrt(s.num / s.den) : std::sqrt(s.num);
      by_kind[kind_of(n)].push_back({rel, std::atoi(n.c_str() + n.rfind('-') + 1)});
      if (verbose) std::printf("  %-28s rel L2 %.3e  max abs %.3e (ref max %.3e)\n", n.c_str(), rel, s.maxabs, s.refmax);
    }
    std::printf("\n%-24s %8s %12s %12s %12s\n", "tensor", "layers", "median relL2", "worst relL2", "worst layer");
    for (auto& [k, v] : by_kind) {
      std::sort(v.begin(), v.end());
      std::printf("%-24s %8zu %12.3e %12.3e %12d\n", k.c_str(), v.size(), v[v.size() / 2].first, v.back().first, v.back().second);
    }
    if (!route.empty()) {
      int64_t same = 0, tot = 0;
      int worst = -1;
      double worst_frac = 2;
      for (const auto& [il, r] : route) {
        same += r.first, tot += r.second;
        const double f = double(r.first) / double(std::max<int64_t>(1, r.second));
        if (f < worst_frac) worst_frac = f, worst = il;
      }
      std::printf("router top-8 sets equal to llama.cpp's: %lld of %lld (%.3f%%), worst layer %d at %.3f%%\n", (long long)same, (long long)tot,
                  100.0 * double(same) / double(std::max<int64_t>(1, tot)), worst, 100.0 * worst_frac);
    }

    if (decode_bench > 0) {
      bench = true;
      std::vector<double> ms;
      for (int64_t i = 0; i < decode_bench; ++i) {
        bench_row = N + i;
        engine::qwen4::Chunk c;
        c.slot = 0;
        c.start_pos = N + i;
        c.tokens = {q0.tokens[size_t((N + i) % N)]};
        c.logits_rows = 0;
        const auto ts = std::chrono::steady_clock::now();
        eng.step({c}, nullptr, &teacher);
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count());
      }
      std::sort(ms.begin(), ms.end());
      double sum = 0;
      for (double v : ms) sum += v;
      std::printf("decode (1 token a step, teacher rows, no head, no hyper-connections or attention): median %.2f ms, mean %.2f ms, min %.2f, max %.2f over %lld steps\n",
                  ms[ms.size() / 2], sum / double(ms.size()), ms.front(), ms.back(), (long long)decode_bench);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
