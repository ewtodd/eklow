// eklow-engine-run-qwen4: Qwen 4 35B-A3B's serving engine (engine/engine_qwen4) over one of Q0's prompts (llama.cpp 59b71652's
// dumps, ~/Software/eklow-data/qwen4/q0/fwd/CASE), with every module held to llama.cpp's tensors.
//
//   eklow-engine-run-qwen4 --model FIRST_SHARD.gguf --q0 DIR [--teacher | --teacher-attn | --extras] [--chunk N] [--layers 0,3,...] [--experts-per-layer N]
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
#include <functional>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "core/json.hpp"
#include "core/json_value.hpp"
#include <level_zero/ze_api.h>
#include <level_zero/layers/zel_tracing_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include "engine/engine_qwen4.hpp"
#include "engine/extras_qwen4.hpp"
#include "engine/qsa_extras.hpp"
#include "model/qwen4.hpp"
#include "rt/device.hpp"

using namespace eklow;

namespace {

// EKLOW_TRACE=1: a step's kernels on the card, by the Level Zero loader's tracing layer: each kernel (and copy) appended
// to a command list gets a global timestamp written after it, so that the time from one to the next is that kernel and
// the gap before it. Printed per kernel name for the 10th decode step (speed work).
struct Tracer {
  zel_tracer_handle_t h = nullptr;
  uint64_t* ts = nullptr;  // host memory the card writes
  static constexpr size_t kMax = 16384;
  std::vector<std::string> names;
  bool on = false;
  double ns_per_tick = 1;
  void stamp(ze_command_list_handle_t cl, std::string name) {
    if (!on || names.size() >= kMax) return;
    on = false;  // our own append below is not traced
    zeCommandListAppendWriteGlobalTimestamp(cl, ts + names.size(), nullptr, 0, nullptr);
    on = true;
    names.push_back(std::move(name));
  }
};
Tracer g_tr;

void tracer_start(sycl::queue& q) {
  ze_context_handle_t zc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  ze_device_handle_t zd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
  ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
  void* p = nullptr;
  if (zeMemAllocHost(zc, &hd, Tracer::kMax * 8, 64, &p) != ZE_RESULT_SUCCESS) throw std::runtime_error("trace: host memory");
  g_tr.ts = static_cast<uint64_t*>(p);
  ze_device_properties_t dp{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
  zeDeviceGetProperties(zd, &dp);
  g_tr.ns_per_tick = double(dp.timerResolution);  // with ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: nanoseconds a tick
  zel_tracer_desc_t td{ZEL_STRUCTURE_TYPE_TRACER_EXP_DESC, nullptr, &g_tr};
  if (zelTracerCreate(&td, &g_tr.h) != ZE_RESULT_SUCCESS) throw std::runtime_error("trace: zelTracerCreate (ZE_ENABLE_TRACING_LAYER=1?)");
  zel_core_callbacks_t ep{};
  ep.CommandList.pfnAppendLaunchKernelCb = [](ze_command_list_append_launch_kernel_params_t* pr, ze_result_t, void* ud, void**) {
    auto* t = static_cast<Tracer*>(ud);
    if (!t->on) return;
    size_t n = 0;
    zeKernelGetName(*pr->phKernel, &n, nullptr);
    std::string name(n, '\0');
    zeKernelGetName(*pr->phKernel, &n, name.data());
    t->stamp(*pr->phCommandList, name.c_str());
  };
  ep.CommandList.pfnAppendMemoryCopyCb = [](ze_command_list_append_memory_copy_params_t* pr, ze_result_t, void* ud, void**) {
    static_cast<Tracer*>(ud)->stamp(*pr->phCommandList, "(copy)");
  };
  ep.CommandList.pfnAppendBarrierCb = [](ze_command_list_append_barrier_params_t* pr, ze_result_t, void* ud, void**) {
    static_cast<Tracer*>(ud)->stamp(*pr->phCommandList, "(barrier)");
  };
  zelTracerSetEpilogues(g_tr.h, &ep);
  zelTracerSetEnabled(g_tr.h, true);
}

void tracer_print() {
  // a kernel's time: from the previous stamp to its own (its run and the gap before it); the first has none
  struct Agg {
    int n = 0;
    double us = 0;
  };
  std::map<std::string, Agg> agg;
  double total = 0;
  for (size_t i = 1; i < g_tr.names.size(); ++i) {
    std::string nm = g_tr.names[i];
    // shorten the mangled names: drop the template arguments past the first 60 characters
    if (nm.size() > 70) nm = nm.substr(0, 70);
    const double us = double(g_tr.ts[i] - g_tr.ts[i - 1]) * g_tr.ns_per_tick * 1e-3;
    agg[nm].n++, agg[nm].us += us, total += us;
  }
  if (const char* full = std::getenv("EKLOW_TRACE_FULL")) {  // every command in order: the time since the previous one (us), the kernel
    if (FILE* fp = std::fopen(full, "w")) {
      for (size_t i = 1; i < g_tr.names.size(); ++i) std::fprintf(fp, "%8.1f  %s\n", double(g_tr.ts[i] - g_tr.ts[i - 1]) * g_tr.ns_per_tick * 1e-3, g_tr.names[i].substr(0, 90).c_str());
      std::fclose(fp);
    }
  }
  std::vector<std::pair<std::string, Agg>> v(agg.begin(), agg.end());
  std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
  std::printf("trace: %zu commands, %.1f us from the first to the last\n", g_tr.names.size(), total);
  for (const auto& [nm, a] : v) std::printf("  %8.1f us %5d x %6.1f us  %s\n", a.us, a.n, a.us / a.n, nm.c_str());
}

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

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string p; std::getline(ss, p, ',');)
    if (!p.empty()) out.push_back(p);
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
  int64_t n_tokens = 0, first_position = 0, logits_first = 0;  // the dumps hold positions first_position .. n_tokens - 1 (llama.cpp's --dump-last)

  explicit Q0(const std::string& d) : dir(d) {
    auto read = [&](const char* name) {
      std::ifstream in(dir / name);
      if (!in) throw std::runtime_error("cannot read " + (dir / name).string());
      return json::parse(std::string((std::istreambuf_iterator<char>(in)), {}));
    };
    const json::Value ix = read("index.json");
    n_tokens = std::atoll(ix.find("n_tokens")->int_digits().c_str());
    if (const json::Value* fp = ix.find("first_position")) first_position = std::atoll(fp->int_digits().c_str());
    logits_first = first_position;
    if (const json::Value* lf = ix.find("logits_first")) logits_first = std::atoll(lf->int_digits().c_str());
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
    first -= n == "result_output" ? logits_first : first_position;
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

// top-1 agreement and mean KL(ref || got) over R rows of V logits
void compare_logits(const std::vector<float>& ref, const std::vector<float>& got, int64_t R, int64_t V, int64_t& agree, double& kl_mean) {
  agree = 0;
  double kl = 0;
  for (int64_t r = 0; r < R; ++r) {
    const float *a = &ref[size_t(r * V)], *b = &got[size_t(r * V)];
    int64_t ia = 0, ib = 0;
    double ma = a[0], mb = b[0];
    for (int64_t v = 1; v < V; ++v) {
      if (a[v] > ma) ma = a[v], ia = v;
      if (b[v] > mb) mb = b[v], ib = v;
    }
    agree += ia == ib;
    double za = 0, zb = 0;
    for (int64_t v = 0; v < V; ++v) za += std::exp(double(a[v]) - ma), zb += std::exp(double(b[v]) - mb);
    double k = 0;
    for (int64_t v = 0; v < V; ++v) {
      const double pa = std::exp(double(a[v]) - ma) / za, lpb = double(b[v]) - mb - std::log(zb);
      if (pa > 1e-12) k += pa * (std::log(pa) - lpb);
    }
    kl += k;
  }
  kl_mean = kl / double(std::max<int64_t>(R, 1));
}

}  // namespace

int main(int argc, char** argv) {
  // the server's runtime for Qwen 4 (tools/server/main.cpp): Level Zero's v2 adapter unless SYCL_UR_USE_LEVEL_ZERO_V2 is set (before any SYCL call)
  if (!std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2")) setenv("SYCL_UR_USE_LEVEL_ZERO_V2", "1", 1);
  if (std::getenv("EKLOW_TRACE")) setenv("ZE_ENABLE_TRACING_LAYER", "1", 1);
  std::string model_path, q0_dir, profile, out_dir, band_dir, profile_from, profile_out;
  bool teacher_noattn = false, want_picks = false, use_qsa = false, profile_on = false, teacher_on = false, teacher_attn = false, use_extras = false, verbose = false;
  int64_t group_n = 0;
  std::string eq_out;  // --eq-out FILE: the last prefill step's logits and then 12 one-row steps' (the prompt's first tokens as input), raw fp32: the groups-against-steps equality check
  int64_t gen_steps = 0, gen_chunk = 1, gen_both = 0, kv_pool = 70000, prefill_bench = 0, chunk = 512, decode_bench = 0, logits = 0, epl = -1;
  int cpu_threads = 8;
  std::string ab_opts;  // --ab a,b: interleaved rounds of --gen with the named engine options off, then on
  int64_t ab_rounds = 4;
  std::vector<int64_t> layers;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--model") model_path = next();
    else if (a == "--q0") q0_dir = next();
    else if (a == "--teacher") teacher_on = true;
    else if (a == "--teacher-noattn") teacher_on = use_extras = use_qsa = true, teacher_noattn = true;
    else if (a == "--teacher-attn") teacher_attn = use_extras = true;
    else if (a == "--extras") use_extras = true;
    else if (a == "--qsa") use_qsa = use_extras = true;
    else if (a == "--picks") want_picks = true;
    else if (a == "--kv-pool") kv_pool = std::atoll(next().c_str());
    else if (a == "--gen") gen_steps = std::atoll(next().c_str());
    else if (a == "--gen-chunk") gen_chunk = std::atoll(next().c_str());
    else if (a == "--gen-both") gen_both = std::atoll(next().c_str());  // after the prefill: the gen steps one row a step, then (rewound by a snapshot) in chunks of N rows
    else if (a == "--chunk") chunk = std::atoll(next().c_str());
    else if (a == "--group") group_n = std::atoll(next().c_str());
    else if (a == "--eq-out") eq_out = next();
    else if (a == "--layers") layers = list(next());
    else if (a == "--experts-per-layer") epl = std::atoll(next().c_str());
    else if (a == "--experts") profile = next();
    else if (a == "--ab") ab_opts = next();
    else if (a == "--rounds") ab_rounds = std::atoll(next().c_str());
    else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
    else if (a == "--decode-bench") decode_bench = std::atoll(next().c_str());
    else if (a == "--logits") logits = std::atoll(next().c_str());
    else if (a == "--out") out_dir = next();
    else if (a == "--verbose") verbose = true;
    else if (a == "--profile") profile_on = true;
    else if (a == "--bench-prefill") prefill_bench = std::atoll(next().c_str());
    else if (a == "--band") band_dir = next();
    else if (a == "--profile-from") profile_from = next();
    else if (a == "--profile-out") profile_out = next();
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (!profile_from.empty()) {
    // A routing profile from Q0's dumps: how often each expert is among a token's 8 in each layer, over the dumped positions of the
    // given case directories (comma-separated). It places the experts (--experts); a real traffic's profile should replace it.
    try {
      std::vector<std::vector<int64_t>> count(40, std::vector<int64_t>(256, 0));
      int64_t rows = 0;
      std::stringstream ss(profile_from);
      for (std::string d; std::getline(ss, d, ',');) {
        Q0 c(d);
        const int64_t n = c.n_tokens - c.first_position;
        rows += n;
        for (int il = 0; il < 40; ++il) {
          const std::string an = "ffn_moe_argsort-" + std::to_string(il);
          if (!c.has(an)) continue;
          const auto v = c.rows_i32(an, c.first_position, n, 256);
          for (int64_t t = 0; t < n; ++t)
            for (int i = 0; i < 8; ++i) ++count[size_t(il)][size_t(v[size_t(t * 256 + i)])];
        }
      }
      std::ofstream out(profile_out.empty() ? "profile.json" : profile_out);
      out << "{\"source\": \"llama.cpp 59b71652 top-8 routing of Q0's dumped positions: " << rows << " rows\", \"decode\": [\n";
      for (int il = 0; il < 40; ++il) {
        out << "[";
        for (int e = 0; e < 256; ++e) out << (e ? "," : "") << count[size_t(il)][size_t(e)];
        out << "]" << (il < 39 ? ",\n" : "\n");
      }
      out << "]}\n";
      std::printf("profile of %lld rows written\n", (long long)rows);
      return 0;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "error: %s\n", e.what());
      return 1;
    }
  }
  if (model_path.empty() || q0_dir.empty()) {
    std::fprintf(stderr, "usage: eklow-engine-run-qwen4 --model FIRST_SHARD --q0 DIR [--teacher] [--chunk N] [--experts-per-layer N] ...\n");
    return 2;
  }
  try {
    Q0 q0(q0_dir);
    sycl::queue q(rt::pick_device(), sycl::property::queue::in_order());
    if (std::getenv("EKLOW_TRACE")) tracer_start(q);
    model::Qwen4Model model(shards_of(model_path));
    const model::Qwen4Config& mc = model.config();
    engine::qwen4::Config cfg;
    cfg.n_slots = 1;
    cfg.max_batch = cfg.max_chunk = std::max<int64_t>(chunk, std::max<int64_t>(gen_both, gen_chunk));
    cfg.max_group = std::max<int64_t>(group_n, cfg.max_batch);  // --group N: a step is up to N tokens, run layer-major in sub-batches of --chunk
    cfg.expert_profile = profile;
    cfg.experts_per_layer = epl;
    cfg.cpu_threads = cpu_threads;
    cfg.max_logits = std::max<int64_t>(64, logits);
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<engine::qwen4::Extras> extras;
    // QSA's picks against llama.cpp's indexer_top_k (the dumped positions): per layer, the blocks mine and Q0's both hold over Q0's valid ones
    struct PickStat { double overlap = 0; int64_t n = 0, exact = 0; };
    std::map<int, PickStat> picks;
    std::map<int, std::vector<int32_t>> topk_cache;
    int64_t miss_total = 0, miss_steps = 0;
    std::function<void(const std::string&, int, int64_t, int, const std::vector<float>&)> stage_cb;  // QSA's stage outputs against Q0 (set below)
    if (use_extras) {
      std::unique_ptr<engine::qwen4::Extras> qsa;
      if (use_qsa) {
        engine::qwen4::QsaConfig qc;
        qc.n_slots = cfg.n_slots;
        qc.pool_positions = kv_pool;
        qc.max_rows = cfg.max_batch;
        if (want_picks) qc.on_picks = [&](int layer, int, int64_t pos, const int32_t* blocks, int n) {
          const std::string nmk = "indexer_top_k-" + std::to_string(layer);
          if (!q0.has(nmk) || pos < q0.first_position || pos >= q0.n_tokens) return;
          const auto& ne = q0.idx.at(nmk).ne;
          auto& v = topk_cache[layer];
          if (v.empty()) v = q0.rows_i32(nmk, q0.first_position, q0.n_tokens - q0.first_position, ne[0]);
          const int32_t* row = &v[size_t((pos - q0.first_position) * ne[0])];
          const int64_t nvis = (pos + 1) / 4;
          std::set<int32_t> ref;
          for (int64_t i = 0; i < ne[0]; ++i)
            if (row[i] >= 0 && row[i] < nvis) ref.insert(row[i]);
          std::set<int32_t> mine(blocks, blocks + n);
          int64_t both = 0;
          for (int32_t b : mine) both += ref.count(b);
          PickStat& st = picks[layer];
          st.overlap += ref.empty() ? 1.0 : double(both) / double(ref.size());
          st.exact += mine == ref;
          st.n += 1;
        };
        // the stage hook reads q and the attention back synchronously a layer: only for the per-stage table (--verbose / EKLOW_STAGE_CHECK=1), never in a timing run
        if (verbose || std::getenv("EKLOW_STAGE_CHECK")) qc.on_stage = [&](const std::string& nm, int layer, int, int64_t pos0, int n, const std::vector<float>& d) {
          if (stage_cb) stage_cb(nm, layer, pos0, n, d);
        };
        if (want_picks) qc.on_misses = [&](int, int, int64_t, int m) { miss_total += m; ++miss_steps; };
        qsa = engine::qwen4::make_qsa(q, model, qc);
      }
      extras = std::make_unique<engine::qwen4::KernelExtras>(q, model, cfg.n_slots, cfg.max_batch, shards_of(model_path).back(), 8, std::move(qsa));
    }
    engine::qwen4::Engine eng(q, model, cfg, std::move(extras));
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
        std::vector<float> a, b;
        try {
          a = q0.rows(n, q0.first_position, q0.n_tokens - q0.first_position), b = cpu.rows(n, q0.first_position, q0.n_tokens - q0.first_position);
        } catch (const std::exception&) {
          continue;
        }
        double num = 0, den = 0;
        for (size_t i = 0; i < a.size(); ++i) num += (double(a[i]) - double(b[i])) * (double(a[i]) - double(b[i])), den += double(a[i]) * double(a[i]);
        bk[kind_of(n)].push_back({den > 0 ? std::sqrt(num / den) : std::sqrt(num), std::atoi(n.c_str() + n.rfind('-') + 1)});
      }
      if (cpu.has("result_output") && q0.has("result_output") && logits > 0) {
        const int64_t R = logits, V = mc.n_vocab;
        int64_t agree = 0;
        double kl = 0;
        compare_logits(q0.rows("result_output", q0.n_tokens - R, R), cpu.rows("result_output", q0.n_tokens - R, R), R, V, agree, kl);
        std::printf("llama.cpp CPU against CUDA: logits of the last %lld positions: top-1 agrees at %lld, mean KL(CUDA || CPU) %.3e\n", (long long)R, (long long)agree, kl);
      }
      {
        int64_t same = 0, tot = 0;
        for (int il = 0; il < mc.n_layer; ++il) {
          const std::string an = "ffn_moe_argsort-" + std::to_string(il);
          if (!layer_ok(il) || !q0.has(an) || !cpu.has(an)) continue;
          const int64_t n = q0.n_tokens - q0.first_position;
          const auto a = q0.rows_i32(an, q0.first_position, n, mc.n_expert), b = cpu.rows_i32(an, q0.first_position, n, mc.n_expert);
          for (int64_t t = 0; t < n; ++t) {
            std::set<int> sa, sb;
            for (int i = 0; i < mc.n_expert_used; ++i) sa.insert(a[size_t(t * mc.n_expert + i)]), sb.insert(b[size_t(t * mc.n_expert + i)]);
            same += sa == sb;
            ++tot;
          }
        }
        std::printf("llama.cpp CPU against CUDA: router top-8 sets equal in %lld of %lld (%.3f%%)\n", (long long)same, (long long)tot, 100.0 * double(same) / double(std::max<int64_t>(1, tot)));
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
      if (n.compare(0, 13, "ffn_moe_topk-") == 0) return layer_ok(std::atoi(n.c_str() + 13));
      return want.count(n) != 0;
    };
    sink.put = [&](const std::string& n, const std::vector<float>& data, const std::vector<int64_t>&) {
      if (n.compare(0, 13, "ffn_moe_topk-") == 0) {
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
      std::vector<float> ref;
      try {
        ref = q0.rows(n, cur_start, cur_n);
      } catch (const std::exception&) {
        return;  // the dump directory lacks this tensor
      }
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
    stage_cb = [&](const std::string& nm, int layer, int64_t pos0, int n, const std::vector<float>& d) {
      const int64_t lo = std::max<int64_t>(pos0, q0.first_position);
      if (lo >= pos0 + n) return;
      const std::string full = nm + "-" + std::to_string(layer);
      std::vector<float> ref;
      try {
        if (nm == "attn_gated") {
          ref = q0.rows("attn_pregate-" + std::to_string(layer), lo, pos0 + n - lo);
          const auto g = q0.rows("gate_sigmoid-" + std::to_string(layer), lo, pos0 + n - lo);
          for (size_t i = 0; i < ref.size(); ++i) ref[i] *= g[i];
        } else {
          ref = q0.rows(full, lo, pos0 + n - lo);
        }
      } catch (const std::exception&) {
        return;
      }
      const size_t off = size_t(lo - pos0) * 4096;
      if (ref.size() + off != d.size()) return;
      Stat& s = stats[full];
      for (size_t i = 0; i < ref.size(); ++i) {
        const double e = double(d[off + i]) - double(ref[i]);
        s.num += e * e, s.den += double(ref[i]) * double(ref[i]);
        s.maxabs = std::max(s.maxabs, std::fabs(e)), s.refmax = std::max(s.refmax, double(std::fabs(ref[i])));
      }
    };
    // llama.cpp's tensors as the stages' replacements (for the chunk being run); in the decode bench the rows repeat past the prompt
    bool bench = false;
    int64_t bench_row = 0;
    engine::qwen4::Teacher teacher = [&](const std::string& name, std::vector<float>& out) {
      static const std::set<std::string> kinds_forced = {"hc_mixed", "hc_inject", "hc_combine", "attn_output", "l_last", "hc_mixed#1", "hc_inject#1"};
      if (teacher_attn && kind_of(name) != "attn_output") return false;  // the hybrid: only the attention layers' blocks are llama.cpp's
      if (teacher_noattn && kind_of(name) == "attn_output") return false;  // the attention (QSA) computes its block from llama.cpp's input
      if (bench && kind_of(name) == "attn_output" && std::getenv("EKLOW_BENCH_ATTN")) return false;  // the benches run QSA itself (EKLOW_BENCH_ATTN=1)
      if (!bench && cur_start < q0.first_position) return false;  // no dump of those positions
      if (!kinds_forced.count(kind_of(name))) return false;
      if (!q0.has(name)) return false;
      if (kind_of(name) == "attn_output") {
        // GDN layers have a scan output of that name (not a stage result): only the attention layers' o-projection output is replaced
        const int il = std::atoi(name.c_str() + name.rfind('-') + 1);
        if (mc.recurrent[size_t(il)]) return false;
      }
      out = bench ? q0.rows(name, q0.first_position + bench_row % (N - q0.first_position), cur_n) : q0.rows(name, cur_start, cur_n);
      return true;
    };

    // prefill in chunks
    const auto tp0 = std::chrono::steady_clock::now();
    std::map<std::string, double> prof_main;  // --profile: the stage times of this whole prompt prefill (what the real prompt costs, QSA included)
    if (profile_on) eng.set_profile(&prof_main);
    const bool free_run = use_qsa && (!teacher_on || teacher_noattn);  // the whole prompt runs, the dumps compared where Q0 has them
    if (q0.first_position > 0 && !free_run) {
      std::printf("Q0's dumps start at position %lld: the earlier positions are not run (the DeltaNet state of the rest starts from zero, so the DeltaNet layers' numbers below are not meaningful; everything else is per position)\n", (long long)q0.first_position);
      eng.skip(0, q0.first_position);
    }
    std::vector<float> eq_last;
    int64_t lg_agree = 0, lg_rows = 0;
    double lg_kl = 0;
    for (int64_t s = free_run ? 0 : q0.first_position, step_n = 0; s < N; s += step_n) {
      cur_start = s;
      cur_n = std::min<int64_t>(group_n > 0 ? group_n : chunk, N - s);
      const bool predump = free_run && s < q0.first_position;
      if (predump && !std::getenv("EKLOW_QWEN4_DENSE_ATTN")) cur_n = std::min<int64_t>(cur_n, q0.first_position - s);
      step_n = cur_n;
      engine::qwen4::Chunk c;
      c.slot = 0;
      c.start_pos = s;
      c.tokens.assign(q0.tokens.begin() + s, q0.tokens.begin() + s + cur_n);
      // logits for the rows of this chunk that lie in the last `logits` positions (the chunks may be single tokens)
      c.logits_rows = std::max<int64_t>(0, std::min<int64_t>(cur_n, s + cur_n - (N - logits)));

      const auto ts = std::chrono::steady_clock::now();
      const bool trace_now = std::getenv("EKLOW_TRACE") && s == 4096;  // the second chunk of the prompt (SYCL_UR_USE_LEVEL_ZERO_V2=0)
      if (trace_now) q.wait(), g_tr.names.clear(), g_tr.on = true;
      const std::vector<float> lg = eng.step({c}, (predump || group_n > 0 || !eq_out.empty()) ? nullptr : &sink, teacher_on || teacher_attn ? &teacher : nullptr);
      if (!lg.empty()) eq_last = lg;
      if (trace_now) q.wait(), g_tr.on = false, tracer_print();
      if (!lg.empty() && q0.has("result_output")) {
        const int64_t V = mc.n_vocab, R = c.logits_rows;
        const std::vector<float> ref = q0.rows("result_output", s + cur_n - R, R);
        int64_t agree = 0;
        double kl = 0;
        compare_logits(ref, lg, R, V, agree, kl);
        lg_agree += agree, lg_rows += R, lg_kl += kl * double(R);
      }
      if (verbose) std::printf("chunk %lld..%lld: %.2f s\n", (long long)s, (long long)(s + cur_n), std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count());
    }
    if (lg_rows > 0) std::printf("logits of the last %lld positions: top-1 agrees at %lld, mean KL(llama.cpp || eklow) %.3e\n", (long long)lg_rows, (long long)lg_agree, lg_kl / double(lg_rows));
    const double pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    std::printf("prefill of %lld tokens with dumps: %.2f s\n", (long long)N, pf);
    if (!eq_out.empty()) {
      // the equality check: the last prefill step's logits, then 12 one-row steps and one step of 4 rows from the prompt's end (they read every layer's DeltaNet state and K/V pages)
      std::vector<float> all = eq_last;
      const int64_t V = mc.n_vocab;
      int64_t pos = N;
      auto go = [&](int64_t n, int64_t from) {
        engine::qwen4::Chunk c;
        c.slot = 0, c.start_pos = pos, c.logits_rows = n;
        c.tokens.assign(q0.tokens.begin() + from, q0.tokens.begin() + from + n);
        const std::vector<float> lg = eng.step({c});
        all.insert(all.end(), lg.begin(), lg.end());
        pos += n;
      };
      for (int64_t i = 0; i < 12; ++i) go(1, i);
      go(4, 20);
      (void)V;
      std::ofstream o(eq_out, std::ios::binary);
      o.write(reinterpret_cast<const char*>(all.data()), std::streamsize(all.size() * 4));
      std::printf("eq-out: %zu floats to %s\n", all.size(), eq_out.c_str());
    }
    if (profile_on) {
      eng.set_profile(nullptr);
      for (const auto& [k, v] : prof_main) std::printf("  %-12s %8.3f s over the prompt\n", k.c_str(), v);
    }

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
    if (!picks.empty()) {
      double ov = 0;
      int64_t n = 0, ex = 0;
      for (const auto& [il, st] : picks) ov += st.overlap, n += st.n, ex += st.exact;
      std::printf("QSA picks against llama.cpp's indexer_top_k over %zu layers, %lld (layer, position) pairs: mean overlap %.4f of Q0's blocks, identical sets %.2f%%\n", picks.size(), (long long)n, ov / double(std::max<int64_t>(n, 1)), 100.0 * double(ex) / double(std::max<int64_t>(n, 1)));
    }
    if (gen_steps > 0 && q0.has("result_output")) {
      // decode steps fed llama.cpp's greedy tokens (gen.json), against its logits_gen.f32 (row 0 the prompt's last position)
      const json::Value gj = [&] { std::ifstream in(q0.dir / "gen.json"); return json::parse(std::string((std::istreambuf_iterator<char>(in)), {})); }();
      std::vector<int32_t> ids;
      for (const auto& v : gj.find("ids")->items()) ids.push_back(int32_t(std::atoll(v.int_digits().c_str())));
      std::ifstream lf(q0.dir / "logits_gen.f32", std::ios::binary);
      const int64_t V = mc.n_vocab;
      int64_t agree = 0, done = 0;
      double klsum = 0;
      std::vector<double> ms;
      const int64_t nsteps = std::min<int64_t>(gen_steps, int64_t(ids.size()) - 1);
      // `rows` greedy tokens a step (1: the decode kernels; more: a chunk, the batch kernels), each row against llama.cpp's logits
      auto run_gen = [&](int64_t rows) {
        agree = 0, done = 0, klsum = 0;
        ms.clear();
        for (int64_t i = 0; i < nsteps; i += rows) {
          const int64_t n = std::min<int64_t>(rows, nsteps - i);
          engine::qwen4::Chunk c;
          c.slot = 0;
          c.start_pos = N + i;
          c.tokens.assign(ids.begin() + i, ids.begin() + i + n);
          c.logits_rows = n;
          static bool traced = false;
          const bool trace_now = std::getenv("EKLOW_TRACE") && !traced && i >= 10;
          traced |= trace_now;
          if (trace_now) q.wait(), g_tr.names.clear(), g_tr.on = true;
          const auto ts = std::chrono::steady_clock::now();
          const std::vector<float> lg = eng.step({c});
          ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count());
          if (trace_now) q.wait(), g_tr.on = false, tracer_print();
          std::vector<float> ref(static_cast<size_t>(V * n));
          lf.seekg(std::streamoff((i + 1) * V * 4));
          lf.read(reinterpret_cast<char*>(ref.data()), std::streamsize(V * n * 4));
          int64_t a = 0;
          double kl = 0;
          compare_logits(ref, lg, n, V, a, kl);
          agree += a, klsum += kl * double(n), done += n;
        }
      };
      if (!ab_opts.empty()) {
        // interleaved A/B of engine options in one process: the snapshot after the prompt, then per round the options off (A) and on (B), each 1-row run of the greedy tokens from it
        engine::qwen4::Engine::Opt on = eng.opt(), off = on;
        for (const std::string& n : split_csv(ab_opts)) {
          if (n == "hc_fuse") on.hc_fuse = true, off.hc_fuse = false;
          else if (n == "hc_prefill_fuse") on.hc_prefill_fuse = true, off.hc_prefill_fuse = false;
          else if (n == "shared_early") on.shared_early = true, off.shared_early = false;
          else if (n == "q8_threads") on.q8_threads = true, off.q8_threads = false;
          else if (n == "route_pack") on.route_pack = true, off.route_pack = false;
          else if (n == "router_fused") on.router_fused = true, off.router_fused = false;
          else if (n == "up4") on.up4 = true, off.up4 = false;
          else throw std::runtime_error("--ab: unknown option " + n);
        }
        auto snap = eng.snapshot(0);
        std::vector<double> ma, mb;
        int64_t ag_a = 0, ag_b = 0;
        double kl_a = 0, kl_b = 0;
        for (int64_t r = 0; r < ab_rounds; ++r) {
          for (int side = 0; side < 2; ++side) {
            eng.restore(0, snap);
            eng.set_opt(side ? on : off);
            run_gen(gen_chunk);  // --gen-chunk R: rows a step (2: a verify block's shape)
            auto& dst = side ? mb : ma;
            dst.insert(dst.end(), ms.begin(), ms.end());
            (side ? ag_b : ag_a) = agree, (side ? kl_b : kl_a) = klsum / double(std::max<int64_t>(done, 1));
          }
        }
        std::sort(ma.begin(), ma.end()), std::sort(mb.begin(), mb.end());
        std::printf("A/B (%s), %lld rounds of %lld steps: A (off) median %.2f ms, B (on) median %.2f ms (%+.1f%%); top-1 agrees A %lld B %lld of %lld, mean KL A %.3e B %.3e\n", ab_opts.c_str(), (long long)ab_rounds, (long long)done,
                    ma[ma.size() / 2], mb[mb.size() / 2], 100.0 * (ma[ma.size() / 2] / mb[mb.size() / 2] - 1.0), (long long)ag_a, (long long)ag_b, (long long)done, kl_a, kl_b);
        ms = mb;
      } else if (gen_both > 0) {
        auto snap = eng.snapshot(0);
        run_gen(1);
        std::printf("decode fed llama.cpp's greedy tokens, ONE ROW a step, %lld steps: top-1 agrees at %lld, mean KL %.3e\n", (long long)done, (long long)agree, klsum / double(std::max<int64_t>(done, 1)));
        eng.restore(0, snap);
        run_gen(gen_both);
        std::printf("decode fed llama.cpp's greedy tokens, CHUNKS OF %lld rows, %lld steps: top-1 agrees at %lld, mean KL %.3e\n", (long long)gen_both, (long long)done, (long long)agree, klsum / double(std::max<int64_t>(done, 1)));
      } else {
        std::map<std::string, double> gprof;
        if (profile_on) eng.set_profile(&gprof);  // with EKLOW_HOST_PROFILE=1 the host's time a stage, without waiting for the card
        run_gen(gen_chunk);
        if (profile_on) {
          eng.set_profile(nullptr);
          for (const auto& [k, v] : gprof) std::printf("  %-12s %8.3f ms a step\n", k.c_str(), v * 1e3 / double(std::max<int64_t>(1, int64_t(ms.size()))));
        }
      }
      std::sort(ms.begin(), ms.end());
      std::printf("decode fed llama.cpp's greedy tokens, %lld steps: top-1 agrees at %lld, mean KL %.3e, median step %.2f ms\n", (long long)done, (long long)agree, klsum / double(std::max<int64_t>(done, 1)), ms.empty() ? 0.0 : ms[ms.size() / 2]);
    }
    if (miss_steps > 0) std::printf("decode cache misses: %.2f blocks a (layer, step) over %lld\n", double(miss_total) / double(miss_steps), (long long)miss_steps);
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

    std::map<std::string, double> prof;
    int64_t bench_pos = N;  // where the benches' steps continue
    if (prefill_bench > 0) {
      // chunks of --chunk tokens on the teacher's rows (the first dumped rows, over and over), after the prompt, without dumps
      bench = true;
      bench_row = 0;
      if (profile_on) eng.set_profile(&prof);
      const int64_t n = std::min<int64_t>(chunk, N - q0.first_position);
      std::vector<double> sec;
      for (int64_t i = 0; i < prefill_bench; ++i) {
        engine::qwen4::Chunk c;
        c.slot = 0;
        c.start_pos = bench_pos;
        bench_pos += n;
        c.tokens.assign(q0.tokens.begin() + q0.first_position, q0.tokens.begin() + q0.first_position + n);
        c.logits_rows = use_extras ? 1 : 0;
        cur_n = n;
        const auto ts = std::chrono::steady_clock::now();
        eng.step({c}, nullptr, &teacher);
        sec.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count());
      }
      std::sort(sec.begin(), sec.end());
      std::printf("prefill (chunks of %lld tokens, no dumps, teacher rows for the attention layers' blocks%s): median %.3f s a chunk, %.0f tokens/s\n", (long long)n,
                  teacher_on ? " and every hyper-connection stage" : "", sec[sec.size() / 2], double(n) / sec[sec.size() / 2]);
      if (profile_on)
        for (const auto& [k, v] : prof) std::printf("  %-12s %8.3f ms a chunk\n", k.c_str(), v * 1e3 / double(prefill_bench));
      prof.clear();
      bench = false;
    }
    if (decode_bench > 0) {
      bench = true;
      if (profile_on) eng.set_profile(&prof);
      std::vector<double> ms;
      for (int64_t i = 0; i < decode_bench; ++i) {
        bench_row = N + i;
        engine::qwen4::Chunk c;
        c.slot = 0;
        c.start_pos = bench_pos++;
        cur_n = 1;
        c.tokens = {q0.tokens[size_t((N + i) % N)]};
        c.logits_rows = use_extras ? 1 : 0;
        const auto ts = std::chrono::steady_clock::now();
        eng.step({c}, nullptr, &teacher);
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count());
      }
      std::sort(ms.begin(), ms.end());
      double sum = 0;
      for (double v : ms) sum += v;
      std::printf("decode (1 token a step, teacher rows, no head, no hyper-connections or attention): median %.2f ms, mean %.2f ms, min %.2f, max %.2f over %lld steps\n",
                  ms[ms.size() / 2], sum / double(ms.size()), ms.front(), ms.back(), (long long)decode_bench);
      if (profile_on)
        for (const auto& [k, v] : prof) std::printf("  %-12s %8.3f ms a token\n", k.c_str(), v * 1e3 / double(decode_bench));
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
