// eklow-ref-host: the fp32 reference forward for qwen4exp (Qwen 4 35B-A3B) on the host, plain C++ and OpenMP, no SYCL.
//
//   eklow-ref-host --model GGUF --out DIR --tokens-json FILE [--tensors PREFIX,...] [--threads N]
//                  [--logits-last N] [--layers N] [--emulate-cpu-quant]
//
// Writes the format of tools/ref/oracle (llama.cpp's CPU run), so tools/ref/compare_dumps.py sets the two side by side:
//   index.json   {"n_tokens", "n_vocab", "logits_rows", "tensors": [{name, type, ne, file}, ...]}
//   NAME.f32     the tensor as float32 in ggml order (ne[0] fastest); a name that repeats (hc_norm-0 for the attention
//                mixer, hc_norm-0#1 for the feed-forward one) is numbered as in the oracle's
//   logits.f32   n_vocab logits for each of the last --logits-last positions (default all)
// --tokens-json is the oracle's tokens.json (an "ids" array of token ids). --tensors takes name prefixes (a trailing $
// makes one an exact name; "all" takes everything); the default is the oracle's: l_last-, result_norm, result_output.
// The chosen experts of every layer go to ffn_moe_topk-N, ids as floats, [n_expert_used, tokens].
// --emulate-cpu-quant quantizes each matmul's activations as llama.cpp's CPU backend does (see qwen4.hpp), to compare with
// its dumps without the quantization noise; the default is the exact fp32 forward.
// --teacher DIR (an oracle dump of every layer's residual, l_last-N, holding all positions) starts each layer from the
// oracle's input instead of the forward's own, so each layer's error is its own and not the sum of those before.
// --layers N stops after N layers (no logits). --model may name the first shard of a split GGUF
// (NAME-00001-of-0000K.gguf); the others are found beside it.
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "model/qwen4.hpp"

using namespace eklow;

namespace {

std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += char(c);
    else if (c < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else o += char(c);
  }
  return o + "\"";
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string p; std::getline(ss, p, sep);)
    if (!p.empty()) out.push_back(p);
  return out;
}

// The integers of the "ids" array.
std::vector<int32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  const size_t k = s.find("\"ids\"");
  if (k == std::string::npos) throw std::runtime_error(path + ": no \"ids\" array");
  size_t i = s.find('[', k);
  if (i == std::string::npos) throw std::runtime_error(path + ": no \"ids\" array");
  std::vector<int32_t> ids;
  for (++i; i < s.size() && s[i] != ']';) {
    if (s[i] == '-' || (s[i] >= '0' && s[i] <= '9')) {
      char* end;
      ids.push_back(int32_t(std::strtol(s.c_str() + i, &end, 10)));
      i = size_t(end - s.c_str());
    } else {
      ++i;
    }
  }
  return ids;
}

// NAME-00001-of-0000K.gguf and its siblings, or just the file.
std::vector<std::string> shard_paths(const std::string& path) {
  static const std::regex re(R"((.*)-(\d{5})-of-(\d{5})\.gguf)");
  std::smatch m;
  if (!std::regex_match(path, m, re)) return {path};
  const int n = std::stoi(m[3]);
  std::vector<std::string> out;
  for (int i = 1; i <= n; ++i) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, n);
    out.push_back(m[1].str() + buf);
  }
  return out;
}

int usage() {
  std::fprintf(stderr,
               "usage: eklow-ref-host --model GGUF --out DIR --tokens-json FILE [--tensors PREFIX,...] [--threads N]\n"
               "                      [--logits-last N] [--layers N] [--emulate-cpu-quant] [--teacher DIR]\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, out, tokens_json, tensors = "l_last-,result_norm,result_output";
  int threads = 0, logits_last = 0, layers = 0;
  bool emulate = false;
  std::string teacher;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model") model = next();
    else if (a == "--out") out = next();
    else if (a == "--tokens-json") tokens_json = next();
    else if (a == "--tensors") tensors = next();
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--logits-last") logits_last = std::atoi(next().c_str());
    else if (a == "--layers") layers = std::atoi(next().c_str());
    else if (a == "--emulate-cpu-quant") emulate = true;
    else if (a == "--teacher") teacher = next();
    else return usage();
  }
  if (model.empty() || out.empty() || tokens_json.empty()) return usage();
  try {
    if (threads > 0) omp_set_num_threads(threads);
    model::qwen4_emulate_cpu_quantization(emulate);
    if (!teacher.empty()) {
      auto files = std::make_shared<std::map<std::string, std::string>>();
      std::ifstream tf(teacher + "/index.json");
      std::stringstream tss;
      tss << tf.rdbuf();
      const std::string js = tss.str();
      // entries are {"name": "...", ..., "file": "..."} one a line pair: read each name and the next file
      for (size_t pos = 0; (pos = js.find("\"name\": \"", pos)) != std::string::npos;) {
        const size_t a0 = pos + 9, a1 = js.find('"', a0), f0 = js.find("\"file\": \"", a1) + 9, f1 = js.find('"', f0);
        (*files)[js.substr(a0, a1 - a0)] = js.substr(f0, f1 - f0);
        pos = f1;
      }
      model::qwen4_set_teacher([files, teacher](const std::string& name, std::vector<float>& out) {
        const auto it = files->find(name);
        if (it == files->end()) return false;
        std::ifstream f(teacher + "/" + it->second, std::ios::binary | std::ios::ate);
        if (!f) return false;
        out.resize(size_t(f.tellg()) / sizeof(float));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size() * sizeof(float)));
        return true;
      });
    }
    model::Qwen4Model m(shard_paths(model));
    const std::vector<int32_t> ids = read_ids(tokens_json);
    const int64_t n_tok = int64_t(ids.size());

    const std::vector<std::string> prefixes = split(tensors, ',');
    const bool all = std::find(prefixes.begin(), prefixes.end(), "all") != prefixes.end();
    std::ostringstream index;
    bool first = true;
    model::DumpSink sink;
    sink.wants = [&](const std::string& name) {
      if (all) return true;
      for (const auto& p : prefixes) {
        if (!p.empty() && p.back() == '$') {
          if (p.compare(0, p.size() - 1, name) == 0) return true;
        } else if (name.compare(0, p.size(), p) == 0) {
          return true;
        }
      }
      return false;
    };
    std::map<std::string, int> seen;
    sink.put = [&](const std::string& base, const std::vector<float>& data, const std::vector<int64_t>& ne) {
      // a name that repeats (the hc_* tensors of a layer's attention and then its FFN) is NAME, NAME#1, as the oracle's
      const int occ = seen[base]++;
      const std::string name = occ ? base + "#" + std::to_string(occ) : base;
      const std::string file = name + ".f32";
      std::ofstream(out + "/" + file, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * sizeof(float)));
      int64_t n[4] = {1, 1, 1, 1};
      for (size_t i = 0; i < ne.size() && i < 4; ++i) n[i] = ne[i];
      index << (first ? "\n" : ",\n") << "  {\"name\": " << json_str(name) << ", \"type\": \"f32\", \"ne\": [" << n[0] << ", " << n[1]
            << ", " << n[2] << ", " << n[3] << "], \"file\": " << json_str(file) << "}";
      first = false;
    };
    std::filesystem::create_directories(out);

    const int64_t rows = logits_last > 0 && logits_last < n_tok ? logits_last : n_tok;
    std::vector<float> logits = model::qwen4_forward(m, ids, rows, &sink, nullptr, layers);
    if (!logits.empty())
      std::ofstream(out + "/logits.f32", std::ios::binary).write(reinterpret_cast<const char*>(logits.data()), std::streamsize(logits.size() * sizeof(float)));
    std::ofstream(out + "/index.json") << "{\"n_tokens\": " << n_tok << ", \"n_vocab\": " << m.config().n_vocab << ", \"logits_rows\": " << rows
                                       << ", \"tensors\": [" << index.str() << "\n]}\n";
    std::fprintf(stderr, "eklow-ref-host: %lld tokens, %d layers%s\n", (long long)n_tok, layers > 0 ? layers : m.config().n_layer,
                 logits.empty() ? ", no logits" : "");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eklow-ref-host: %s\n", e.what());
    return 1;
  }
  return 0;
}
