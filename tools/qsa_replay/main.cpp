// eklow-qsa-replay: the 4090's decode picks (llama.cpp 59b71652's indexer_top_k, eklow-oracle --gen-tensors: DIR/gen_index.json and
// gen.indexer_top_k-<layer>.i32, [steps][512] blocks) through an LRU cache of C pages a layer, as qsa::resolve keeps it (picks, then the tail
// block, a miss takes the least recently used slot not used by the step): blocks missed a (layer, step) and a token (all layers).
//   eklow-qsa-replay [--cache 1024,2048] DIR...
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <list>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/json_value.hpp"

using namespace eklow;

int main(int argc, char** argv) {
  std::vector<int> caches = {1024, 2048};
  std::vector<std::string> dirs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--cache" && i + 1 < argc) {
      caches.clear();
      std::stringstream ss(argv[++i]);
      for (std::string p; std::getline(ss, p, ',');) caches.push_back(std::atoi(p.c_str()));
    } else {
      dirs.push_back(a);
    }
  }
  for (const std::string& d : dirs) {
    std::ifstream in(d + "/gen_index.json");
    if (!in) {
      std::fprintf(stderr, "no %s/gen_index.json\n", d.c_str());
      continue;
    }
    const json::Value gi = json::parse(std::string((std::istreambuf_iterator<char>(in)), {}));
    const int64_t first = std::atoll(gi.find("first_position")->int_digits().c_str());
    struct Layer {
      int id;
      int64_t steps, width;
      std::vector<int32_t> v;
    };
    std::vector<Layer> layers;
    for (const auto& t : gi.find("tensors")->items()) {
      const std::string name = t.find("name")->as_string();
      if (name.compare(0, 14, "indexer_top_k-") != 0) continue;
      Layer L;
      L.id = std::atoi(name.c_str() + 14);
      L.steps = std::atoll(t.find("steps")->int_digits().c_str());
      L.width = std::atoll(t.find("ne")->items()[0].int_digits().c_str());
      std::ifstream f(d + "/" + t.find("file")->as_string(), std::ios::binary);
      L.v.resize(size_t(L.steps * L.width));
      f.read(reinterpret_cast<char*>(L.v.data()), std::streamsize(L.v.size() * 4));
      layers.push_back(std::move(L));
    }
    if (layers.empty()) continue;
    for (int C : caches) {
      const int64_t steps = layers[0].steps;
      std::vector<double> per_token(size_t(steps), 0.0);
      double sum = 0, cnt = 0;
      for (const Layer& L : layers) {
        std::list<int32_t> lru;  // most recent at the front
        std::unordered_map<int32_t, std::list<int32_t>::iterator> where;
        for (int64_t s = 0; s < L.steps; ++s) {
          const int64_t pos = first + s, nvis = (pos + 1) / 4;
          std::vector<int32_t> entries;
          for (int64_t i = 0; i < L.width; ++i) {
            const int32_t b = L.v[size_t(s * L.width + i)];
            if (b >= 0 && b < nvis) entries.push_back(b);
          }
          if ((pos + 1) % 4 != 0) entries.push_back(int32_t(pos / 4));
          int miss = 0;
          std::vector<int32_t> used;
          for (int32_t b : entries) {
            auto it = where.find(b);
            if (it != where.end()) {
              lru.erase(it->second);
            } else {
              ++miss;
              if (int(lru.size()) >= C) {  // evict the oldest that this step does not use
                for (auto r = lru.rbegin(); r != lru.rend(); ++r)
                  if (std::find(used.begin(), used.end(), *r) == used.end()) {
                    where.erase(*r);
                    lru.erase(std::next(r).base());
                    break;
                  }
              }
            }
            lru.push_front(b);
            where[b] = lru.begin();
            used.push_back(b);
          }
          if (s >= 8) per_token[size_t(s)] += miss, sum += miss, cnt += 1;  // the first steps fill the cache
        }
      }
      std::vector<double> pt(per_token.begin() + 8, per_token.end());
      std::sort(pt.begin(), pt.end());
      std::printf("%-44s depth %lld+%lld cache %4d: misses a (layer, step) %.1f, a token over %zu layers: mean %.1f p95 %.1f max %.0f (%.2f MiB mean at 4 KiB a block)\n", d.c_str(),
                  (long long)first, (long long)steps, C, sum / cnt, layers.size(), sum / double(pt.size()), pt[size_t(double(pt.size()) * 0.95)], pt.back(), sum / double(pt.size()) * 4224.0 / 1048576.0);
    }
  }
  return 0;
}
