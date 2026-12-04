// eklow-kvgather-test: what Qwen 4's sparse attention would pay on the A770M to keep its K/V in host memory.
//
//   eklow-kvgather-test [--ctx N] [--cache N] [--steps N] [--m 0,1,4,...]
//
// Each decode step a full-attention layer's indexer picks 512 blocks of 4 cells and the layer attends to only those.
// With the K/V in pinned host memory and a cache of blocks on the card, the picks the cache lacks must cross PCIe before
// the layer's attention can run, so their latency is on the step's critical path. A block is 4 KiB at int8 K/V (4 cells
// x 2 KV heads x 256 dims x K and V). For M missing blocks a layer, ten layers a step, it times from submit to done:
//   kernel   one work-group per block reads it from host USM over PCIe and writes its cache slot; the miss list stays on
//            the card (the indexer and the cache tags would be there)
//   memcpy   the miss list read back to the host, then one queue memcpy per block
//   staged   the miss list read back, the host packs the blocks into one pinned buffer, one memcpy, a kernel scatters them
// and checks the cached bytes after each method. --ctx cells per layer (default 65536), --cache blocks a layer on the
// card (1024), --steps decode steps per M (200).
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "rt/device.hpp"

using namespace eklow;
using Clock = std::chrono::steady_clock;
using u4 = sycl::vec<uint32_t, 4>;

namespace {

constexpr int kLayers = 10;
constexpr int kBlockBytes = 4096;
constexpr int kLanes = kBlockBytes / 16;  // one 16-byte load a work-item

// The pattern of host block b's word w: any copy of the wrong block or slot shows.
uint32_t word(uint64_t b, uint32_t w) { return uint32_t(b * 2654435761u) ^ (w * 40503u + 7u); }

struct Times {
  std::vector<double> per_layer_us;
  double mean() const { return std::accumulate(per_layer_us.begin(), per_layer_us.end(), 0.0) / per_layer_us.size(); }
  double pct(double p) {
    std::vector<double> v = per_layer_us;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(p * v.size()))];
  }
};

std::vector<int> parse_list(const std::string& s) {
  std::vector<int> out;
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    out.push_back(std::atoi(s.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str()));
    if (j == std::string::npos) break;
    i = j + 1;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  int64_t ctx = 65536;
  int cache = 1024, steps = 200;
  std::vector<int> ms = {0, 1, 4, 16, 32, 64, 128, 256, 512};
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "eklow-kvgather-test: %s needs a value\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--ctx") ctx = std::atoll(next().c_str());
    else if (a == "--cache") cache = std::atoi(next().c_str());
    else if (a == "--steps") steps = std::atoi(next().c_str());
    else if (a == "--m") ms = parse_list(next());
    else {
      std::fprintf(stderr, "usage: eklow-kvgather-test [--ctx N] [--cache N] [--steps N] [--m 0,1,4,...]\n");
      return 2;
    }
  }
  const int64_t blocks = ctx / 4;
  const int max_m = *std::max_element(ms.begin(), ms.end());
  if (max_m > cache || max_m > blocks) {
    std::fprintf(stderr, "eklow-kvgather-test: M up to %d needs a cache and a context of at least that many blocks\n", max_m);
    return 2;
  }

  sycl::queue q(rt::pick_device(), sycl::property::queue::in_order{});
  std::printf("device: %s; %lld cells a layer (%lld blocks, %.0f MiB of host K/V), cache %d blocks a layer (%.0f MiB)\n",
              q.get_device().get_info<sycl::info::device::name>().c_str(), (long long)ctx, (long long)blocks,
              double(kLayers) * blocks * kBlockBytes / (1 << 20), cache, double(kLayers) * cache * kBlockBytes / (1 << 20));

  // the K/V store in pinned host memory, the cache and the staging buffers
  const size_t host_words = size_t(kLayers) * blocks * (kBlockBytes / 4);
  auto* host = sycl::malloc_host<uint32_t>(host_words, q);
  auto* cache_d = sycl::malloc_device<uint32_t>(size_t(kLayers) * cache * (kBlockBytes / 4), q);
  auto* stage_h = sycl::malloc_host<uint32_t>(size_t(max_m) * (kBlockBytes / 4), q);
  auto* stage_d = sycl::malloc_device<uint32_t>(size_t(max_m) * (kBlockBytes / 4), q);
  // per step and layer: the missing blocks (host block id) and their slots, on the card and their copies on the host
  const size_t list_n = size_t(kLayers) * std::max(max_m, 1);
  auto* src_d = sycl::malloc_device<int32_t>(list_n, q);
  auto* dst_d = sycl::malloc_device<int32_t>(list_n, q);
  auto* list_h = sycl::malloc_host<int32_t>(2 * list_n, q);
  if (!host || !cache_d || !stage_h || !stage_d || !src_d || !dst_d || !list_h) {
    std::fprintf(stderr, "eklow-kvgather-test: allocation failed\n");
    return 1;
  }
  for (int l = 0; l < kLayers; ++l)
    for (int64_t b = 0; b < blocks; ++b)
      for (uint32_t w = 0; w < kBlockBytes / 4; ++w)
        host[(size_t(l) * blocks + b) * (kBlockBytes / 4) + w] = word(uint64_t(l) * blocks + b, w);

  std::mt19937_64 rng(42);
  std::vector<int32_t> src(list_n), dst(list_n);
  auto draw = [&](int m) {  // M distinct blocks and M distinct slots a layer
    std::vector<int32_t> pool(blocks), slots(cache);
    for (int l = 0; l < kLayers; ++l) {
      std::iota(pool.begin(), pool.end(), 0);
      std::iota(slots.begin(), slots.end(), 0);
      for (int i = 0; i < m; ++i) {
        std::swap(pool[i], pool[i + rng() % (blocks - i)]);
        std::swap(slots[i], slots[i + rng() % (cache - i)]);
        src[size_t(l) * m + i] = pool[i];
        dst[size_t(l) * m + i] = slots[i];
      }
    }
  };
  auto check = [&](int m, const char* what) {  // the last step's slots hold their blocks
    std::vector<uint32_t> got(size_t(kLayers) * cache * (kBlockBytes / 4));
    q.memcpy(got.data(), cache_d, got.size() * 4).wait();
    for (int l = 0; l < kLayers; ++l)
      for (int i = 0; i < m; ++i) {
        const uint64_t b = uint64_t(l) * blocks + uint64_t(src[size_t(l) * m + i]);
        const uint32_t* s = &got[(size_t(l) * cache + dst[size_t(l) * m + i]) * (kBlockBytes / 4)];
        for (uint32_t w = 0; w < kBlockBytes / 4; ++w)
          if (s[w] != word(b, w)) {
            std::fprintf(stderr, "eklow-kvgather-test: %s, M=%d: layer %d slot %d word %u wrong\n", what, m, l,
                         dst[size_t(l) * m + i], w);
            std::exit(1);
          }
      }
  };

  const u4* host4 = reinterpret_cast<const u4*>(host);
  u4* cache4 = reinterpret_cast<u4*>(cache_d);
  u4* stage4 = reinterpret_cast<u4*>(stage_d);
  const int64_t nblocks = blocks;
  const int ncache = cache;

  std::printf("%5s | %-28s | %-28s | %-28s\n", "M", "kernel: us a layer (p95)", "memcpy: us a layer (p95)",
              "staged: us a layer (p95)");
  for (int m : ms) {
    Times tk, tm, ts;
    for (int method = 0; method < 3; ++method) {
      Times& t = method == 0 ? tk : method == 1 ? tm : ts;
      for (int s = -5; s < steps; ++s) {  // 5 warm-up steps
        draw(m);
        if (m > 0) {
          q.memcpy(src_d, src.data(), size_t(kLayers) * m * 4);
          q.memcpy(dst_d, dst.data(), size_t(kLayers) * m * 4).wait();
        }
        for (int l = 0; l < kLayers; ++l) {
          const auto t0 = Clock::now();
          if (m > 0) {
            const int32_t* sl = src_d + size_t(l) * m;
            const int32_t* dl = dst_d + size_t(l) * m;
            const int64_t lb = int64_t(l) * nblocks, lc = int64_t(l) * ncache;
            if (method == 0) {
              q.parallel_for(sycl::nd_range<1>(size_t(m) * kLanes, kLanes), [=](sycl::nd_item<1> it) {
                const int g = int(it.get_group(0)), lane = int(it.get_local_id(0));
                cache4[(lc + dl[g]) * kLanes + lane] = host4[(lb + sl[g]) * kLanes + lane];
              });
            } else {
              // the miss list comes back to the host first
              q.memcpy(list_h, sl, size_t(m) * 4);
              q.memcpy(list_h + m, dl, size_t(m) * 4).wait();
              if (method == 1) {
                for (int i = 0; i < m; ++i)
                  q.memcpy(cache_d + (size_t(lc) + list_h[m + i]) * (kBlockBytes / 4),
                           host + (size_t(lb) + list_h[i]) * (kBlockBytes / 4), kBlockBytes);
              } else {
                for (int i = 0; i < m; ++i)
                  std::memcpy(stage_h + size_t(i) * (kBlockBytes / 4), host + (size_t(lb) + list_h[i]) * (kBlockBytes / 4),
                              kBlockBytes);
                q.memcpy(stage_d, stage_h, size_t(m) * kBlockBytes);
                q.parallel_for(sycl::nd_range<1>(size_t(m) * kLanes, kLanes), [=](sycl::nd_item<1> it) {
                  const int g = int(it.get_group(0)), lane = int(it.get_local_id(0));
                  cache4[(lc + dl[g]) * kLanes + lane] = stage4[size_t(g) * kLanes + lane];
                });
              }
            }
          }
          q.wait();
          if (s >= 0) t.per_layer_us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        }
      }
      check(m, method == 0 ? "kernel" : method == 1 ? "memcpy" : "staged");
    }
    std::printf("%5d | %8.1f (%7.1f) %6.0f/tok | %8.1f (%7.1f) %6.0f/tok | %8.1f (%7.1f) %6.0f/tok\n", m, tk.mean(),
                tk.pct(0.95), tk.mean() * kLayers, tm.mean(), tm.pct(0.95), tm.mean() * kLayers, ts.mean(), ts.pct(0.95),
                ts.mean() * kLayers);
  }
  std::printf("(us a layer from submit to done, mean and p95 over %d steps x %d layers; /tok = mean x %d layers)\n", steps,
              kLayers, kLayers);
  sycl::free(host, q);
  sycl::free(cache_d, q);
  sycl::free(stage_h, q);
  sycl::free(stage_d, q);
  sycl::free(src_d, q);
  sycl::free(dst_d, q);
  sycl::free(list_h, q);
  return 0;
}
