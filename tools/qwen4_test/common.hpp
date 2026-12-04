// Shared by the Qwen 4 kernel tests: random data, error statistics, timing, and the real file's tensors.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "model/qwen4.hpp"

namespace q4t {

using Clock = std::chrono::steady_clock;
inline double now_us() { return std::chrono::duration<double, std::micro>(Clock::now().time_since_epoch()).count(); }

inline std::vector<float> randn(size_t n, uint64_t seed, float scale = 1.0f) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> d(0.f, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = d(g);
  return v;
}

inline float half_bits_to_float(uint16_t h) {
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  float v;
  if (e == 0) v = std::ldexp(float(m), -24);
  else if (e == 31) v = m ? NAN : INFINITY;
  else v = std::ldexp(float(m | 1024), int(e) - 25);
  return s ? -v : v;
}
inline uint16_t float_to_half_bits(float f) {
  sycl::half h(f);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

// ggml Q8_0 of a [n][k] matrix of floats (k a multiple of 32), and its values back.
inline std::vector<uint8_t> quantize_q8_0(const float* w, int64_t n, int64_t k) {
  std::vector<uint8_t> out(size_t(n) * size_t(k / 32) * 34);
  size_t o = 0;
  for (int64_t r = 0; r < n; ++r)
    for (int64_t b = 0; b < k / 32; ++b) {
      const float* p = w + r * k + b * 32;
      float amax = 0;
      for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(p[j]));
      const uint16_t hb = float_to_half_bits(amax / 127.0f);
      const float d = half_bits_to_float(hb), id = d != 0 ? 1.0f / d : 0.0f;
      std::memcpy(&out[o], &hb, 2);
      for (int j = 0; j < 32; ++j) out[o + 2 + j] = uint8_t(int8_t(std::lround(p[j] * id)));
      o += 34;
    }
  return out;
}
inline std::vector<float> dequant_q8_0(const uint8_t* q, int64_t n, int64_t k) {
  std::vector<float> out(size_t(n) * size_t(k));
  for (int64_t r = 0; r < n; ++r)
    for (int64_t b = 0; b < k / 32; ++b) {
      const uint8_t* p = q + (size_t(r) * size_t(k / 32) + size_t(b)) * 34;
      uint16_t hb;
      std::memcpy(&hb, p, 2);
      const float d = half_bits_to_float(hb);
      for (int j = 0; j < 32; ++j) out[size_t(r * k + b * 32 + j)] = d * float(int8_t(p[2 + j]));
    }
  return out;
}

struct Err {
  double max_abs = 0, rms_err = 0, rms_ref = 0, max_rel_to_rms = 0;
  size_t worst = 0;
  size_t bad = 0;  // non-finite
};
inline Err compare(const float* got, const double* ref, size_t n) {
  Err e;
  double se = 0, sr = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i])) { ++e.bad; continue; }
    const double d = std::fabs(double(got[i]) - ref[i]);
    if (d > e.max_abs) e.max_abs = d, e.worst = i;
    se += d * d;
    sr += ref[i] * ref[i];
  }
  e.rms_err = std::sqrt(se / double(n));
  e.rms_ref = std::sqrt(sr / double(n));
  e.max_rel_to_rms = e.rms_ref > 0 ? e.max_abs / e.rms_ref : e.max_abs;
  return e;
}
inline void print_err(const char* what, const Err& e) {
  std::printf("  %-34s max|d| %.3e  rms d %.3e  rms ref %.3e  (max/rms ref %.2e, rms d/rms ref %.2e)%s\n", what, e.max_abs, e.rms_err,
              e.rms_ref, e.max_rel_to_rms, e.rms_ref > 0 ? e.rms_err / e.rms_ref : 0.0, e.bad ? "  NON-FINITE" : "");
}

template <class T>
T* dev_copy(sycl::queue& q, const std::vector<T>& v) {
  T* p = sycl::malloc_device<T>(std::max<size_t>(v.size(), 1), q);
  if (!p) { std::fprintf(stderr, "out of device memory\n"); std::exit(1); }
  if (!v.empty()) q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  return p;
}
template <class T>
std::vector<T> host_copy(sycl::queue& q, const T* p, size_t n) {
  std::vector<T> v(n);
  q.memcpy(v.data(), p, n * sizeof(T)).wait();
  return v;
}

inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu(double x) { return x / (1.0 + std::exp(-x)); }

// Opens the model's shards (EKLOW_QWEN4 = the first shard's path, or the default on fiona); null when absent.
inline eklow::model::Qwen4Model* open_model() {
  const char* p = std::getenv("EKLOW_QWEN4");
  std::string path = p ? p : std::string(std::getenv("HOME")) + "/qwen4/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
  std::vector<std::string> paths = {path};
  std::string second = path;
  if (auto pos = second.find("00001-of-00002"); pos != std::string::npos) second.replace(pos, 14, "00002-of-00002"); else second.clear();
  if (FILE* f = second.empty() ? nullptr : std::fopen(second.c_str(), "rb")) { std::fclose(f); paths.push_back(second); }
  try {
    return new eklow::model::Qwen4Model(paths);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "no real file (%s): %s\n", path.c_str(), ex.what());
    return nullptr;
  }
}

}  // namespace q4t
