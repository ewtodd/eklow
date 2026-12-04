#include "model/qwen4.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace eklow::model {

namespace {

using gguf::Type;

[[noreturn]] void unsupported(const GgufSet& f, const std::string& what) {
  throw std::runtime_error(f.path() + ": not a qwen4exp this code runs: " + what);
}

int64_t get_int(const GgufSet& f, const std::string& key) { return f.at(key).as_int(); }

// A key that is a scalar or one value a layer (llama.cpp get_key_or_arr): the largest value.
int get_int_or_max(const GgufSet& f, const std::string& key) {
  const gguf::Value& v = f.at(key);
  if (v.kind != gguf::Value::Kind::Array) return int(v.as_int());
  int r = 0;
  for (const auto& e : v.as_array()) r = std::max(r, int(e.as_int()));
  return r;
}

float half_to_float(uint16_t h) {
  const uint32_t sign = uint32_t(h >> 15) << 31, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
  uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {  // subnormal: renormalise
      int e = -1;
      uint32_t m = man;
      do {
        ++e;
        m <<= 1;
      } while (!(m & 0x400));
      bits = sign | uint32_t(127 - 15 - e) << 23 | (m & 0x3ff) << 13;
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | man << 13;
  } else {
    bits = sign | (exp + 127 - 15) << 23 | man << 13;
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

}  // namespace

std::optional<gguf::TypeTraits> type_traits(Type t) {
  if (t == Type::Q2_0) return gguf::TypeTraits{"Q2_0", 64, 18};
  return gguf::traits(t);
}

uint64_t row_bytes(Type t, int64_t k) {
  auto tr = type_traits(t);
  if (!tr || k % tr->block) throw std::runtime_error("bad row length for a quantized type");
  return uint64_t(k / tr->block) * tr->bytes;
}

namespace {

// kvalues_iq4nl, ggml-common.h:1120
constexpr int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

float f16_at(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  return half_to_float(h);
}

// get_scale_min_k4, ggml-quants.c:889: the 6-bit scale and min of sub-block j in a Q4_K / Q5_K's 12 scale bytes
void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// Each function below is one dequantize_row_* of ggml-quants.c (the line is given), block by block, writing the same
// floats in the same order.

// ggml-quants.c:442; 00 = -1, 01 = 0, 10 = +1, 11 = +2, times the scale
void deq_q2_0(const uint8_t* x, int64_t nb, float* y) {
  for (int64_t i = 0; i < nb; ++i, x += 18, y += 64) {
    const float d = f16_at(x);
    for (int j = 0; j < 64; ++j) y[j] = (int((x[2 + j / 4] >> ((j % 4) * 2)) & 0x03) - 1) * d;
  }
}

// ggml-quants.c:462
void deq_q4_0(const uint8_t* x, int64_t nb, float* y) {
  for (int64_t i = 0; i < nb; ++i, x += 18, y += 32) {
    const float d = f16_at(x);
    for (int j = 0; j < 16; ++j) {
      y[j] = ((x[2 + j] & 0x0F) - 8) * d;
      y[j + 16] = ((x[2 + j] >> 4) - 8) * d;
    }
  }
}

// ggml-quants.c:503
void deq_q5_0(const uint8_t* x, int64_t nb, float* y) {
  for (int64_t i = 0; i < nb; ++i, x += 22, y += 32) {
    const float d = f16_at(x);
    uint32_t qh;
    std::memcpy(&qh, x + 2, 4);
    for (int j = 0; j < 16; ++j) {
      const uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
      const uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;
      y[j] = int32_t(((x[6 + j] & 0x0F) | xh_0) - 16) * d;
      y[j + 16] = int32_t(((x[6 + j] >> 4) | xh_1) - 16) * d;
    }
  }
}

// ggml-quants.c:556
void deq_q8_0(const uint8_t* x, int64_t nb, float* y) {
  for (int64_t i = 0; i < nb; ++i, x += 34, y += 32) {
    const float d = f16_at(x);
    for (int j = 0; j < 32; ++j) y[j] = int8_t(x[2 + j]) * d;
  }
}

// ggml-quants.c:1315: hmask[32], qs[64], scales[12], d
void deq_q3_k(const uint8_t* x, int64_t nb, float* y) {
  const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
  for (int64_t i = 0; i < nb; ++i, x += 110) {
    const float d_all = f16_at(x + 108);
    const uint8_t* q = x + 32;
    const uint8_t* hm = x;
    uint8_t m = 1;
    uint32_t aux[4];
    std::memcpy(aux, x + 96, 12);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        float dl = d_all * (scales[is++] - 32);
        for (int l = 0; l < 16; ++l) *y++ = dl * (int8_t((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
        dl = d_all * (scales[is++] - 32);
        for (int l = 0; l < 16; ++l) *y++ = dl * (int8_t((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
        shift += 2;
        m <<= 1;
      }
      q += 32;
    }
  }
}

// ggml-quants.c:1539: d, dmin, scales[12], qs[128]
void deq_q4_k(const uint8_t* x, int64_t nb, float* y) {
  for (int64_t i = 0; i < nb; ++i, x += 144) {
    const float d = f16_at(x), min = f16_at(x + 2);
    const uint8_t* scales = x + 4;
    const uint8_t* q = x + 16;
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < 256; j += 64) {
      scale_min_k4(is + 0, scales, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      scale_min_k4(is + 1, scales, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
      q += 32, is += 2;
    }
  }
}

// ggml-quants.c:1741: d, dmin, scales[12], qh[32], qs[128]
void deq_q5_k(const uint8_t* x, int64_t nb, float* y) {
  for (int64_t i = 0; i < nb; ++i, x += 176) {
    const float d = f16_at(x), min = f16_at(x + 2);
    const uint8_t* scales = x + 4;
    const uint8_t* qh = x + 16;
    const uint8_t* ql = x + 48;
    int is = 0;
    uint8_t sc, m;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
      scale_min_k4(is + 0, scales, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      scale_min_k4(is + 1, scales, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
      ql += 32, is += 2;
      u1 <<= 2, u2 <<= 2;
    }
  }
}

// ggml-quants.c:1949: ql[128], qh[64], scales[16] (int8), d
void deq_q6_k(const uint8_t* x, int64_t nb, float* y) {
  for (int64_t i = 0; i < nb; ++i, x += 210) {
    const float d = f16_at(x + 208);
    const uint8_t* ql = x;
    const uint8_t* qh = x + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(x + 192);
    for (int n = 0; n < 256; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int8_t q1 = int8_t((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const int8_t q2 = int8_t((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const int8_t q3 = int8_t((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const int8_t q4 = int8_t((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        y[l + 0] = d * sc[is + 0] * q1;
        y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;
        y[l + 96] = d * sc[is + 6] * q4;
      }
      y += 128, ql += 64, qh += 32, sc += 8;
    }
  }
}

// ggml-quants.c:2741
void deq_iq4_nl(const uint8_t* x, int64_t nb, float* y) {
  for (int64_t i = 0; i < nb; ++i, x += 18, y += 32) {
    const float d = f16_at(x);
    for (int j = 0; j < 16; ++j) {
      y[j] = d * kIq4nl[x[2 + j] & 0xf];
      y[j + 16] = d * kIq4nl[x[2 + j] >> 4];
    }
  }
}

// ggml-quants.c:2759: d, scales_h (u16), scales_l[4], qs[128]
void deq_iq4_xs(const uint8_t* x, int64_t nb, float* y) {
  for (int64_t i = 0; i < nb; ++i, x += 136) {
    const float d = f16_at(x);
    uint16_t scales_h;
    std::memcpy(&scales_h, x + 2, 2);
    const uint8_t* scales_l = x + 4;
    const uint8_t* qs = x + 8;
    for (int ib = 0; ib < 8; ++ib) {
      const int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
      const float dl = d * (ls - 32);
      for (int j = 0; j < 16; ++j) {
        y[j + 0] = dl * kIq4nl[qs[j] & 0xf];
        y[j + 16] = dl * kIq4nl[qs[j] >> 4];
      }
      y += 32, qs += 16;
    }
  }
}

}  // namespace

void dequantize_row(Type t, const uint8_t* src, int64_t n, float* dst) {
  auto tr = type_traits(t);
  if (!tr) throw std::runtime_error(std::string("no dequantization for type ") + std::to_string(uint32_t(t)));
  if (n % tr->block) throw std::runtime_error(std::string(tr->name) + ": a row is not a whole number of blocks");
  const int64_t nb = n / tr->block;
  switch (t) {
    case Type::F32: std::memcpy(dst, src, size_t(n) * 4); return;
    case Type::F16:
      for (int64_t i = 0; i < n; ++i) dst[i] = f16_at(src + 2 * i);
      return;
    case Type::BF16:  // bfloat16 is the top half of a float32
      for (int64_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, src + 2 * i, 2);
        const uint32_t bits = uint32_t(h) << 16;
        std::memcpy(dst + i, &bits, 4);
      }
      return;
    case Type::Q2_0: deq_q2_0(src, nb, dst); return;
    case Type::Q4_0: deq_q4_0(src, nb, dst); return;
    case Type::Q5_0: deq_q5_0(src, nb, dst); return;
    case Type::Q8_0: deq_q8_0(src, nb, dst); return;
    case Type::Q3_K: deq_q3_k(src, nb, dst); return;
    case Type::Q4_K: deq_q4_k(src, nb, dst); return;
    case Type::Q5_K: deq_q5_k(src, nb, dst); return;
    case Type::Q6_K: deq_q6_k(src, nb, dst); return;
    case Type::IQ4_NL: deq_iq4_nl(src, nb, dst); return;
    case Type::IQ4_XS: deq_iq4_xs(src, nb, dst); return;
    default: throw std::runtime_error(std::string("no dequantization for ") + tr->name);
  }
}

Qwen4Config Qwen4Config::from_gguf(const GgufSet& f) {
  if (f.at("general.architecture").as_string() != "qwen4exp") unsupported(f, "architecture is not qwen4exp");
  Qwen4Config c;
  const std::string p = "qwen4exp.";
  const int all = int(get_int(f, p + "block_count"));
  const int nextn = f.find(p + "nextn_predict_layers") ? int(get_int(f, p + "nextn_predict_layers")) : 0;
  c.n_layer = all - nextn;
  c.n_embd = int(get_int(f, p + "embedding_length"));
  c.n_head = get_int_or_max(f, p + "attention.head_count");
  c.n_head_kv = f.find(p + "attention.head_count_kv") ? get_int_or_max(f, p + "attention.head_count_kv") : c.n_head;
  c.head_dim = int(get_int(f, p + "attention.key_length"));
  if (get_int(f, p + "attention.value_length") != c.head_dim) unsupported(f, "value heads differ from key heads");
  c.n_rot = int(get_int(f, p + "rope.dimension_count"));
  c.rope_base = float(f.at(p + "rope.freq_base").as_float());
  c.eps = float(f.at(p + "attention.layer_norm_rms_epsilon").as_float());
  c.n_expert = int(get_int(f, p + "expert_count"));
  c.n_expert_used = int(get_int(f, p + "expert_used_count"));
  c.n_ff_exp = int(f.find(p + "expert_feed_forward_length") ? get_int_or_max(f, p + "expert_feed_forward_length") : 0);
  c.n_ff_shexp = int(get_int(f, p + "expert_shared_feed_forward_length"));
  c.ssm_conv = int(get_int(f, p + "ssm.conv_kernel"));
  c.ssm_inner = int(get_int(f, p + "ssm.inner_size"));
  c.ssm_head_dim = int(get_int(f, p + "ssm.state_size"));
  c.ssm_k_heads = int(get_int(f, p + "ssm.group_count"));
  c.ssm_v_heads = int(get_int(f, p + "ssm.time_step_rank"));
  c.hc = int(get_int(f, p + "hyper_connection.count"));
  c.hc_rank = int(get_int(f, p + "hyper_connection.low_rank"));
  c.idx_heads = int(get_int(f, p + "attention.indexer.head_count"));
  c.idx_dim = int(get_int(f, p + "attention.indexer.key_length"));
  c.idx_top_k = int(get_int(f, p + "attention.indexer.top_k"));
  // qwen4exp.cpp:47-53: a count of 1 has nothing to mix
  if (c.hc <= 1 || c.hc_rank <= 0) unsupported(f, "hyper-connection count or rank");
  if (c.n_layer <= 0 || c.n_embd <= 0 || c.n_head <= 0 || c.n_head_kv <= 0 || c.head_dim <= 0 || c.n_expert <= 0 ||
      c.n_expert_used <= 0 || c.n_ff_shexp <= 0 || c.ssm_conv <= 0 || c.ssm_head_dim <= 0 || c.ssm_k_heads <= 0 ||
      c.ssm_v_heads <= 0 || c.idx_heads <= 0 || c.idx_dim <= 0 || c.idx_top_k <= 0)
    unsupported(f, "metadata");
  if (c.ssm_inner != c.ssm_v_heads * c.ssm_head_dim || c.ssm_v_heads % c.ssm_k_heads != 0)
    unsupported(f, "DeltaNet head layout (value heads must be a multiple of key heads, all of one size)");
  if (c.n_head % c.n_head_kv != 0 || c.n_rot > c.head_dim || c.n_rot % 2) unsupported(f, "attention layout");
  if (c.n_rot > c.idx_dim) unsupported(f, "indexer keys shorter than the rotated dims");

  const auto& sec = f.at(p + "rope.dimension_sections").as_array();
  if (sec.size() < 4) unsupported(f, "fewer than 4 rope sections");
  for (int i = 0; i < 4; ++i) c.rope_sections[i] = int(sec[size_t(i)].as_int());
  if (c.rope_sections[0] + c.rope_sections[1] + c.rope_sections[2] + c.rope_sections[3] <= 0) unsupported(f, "rope sections");

  // qwen4exp.cpp:151-159: linear attention everywhere except every full_attention_interval-th layer
  if (const gguf::Value* rl = f.find(p + "attention.recurrent_layers")) {
    for (const auto& v : rl->as_array()) c.recurrent.push_back(v.kind == gguf::Value::Kind::Bool ? std::get<bool>(v.v) : v.as_int() != 0);
    c.recurrent.resize(size_t(c.n_layer));
  } else {
    const int interval = f.find(p + "full_attention_interval") ? int(get_int(f, p + "full_attention_interval")) : 4;
    if (interval <= 0) unsupported(f, "full_attention_interval");
    for (int i = 0; i < c.n_layer; ++i) c.recurrent.push_back((i + 1) % interval != 0);
  }

  // qwen4exp.cpp:62-79: one pooled block size for the whole model
  c.compress_ratio.assign(size_t(c.n_layer), 0);
  if (const gguf::Value* cr = f.find(p + "attention.compress_ratios")) {
    const auto& a = cr->as_array();
    for (size_t i = 0; i < a.size() && i < size_t(c.n_layer); ++i) c.compress_ratio[i] = int(a[i].as_int());
  }
  for (int r : c.compress_ratio) {
    if (r == 0) continue;
    if (c.kpool != 0 && r != c.kpool) unsupported(f, "QSA layers with different compress ratios");
    c.kpool = r;
  }
  if (c.kpool == 1 || (c.kpool > 0 && c.idx_top_k % c.kpool != 0)) unsupported(f, "a compress ratio that does not divide the budget");

  // qwen4exp.cpp:85-149: the PLE n-gram hash embeddings
  c.is_ple.assign(size_t(c.n_layer), false);
  if (const gguf::Value* pl = f.find(p + "ple.layers"); pl && !pl->as_array().empty()) {
    if (pl->as_array().size() != 1) unsupported(f, "more than one PLE layer");
    const int il = int(pl->as_array()[0].as_int());
    if (il < 0 || il >= c.n_layer) unsupported(f, "PLE layer out of range");
    c.is_ple[size_t(il)] = true;
    c.ple_ngram = int(get_int(f, p + "ple.ngram_size"));
    c.ple_heads_per_ngram = int(get_int(f, p + "ple.heads_per_ngram"));
    c.ple_kernel = int(get_int(f, p + "ple.conv_kernel"));
    c.ple_eos = uint32_t(get_int(f, p + "ple.eos_token_id"));
    c.ple_head_dim = int(get_int(f, p + "embedding_length_per_layer_input"));
    c.ple_n_heads = (c.ple_ngram - 1) * c.ple_heads_per_ngram;
    if (c.ple_ngram < 2 || c.ple_kernel <= 0 || c.ple_head_dim <= 0 || c.ple_n_heads <= 0) unsupported(f, "PLE metadata");
    for (const auto& v : f.at(p + "ple.layer_multipliers").as_array()) c.ple_multipliers.push_back(v.as_uint());
    for (const auto& v : f.at(p + "ple.head_offsets").as_array()) c.ple_head_offsets.push_back(v.as_uint());
    for (const auto& v : f.at(p + "ple.head_vocab_sizes").as_array()) c.ple_head_vocab.push_back(v.as_uint());
    if (int64_t(c.ple_n_heads) * c.ple_head_dim != c.n_embd) unsupported(f, "PLE rows that do not fill n_embd");
    if (c.ple_multipliers.size() < size_t(c.ple_ngram) || c.ple_head_offsets.size() < size_t(c.ple_n_heads) ||
        c.ple_head_vocab.size() < size_t(c.ple_n_heads))
      unsupported(f, "PLE hash tables shorter than the heads");
  }
  const gguf::Tensor* emb = f.tensor("token_embd.weight");
  if (!emb || emb->ne.size() != 2) unsupported(f, "no token_embd.weight");
  c.n_vocab = int(emb->ne[1]);
  return c;
}

// ---- the GGUF reader ----------------------------------------------------------------------------------------------------

struct GgufSet::Impl {
  struct Map {
    const uint8_t* base = nullptr;
    uint64_t size = 0;
  };
  std::vector<std::string> paths;
  std::vector<Map> maps;
  gguf::Metadata kv;                  // the first shard's
  std::vector<gguf::Tensor> tensors;  // every shard's, in order
  std::map<std::string, size_t, std::less<>> by_name;
  ~Impl() {
    for (auto& m : maps)
      if (m.base) munmap(const_cast<uint8_t*>(m.base), m.size);
  }
};

namespace {

[[noreturn]] void gguf_fail(const std::string& path, const std::string& what) { throw std::runtime_error(path + ": " + what); }

// Bounds-checked little-endian reads over a mapping.
struct Cursor {
  const uint8_t* p;
  uint64_t size;
  uint64_t pos = 0;
  const std::string& path;
  void need(uint64_t n, const char* what) const {
    if (n > size - pos) gguf_fail(path, std::string("truncated reading ") + what + " at byte " + std::to_string(pos));
  }
  template <class T>
  T get(const char* what) {
    need(sizeof(T), what);
    T v;
    std::memcpy(&v, p + pos, sizeof(T));
    pos += sizeof(T);
    return v;
  }
  std::string str(const char* what) {
    const uint64_t n = get<uint64_t>(what);
    need(n, what);
    std::string s(reinterpret_cast<const char*>(p + pos), n);
    pos += n;
    return s;
  }
};

uint64_t min_value_bytes(gguf::Value::Kind k) {
  using K = gguf::Value::Kind;
  switch (k) {
    case K::U8: case K::I8: case K::Bool: return 1;
    case K::U16: case K::I16: return 2;
    case K::U32: case K::I32: case K::F32: return 4;
    case K::U64: case K::I64: case K::F64: case K::String: return 8;
    case K::Array: return 12;
  }
  return 1;
}

// One metadata value. An array of strings is read past and kept empty.
gguf::Value read_value(Cursor& c, gguf::Value::Kind kind, int depth) {
  using K = gguf::Value::Kind;
  gguf::Value out{kind, K::U8, uint64_t{0}};
  switch (kind) {
    case K::U8: out.v = uint64_t{c.get<uint8_t>("u8")}; break;
    case K::I8: out.v = int64_t{c.get<int8_t>("i8")}; break;
    case K::U16: out.v = uint64_t{c.get<uint16_t>("u16")}; break;
    case K::I16: out.v = int64_t{c.get<int16_t>("i16")}; break;
    case K::U32: out.v = uint64_t{c.get<uint32_t>("u32")}; break;
    case K::I32: out.v = int64_t{c.get<int32_t>("i32")}; break;
    case K::U64: out.v = c.get<uint64_t>("u64"); break;
    case K::I64: out.v = c.get<int64_t>("i64"); break;
    case K::F32: out.v = double{c.get<float>("f32")}; break;
    case K::F64: out.v = c.get<double>("f64"); break;
    case K::Bool: {
      const uint8_t b = c.get<uint8_t>("bool");
      if (b > 1) gguf_fail(c.path, "bool value " + std::to_string(b));
      out.v = b == 1;
      break;
    }
    case K::String: out.v = c.str("string"); break;
    case K::Array: {
      if (depth > 0) gguf_fail(c.path, "nested metadata arrays");
      const uint32_t et = c.get<uint32_t>("array type");
      if (et > 12) gguf_fail(c.path, "unknown array element type " + std::to_string(et));
      const uint64_t n = c.get<uint64_t>("array length");
      if (n > (c.size - c.pos) / min_value_bytes(K(et))) gguf_fail(c.path, "array of " + std::to_string(n) + " elements runs past the file");
      gguf::Array a;
      if (K(et) == K::String) {
        for (uint64_t i = 0; i < n; ++i) c.str("array string");
      } else {
        a.reserve(n);
        for (uint64_t i = 0; i < n; ++i) a.push_back(read_value(c, K(et), depth + 1));
      }
      out.elem = K(et);
      out.v = std::move(a);
      break;
    }
  }
  return out;
}

}  // namespace

GgufSet::GgufSet(const std::vector<std::string>& paths) : impl_(std::make_unique<Impl>()) {
  if (paths.empty()) throw std::runtime_error("no GGUF file");
  impl_->paths = paths;
  for (size_t s = 0; s < paths.size(); ++s) {
    const std::string& path = paths[s];
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) gguf_fail(path, std::string("cannot open: ") + std::strerror(errno));
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < 24) {
      ::close(fd);
      gguf_fail(path, "not a GGUF file");
    }
    void* m = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) gguf_fail(path, "cannot map");
    impl_->maps.push_back({static_cast<const uint8_t*>(m), uint64_t(st.st_size)});
    Cursor c{static_cast<const uint8_t*>(m), uint64_t(st.st_size), 0, impl_->paths[s]};
    if (c.get<uint32_t>("magic") != 0x46554747) gguf_fail(path, "not a GGUF file (bad magic)");
    const uint32_t version = c.get<uint32_t>("version");
    if (version != 2 && version != 3) gguf_fail(path, "GGUF version " + std::to_string(version) + " is not 2 or 3");
    const uint64_t n_tensors = c.get<uint64_t>("tensor count"), n_kv = c.get<uint64_t>("kv count");
    if (n_kv > (c.size - c.pos) / 12) gguf_fail(path, "metadata count runs past the file");
    gguf::Metadata kv;
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string key = c.str("key");
      const uint32_t kind = c.get<uint32_t>("value type");
      if (kind > 12) gguf_fail(path, "unknown metadata type " + std::to_string(kind) + " for " + key);
      kv.emplace(std::move(key), read_value(c, gguf::Value::Kind(kind), 0));
    }
    uint64_t alignment = 32;
    if (auto it = kv.find("general.alignment"); it != kv.end()) alignment = it->second.as_uint();
    if (alignment == 0 || (alignment & (alignment - 1))) gguf_fail(path, "general.alignment is not a power of two");
    if (n_tensors > (c.size - c.pos) / 32) gguf_fail(path, "tensor count runs past the file");
    std::vector<gguf::Tensor> ts;
    for (uint64_t i = 0; i < n_tensors; ++i) {
      gguf::Tensor t{};
      t.name = c.str("tensor name");
      const uint32_t nd = c.get<uint32_t>("dims");
      if (nd == 0 || nd > 4) gguf_fail(path, t.name + ": " + std::to_string(nd) + " dimensions");
      for (uint32_t d = 0; d < nd; ++d) t.ne.push_back(c.get<uint64_t>("dim"));
      t.type = gguf::Type(c.get<uint32_t>("tensor type"));
      t.offset = c.get<uint64_t>("tensor offset");
      ts.push_back(std::move(t));
    }
    const uint64_t data_off = (c.pos + alignment - 1) / alignment * alignment;
    for (auto& t : ts) {
      // A type this code cannot size keeps nbytes 0 and fails if anyone reads it; the file still opens.
      if (auto tr = type_traits(t.type); tr && t.ne[0] % tr->block == 0) {
        uint64_t rows = 1;
        for (size_t d = 1; d < t.ne.size(); ++d) rows *= t.ne[d];
        t.nbytes = rows * (t.ne[0] / tr->block) * tr->bytes;
        if (data_off > c.size || t.offset > c.size - data_off || t.nbytes > c.size - data_off - t.offset)
          gguf_fail(path, t.name + ": data runs past the end of the file");
        t.data = c.p + data_off + t.offset;
      } else {
        t.nbytes = 0;
        t.data = nullptr;
      }
    }
    if (s == 0) impl_->kv = std::move(kv);
    else if (auto it = kv.find("split.no"); it != kv.end() && it->second.as_int() != int64_t(s))
      gguf_fail(path, "split.no is " + std::to_string(it->second.as_int()) + ", the shard is number " + std::to_string(s));
    for (auto& t : ts) {
      if (impl_->by_name.count(t.name)) gguf_fail(path, "tensor " + t.name + " is in two shards");
      impl_->by_name[t.name] = impl_->tensors.size();
      impl_->tensors.push_back(std::move(t));
    }
  }
  if (auto it = impl_->kv.find("split.count"); it != impl_->kv.end() && it->second.as_int() != int64_t(paths.size()))
    gguf_fail(paths[0], "split.count is " + std::to_string(it->second.as_int()) + ", " + std::to_string(paths.size()) + " shards given");
  if (auto it = impl_->kv.find("split.tensors.count"); it != impl_->kv.end() && it->second.as_int() != int64_t(impl_->tensors.size()))
    gguf_fail(paths[0], "split.tensors.count is " + std::to_string(it->second.as_int()) + ", the shards hold " + std::to_string(impl_->tensors.size()));
}

GgufSet::GgufSet(GgufSet&&) noexcept = default;
GgufSet& GgufSet::operator=(GgufSet&&) noexcept = default;
GgufSet::~GgufSet() = default;

const std::string& GgufSet::path() const { return impl_->paths.front(); }
const gguf::Value* GgufSet::find(std::string_view key) const {
  auto it = impl_->kv.find(key);
  return it == impl_->kv.end() ? nullptr : &it->second;
}
const gguf::Metadata& GgufSet::metadata() const { return impl_->kv; }
const gguf::Value& GgufSet::at(std::string_view key) const {
  if (const gguf::Value* v = find(key)) return *v;
  throw std::runtime_error(path() + ": missing metadata key " + std::string(key));
}
const gguf::Tensor* GgufSet::tensor(std::string_view name) const {
  auto it = impl_->by_name.find(name);
  return it == impl_->by_name.end() ? nullptr : &impl_->tensors[it->second];
}
const std::vector<gguf::Tensor>& GgufSet::tensors() const { return impl_->tensors; }

namespace {

// ---- weights as fp32 ------------------------------------------------------------------------------------------

// n rows of k floats: y[o] = sum_i w[o*k + i] x[i].
struct Mat {
  int64_t k = 0, n = 0;
  std::vector<float> w;
  Type qt = Type::F32;  // the file's type of the weights: llama.cpp's CPU backend quantizes the activations to match it
};

const gguf::Tensor& need(const Qwen4Model& m, const std::string& name) {
  const gguf::Tensor* t = m.tensor(name);
  if (!t) throw std::runtime_error(m.gguf().path() + ": missing tensor " + name);
  return *t;
}

uint64_t n_rows_of(const gguf::Tensor& t) {
  uint64_t r = 1;
  for (size_t i = 1; i < t.ne.size(); ++i) r *= t.ne[i];
  return r;
}

// Rows [row0, row0 + nrows) of a tensor whose rows are k long, dequantized (a 3-d expert tensor counts ne[1]*ne[2] rows).
void read_rows(const gguf::Tensor& t, int64_t row0, int64_t nrows, float* dst) {
  const int64_t k = int64_t(t.ne[0]);
  const uint64_t rb = row_bytes(t.type, k);
  if (row0 < 0 || nrows < 0 || uint64_t(row0 + nrows) > n_rows_of(t)) throw std::runtime_error(t.name + ": rows out of range");
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < nrows; ++r) dequantize_row(t.type, t.data + uint64_t(row0 + r) * rb, k, dst + r * k);
}

Mat load_rows(const Qwen4Model& m, const std::string& name, int64_t k, int64_t n_all, int64_t row0, int64_t nrows) {
  const gguf::Tensor& t = need(m, name);
  if (int64_t(t.ne[0]) != k || int64_t(n_rows_of(t)) != n_all)
    throw std::runtime_error(m.gguf().path() + ": " + name + " has an unexpected shape");
  Mat r;
  r.k = k, r.n = nrows;
  r.qt = t.type;
  r.w.resize(size_t(k * nrows));
  read_rows(t, row0, nrows, r.w.data());
  return r;
}

Mat load_mat(const Qwen4Model& m, const std::string& name, int64_t k, int64_t n) { return load_rows(m, name, k, n, 0, n); }

std::vector<float> load_vec(const Qwen4Model& m, const std::string& name, int64_t n) {
  const gguf::Tensor& t = need(m, name);
  uint64_t el = 1;
  for (auto e : t.ne) el *= e;
  if (int64_t(el) != n) throw std::runtime_error(m.gguf().path() + ": " + name + " does not hold " + std::to_string(n) + " values");
  std::vector<float> v(static_cast<size_t>(n));
  dequantize_row(t.type, t.data, n, v.data());
  return v;
}

// A matmul pair that the converter may have merged into [a | b] rows (qwen4exp.cpp create_merged).
void load_merged(const Qwen4Model& m, const std::string& base, const std::string& merged, const std::string& na,
                 const std::string& nb, int64_t k, int64_t ra, int64_t rb, Mat& a, Mat& b) {
  if (m.tensor(base + merged)) {
    a = load_rows(m, base + merged, k, ra + rb, 0, ra);
    b = load_rows(m, base + merged, k, ra + rb, ra, rb);
  } else {
    a = load_mat(m, base + na, k, ra);
    b = load_mat(m, base + nb, k, rb);
  }
}

struct HcWeights {
  std::vector<float> norm;  // [n_embd, hc], the converter folded each gamma to (1 + w)
  Mat down, up, inject;
};

struct Layer {
  HcWeights hc_attn, hc_ffn;
  // Gated DeltaNet
  Mat wqkv, wz, w_beta, w_alpha, ssm_out;
  std::vector<float> conv1d, dt_bias, ssm_a, ssm_norm;
  // QSA / attention
  Mat wq, wk, wv, wo, idx_q, idx_k;
  std::vector<float> q_norm, k_norm, idx_qn, idx_kn;
  // PLE
  Mat ple_key, ple_value;
  std::vector<float> ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
  // MoE
  Mat router, shexp_gate, shexp_up, shexp_down;
  std::vector<float> shexp_gate_inp;
  const gguf::Tensor *exp_gate = nullptr, *exp_up = nullptr, *exp_gate_up = nullptr, *exp_down = nullptr;
};

HcWeights load_hc(const Qwen4Model& m, const Qwen4Config& c, const std::string& pre) {
  HcWeights h;
  h.norm = load_vec(m, pre + "_norm.weight", int64_t(c.hc) * c.n_embd);
  h.up = load_mat(m, pre + "_up.weight", c.hc_rank, c.hc_dim());
  load_merged(m, pre, "_down_inject.weight", "_down.weight", "_inject.weight", c.hc_dim(), c.hc_rank, c.hc, h.down, h.inject);
  return h;
}

Layer load_layer(const Qwen4Model& m, const Qwen4Config& c, int il) {
  const std::string b = "blk." + std::to_string(il) + ".";
  const int64_t E = c.n_embd, D = c.head_dim, H = c.n_head, Hkv = c.n_head_kv;
  Layer L;
  L.hc_attn = load_hc(m, c, b + "hc_attn");
  L.hc_ffn = load_hc(m, c, b + "hc_ffn");
  if (c.recurrent[size_t(il)]) {
    const int64_t key = int64_t(c.ssm_head_dim) * c.ssm_k_heads, val = c.ssm_inner, conv = 2 * key + val;
    load_merged(m, b, "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", E, conv, val, L.wqkv, L.wz);
    load_merged(m, b, "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", E, c.ssm_v_heads, c.ssm_v_heads,
                L.w_beta, L.w_alpha);
    L.conv1d = load_vec(m, b + "ssm_conv1d.weight", int64_t(c.ssm_conv) * conv);
    L.dt_bias = load_vec(m, b + "ssm_dt.bias", c.ssm_v_heads);
    L.ssm_a = load_vec(m, b + "ssm_a", c.ssm_v_heads);
    L.ssm_norm = load_vec(m, b + "ssm_norm.weight", c.ssm_head_dim);
    L.ssm_out = load_mat(m, b + "ssm_out.weight", val, E);
  } else {
    if (m.tensor(b + "attn_q.weight")) {
      L.wq = load_mat(m, b + "attn_q.weight", E, 2 * D * H);
      L.wk = load_mat(m, b + "attn_k.weight", E, D * Hkv);
      L.wv = load_mat(m, b + "attn_v.weight", E, D * Hkv);
    } else {  // create_tensor_qkv: one [q | k | v] weight
      const int64_t nq = 2 * D * H, nk = D * Hkv;
      L.wq = load_rows(m, b + "attn_qkv.weight", E, nq + 2 * nk, 0, nq);
      L.wk = load_rows(m, b + "attn_qkv.weight", E, nq + 2 * nk, nq, nk);
      L.wv = load_rows(m, b + "attn_qkv.weight", E, nq + 2 * nk, nq + nk, nk);
    }
    L.wo = load_mat(m, b + "attn_output.weight", D * H, E);
    L.q_norm = load_vec(m, b + "attn_q_norm.weight", D);
    L.k_norm = load_vec(m, b + "attn_k_norm.weight", D);
    if (c.compress_ratio[size_t(il)] > 0) {
      L.idx_q = load_mat(m, b + "indexer.q_proj.weight", E, int64_t(c.idx_heads) * c.idx_dim);
      L.idx_k = load_mat(m, b + "indexer.k_proj.weight", E, c.idx_dim);
      L.idx_qn = load_vec(m, b + "indexer.q_norm.weight", c.idx_dim);
      L.idx_kn = load_vec(m, b + "indexer.k_norm.weight", c.idx_dim);
    }
  }
  if (c.is_ple[size_t(il)]) {
    L.ple_key = load_mat(m, b + "ple_key.weight", E, c.hc_dim());
    L.ple_value = load_mat(m, b + "ple_value.weight", E, E);
    L.ple_norm_key = load_vec(m, b + "ple_norm_key.weight", int64_t(c.hc) * E);
    L.ple_norm_query = load_vec(m, b + "ple_norm_query.weight", int64_t(c.hc) * E);
    L.ple_norm_conv = load_vec(m, b + "ple_norm_conv.weight", int64_t(c.hc) * E);
    L.ple_conv1d = load_vec(m, b + "ple_conv1d.weight", int64_t(c.ple_kernel) * c.hc_dim());
  }
  L.router = load_mat(m, b + "ffn_gate_inp.weight", E, c.n_expert);
  L.shexp_gate_inp = load_vec(m, b + "ffn_gate_inp_shexp.weight", E);
  L.shexp_gate = load_mat(m, b + "ffn_gate_shexp.weight", E, c.n_ff_shexp);
  L.shexp_up = load_mat(m, b + "ffn_up_shexp.weight", E, c.n_ff_shexp);
  L.shexp_down = load_mat(m, b + "ffn_down_shexp.weight", c.n_ff_shexp, E);
  L.exp_down = &need(m, b + "ffn_down_exps.weight");
  if (m.tensor(b + "ffn_gate_up_exps.weight")) {
    L.exp_gate_up = &need(m, b + "ffn_gate_up_exps.weight");
  } else {
    L.exp_gate = &need(m, b + "ffn_gate_exps.weight");
    L.exp_up = &need(m, b + "ffn_up_exps.weight");
  }
  return L;
}

// ---- the operators, on row-major [rows][dim] arrays (ggml's ne[0] is the dim) ---------------------------------------

// ---- llama.cpp's CPU activation quantization, optionally emulated ------------------------------------------------------
// ggml's CPU backend multiplies a quantized weight by activations quantized to the weight's vec_dot_type: Q8_0 weights
// by Q8_0 activations (blocks of 32), the K-quants and IQ4_XS by Q8_K (blocks of 256), BF16 weights by BF16 activations.
// The integer dot of the two is, up to float rounding, the dot of the dequantized values, so the emulation replaces the
// activations by their quantize/dequantize round trip and keeps the fp32 weights. The CUDA backend quantizes the same
// way (Q8_1 for Q8_0's, the same 127 levels), which is why llama.cpp's two backends agree on the noise and an exact fp32
// forward differs from both. Off by default: the reference is the exact one.
std::atomic<bool> g_emulate_cpu_quant{false};
std::function<bool(const std::string&, std::vector<float>&)> g_teacher;

uint16_t float_to_half(float f) {  // round to nearest even, as the F16C instruction and ggml's GGML_CPU_FP32_TO_FP16
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = int32_t((x >> 23) & 0xff) - 127 + 15;
  uint32_t man = x & 0x7fffffu;
  if (((x >> 23) & 0xff) == 0xff) return uint16_t(sign | 0x7c00u | (man ? 0x200u : 0));
  if (exp >= 31) return uint16_t(sign | 0x7c00u);
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    man |= 0x800000u;
    const int shift = 14 - exp;
    uint32_t h = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return uint16_t(sign | h);
  }
  uint32_t h = (uint32_t(exp) << 10) | (man >> 13);
  const uint32_t rem = man & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
  return uint16_t(sign | h);
}

float round_even(float v) { return std::nearbyint(v); }

// y = dequantize(quantize_row_q8_0(x)) for n values (a multiple of 32); the AVX2 path of ggml-cpu/arch/x86/quants.c
void roundtrip_q8_0(const float* x, float* y, int64_t n) {
  for (int64_t b = 0; b < n; b += 32) {
    float amax = 0;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
    const float d = amax / 127.f;
    const float dh = half_to_float(float_to_half(d));
    const float id = amax != 0.0f ? 127.f / amax : 0.0f;
    for (int j = 0; j < 32; ++j) y[b + j] = float(int(round_even(x[b + j] * id))) * dh;
  }
}

// y = dequantize(quantize_row_q8_K(x)) for n values (a multiple of 256), ggml-quants.c quantize_row_q8_K_ref
void roundtrip_q8_k(const float* x, float* y, int64_t n) {
  for (int64_t b = 0; b < n; b += 256) {
    float max = 0, amax = 0;
    for (int j = 0; j < 256; ++j) {
      const float ax = std::fabs(x[b + j]);
      if (ax > amax) amax = ax, max = x[b + j];
    }
    if (amax == 0) {
      for (int j = 0; j < 256; ++j) y[b + j] = 0;
      continue;
    }
    const float iscale = -127.f / max;
    const float d = 1.0f / iscale;
    for (int j = 0; j < 256; ++j) y[b + j] = float(std::min(127, int(round_even(iscale * x[b + j])))) * d;
  }
}

void roundtrip_bf16(const float* x, float* y, int64_t n) {  // GGML_FP32_TO_BF16: round to nearest even
  for (int64_t i = 0; i < n; ++i) {
    uint32_t u;
    std::memcpy(&u, &x[i], 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) u = (u | 0x400000u) & 0xffff0000u;  // NaN stays one
    else u = (u + (0x7fffu + ((u >> 16) & 1))) & 0xffff0000u;
    std::memcpy(&y[i], &u, 4);
  }
}

// The activations as llama.cpp's CPU backend multiplies them by weights of type qt; `buf` holds the result when it is
// not the input itself.
const float* activations_for(Type qt, const float* x, int64_t rows, int64_t k, std::vector<float>& buf) {
  if (!g_emulate_cpu_quant.load(std::memory_order_relaxed)) return x;
  void (*fn)(const float*, float*, int64_t) = nullptr;
  switch (qt) {
    case Type::Q8_0: case Type::IQ4_NL: case Type::Q4_0: case Type::Q5_0: fn = roundtrip_q8_0; break;
    case Type::Q4_K: case Type::Q5_K: case Type::Q6_K: case Type::IQ4_XS: case Type::Q3_K: fn = roundtrip_q8_k; break;
    case Type::BF16: fn = roundtrip_bf16; break;
    default: return x;
  }
  buf.resize(size_t(rows * k));
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < rows; ++r) fn(x + r * k, buf.data() + r * k, k);
  return buf.data();
}

// y[t][o] = sum_i w[o][i] x[t][i], summed in double: this is the reference.
void matmul(const Mat& m, const float* x, int64_t T, float* y) {
  const int64_t k = m.k, n = m.n;
  std::vector<float> qbuf;
  x = activations_for(m.qt, x, T, k, qbuf);
#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t o = 0; o < n; ++o) {
    for (int64_t t = 0; t < T; ++t) {
      const float* w = m.w.data() + o * k;
      const float* xt = x + t * k;
      double s = 0;
      for (int64_t i = 0; i < k; ++i) s += double(w[i]) * double(xt[i]);
      y[t * n + o] = float(s);
    }
  }
}

// ggml_rms_norm over rows of n (ggml-cpu ops.cpp: the sum of squares in double, 1/sqrtf(mean + eps)), times w when given.
// `wrow` > 0: w holds that many gammas and row r uses the one at r % wrow ... see callers; here w has n values.
void rms_norm_row(const float* x, float* y, int64_t n, const float* w, float eps) {
  double sum = 0;
  for (int64_t i = 0; i < n; ++i) sum += double(x[i] * x[i]);
  const float mean = float(sum / double(n));
  const float scale = 1.0f / std::sqrt(mean + eps);
  for (int64_t i = 0; i < n; ++i) y[i] = w ? x[i] * scale * w[i] : x[i] * scale;
}

float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }
float siluf(float x) { return x / (1.0f + std::exp(-x)); }
float softplusf(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }  // op_softplus in unary-ops.cpp

// ggml_soft_max over one row: exp(x - max), the sum in double, scaled by float(1/sum).
void softmax_row(float* x, int64_t n) {
  float mx = -INFINITY;
  for (int64_t i = 0; i < n; ++i) mx = std::max(mx, x[i]);
  double sum = 0;
  for (int64_t i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - mx);
    sum += double(x[i]);
  }
  const float inv = float(1.0 / sum);
  for (int64_t i = 0; i < n; ++i) x[i] *= inv;
}

// IMRoPE as ggml_mrope_cache_init (ggml-cpu ops.cpp) with no YaRN: the cos and sin of each rotated pair for one
// token whose position components are t, h, w, e. Pair i0/2 takes the component its sector (i0/2 mod the section
// total) names, interleaved t, h, w. Text tokens are [p, p, p, 0] (llama-batch.cpp:175), a pooled key's four are its
// first member's position.
struct RopeCache {
  std::vector<float> cs;
  void init(const Qwen4Config& c, int64_t pt, int64_t ph, int64_t pw, int64_t pe, int ne0) {
    cs.assign(size_t(ne0), 0.f);
    const float theta_scale = std::pow(c.rope_base, -2.0f / float(c.n_rot));
    const int* s = c.rope_sections;
    const int sect_dims = s[0] + s[1] + s[2] + s[3];
    float tt = float(pt), th = float(ph), tw = float(pw), te = float(pe);
    for (int i0 = 0; i0 < ne0; i0 += 2) {
      const int sector = (i0 / 2) % sect_dims;
      float theta;
      if (sector % 3 == 1 && sector < 3 * s[1]) theta = th;
      else if (sector % 3 == 2 && sector < 3 * s[2]) theta = tw;
      else if (sector % 3 == 0 && sector < 3 * s[0]) theta = tt;
      else theta = te;
      cs[size_t(i0)] = std::cos(theta);
      cs[size_t(i0) + 1] = std::sin(theta);
      tt *= theta_scale, th *= theta_scale, tw *= theta_scale, te *= theta_scale;
    }
  }
  // rotate_pairs for GGML_ROPE_TYPE_IMROPE: pair (ic, ic + n_rot/2) for ic < n_rot/2; the rest is left alone
  void apply(const Qwen4Config& c, float* v) const {
    const int half = c.n_rot / 2;
    for (int i0 = 0; i0 < c.n_rot; i0 += 2) {
      const int ic = i0 / 2;
      const float x0 = v[ic], x1 = v[ic + half];
      v[ic] = x0 * cs[size_t(i0)] - x1 * cs[size_t(i0) + 1];
      v[ic + half] = x0 * cs[size_t(i0) + 1] + x1 * cs[size_t(i0)];
    }
  }
};

// ---- dumps ------------------------------------------------------------------------------------------------------------

struct Dumper {
  const DumpSink* sink;
  bool wants(const std::string& name) const { return sink && sink->wants(name); }
  void put(const std::string& name, const float* p, std::vector<int64_t> ne) const {
    if (!wants(name)) return;
    int64_t n = 1;
    for (auto e : ne) n *= e;
    sink->put(name, std::vector<float>(p, p + n), ne);
  }
  void put(const std::string& name, const std::vector<float>& v, std::vector<int64_t> ne) const { put(name, v.data(), std::move(ne)); }
};

std::string nm(const char* base, int il) { return std::string(base) + "-" + std::to_string(il); }

// ---- the hyper-connection mixer and combine (qwen4exp.cpp build_hc_mix, build_hc_combine) ------------------------------

struct HcMix {
  std::vector<float> cur;     // [T][n_embd]
  std::vector<float> inject;  // [T][hc]; empty for the head
};

HcMix hc_mix(const Qwen4Config& c, const Dumper& dp, const std::vector<float>& x, int64_t T, const HcWeights& w, bool head,
             int il) {
  const int64_t E = c.n_embd, hc = c.hc, HD = c.hc_dim();
  const std::string sfx = il >= 0 ? "-" + std::to_string(il) : "";
  // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma (line 362)
  std::vector<float> xn(size_t(T * HD));
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < T * hc; ++r) rms_norm_row(&x[size_t(r * E)], &xn[size_t(r * E)], E, &w.norm[size_t((r % hc) * E)], c.eps);
  dp.put("hc_norm" + sfx, xn, {HD, T});
  dp.put("hc_norm" + sfx + " (reshaped)", xn, {E, hc, T});

  // lo = silu(down(xn) / hc), inject = inject(xn) / hc (lines 368-381)
  std::vector<float> lo(size_t(T * c.hc_rank)), gate(size_t(T * HD));
  matmul(w.down, xn.data(), T, lo.data());
  for (auto& v : lo) v = siluf(v * (1.0f / float(hc)));
  matmul(w.up, lo.data(), T, gate.data());
  dp.put("hc_gate" + sfx, gate, {HD, T});
  dp.put("hc_gate" + sfx + " (reshaped)", gate, {E, hc, T});

  HcMix out;
  if (!head) {
    out.inject.resize(size_t(T * hc));
    matmul(w.inject, xn.data(), T, out.inject.data());
    for (auto& v : out.inject) v *= 1.0f / float(hc);
  }
  // mean over the streams of xn * sigmoid(gate) (lines 392-405)
  out.cur.assign(size_t(T * E), 0.f);
#pragma omp parallel for schedule(static)
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t s = 0; s < hc; ++s) {
      for (int64_t i = 0; i < E; ++i) {
        const size_t j = size_t((t * hc + s) * E + i);
        const float g = xn[j] * sigmoidf(gate[j]);
        if (s == 0) out.cur[size_t(t * E + i)] = g;
        else out.cur[size_t(t * E + i)] += g;
      }
    }
    for (int64_t i = 0; i < E; ++i) out.cur[size_t(t * E + i)] *= 1.0f / float(hc);
  }
  dp.put(head ? "result_norm" : "hc_mixed" + sfx, out.cur, {E, T});
  if (!head) dp.put("hc_inject" + sfx, out.inject, {hc, T});
  return out;
}

// x[s] += block[t] * 2 sigmoid(inject[s]) (lines 426-440)
void hc_combine(const Qwen4Config& c, std::vector<float>& x, const std::vector<float>& block, const std::vector<float>& inject,
                int64_t T) {
  const int64_t E = c.n_embd, hc = c.hc;
#pragma omp parallel for schedule(static)
  for (int64_t t = 0; t < T; ++t)
    for (int64_t s = 0; s < hc; ++s) {
      const float w = 2.0f * sigmoidf(inject[size_t(t * hc + s)]);
      for (int64_t i = 0; i < E; ++i) x[size_t((t * hc + s) * E + i)] += block[size_t(t * E + i)] * w;
    }
}

// ---- PLE (qwen4exp.cpp build_inp_ple's host hash, build_ple) -----------------------------------------------------------

// The rows of the shared table each token gathers (qwen4exp.cpp:1327-1361): the hash of the last n-gram tokens, an EOS
// (or a missing predecessor) cutting the window.
std::vector<int64_t> ple_rows(const Qwen4Config& c, const std::vector<int32_t>& tok) {
  const int64_t T = int64_t(tok.size()), n_gram = c.ple_ngram, per_gram = c.ple_heads_per_ngram, eos = c.ple_eos;
  std::vector<int64_t> rows(size_t(T * c.ple_n_heads));
  for (int64_t i = 0; i < T; ++i) {
    std::vector<int64_t> ctx(static_cast<size_t>(n_gram));
    ctx[0] = tok[size_t(i)];
    bool cut = false;
    for (int64_t s = 1; s < n_gram; ++s) {
      const int64_t t = cut ? -1 : (i - s >= 0 ? tok[size_t(i - s)] : -1);
      cut = cut || t < 0 || t == eos;
      ctx[size_t(s)] = cut ? eos : t;
    }
    for (int64_t n = 2; n <= n_gram; ++n) {
      uint64_t mixed = uint64_t(ctx[0]) * c.ple_multipliers[0];
      for (int64_t j = 1; j < n; ++j) mixed ^= uint64_t(ctx[size_t(j)]) * c.ple_multipliers[size_t(j)];
      const int64_t base = (n - 2) * per_gram;
      for (int64_t g = 0; g < per_gram; ++g) {
        const size_t h = size_t(base + g);
        rows[size_t(i * c.ple_n_heads) + h] = int64_t(mixed % c.ple_head_vocab[h] + c.ple_head_offsets[h]);
      }
    }
  }
  return rows;
}

// x[t][s] += gate * value + conv(...) with one gate a stream (qwen4exp.cpp:1426-1513). `emb` is [T][ple_n_heads*ple_head_dim].
void build_ple(const Qwen4Config& c, const Dumper& dp, const Layer& L, const std::vector<float>& emb, std::vector<float>& x,
               int64_t T, int il) {
  const int64_t E = c.n_embd, hc = c.hc, HD = c.hc_dim();
  std::vector<float> key(size_t(T * HD)), value(size_t(T * E));
  matmul(L.ple_key, emb.data(), T, key.data());
  matmul(L.ple_value, emb.data(), T, value.data());

  // both norms group over one hc stream, with a [n_embd, hc] weight
  auto grouped_norm = [&](const float* in, const std::vector<float>& w, std::vector<float>& out) {
    out.resize(size_t(T * HD));
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < T * hc; ++r) rms_norm_row(in + r * E, &out[size_t(r * E)], E, &w[size_t((r % hc) * E)], c.eps);
  };
  std::vector<float> keyn, query;
  grouped_norm(key.data(), L.ple_norm_key, keyn);
  grouped_norm(x.data(), L.ple_norm_query, query);

  // per-stream dot product over n_embd, scaled, then a signed square root before the sigmoid
  std::vector<float> gate(size_t(T * hc)), gated(size_t(T * HD));
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < T * hc; ++r) {
    float s = 0;
    for (int64_t i = 0; i < E; ++i) s += keyn[size_t(r * E + i)] * query[size_t(r * E + i)];
    s *= 1.0f / std::sqrt(float(E));
    const float mag = std::sqrt(std::min(std::max(std::fabs(s), 1e-6f), std::numeric_limits<float>::infinity()));
    const float sgn = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
    gate[size_t(r)] = sigmoidf(sgn * mag);
    const int64_t t = r / hc;
    for (int64_t i = 0; i < E; ++i) gated[size_t(r * E + i)] = value[size_t(t * E + i)] * gate[size_t(r)];
  }
  dp.put(nm("ple_gate", il), gate, {1, hc, T});
  dp.put(nm("ple_gated_value", il), gated, {E, hc, T});

  std::vector<float> normalized;
  grouped_norm(gated.data(), L.ple_norm_conv, normalized);

  // depthwise causal conv dilated by the n-gram size: out[c][t] = sum_k w[c][k] x[c][t - (kern-1-k)*dil], zeros before
  // the start (a fresh history), then silu
  const int64_t kern = c.ple_kernel, dil = c.ple_ngram;
  std::vector<float> conv(size_t(T * HD));
#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t t = 0; t < T; ++t)
    for (int64_t ch = 0; ch < HD; ++ch) {
      float acc = 0;
      bool first = true;
      for (int64_t k = 0; k < kern; ++k) {
        const int64_t src = t - (kern - 1 - k) * dil;
        const float xv = src >= 0 ? normalized[size_t(src * HD + ch)] : 0.f;
        const float term = xv * L.ple_conv1d[size_t(ch * kern + k)];
        acc = first ? term : acc + term;
        first = false;
      }
      conv[size_t(t * HD + ch)] = siluf(acc);
    }
  dp.put(nm("ple_conv_out", il), conv, {E, hc, T});
  for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] + (gated[i] + conv[i]);
}

// ---- the token mixers --------------------------------------------------------------------------------------------------

// Gated DeltaNet (qwen4exp.cpp build_layer_attn_linear), a fresh state. Returns [T][n_embd].
std::vector<float> gated_delta_net(const Qwen4Config& c, const Dumper& dp, const Layer& L, const std::vector<float>& cur, int64_t T,
                                   int il) {
  const int64_t S = c.ssm_head_dim, HK = c.ssm_k_heads, HV = c.ssm_v_heads, KEY = S * HK, VAL = c.ssm_inner;
  const int64_t CD = c.conv_dim(), K = c.ssm_conv, E = c.n_embd;
  std::vector<float> qkv(size_t(T * CD)), z(size_t(T * VAL)), beta(size_t(T * HV)), alpha(size_t(T * HV));
  matmul(L.wqkv, cur.data(), T, qkv.data());
  matmul(L.wz, cur.data(), T, z.data());
  dp.put(nm("linear_attn_qkv_mixed", il), qkv, {CD, T});
  dp.put(nm("z", il), z, {VAL, T});
  dp.put(nm("z", il) + " (view)", z, {S, HV, T});
  matmul(L.w_beta, cur.data(), T, beta.data());
  matmul(L.w_alpha, cur.data(), T, alpha.data());
  dp.put(nm("beta", il), beta, {1, HV, T});
  dp.put(nm("alpha", il), alpha, {HV, T});
  for (auto& v : beta) v = sigmoidf(v);
  dp.put(nm("beta_sigmoid", il), beta, {1, HV, T});
  std::vector<float> g(size_t(T * HV));
  for (int64_t t = 0; t < T; ++t)
    for (int64_t h = 0; h < HV; ++h) {
      const float sp = softplusf(alpha[size_t(t * HV + h)] + L.dt_bias[size_t(h)]);
      alpha[size_t(t * HV + h)] = sp;
      g[size_t(t * HV + h)] = sp * L.ssm_a[size_t(h)];  // ssm_a = -exp(A_log)
    }
  dp.put(nm("a_softplus", il), alpha, {HV, T});
  dp.put(nm("gate", il), g, {HV, T});
  dp.put(nm("gate", il) + " (reshaped)", g, {1, HV, T});

  // ggml_ssm_conv over [zero state | qkv]: out[t][ch] = sum_k in[t + k] w[ch][k], then silu
  std::vector<float> conv(size_t(T * CD)), convs(size_t(T * CD));
#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t t = 0; t < T; ++t)
    for (int64_t ch = 0; ch < CD; ++ch) {
      float s = 0.f;
      for (int64_t k = 0; k < K; ++k) {
        const int64_t src = t + k - (K - 1);
        const float xv = src >= 0 ? qkv[size_t(src * CD + ch)] : 0.f;
        s += xv * L.conv1d[size_t(ch * K + k)];
      }
      conv[size_t(t * CD + ch)] = s;
      convs[size_t(t * CD + ch)] = siluf(s);
    }
  dp.put(nm("conv_output_raw", il), conv, {CD, T, 1});
  dp.put(nm("conv_output_silu", il), convs, {CD, T, 1});

  // q, k per key head l2-normalised as build_gdn_l2_norm: rms_norm(x, eps/n) / sqrt(n) = x / sqrt(sum x^2 + eps)
  std::vector<float> qn(size_t(T * KEY)), kn(size_t(T * KEY));
  auto l2 = [&](const float* in, float* out) {
    double sum = 0;
    for (int64_t i = 0; i < S; ++i) sum += double(in[i] * in[i]);
    const float mean = float(sum / double(S));
    const float scale = 1.0f / std::sqrt(mean + c.eps / float(S));
    const float inv_sqrt_n = 1.0f / std::sqrt(float(S));
    for (int64_t i = 0; i < S; ++i) out[i] = in[i] * scale * inv_sqrt_n;
  };
#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t t = 0; t < T; ++t)
    for (int64_t h = 0; h < HK; ++h) {
      l2(&convs[size_t(t * CD + h * S)], &qn[size_t(t * KEY + h * S)]);
      l2(&convs[size_t(t * CD + KEY + h * S)], &kn[size_t(t * KEY + h * S)]);
    }
  dp.put(nm("q_conv_predelta", il), qn, {S, HK, T, 1});
  dp.put(nm("k_conv_predelta", il), kn, {S, HK, T, 1});

  // the recurrence, as ggml_compute_forward_gated_delta_net_one_chunk: value head h reads key head h % HK;
  // M[j][i] = S[i][j]; M *= exp(g); delta[j] = (v[j] - M[j].k) * beta; M[j] += delta[j] k; out[j] = M[j].q / sqrt(S)
  std::vector<float> o(size_t(T * VAL));
#pragma omp parallel for schedule(static)
  for (int64_t h = 0; h < HV; ++h) {
    std::vector<float> M(size_t(S * S), 0.f), delta(static_cast<size_t>(S));
    const int64_t hk = h % HK;
    const float scale = 1.0f / std::sqrt(float(S));
    for (int64_t t = 0; t < T; ++t) {
      const float* q = &qn[size_t(t * KEY + hk * S)];
      const float* k = &kn[size_t(t * KEY + hk * S)];
      const float* v = &convs[size_t(t * CD + 2 * KEY + h * S)];
      const float eg = std::exp(g[size_t(t * HV + h)]);
      const float bt = beta[size_t(t * HV + h)];
      for (auto& m : M) m *= eg;
      for (int64_t j = 0; j < S; ++j) {
        float sum = 0.f;
        for (int64_t i = 0; i < S; ++i) sum += M[size_t(j * S + i)] * k[i];
        delta[size_t(j)] = (v[j] - sum) * bt;
      }
      for (int64_t j = 0; j < S; ++j)
        for (int64_t i = 0; i < S; ++i) M[size_t(j * S + i)] += k[i] * delta[size_t(j)];
      for (int64_t j = 0; j < S; ++j) {
        float sum = 0.f;
        for (int64_t i = 0; i < S; ++i) sum += M[size_t(j * S + i)] * q[i];
        o[size_t(t * VAL + h * S + j)] = sum * scale;
      }
    }
  }
  dp.put(nm("attn_output", il), o, {S, HV, T, 1});

  // the output gate (build_norm_gated, line 703): rmsnorm(out) * ssm_norm * sigmoid(z), where Qwen3.5 has silu
  std::vector<float> fin(size_t(T * VAL));
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < T * HV; ++r) {
    rms_norm_row(&o[size_t(r * S)], &fin[size_t(r * S)], S, L.ssm_norm.data(), c.eps);
    for (int64_t i = 0; i < S; ++i) fin[size_t(r * S + i)] *= sigmoidf(z[size_t(r * S + i)]);
  }
  dp.put(nm("final_output", il), fin, {VAL, T, 1});
  std::vector<float> out(size_t(T * E));
  matmul(L.ssm_out, fin.data(), T, out.data());
  dp.put(nm("linear_attn_out", il), out, {E, T, 1});
  return out;
}

// QSA attention (qwen4exp.cpp build_layer_attn, build_qsa_sel, build_attn_qsa) over one fresh sequence whose cell i
// holds position i. Returns [T][n_embd]. A layer with no compress ratio attends densely and causally.
std::vector<float> attention(const Qwen4Config& c, const Dumper& dp, const Layer& L, const std::vector<float>& cur, int64_t T,
                             int il) {
  const int64_t E = c.n_embd, D = c.head_dim, H = c.n_head, Hkv = c.n_head_kv;
  const int64_t kp = c.kpool, ID = c.idx_dim, IH = c.idx_heads;
  const bool qsa = c.compress_ratio[size_t(il)] > 0;

  // ---- the selection: which cells each token reads (a mask row of 0 / -inf over the n_kv = T cells)
  std::vector<std::vector<int32_t>> sel(static_cast<size_t>(T));  // ascending cell ids a token reads
  if (!qsa) {
    for (int64_t t = 0; t < T; ++t) {
      sel[size_t(t)].resize(size_t(t + 1));
      std::iota(sel[size_t(t)].begin(), sel[size_t(t)].end(), 0);
    }
  } else {
    // the raw keys; cache rows are "raw key | pooled key" and pooling precedes norm and rotation (lines 826-833)
    std::vector<float> k_raw(size_t(T * ID));
    matmul(L.idx_k, cur.data(), T, k_raw.data());
    dp.put(nm("indexer_k_raw", il), k_raw, {ID, T});

    // blocks of kp cells in cache order; a trailing incomplete block gets no pooled key (kpool_layout_update)
    const int64_t n_pool_real = T / kp;
    // n_pool is padded so the last slot is never used (kpool_pad, llama-memory-hybrid-idx.cpp:363)
    const int64_t n_pool = std::max<int64_t>(64, (n_pool_real + 1 + 63) / 64 * 64);
    std::vector<float> pooled(size_t(n_pool * ID), 0.f);  // padded pools read an all-zero row (the dummy cell's pooled slot)
    // mean over the members, then rmsnorm, then rope at the first member's position (lines 843-853)
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < n_pool_real; ++j) {
      std::vector<float> mean(static_cast<size_t>(ID));
      for (int64_t d = 0; d < ID; ++d) {
        float s = k_raw[size_t((j * kp) * ID + d)];
        for (int64_t i = 1; i < kp; ++i) s += k_raw[size_t((j * kp + i) * ID + d)];
        mean[size_t(d)] = s * (1.0f / float(kp));
      }
      float* row = &pooled[size_t(j * ID)];
      rms_norm_row(mean.data(), row, ID, L.idx_kn.data(), c.eps);
      RopeCache rc;
      rc.init(c, j * kp, j * kp, j * kp, j * kp, int(ID));
      rc.apply(c, row);
    }
    dp.put(nm("indexer_pool_k_new", il), pooled.data(), {ID, n_pool_real});
    dp.put(nm("indexer_k", il), pooled, {ID, 1, n_pool});

    std::vector<float> q(size_t(T * IH * ID));
    matmul(L.idx_q, cur.data(), T, q.data());
#pragma omp parallel for schedule(static)
    for (int64_t t = 0; t < T; ++t) {
      RopeCache rc;
      rc.init(c, t, t, t, 0, int(ID));
      for (int64_t h = 0; h < IH; ++h) {
        float* row = &q[size_t((t * IH + h) * ID)];
        rms_norm_row(row, row, ID, L.idx_qn.data(), c.eps);
        rc.apply(c, row);
      }
    }
    dp.put(nm("indexer_q", il), q, {ID, IH, T});

    // the lightning indexer with every head weight 1/sqrt(head_dim): sum_h relu(q_h . k) w + mask, where a pool is
    // visible to the tokens at or after its last member (lines 868-873; ggml_compute_forward_lightning_indexer)
    const float wgt = 1.0f / std::sqrt(float(ID));
    std::vector<float> score(size_t(T * n_pool));
    const int64_t n_top = std::min<int64_t>(n_pool, c.idx_top_k / kp);
    std::vector<float> top_ids(size_t(T * n_top));  // indexer_top_k: the picked pool ids as floats, best first
#pragma omp parallel for schedule(static)
    for (int64_t t = 0; t < T; ++t) {
      const int64_t nv = std::min<int64_t>(n_pool_real, (t + 1) / kp);
      float* srow = &score[size_t(t * n_pool)];
      for (int64_t p = 0; p < n_pool; ++p) {
        float s = 0.f;
        for (int64_t h = 0; h < IH; ++h) {
          double qk = 0;
          for (int64_t d = 0; d < ID; ++d) qk += double(q[size_t((t * IH + h) * ID + d)]) * double(pooled[size_t(p * ID + d)]);
          s += std::max(float(qk), 0.0f) * wgt;
        }
        srow[p] = s + (p < nv ? 0.0f : -INFINITY);
      }
      // ggml_top_k (ops.cpp:8777): std::partial_sort of the pool ids by score, over all n_pool slots. The picked set is
      // what counts; the sort is the one ggml runs so that equal scores break the same way.
      std::vector<int32_t> ids(static_cast<size_t>(n_pool));
      std::iota(ids.begin(), ids.end(), 0);
      std::partial_sort(ids.begin(), ids.begin() + n_top, ids.end(), [&](int32_t a, int32_t b) { return srow[a] > srow[b]; });
      for (int64_t i = 0; i < n_top; ++i) top_ids[size_t(t * n_top + i)] = float(ids[size_t(i)]);
      auto& cells = sel[size_t(t)];
      // a picked pool is live when visible (a visible score is a rectified sum >= 0, an invisible one -inf, lines 925-931)
      for (int64_t i = 0; i < n_top; ++i) {
        const int32_t p = ids[size_t(i)];
        if (p < nv)
          for (int64_t k = 0; k < kp; ++k) cells.push_back(int32_t(p * kp + k));
      }
      // the incomplete tail: the (t + 1) % kp newest cells including the token itself
      const int64_t n_tail = (t + 1) % kp;
      for (int64_t k = 0; k < n_tail; ++k) cells.push_back(int32_t(t - k));
      std::sort(cells.begin(), cells.end());
    }
    dp.put(nm("indexer_score", il), score, {n_pool, T});
    dp.put(nm("indexer_top_k", il), top_ids, {n_top, T});
    if (dp.wants(nm("indexer_sel", il))) {
      std::vector<float> mask(size_t(T * T), -INFINITY);
      for (int64_t t = 0; t < T; ++t)
        for (int32_t cell : sel[size_t(t)]) mask[size_t(t * T + cell)] = 0.f;
      dp.put(nm("indexer_sel", il), mask, {T, T});
    }
  }

  // ---- q [q | gate] per head, k, v
  std::vector<float> qfull(size_t(T * 2 * D * H)), kcur(size_t(T * D * Hkv)), vcur(size_t(T * D * Hkv));
  matmul(L.wq, cur.data(), T, qfull.data());
  matmul(L.wk, cur.data(), T, kcur.data());
  matmul(L.wv, cur.data(), T, vcur.data());
  dp.put(nm("Qcur_full", il), qfull, {2 * D * H, T});
  dp.put(nm("Vcur", il), vcur, {D, Hkv, T});
  std::vector<float> qh(size_t(T * H * D)), gate(size_t(T * H * D));
  for (int64_t t = 0; t < T; ++t)
    for (int64_t h = 0; h < H; ++h)
      for (int64_t d = 0; d < D; ++d) {
        qh[size_t((t * H + h) * D + d)] = qfull[size_t(t * 2 * D * H + h * 2 * D + d)];
        gate[size_t((t * H + h) * D + d)] = qfull[size_t(t * 2 * D * H + h * 2 * D + D + d)];
      }
  dp.put(nm("gate_reshaped", il), gate, {H * D, T});
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < T * H; ++r) rms_norm_row(&qh[size_t(r * D)], &qh[size_t(r * D)], D, L.q_norm.data(), c.eps);
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < T * Hkv; ++r) rms_norm_row(&kcur[size_t(r * D)], &kcur[size_t(r * D)], D, L.k_norm.data(), c.eps);
  dp.put(nm("Qcur_normed", il), qh, {D, H, T});
  dp.put(nm("Kcur_normed", il), kcur, {D, Hkv, T});
#pragma omp parallel for schedule(static)
  for (int64_t t = 0; t < T; ++t) {
    RopeCache rc;
    rc.init(c, t, t, t, 0, int(D));
    for (int64_t h = 0; h < H; ++h) rc.apply(c, &qh[size_t((t * H + h) * D)]);
    for (int64_t h = 0; h < Hkv; ++h) rc.apply(c, &kcur[size_t((t * Hkv + h) * D)]);
  }
  dp.put(nm("Qcur", il), qh, {D, H, T});
  dp.put(nm("Kcur", il), kcur, {D, Hkv, T});

  // ---- softmax(scale * q.k + mask) v over the cells a token reads; heads share K/V in groups of H / Hkv
  const float kq_scale = 1.0f / std::sqrt(float(D));  // f_attention_scale is never read for qwen4exp: 0 -> 1/sqrt(d)
  const int64_t grp = H / Hkv;
  std::vector<float> att(size_t(T * H * D));
#pragma omp parallel for collapse(2) schedule(dynamic)
  for (int64_t t = 0; t < T; ++t)
    for (int64_t h = 0; h < H; ++h) {
      const auto& cells = sel[size_t(t)];
      const int64_t kh = h / grp;
      std::vector<float> p(cells.size());
      const float* qv = &qh[size_t((t * H + h) * D)];
      for (size_t i = 0; i < cells.size(); ++i) {
        const float* kv = &kcur[size_t((int64_t(cells[i]) * Hkv + kh) * D)];
        double s = 0;
        for (int64_t d = 0; d < D; ++d) s += double(qv[d]) * double(kv[d]);
        p[i] = float(s) * kq_scale;
      }
      softmax_row(p.data(), int64_t(p.size()));
      float* o = &att[size_t((t * H + h) * D)];
      for (int64_t d = 0; d < D; ++d) {
        float s = 0.f;
        for (size_t i = 0; i < cells.size(); ++i) s += vcur[size_t((int64_t(cells[i]) * Hkv + kh) * D + d)] * p[i];
        o[d] = s;
      }
    }
  dp.put(nm("attn_pregate", il), att, {H * D, T});
  for (auto& v : gate) v = sigmoidf(v);
  dp.put(nm("gate_sigmoid", il), gate, {H * D, T});
  for (size_t i = 0; i < att.size(); ++i) att[i] *= gate[i];
  dp.put(nm("attn_gated", il), att, {H * D, T});
  std::vector<float> out(size_t(T * E));
  matmul(L.wo, att.data(), T, out.data());
  dp.put(nm("attn_output", il), out, {E, T});
  return out;
}

// ---- the MoE with a shared expert (qwen4exp.cpp build_layer_ffn, llama-graph.cpp build_moe_ffn) ------------------------

std::vector<float> moe(const Qwen4Config& c, const Dumper& dp, const Qwen4Model& model, const Layer& L, const std::vector<float>& cur,
                       int64_t T, int il, std::vector<int32_t>* routing) {
  const int64_t E = c.n_embd, NE = c.n_expert, K = c.n_expert_used, Fe = c.n_ff_exp, Fs = c.n_ff_shexp;
  std::vector<float> logits(size_t(T * NE)), probs(size_t(T * NE));
  matmul(L.router, cur.data(), T, logits.data());
  dp.put(nm("ffn_moe_logits", il), logits, {NE, T});
  probs = logits;
  std::vector<int32_t> topk(size_t(T * K));
  std::vector<float> wsel(size_t(T * K)), wsum(static_cast<size_t>(T)), wclamp(static_cast<size_t>(T)), wnorm(size_t(T * K));
#pragma omp parallel for schedule(static)
  for (int64_t t = 0; t < T; ++t) {
    float* p = &probs[size_t(t * NE)];
    softmax_row(p, NE);
    // ggml_argsort_top_k: std::sort of the ids by descending probability (ops.cpp:8726), the first K
    std::vector<int32_t> ids(static_cast<size_t>(NE));
    std::iota(ids.begin(), ids.end(), 0);
    std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) { return p[a] > p[b]; });
    double dsum = 0;  // ggml_vec_sum_f32 accumulates in double
    for (int64_t i = 0; i < K; ++i) {
      topk[size_t(t * K + i)] = ids[size_t(i)];
      wsel[size_t(t * K + i)] = p[ids[size_t(i)]];
      dsum += double(wsel[size_t(t * K + i)]);
    }
    const float sum = float(dsum);
    wsum[size_t(t)] = sum;
    wclamp[size_t(t)] = std::max(sum, 6.103515625e-5f);  // clamp to the smallest normal F16 (llama-graph.cpp:2398)
    for (int64_t i = 0; i < K; ++i) wnorm[size_t(t * K + i)] = wsel[size_t(t * K + i)] / wclamp[size_t(t)];
  }
  if (c.expert_weights_scale != 0.0f && c.expert_weights_scale != 1.0f)
    for (auto& v : wnorm) v *= c.expert_weights_scale;
  dp.put(nm("ffn_moe_probs", il), probs, {NE, T});
  dp.put(nm("ffn_moe_weights", il), wsel, {1, K, T});
  dp.put(nm("ffn_moe_weights", il) + " (reshaped)", wsel, {K, T});
  dp.put(nm("ffn_moe_weights_sum", il), wsum, {1, T});
  dp.put(nm("ffn_moe_weights_sum_clamped", il), wclamp, {1, T});
  dp.put(nm("ffn_moe_weights_norm", il), wnorm, {K, T});
  dp.put(nm("ffn_moe_weights_norm", il) + " (reshaped)", wnorm, {1, K, T});
  if (routing) routing->insert(routing->end(), topk.begin(), topk.end());
  if (dp.sink) {  // the ids are integers: the dump format has no place for them, so they go out as floats under a name of their own
    std::vector<float> f(topk.begin(), topk.end());
    dp.put(nm("ffn_moe_topk", il), f, {K, T});
  }

  // per expert: dequantize it once, run the tokens routed to it
  std::vector<std::vector<std::pair<int32_t, int32_t>>> routed(static_cast<size_t>(NE));  // (token, slot)
  for (int64_t t = 0; t < T; ++t)
    for (int64_t i = 0; i < K; ++i) routed[size_t(topk[size_t(t * K + i)])].push_back({int32_t(t), int32_t(i)});
  std::vector<float> g_all(size_t(T * K * Fe)), u_all(size_t(T * K * Fe)), s_all(size_t(T * K * Fe)), d_all(size_t(T * K * E));
  const gguf::Tensor* gu = L.exp_gate_up;
  for (int64_t e = 0; e < NE; ++e) {
    const auto& list = routed[size_t(e)];
    if (list.empty()) continue;
    Mat wg, wu, wd;
    wg.k = wu.k = E, wg.n = wu.n = Fe;
    wg.qt = (gu ? gu : L.exp_gate)->type, wu.qt = (gu ? gu : L.exp_up)->type, wd.qt = L.exp_down->type;
    wg.w.resize(size_t(E * Fe)), wu.w.resize(size_t(E * Fe));
    if (gu) {  // merged: the gate is the first Fe rows of each expert, the up the next Fe (llama-graph.cpp:2482)
      if (int64_t(gu->ne[0]) != E || int64_t(gu->ne[1]) != 2 * Fe) throw std::runtime_error(gu->name + ": unexpected shape");
      read_rows(*gu, e * 2 * Fe, Fe, wg.w.data());
      read_rows(*gu, e * 2 * Fe + Fe, Fe, wu.w.data());
    } else {
      if (int64_t(L.exp_gate->ne[0]) != E || int64_t(L.exp_gate->ne[1]) != Fe) throw std::runtime_error(L.exp_gate->name + ": unexpected shape");
      read_rows(*L.exp_gate, e * Fe, Fe, wg.w.data());
      read_rows(*L.exp_up, e * Fe, Fe, wu.w.data());
    }
    wd.k = Fe, wd.n = E;
    wd.w.resize(size_t(Fe * E));
    if (int64_t(L.exp_down->ne[0]) != Fe || int64_t(L.exp_down->ne[1]) != E) throw std::runtime_error(L.exp_down->name + ": unexpected shape");
    read_rows(*L.exp_down, e * E, E, wd.w.data());
#pragma omp parallel for schedule(dynamic)
    for (size_t li = 0; li < list.size(); ++li) {
      const int64_t t = list[li].first, slot = list[li].second, base = (t * K + slot);
      const float* x = &cur[size_t(t * E)];
      float* g = &g_all[size_t(base * Fe)];
      float* u = &u_all[size_t(base * Fe)];
      float* s = &s_all[size_t(base * Fe)];
      std::vector<float> xq, sq;
      const float* xg = activations_for(wg.qt, x, 1, E, xq);
      const float* xu = activations_for(wu.qt, x, 1, E, sq);
      for (int64_t o = 0; o < Fe; ++o) {
        double a = 0, b = 0;
        for (int64_t i = 0; i < E; ++i) a += double(wg.w[size_t(o * E + i)]) * double(xg[i]), b += double(wu.w[size_t(o * E + i)]) * double(xu[i]);
        g[o] = float(a), u[o] = float(b);
        s[o] = siluf(g[o]) * u[o];
      }
      float* d = &d_all[size_t(base * E)];
      std::vector<float> dq;
      const float* sd = activations_for(wd.qt, s, 1, Fe, dq);
      for (int64_t o = 0; o < E; ++o) {
        double a = 0;
        for (int64_t i = 0; i < Fe; ++i) a += double(wd.w[size_t(o * Fe + i)]) * double(sd[i]);
        d[o] = float(a);
      }
    }
  }
  dp.put(nm("ffn_moe_gate", il), g_all, {Fe, K, T});
  dp.put(nm("ffn_moe_up", il), u_all, {Fe, K, T});
  dp.put(nm("ffn_moe_swiglu", il), s_all, {Fe, K, T});
  dp.put(nm("ffn_moe_down", il), d_all, {E, K, T});
  std::vector<float> weighted(d_all.size());
  for (int64_t t = 0; t < T; ++t)
    for (int64_t i = 0; i < K; ++i)
      for (int64_t o = 0; o < E; ++o) weighted[size_t((t * K + i) * E + o)] = d_all[size_t((t * K + i) * E + o)] * wnorm[size_t(t * K + i)];
  dp.put(nm("ffn_moe_weighted", il), weighted, {E, K, T});
  std::vector<float> moe_out(size_t(T * E));
  for (int64_t t = 0; t < T; ++t)
    for (int64_t o = 0; o < E; ++o) {
      float s = weighted[size_t((t * K) * E + o)];
      for (int64_t i = 1; i < K; ++i) s += weighted[size_t((t * K + i) * E + o)];
      moe_out[size_t(t * E + o)] = s;
    }
  dp.put(nm("ffn_moe_out", il), moe_out, {E, T});

  // the shared expert, times sigmoid of its one-row gate (lines 1245-1265)
  std::vector<float> sg(size_t(T * Fs)), su(size_t(T * Fs)), ss(size_t(T * Fs)), sh(size_t(T * E)), sgate(static_cast<size_t>(T));
  matmul(L.shexp_up, cur.data(), T, su.data());
  matmul(L.shexp_gate, cur.data(), T, sg.data());
  for (size_t i = 0; i < ss.size(); ++i) ss[i] = siluf(sg[i]) * su[i];
  matmul(L.shexp_down, ss.data(), T, sh.data());
  dp.put(nm("ffn_up", il), su, {Fs, T});
  dp.put(nm("ffn_gate", il), sg, {Fs, T});
  dp.put(nm("ffn_swiglu", il), ss, {Fs, T});
  dp.put(nm("ffn_shexp", il), sh, {E, T});
  Mat gi;
  gi.k = E, gi.n = 1, gi.w = L.shexp_gate_inp;
  matmul(gi, cur.data(), T, sgate.data());
  dp.put(nm("shared_expert_gate", il), sgate, {1, T});
  for (auto& v : sgate) v = sigmoidf(v);
  dp.put(nm("shared_expert_gate_sigmoid", il), sgate, {1, T});
  for (int64_t t = 0; t < T; ++t)
    for (int64_t o = 0; o < E; ++o) sh[size_t(t * E + o)] *= sgate[size_t(t)];
  dp.put(nm("ffn_shexp_gated", il), sh, {E, T});
  std::vector<float> out(size_t(T * E));
  for (size_t i = 0; i < out.size(); ++i) out[i] = moe_out[i] + sh[i];
  dp.put(nm("ffn_out", il), out, {E, T});
  (void)model;
  return out;
}

}  // namespace

void qwen4_emulate_cpu_quantization(bool on) { g_emulate_cpu_quant.store(on); }

void qwen4_set_teacher(std::function<bool(const std::string&, std::vector<float>&)> fn) { g_teacher = std::move(fn); }

std::vector<float> qwen4_forward(const Qwen4Model& m, const std::vector<int32_t>& tokens, int64_t logits_rows, const DumpSink* dump,
                                  std::vector<int32_t>* routing, int max_layers) {
  const Qwen4Config& c = m.config();
  const int64_t T = int64_t(tokens.size()), E = c.n_embd, hc = c.hc, HD = c.hc_dim();
  if (T < 1) throw std::runtime_error("no tokens");
  if (logits_rows < 1 || logits_rows > T) logits_rows = T;
  const Dumper dp{dump};

  // PLE rows come first in the graph (build_inp_ple) and are dumped as ple_embd [ple_n_heads * ple_head_dim, T]
  std::vector<float> ple_emb;
  if (c.ple_n_heads > 0) {
    const gguf::Tensor& tab = need(m, "per_layer_token_embd.weight");
    if (int64_t(tab.ne[0]) != c.ple_head_dim) throw std::runtime_error(tab.name + ": row length is not embedding_length_per_layer_input");
    const std::vector<int64_t> rows = ple_rows(c, tokens);
    const int64_t n_rows = int64_t(tab.ne[1]);
    ple_emb.resize(size_t(T * c.ple_n_heads * c.ple_head_dim));
    for (size_t i = 0; i < rows.size(); ++i) {
      if (rows[i] >= n_rows) throw std::runtime_error("PLE hash row beyond the table");
      read_rows(tab, rows[i], 1, &ple_emb[i * size_t(c.ple_head_dim)]);
    }
    dp.put("ple_embd", ple_emb, {int64_t(c.ple_n_heads) * c.ple_head_dim, T});
  }

  // embedding, then hc identical copies of it
  std::vector<float> embd(size_t(T * E));
  {
    const gguf::Tensor& te = need(m, "token_embd.weight");
    for (int64_t t = 0; t < T; ++t) {
      if (tokens[size_t(t)] < 0 || tokens[size_t(t)] >= c.n_vocab) throw std::runtime_error("token id out of range");
      read_rows(te, tokens[size_t(t)], 1, &embd[size_t(t * E)]);
    }
  }
  dp.put("model.input_embed", embd, {E, T});
  dp.put("model.input_embed (reshaped)", embd, {E, 1, T});
  std::vector<float> x(size_t(T * HD));
  for (int64_t t = 0; t < T; ++t)
    for (int64_t s = 0; s < hc; ++s) std::memcpy(&x[size_t((t * hc + s) * E)], &embd[size_t(t * E)], size_t(E) * 4);
  dp.put("hc_init", x, {E, hc, T});

  const int n_run = max_layers > 0 ? std::min(max_layers, c.n_layer) : c.n_layer;
  for (int il = 0; il < n_run; ++il) {
    const Layer L = load_layer(m, c, il);
    if (g_teacher) {  // the residual the oracle held entering this layer, so the layer's own error shows apart from the drift
      std::vector<float> in;
      if (g_teacher(il == 0 ? std::string("hc_init") : nm("l_last", il - 1), in) && in.size() == x.size()) x = std::move(in);
    }
    if (c.is_ple[size_t(il)]) build_ple(c, dp, L, ple_emb, x, T, il);

    HcMix am = hc_mix(c, dp, x, T, L.hc_attn, false, il);
    std::vector<float> blk = c.recurrent[size_t(il)] ? gated_delta_net(c, dp, L, am.cur, T, il) : attention(c, dp, L, am.cur, T, il);
    hc_combine(c, x, blk, am.inject, T);
    dp.put(nm("hc_combine", il), x, {E, hc, T});

    HcMix fm = hc_mix(c, dp, x, T, L.hc_ffn, false, il);
    std::vector<float> ffn = moe(c, dp, m, L, fm.cur, T, il, routing);
    hc_combine(c, x, ffn, fm.inject, T);
    dp.put(nm("l_last", il), x, {E, hc, T});
  }
  if (n_run < c.n_layer) return {};

  // the final mixer is the output norm: there is no separate one (line 563)
  HcWeights head;
  head.norm = load_vec(m, "output_hc_norm.weight", int64_t(hc) * E);
  head.up = load_mat(m, "output_hc_up.weight", c.hc_rank, HD);
  head.down = load_mat(m, "output_hc_down.weight", HD, c.hc_rank);
  HcMix hm = hc_mix(c, dp, x, T, head, true, -1);

  // output.weight, or the tied token embedding
  const gguf::Tensor* ow = m.tensor("output.weight");
  Mat out;
  out.k = E, out.n = c.n_vocab;
  const gguf::Tensor& wt = ow ? *ow : need(m, "token_embd.weight");
  out.w.resize(size_t(E) * size_t(c.n_vocab));
  read_rows(wt, 0, c.n_vocab, out.w.data());
  std::vector<float> logits(size_t(logits_rows * c.n_vocab));
  matmul(out, hm.cur.data() + (T - logits_rows) * E, logits_rows, logits.data());
  if (dump && dump->wants("result_output")) {
    // result_output is the logits of every output row, dumped whole like the oracle's
    dp.put("result_output", logits, {c.n_vocab, logits_rows});
  }
  return logits;
}


std::vector<float> qwen4_mtp_forward(const Qwen4Model& m, const std::vector<float>& h, const std::vector<int32_t>& next, int64_t logits_rows,
                                     std::vector<float>* h_out) {
  Qwen4Config c = m.config();
  const int il = c.n_layer;
  const int64_t T = int64_t(next.size()), E = c.n_embd, hc = c.hc, HD = c.hc_dim();
  if (T < 1 || int64_t(h.size()) != T * HD) throw std::runtime_error("mtp reference: h must be [T][hc][n_embd]");
  if (logits_rows < 1 || logits_rows > T) logits_rows = T;
  c.compress_ratio.push_back(c.kpool);  // the block is a QSA layer
  c.recurrent.push_back(false);
  c.is_ple.push_back(false);
  const Dumper dp{nullptr};
  const std::string b = "blk." + std::to_string(il) + ".nextn.";
  const Layer L = load_layer(m, c, il);
  const std::vector<float> enorm = load_vec(m, b + "enorm.weight", E), hnorm = load_vec(m, b + "hnorm.weight", hc * E);
  const Mat eh = load_mat(m, b + "eh_proj.weight", 2 * E, E);
  // the streams' input: eh_proj([enorm(e); hnorm_s(h_s)])
  std::vector<float> in(size_t(T * hc * 2 * E)), x(size_t(T * HD));
  {
    const gguf::Tensor& te = need(m, "token_embd.weight");
    std::vector<float> e(static_cast<size_t>(E));
    for (int64_t t = 0; t < T; ++t) {
      read_rows(te, next[size_t(t)], 1, e.data());
      std::vector<float> en(static_cast<size_t>(E));
      rms_norm_row(e.data(), en.data(), E, enorm.data(), c.eps);
      for (int64_t s = 0; s < hc; ++s) {
        float* o = &in[size_t((t * hc + s) * 2 * E)];
        std::memcpy(o, en.data(), size_t(E) * 4);
        rms_norm_row(&h[size_t((t * hc + s) * E)], o + E, E, &hnorm[size_t(s * E)], c.eps);
      }
    }
  }
  matmul(eh, in.data(), T * hc, x.data());
  HcMix am = hc_mix(c, dp, x, T, L.hc_attn, false, il);
  std::vector<float> blk = attention(c, dp, L, am.cur, T, il);
  hc_combine(c, x, blk, am.inject, T);
  HcMix fm = hc_mix(c, dp, x, T, L.hc_ffn, false, il);
  std::vector<float> ffn = moe(c, dp, m, L, fm.cur, T, il, nullptr);
  hc_combine(c, x, ffn, fm.inject, T);
  if (h_out) *h_out = x;
  HcWeights head;
  head.norm = load_vec(m, b + "hc_head_norm.weight", hc * E);
  head.up = load_mat(m, b + "hc_head_up.weight", c.hc_rank, HD);
  head.down = load_mat(m, b + "hc_head_down.weight", HD, c.hc_rank);
  HcMix hm = hc_mix(c, dp, x, T, head, true, -1);
  const gguf::Tensor* ow = m.tensor("output.weight");
  Mat out;
  out.k = E, out.n = c.n_vocab;
  const gguf::Tensor& wt = ow ? *ow : need(m, "token_embd.weight");
  out.w.resize(size_t(E) * size_t(c.n_vocab));
  read_rows(wt, 0, c.n_vocab, out.w.data());
  std::vector<float> logits(size_t(logits_rows * c.n_vocab));
  matmul(out, hm.cur.data() + (T - logits_rows) * E, logits_rows, logits.data());
  return logits;
}
}  // namespace eklow::model
