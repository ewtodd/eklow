// eklow-ref-host-dequant-test: the host reference's dequantization of every type in the Flash-Next file, and its reading of
// a GGUF split in two shards. Plain C++, no SYCL.
//
//   eklow-ref-host-dequant-test [--tiny GGUF]            hand-made blocks with the values worked out by hand; with
//                                                        --tiny, also the tiny model run whole and split in two shards
//   eklow-ref-host-dequant-test --blocks TYPE IN OUT     raw blocks of ggml type number TYPE in IN, dequantized to float32
//                                                        in OUT (tools/ref_host/dequant_check.py sets that against gguf-py)
//
// The hand-made blocks are structured so that each expected value follows from the format by arithmetic on the page
// (a scale of 0.25, nibbles that count up, sub-block scales 2 and 3), not from running a dequantizer; ggml-quants.c is the
// reference they are read against (the line of each dequantize_row_* is in qwen4.cpp). Exact equality is the test:
// every expected value is a small dyadic number.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <vector>

#include "model/qwen4.hpp"

using namespace eklow;
using gguf::Type;
using Bytes = std::vector<uint8_t>;

namespace {

int failures = 0, checks = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::printf("FAIL  %s\n", what.c_str());
  }
}

void put_half(Bytes& b, size_t off, uint16_t h) {
  b[off] = uint8_t(h & 0xff);
  b[off + 1] = uint8_t(h >> 8);
}
constexpr uint16_t H_1 = 0x3c00, H_HALF = 0x3800, H_QUARTER = 0x3400;  // 1, 0.5, 0.25 in fp16

// the same 16 values as kvalues_iq4nl (ggml-common.h:1120), typed again
constexpr float kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

void expect_row(const std::string& name, Type t, const Bytes& block, const std::vector<float>& want) {
  std::vector<float> got(want.size(), -12345.f);
  try {
    model::dequantize_row(t, block.data(), int64_t(want.size()), got.data());
  } catch (const std::exception& e) {
    check(false, name + ": " + e.what());
    return;
  }
  int bad = 0;
  size_t first = 0;
  for (size_t i = 0; i < want.size(); ++i)
    if (!(got[i] == want[i]) && !bad++) first = i;
  check(!bad, name + " (" + std::to_string(bad) + " of " + std::to_string(want.size()) + " differ; first at " + std::to_string(first) +
                  ": got " + std::to_string(got[first]) + ", want " + std::to_string(want[first]) + ")");
  // and the number of bytes a row of that length takes is the block it was handed
  check(model::row_bytes(t, int64_t(want.size())) == block.size(), name + ": row_bytes");
}

void fill(std::vector<float>& v, size_t at, size_t n, float x) {
  for (size_t i = 0; i < n; ++i) v[at + i] = x;
}

void test_blocks() {
  // F32, F16 (1, -2, 1/3 rounded, the smallest subnormal, the largest finite), BF16 (1.5, -5, FLT_MIN)
  {
    Bytes b(8);
    const float f[2] = {1.5f, -2.25f};
    std::memcpy(b.data(), f, 8);
    expect_row("F32", Type::F32, b, {1.5f, -2.25f});
  }
  {
    Bytes b(10);
    const uint16_t h[5] = {0x3c00, 0xc000, 0x3555, 0x0001, 0x7bff};
    std::memcpy(b.data(), h, 10);
    expect_row("F16", Type::F16, b, {1.0f, -2.0f, 0.333251953125f, std::ldexp(1.0f, -24), 65504.0f});
  }
  {
    Bytes b(6);
    const uint16_t h[3] = {0x3fc0, 0xc0a0, 0x0080};
    std::memcpy(b.data(), h, 6);
    expect_row("BF16", Type::BF16, b, {1.5f, -5.0f, std::ldexp(1.0f, -126)});
  }

  // Q8_0: d = 0.5, qs[i] = i - 16, two blocks (the second twice the first)
  {
    Bytes b(68);
    put_half(b, 0, H_HALF);
    put_half(b, 34, H_1);
    std::vector<float> w(64);
    for (int i = 0; i < 32; ++i) {
      b[2 + i] = uint8_t(int8_t(i - 16));
      b[36 + i] = uint8_t(int8_t(i - 16));
      w[i] = 0.5f * float(i - 16);
      w[32 + i] = 1.0f * float(i - 16);
    }
    expect_row("Q8_0", Type::Q8_0, b, w);
  }
  // Q4_0: d = 0.25, byte j = j | (15 - j) << 4: element j = (j - 8) d, element 16 + j = (15 - j - 8) d
  {
    Bytes b(18);
    put_half(b, 0, H_QUARTER);
    std::vector<float> w(32);
    for (int j = 0; j < 16; ++j) {
      b[2 + j] = uint8_t(j | ((15 - j) << 4));
      w[j] = float(j - 8) * 0.25f;
      w[16 + j] = float(15 - j - 8) * 0.25f;
    }
    expect_row("Q4_0", Type::Q4_0, b, w);
  }
  // Q5_0: the same bytes, d = 1, and the fifth bits of elements 0, 5 (low nibbles, qh bits 0 and 5) and 16 + 2 (high
  // nibbles, qh bit 16 + 2): those three gain 16 before the -16 offset
  {
    Bytes b(22);
    put_half(b, 0, H_1);
    const uint32_t qh = (1u << 0) | (1u << 5) | (1u << 18);
    std::memcpy(&b[2], &qh, 4);
    std::vector<float> w(32);
    for (int j = 0; j < 16; ++j) {
      b[6 + j] = uint8_t(j | ((15 - j) << 4));
      w[j] = float(j - 16 + ((j == 0 || j == 5) ? 16 : 0));
      w[16 + j] = float(15 - j - 16 + (j == 2 ? 16 : 0));
    }
    expect_row("Q5_0", Type::Q5_0, b, w);
  }
  // Q2_0 (ggml type 42): 00 = -1, 01 = 0, 10 = +1, 11 = +2 times d. Every byte 0xE4 = 11 10 01 00 reads -1, 0, 1, 2 from
  // its low pair up; then a block whose byte b is b
  {
    Bytes b(18, 0xE4);
    put_half(b, 0, H_HALF);
    std::vector<float> w(64);
    for (int j = 0; j < 64; ++j) w[j] = float(j % 4 - 1) * 0.5f;
    expect_row("Q2_0, bytes 0xE4", Type::Q2_0, b, w);
    for (int i = 0; i < 16; ++i) b[2 + i] = uint8_t(i * 7 + 3);
    put_half(b, 0, H_QUARTER);
    for (int j = 0; j < 64; ++j) w[j] = float(((b[2 + j / 4] >> (2 * (j % 4))) & 3) - 1) * 0.25f;
    expect_row("Q2_0, varied bytes", Type::Q2_0, b, w);
    check(model::row_bytes(Type::Q2_0, 64) == 18 && model::row_bytes(Type::Q2_0, 128) == 36, "Q2_0 row_bytes");
  }
  // IQ4_NL: d = 0.5, byte j = j | (15 - j) << 4 picks table[j] and table[15 - j]
  {
    Bytes b(18);
    put_half(b, 0, H_HALF);
    std::vector<float> w(32);
    for (int j = 0; j < 16; ++j) {
      b[2 + j] = uint8_t(j | ((15 - j) << 4));
      w[j] = 0.5f * kIq4[j];
      w[16 + j] = 0.5f * kIq4[15 - j];
    }
    expect_row("IQ4_NL", Type::IQ4_NL, b, w);
  }
  // IQ4_XS: d = 0.5; the 6-bit scale of sub-block ib is ib + 32 (low nibble ib, two high bits 10), so the sub-block's
  // scale is 0.5 ib; the same nibble pattern as IQ4_NL in every sub-block
  {
    Bytes b(136);
    put_half(b, 0, H_HALF);
    put_half(b, 2, 0xAAAA);
    for (int k = 0; k < 4; ++k) b[4 + k] = uint8_t(((2 * k + 1) << 4) | (2 * k));
    std::vector<float> w(256);
    for (int ib = 0; ib < 8; ++ib)
      for (int j = 0; j < 16; ++j) {
        b[8 + 16 * ib + j] = uint8_t(j | ((15 - j) << 4));
        w[32 * ib + j] = 0.5f * float(ib) * kIq4[j];
        w[32 * ib + 16 + j] = 0.5f * float(ib) * kIq4[15 - j];
      }
    expect_row("IQ4_XS", Type::IQ4_XS, b, w);
  }
  // Q4_K: d = 1, dmin = 0.5; sub-blocks 0-3 have scale 2 and min 4, sub-blocks 4-7 scale 3 and min 5 (bytes 4-7 = 4,
  // bytes 8-11 = 0x53); every quant byte 0x21, so the low nibbles read 1 and the high ones 2. A 64-wide chunk is
  // (d sc 1 - dmin m) over 32 then (d sc 2 - dmin m) over 32: 2*1-2 = 0 and 2*2-2 = 2, then 3*1-2.5 = 0.5 and 3*2-2.5 = 3.5
  {
    Bytes b(144, 0);
    put_half(b, 0, H_1);
    put_half(b, 2, H_HALF);
    for (int j = 0; j < 4; ++j) b[4 + j] = 2, b[8 + j] = 4, b[12 + j] = 0x53;
    for (int i = 0; i < 128; ++i) b[16 + i] = 0x21;
    std::vector<float> w(256);
    fill(w, 0, 32, 0), fill(w, 32, 32, 2), fill(w, 64, 32, 0), fill(w, 96, 32, 2);
    fill(w, 128, 32, 0.5f), fill(w, 160, 32, 3.5f), fill(w, 192, 32, 0.5f), fill(w, 224, 32, 3.5f);
    expect_row("Q4_K", Type::Q4_K, b, w);

    // Q5_K: the same scales; every qh byte 0x03 sets the fifth bit of both halves of the first chunk only
    // (u1 = 1, u2 = 2 there, 4 and 8 in the next): (2*17 - 2), (2*18 - 2) = 32, 34
    Bytes c(176, 0);
    put_half(c, 0, H_1);
    put_half(c, 2, H_HALF);
    for (int j = 0; j < 4; ++j) c[4 + j] = 2, c[8 + j] = 4, c[12 + j] = 0x53;
    for (int i = 0; i < 32; ++i) c[16 + i] = 0x03;
    for (int i = 0; i < 128; ++i) c[48 + i] = 0x21;
    fill(w, 0, 32, 32), fill(w, 32, 32, 34);
    expect_row("Q5_K", Type::Q5_K, c, w);
  }
  // Q6_K: d = 0.5, scales[i] = i + 1, ql 0x21 (nibbles 1 and 2). With qh = 0 the quants minus 32 are -31 (low nibble) and
  // -30 (high); the four 32-groups of a 128-half use scales is, is + 2, is + 4, is + 6 (is = l / 16, +8 in the second
  // half). With qh = 0xFF every 2-bit part is 3 (+48): 17 and 18
  {
    for (int hi = 0; hi < 2; ++hi) {
      Bytes b(210, 0);
      for (int i = 0; i < 128; ++i) b[i] = 0x21;
      for (int i = 0; i < 64; ++i) b[128 + i] = hi ? 0xFF : 0x00;
      for (int i = 0; i < 16; ++i) b[192 + i] = uint8_t(i + 1);
      put_half(b, 208, H_HALF);
      std::vector<float> w(256);
      const float lo = hi ? 17.f : -31.f, up = hi ? 18.f : -30.f;
      for (int n = 0; n < 2; ++n)
        for (int l = 0; l < 32; ++l) {
          const int is = l / 16, sc = 8 * n;
          w[128 * n + l] = 0.5f * float(sc + is + 0 + 1) * lo;
          w[128 * n + l + 32] = 0.5f * float(sc + is + 2 + 1) * lo;
          w[128 * n + l + 64] = 0.5f * float(sc + is + 4 + 1) * up;
          w[128 * n + l + 96] = 0.5f * float(sc + is + 6 + 1) * up;
        }
      expect_row(hi ? "Q6_K, qh 0xFF" : "Q6_K, qh 0", Type::Q6_K, b, w);
    }
  }
  // Q3_K: d = 0.25 and all sixteen 6-bit scales 36 (low nibbles 4 in bytes 0-7, two high bits 10 in bytes 8-11 = 0xAA), so
  // each group scales by 0.25 * (36 - 32) = 1; every qs byte 0xE4 gives 0, 1, 2, 3 for shifts 0, 2, 4, 6. hmask 0xFF: no
  // offset. hmask 0xF0: the first 128 (mask bits 1 2 4 8) lose 4, the second (16 32 64 128) do not.
  {
    for (int variant = 0; variant < 2; ++variant) {
      Bytes b(110, 0);
      for (int i = 0; i < 32; ++i) b[i] = variant ? 0xF0 : 0xFF;
      for (int i = 0; i < 64; ++i) b[32 + i] = 0xE4;
      for (int i = 0; i < 8; ++i) b[96 + i] = 0x44;
      for (int i = 0; i < 4; ++i) b[104 + i] = 0xAA;
      put_half(b, 108, H_QUARTER);
      std::vector<float> w(256);
      for (int half = 0; half < 2; ++half)
        for (int s = 0; s < 4; ++s) fill(w, size_t(128 * half + 32 * s), 32, float(s - (variant && half == 0 ? 4 : 0)));
      expect_row(variant ? "Q3_K, hmask 0xF0" : "Q3_K, hmask 0xFF", Type::Q3_K, b, w);
    }
  }
  // sizes and refusals
  check(model::row_bytes(Type::Q4_0, 64) == 36 && model::row_bytes(Type::Q5_0, 32) == 22 && model::row_bytes(Type::Q8_0, 32) == 34 &&
            model::row_bytes(Type::IQ4_NL, 32) == 18 && model::row_bytes(Type::Q3_K, 256) == 110 &&
            model::row_bytes(Type::Q4_K, 256) == 144 && model::row_bytes(Type::Q5_K, 256) == 176 &&
            model::row_bytes(Type::Q6_K, 256) == 210 && model::row_bytes(Type::IQ4_XS, 256) == 136 &&
            model::row_bytes(Type::BF16, 7) == 14 && model::row_bytes(Type::F16, 7) == 14 && model::row_bytes(Type::F32, 7) == 28,
        "row_bytes of every type");
  bool threw = false;
  try {
    model::row_bytes(Type::Q8_0, 33);
  } catch (const std::exception&) {
    threw = true;
  }
  check(threw, "a Q8_0 row of 33 elements is refused");
  threw = false;
  try {
    float f[256];
    Bytes b(84);
    model::dequantize_row(Type::Q2_K, b.data(), 256, f);
  } catch (const std::exception&) {
    threw = true;
  }
  check(threw, "a type with no dequantization (Q2_K) is refused");
}

// ---- reading a split GGUF ---------------------------------------------------------------------------------------------

struct Writer {
  Bytes b;
  template <class T>
  void raw(T v) {
    const size_t n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(&b[n], &v, sizeof(T));
  }
  void str(const std::string& s) {
    raw<uint64_t>(s.size());
    b.insert(b.end(), s.begin(), s.end());
  }
};

void write_value(Writer& w, const gguf::Value& v);
void write_scalar(Writer& w, gguf::Value::Kind k, const gguf::Value& v) {
  using K = gguf::Value::Kind;
  switch (k) {
    case K::U8: w.raw<uint8_t>(uint8_t(v.as_uint())); break;
    case K::I8: w.raw<int8_t>(int8_t(v.as_int())); break;
    case K::U16: w.raw<uint16_t>(uint16_t(v.as_uint())); break;
    case K::I16: w.raw<int16_t>(int16_t(v.as_int())); break;
    case K::U32: w.raw<uint32_t>(uint32_t(v.as_uint())); break;
    case K::I32: w.raw<int32_t>(int32_t(v.as_int())); break;
    case K::U64: w.raw<uint64_t>(v.as_uint()); break;
    case K::I64: w.raw<int64_t>(v.as_int()); break;
    case K::F32: w.raw<float>(float(v.as_float())); break;
    case K::F64: w.raw<double>(v.as_float()); break;
    case K::Bool: w.raw<uint8_t>(std::get<bool>(v.v) ? 1 : 0); break;
    case K::String: w.str(v.as_string()); break;
    case K::Array: break;
  }
}
void write_value(Writer& w, const gguf::Value& v) {
  w.raw<uint32_t>(uint32_t(v.kind));
  if (v.kind == gguf::Value::Kind::Array) {
    w.raw<uint32_t>(uint32_t(v.elem));
    w.raw<uint64_t>(v.as_array().size());
    for (const auto& e : v.as_array()) write_scalar(w, v.elem, e);
  } else {
    write_scalar(w, v.kind, v);
  }
}

void write_shard(const std::string& path, const gguf::Metadata& kv, const std::vector<const gguf::Tensor*>& ts) {
  Writer w;
  w.raw<uint32_t>(0x46554747);
  w.raw<uint32_t>(3);
  w.raw<uint64_t>(ts.size());
  w.raw<uint64_t>(kv.size());
  for (const auto& [k, v] : kv) {
    w.str(k);
    write_value(w, v);
  }
  uint64_t off = 0;
  std::vector<uint64_t> offs;
  for (const auto* t : ts) {
    w.str(t->name);
    w.raw<uint32_t>(uint32_t(t->ne.size()));
    for (auto d : t->ne) w.raw<uint64_t>(d);
    w.raw<uint32_t>(uint32_t(t->type));
    w.raw<uint64_t>(off);
    offs.push_back(off);
    off += (t->nbytes + 31) / 32 * 32;
  }
  while (w.b.size() % 32) w.b.push_back(0);
  const size_t base = w.b.size();
  w.b.resize(base + off, 0);
  for (size_t i = 0; i < ts.size(); ++i) std::memcpy(&w.b[base + offs[i]], ts[i]->data, ts[i]->nbytes);
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(w.b.data()), std::streamsize(w.b.size()));
}

// The tiny model run whole and run from two shards (the tensors cut in the middle, the metadata and a split.* record in the
// first): the logits must be the same bits.
void test_split(const std::string& tiny, const std::string& dir) {
  std::filesystem::create_directories(dir);
  model::GgufSet whole({tiny});
  std::vector<const gguf::Tensor*> a, b;
  const auto& all = whole.tensors();
  for (size_t i = 0; i < all.size(); ++i) (i < all.size() / 2 ? a : b).push_back(&all[i]);
  gguf::Metadata kv = whole.metadata();
  auto num = [](gguf::Value::Kind k, uint64_t v) { return gguf::Value{k, gguf::Value::Kind::U8, v}; };
  kv.insert_or_assign("split.no", num(gguf::Value::Kind::U16, 0));
  kv.insert_or_assign("split.count", num(gguf::Value::Kind::U16, 2));
  kv.insert_or_assign("split.tensors.count", gguf::Value{gguf::Value::Kind::I32, gguf::Value::Kind::U8, int64_t(all.size())});
  gguf::Metadata kv2;
  kv2.insert_or_assign("split.no", num(gguf::Value::Kind::U16, 1));
  const std::string p1 = dir + "/tiny-00001-of-00002.gguf", p2 = dir + "/tiny-00002-of-00002.gguf";
  write_shard(p1, kv, a);
  write_shard(p2, kv2, b);

  model::Qwen4Model m1({tiny}), m2({p1, p2});
  check(m2.gguf().tensors().size() == all.size(), "the two shards hold every tensor");
  bool same_tensors = true;
  for (const auto& t : all) {
    const gguf::Tensor* u = m2.gguf().tensor(t.name);
    same_tensors = same_tensors && u && u->nbytes == t.nbytes && u->ne == t.ne && u->type == t.type && std::memcmp(u->data, t.data, t.nbytes) == 0;
  }
  check(same_tensors, "every tensor of the split reads back byte for byte");
  std::vector<int32_t> ids;
  for (int i = 0; i < 48; ++i) ids.push_back(int32_t((i * 7919 + 13) % 200000));
  const auto l1 = model::qwen4_forward(m1, ids, int64_t(ids.size()), nullptr);
  const auto l2 = model::qwen4_forward(m2, ids, int64_t(ids.size()), nullptr);
  check(!l1.empty() && l1.size() == l2.size() && std::memcmp(l1.data(), l2.data(), l1.size() * 4) == 0,
        "the split model's logits are the whole model's, bit for bit");

  bool threw = false;
  try {
    model::GgufSet one({p1});  // the first shard alone says it is one of two
  } catch (const std::exception&) {
    threw = true;
  }
  check(threw, "a shard given alone is refused (split.count 2)");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 5 && std::string(argv[1]) == "--blocks") {
      const Type t = Type(std::atoi(argv[2]));
      std::ifstream in(argv[3], std::ios::binary);
      Bytes raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      const auto tr = model::type_traits(t);
      if (!tr) throw std::runtime_error("unknown type");
      const uint64_t blocks = raw.size() / tr->bytes;
      if (blocks * tr->bytes != raw.size()) throw std::runtime_error("input is not a whole number of blocks");
      std::vector<float> out(size_t(blocks * tr->block));
      model::dequantize_row(t, raw.data(), int64_t(out.size()), out.data());
      std::ofstream(argv[4], std::ios::binary).write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size() * 4));
      return 0;
    }
    std::string tiny;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--tiny" && i + 1 < argc) tiny = argv[++i];
      else {
        std::fprintf(stderr, "usage: eklow-ref-host-dequant-test [--tiny GGUF] | --blocks TYPE IN OUT\n");
        return 2;
      }
    }
    test_blocks();
    if (!tiny.empty()) test_split(tiny, (std::filesystem::path(tiny).parent_path() / "ref-host" / "split").string());
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eklow-ref-host-dequant-test: %s\n", e.what());
    return 1;
  }
}
