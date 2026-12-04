// Inkling 2 Mini's experts on the A770M (moe.hpp; DECISIONS 2026-11-24, "Inkling M2: the experts").
//
// Layouts. A matrix is records of 8 output columns x 64 K ("a step"), [column unit][step][column group in unit] where a unit
// is `cg` column groups of 8 (gate_up: a gate group and the up group of the same rows, so one thread holds both for SITU;
// down: 2 groups, or 1 for Q8_0's 544-byte records). A record is `meta` bytes then the codes of 4 K16 pieces, each piece
// the 8 columns x 16 K of one dpas B operand:
//   NVFP4  (288 B, 4.5 bits)  meta: ue4m3 scale byte [piece][column] (ggml's 0x7f NaN stored as 0); piece: 16 dwords
//          [K octet][column], a dword holding 8 codes of a column, K pair q (K = 8 kg + 2q, 2q + 1) in nibbles q and 4 + q,
//          so that a K pair's two codes sit in the two fp16 lanes of one dword.
//   Q5_K   (384 B, 6 bits)    meta: per 32-K sub-block fp16 d*sc [column], fp16 dmin*m [column]; then the four pieces'
//          nibbles (16 dwords [K octet][column], K low nibble first), then the 5th bits, a u16 per column per piece.
//   Q8_0   (544 B, 8.5 bits)  meta: fp16 scale [32-K block][column]; piece: int8 in the fp16 B operand's order, word
//          (K pair, column).
// NVFP4 dequantizes without a table: a code's magnitude bits placed at fp16 bits 9..11 and the sign at 15, read as fp16, are
// the e2m1 value / 2^14 (the denormal 0.5 included; the dpas takes denormal inputs). The GEMVs feed those bits to the dpas
// as they are and multiply each K16 result by its group's scale * 2^14 in fp32 ("scale-after"); the GEMM, whose B tile
// serves many rows, multiplies the fp16 values by 2^7 and by the scale * 2^7 (at most 57,344) first: both exact in fp16.
#include "kernels/moe.hpp"

#include "kernels/xmx_fmt.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

namespace eklow::moe {

namespace esimd = sycl::ext::intel::esimd;
namespace xmxd = sycl::ext::intel::esimd::xmx;

namespace {

constexpr int kStepK = 64;        // K a record covers
constexpr int kSlabTokens = 4096; // ffn runs longer steps in slabs of this many tokens (scratch size)
constexpr int kExperts = 128;     // the group kernel's work-group
constexpr int kMaxExperts = 256;  // the experts of a layer on the card (group's tables)
constexpr int kGemvRows = 4;      // rows of a GEMV tile (at most: the dpas repeat count 1, 2 or 4)
constexpr int kGemmWM = 8;        // the GEMM tile: 16 * kGemmWM rows

inline int64_t env_int(const char* name, int64_t def) {
  const char* v = std::getenv(name);
  return v && *v ? std::atoll(v) : def;
}

// ---------------------------------------------------------------------------------------------------------------------
// Format geometry and the device decoders.

template <Format F>
struct Fd;
template <>
struct Fd<Format::NVFP4> {
  static constexpr int REC = 288;
};
template <>
struct Fd<Format::Q5_K> {
  static constexpr int REC = 384;
};
template <>
struct Fd<Format::Q8_0> {
  static constexpr int REC = 544;
};
template <>
struct Fd<Format::Q4_K> {
  static constexpr int REC = 320;
};
template <>
struct Fd<Format::Q6_K> {
  static constexpr int REC = 448;
};
template <>
struct Fd<Format::IQ4_XS> {
  static constexpr int REC = 288;
};

constexpr int record_bytes(Format f) {
  switch (f) {
    case Format::NVFP4: return 288;
    case Format::Q5_K: return 384;
    case Format::Q8_0: return 544;
    case Format::Q4_K: return 320;
    case Format::Q6_K: return 448;
    case Format::IQ4_XS: return 288;
  }
  return 0;
}

// [s0, s0, s1, s1, ...] x 8: a column's scale at both of its elements of every K pair.
SYCL_ESIMD_FUNCTION inline esimd::simd<sycl::half, 128> vnni_cols(esimd::simd<sycl::half, 8> s) {
  esimd::simd<sycl::half, 16> s2;
  s2.select<8, 2>(0) = s;
  s2.select<8, 2>(1) = s;
  return s2.replicate<8>();
}

// x shifted by s (right for s >= 0, left for s < 0).
SYCL_ESIMD_FUNCTION inline esimd::simd<uint32_t, 8> shift_by(esimd::simd<uint32_t, 8> x, int s) {
  if (s >= 0) return x >> s;
  return x << (-s);
}

// 16 dwords ([K octet][column], 8 nibbles, K low nibble first) as the fp16 1024 + q in VNNI order.
SYCL_ESIMD_FUNCTION inline esimd::simd<uint32_t, 64> nibbles_to_pairs(esimd::simd<uint32_t, 16> D) {
  esimd::simd<uint32_t, 64> W;
#pragma unroll
  for (int g2 = 0; g2 < 2; ++g2)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const esimd::simd<uint32_t, 8> t = esimd::simd<uint32_t, 8>(D.select<8, 1>(g2 * 8)) >> (8 * q);
      W.select<8, 1>((g2 * 4 + q) * 8) = (t & 0xF) | ((t << 12) & 0xF0000) | 0x64006400u;
    }
  return W;
}

// Piece H (8 columns x 16 K, the dpas B operand in VNNI order: element (k, n) at (k / 2) * 16 + n * 2 + k % 2) of a record:
// `core` turns the piece's own bytes into it, `piece<H>` takes them from a whole record in registers, `Pc` + `load` +
// `dequant` from the record in memory (a thread dequantizing one piece of a work-group's step).
template <Format F>
struct Dec;

template <>
struct Dec<Format::NVFP4> {
  // sb: the piece's 8 scale bytes (ue4m3), cb: its 64 code bytes
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> core(esimd::simd<uint8_t, 8> sb, esimd::simd<uint8_t, 64> cb) {
    // The scales: ue4m3 (e, m) = (8 [e > 0] + m) 2^(max(e, 1) - 10), times 2^7.
    esimd::simd<uint32_t, 8> x = sb;
    esimd::simd<uint32_t, 8> e = (x >> 3) & 15, m = x & 7, ex = e, mant = m;
    ex.merge(esimd::simd<uint32_t, 8>(1), e == 0);
    mant.merge(m + 8, e != 0);
    esimd::simd<uint32_t, 8> pb = (ex + 117) << 23;
    esimd::simd<float, 8> p2 = pb.template bit_cast_view<float>();
    esimd::simd<float, 8> mf = mant;
    esimd::simd<float, 8> scf = mf * p2 * 128.0f;
    esimd::simd<sycl::half, 8> sc = scf;
    esimd::simd<uint32_t, 16> D = cb.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 64> W;
#pragma unroll
    for (int kg = 0; kg < 2; ++kg) {
      const esimd::simd<uint32_t, 8> d = D.template select<8, 1>(kg * 8);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        // nibbles q (low weight) and 4 + q (high weight): magnitude bits 4q..4q+2 to 9..11, the sign bit 4q+3 to 15
        const esimd::simd<uint32_t, 8> m_ = shift_by(d, 4 * q - 9) & 0x0E000E00u;
        const esimd::simd<uint32_t, 8> s_ = shift_by(d, 4 * q - 12) & 0x80008000u;
        W.template select<8, 1>((kg * 4 + q) * 8) = m_ | s_;
      }
    }
    esimd::simd<sycl::half, 128> w = W.template bit_cast_view<sycl::half>();
    w = w * sycl::half(128.0f);
    return w * vnni_cols(sc);
  }
  template <int H>
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> piece(esimd::simd<uint8_t, 288>& r, uint32_t = 0) {
    return core(r.template select<8, 1>(8 * H), r.template select<64, 1>(32 + 64 * H));
  }
  struct Pc {
    esimd::simd<uint8_t, 8> m;
    esimd::simd<uint8_t, 64> c;
  };
  SYCL_ESIMD_FUNCTION static void load(Pc& p, const uint8_t* rec, int h) {
    p.m = esimd::block_load<uint8_t, 8>(rec + 8 * h);
    p.c = esimd::block_load<uint8_t, 64>(rec + 32 + 64 * h);
  }
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> dequant(Pc& p, uint32_t = 0) { return core(p.m, p.c); }
  // The scale-after form for the GEMVs: the code bits as fp16 are the e2m1 value / 2^14 (denormals the dpas takes as they
  // are), the scales of a record's 4 pieces x 8 columns (32 bytes) as fp32 ue4m3 * 2^14, applied to the dpas result.
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> bits(esimd::simd<uint8_t, 64> cb) {
    esimd::simd<uint32_t, 16> D = cb.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 64> W;
#pragma unroll
    for (int kg = 0; kg < 2; ++kg) {
      const esimd::simd<uint32_t, 8> d = D.template select<8, 1>(kg * 8);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const esimd::simd<uint32_t, 8> m_ = shift_by(d, 4 * q - 9) & 0x0E000E00u;
        const esimd::simd<uint32_t, 8> s_ = shift_by(d, 4 * q - 12) & 0x80008000u;
        W.template select<8, 1>((kg * 4 + q) * 8) = m_ | s_;
      }
    }
    return W.template bit_cast_view<sycl::half>();
  }
  SYCL_ESIMD_FUNCTION static esimd::simd<float, 32> scales(esimd::simd<uint8_t, 32> sb) {
    esimd::simd<uint32_t, 32> x = sb;
    esimd::simd<uint32_t, 32> e = (x >> 3) & 15, m = x & 7, ex = e, mant = m;
    ex.merge(esimd::simd<uint32_t, 32>(1), e == 0);
    mant.merge(m + 8, e != 0);
    esimd::simd<uint32_t, 32> pb = (ex + 131) << 23;  // 2^(ex - 10 + 14)
    esimd::simd<float, 32> p2 = pb.template bit_cast_view<float>();
    esimd::simd<float, 32> mf = mant;
    return mf * p2;
  }
};

template <>
struct Dec<Format::Q5_K> {
  // dd: the sub-block's fp16 d*sc [8] and dmin*m [8], nb: the piece's nibbles, hb: its 5th bits
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> core(esimd::simd<uint8_t, 32> dd, esimd::simd<uint8_t, 64> nb,
                                                               esimd::simd<uint8_t, 16> hb) {
    esimd::simd<sycl::half, 16> dh = dd.template bit_cast_view<sycl::half>();
    esimd::simd<sycl::half, 8> ds = dh.template select<8, 1>(0), dm = dh.template select<8, 1>(8);
    esimd::simd<uint32_t, 16> D = nb.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 64> W = nibbles_to_pairs(D);
    esimd::simd<uint16_t, 8> h16 = hb.template bit_cast_view<uint16_t>();
    const esimd::simd<uint32_t, 8> hm = h16;
#pragma unroll
    for (int kp = 0; kp < 8; ++kp)  // K = 2 kp and 2 kp + 1: bits 2 kp and 2 kp + 1 to bits 4 and 20 of the pair's dword
      W.template select<8, 1>(kp * 8) |= (shift_by(hm, 2 * kp - 4) & 0x10u) | (shift_by(hm, 2 * kp - 19) & 0x100000u);
    esimd::simd<sycl::half, 128> x = W.template bit_cast_view<sycl::half>();
    x = x - sycl::half(1024);
    x = x * vnni_cols(ds);  // two roundings, in two statements, as the reference's emulation does
    x = x - vnni_cols(dm);
    return x;
  }
  template <int H>
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> piece(esimd::simd<uint8_t, 384>& r, uint32_t = 0) {
    return core(r.template select<32, 1>((H / 2) * 32), r.template select<64, 1>(64 + 64 * H), r.template select<16, 1>(64 + 256 + 16 * H));
  }
  struct Pc {
    esimd::simd<uint8_t, 32> d;
    esimd::simd<uint8_t, 64> n;
    esimd::simd<uint8_t, 16> h;
  };
  SYCL_ESIMD_FUNCTION static void load(Pc& p, const uint8_t* rec, int h) {
    p.d = esimd::block_load<uint8_t, 32>(rec + (h / 2) * 32);
    p.n = esimd::block_load<uint8_t, 64>(rec + 64 + 64 * h);
    p.h = esimd::block_load<uint8_t, 16>(rec + 64 + 256 + 16 * h);
  }
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> dequant(Pc& p, uint32_t = 0) { return core(p.d, p.n, p.h); }
};

template <>
struct Dec<Format::Q8_0> {
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> core(esimd::simd<uint8_t, 16> sb, esimd::simd<uint8_t, 128> qb) {
    esimd::simd<sycl::half, 8> sc = sb.template bit_cast_view<sycl::half>();
    esimd::simd<int8_t, 128> q8 = qb.template bit_cast_view<int8_t>();
    esimd::simd<sycl::half, 128> w = q8;
    return w * vnni_cols(sc);
  }
  template <int H>
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> piece(esimd::simd<uint8_t, 544>& r, uint32_t = 0) {
    return core(r.template select<16, 1>((H / 2) * 16), r.template select<128, 1>(32 + 128 * H));
  }
  struct Pc {
    esimd::simd<uint8_t, 16> s;
    esimd::simd<uint8_t, 128> q;
  };
  SYCL_ESIMD_FUNCTION static void load(Pc& p, const uint8_t* rec, int h) {
    p.s = esimd::block_load<uint8_t, 16>(rec + (h / 2) * 16);
    p.q = esimd::block_load<uint8_t, 128>(rec + 32 + 128 * h);
  }
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> dequant(Pc& p, uint32_t = 0) { return core(p.s, p.q); }
};

// Q4_K (320 B, 5 bits): Q5_K's record without the 5th bits. meta: per 32-K sub-block fp16 d*sc [column], fp16 dmin*m [column];
// then the four pieces' nibbles. x = fp16(q * fp16(d sc)) - fp16(dmin m), as Q5_K's.
template <>
struct Dec<Format::Q4_K> {
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> core(esimd::simd<uint8_t, 32> dd, esimd::simd<uint8_t, 64> nb) {
    esimd::simd<sycl::half, 16> dh = dd.template bit_cast_view<sycl::half>();
    esimd::simd<sycl::half, 8> ds = dh.template select<8, 1>(0), dm = dh.template select<8, 1>(8);
    esimd::simd<uint32_t, 16> D = nb.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 64> W = nibbles_to_pairs(D);
    esimd::simd<sycl::half, 128> x = W.template bit_cast_view<sycl::half>();
    x = x - sycl::half(1024);
    x = x * vnni_cols(ds);
    x = x - vnni_cols(dm);
    return x;
  }
  template <int H>
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> piece(esimd::simd<uint8_t, 320>& r, uint32_t = 0) {
    return core(r.template select<32, 1>((H / 2) * 32), r.template select<64, 1>(64 + 64 * H));
  }
  struct Pc {
    esimd::simd<uint8_t, 32> d;
    esimd::simd<uint8_t, 64> n;
  };
  SYCL_ESIMD_FUNCTION static void load(Pc& p, const uint8_t* rec, int h) {
    p.d = esimd::block_load<uint8_t, 32>(rec + (h / 2) * 32);
    p.n = esimd::block_load<uint8_t, 64>(rec + 64 + 64 * h);
  }
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> dequant(Pc& p, uint32_t = 0) { return core(p.d, p.n); }
};

// Q6_K (448 B, 7 bits: ggml's 6.5625 with an fp16 scale a K16 piece): meta: fp16 d*sc [piece][column]; each piece's nibbles as
// Q5_K's (16 dwords [K octet][column]) then the high two bits of its K's: a u16 per (K octet, column), K position j of the octet at
// bits 2j, 2j + 1. x = (q - 32) * fp16(d sc) (a K16 piece is one scale group of Q6_K).
template <>
struct Dec<Format::Q6_K> {
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> core(esimd::simd<uint8_t, 16> sb, esimd::simd<uint8_t, 64> nb, esimd::simd<uint8_t, 32> hb) {
    esimd::simd<sycl::half, 8> ds = sb.template bit_cast_view<sycl::half>();
    esimd::simd<uint32_t, 16> D = nb.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 64> W = nibbles_to_pairs(D);
    esimd::simd<uint16_t, 16> h16 = hb.template bit_cast_view<uint16_t>();
#pragma unroll
    for (int kp = 0; kp < 8; ++kp) {  // K = 2 kp, 2 kp + 1 of octet kp / 4: bit pairs 4 j and 4 j + 2 (j = kp % 4) to bits 4..5 and 20..21
      const esimd::simd<uint32_t, 8> hm = esimd::simd<uint32_t, 8>(h16.template select<8, 1>((kp / 4) * 8));
      W.template select<8, 1>(kp * 8) |= (shift_by(hm, 4 * (kp % 4) - 4) & 0x30u) | (shift_by(hm, 4 * (kp % 4) - 18) & 0x300000u);
    }
    esimd::simd<sycl::half, 128> x = W.template bit_cast_view<sycl::half>();
    x = x - sycl::half(1056);
    return x * vnni_cols(ds);
  }
  template <int H>
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> piece(esimd::simd<uint8_t, 448>& r, uint32_t = 0) {
    return core(r.template select<16, 1>(16 * H), r.template select<64, 1>(64 + 64 * H), r.template select<32, 1>(64 + 256 + 32 * H));
  }
  struct Pc {
    esimd::simd<uint8_t, 16> s;
    esimd::simd<uint8_t, 64> n;
    esimd::simd<uint8_t, 32> h;
  };
  SYCL_ESIMD_FUNCTION static void load(Pc& p, const uint8_t* rec, int h) {
    p.s = esimd::block_load<uint8_t, 16>(rec + 16 * h);
    p.n = esimd::block_load<uint8_t, 64>(rec + 64 + 64 * h);
    p.h = esimd::block_load<uint8_t, 32>(rec + 64 + 256 + 32 * h);
  }
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> dequant(Pc& p, uint32_t = 0) { return core(p.s, p.n, p.h); }
};

// IQ4_XS (288 B, 4.5 bits): meta: fp16 d*(ls - 32) [32-K sub-block][column]; each piece 64 bytes [K pair][column], a byte the 4-bit
// codes of K = 2 kp (low) and 2 kp + 1: a lookup in a 256-entry table of int8 pairs in shared local memory (`tab`, 512 B, filled by
// the kernel: xmx::fmt's) gives the two table values as one word, the int8 pair of the dpas operand's dword. x = value * fp16(dl).
template <>
struct Dec<Format::IQ4_XS> {
  static constexpr uint32_t kTableBytes = 512;
  SYCL_ESIMD_FUNCTION static void fill(int t, int nt, uint32_t base) { xmx::fmt::Dec<xmx::WeightFormat::IQ4_XS>::fill_table(t, nt, base); }
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> core(esimd::simd<uint8_t, 16> sb, esimd::simd<uint8_t, 64> cb, uint32_t tab) {
    esimd::simd<sycl::half, 8> ds = sb.template bit_cast_view<sycl::half>();
    esimd::simd<uint32_t, 64> off = esimd::simd<uint32_t, 64>(cb) << 1;
    off += tab;
    esimd::simd<uint16_t, 64> w16;
    w16.template select<32, 1>(0) = esimd::slm_gather<uint16_t, 32>(off.template select<32, 1>(0));
    w16.template select<32, 1>(32) = esimd::slm_gather<uint16_t, 32>(off.template select<32, 1>(32));
    esimd::simd<int8_t, 128> q8 = w16.template bit_cast_view<int8_t>();
    esimd::simd<sycl::half, 128> w = q8;
    return w * vnni_cols(ds);
  }
  template <int H>
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> piece(esimd::simd<uint8_t, 288>& r, uint32_t tab) {
    return core(r.template select<16, 1>((H / 2) * 16), r.template select<64, 1>(32 + 64 * H), tab);
  }
  struct Pc {
    esimd::simd<uint8_t, 16> s;
    esimd::simd<uint8_t, 64> c;
  };
  SYCL_ESIMD_FUNCTION static void load(Pc& p, const uint8_t* rec, int h) {
    p.s = esimd::block_load<uint8_t, 16>(rec + (h / 2) * 16);
    p.c = esimd::block_load<uint8_t, 64>(rec + 32 + 64 * h);
  }
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> dequant(Pc& p, uint32_t tab) { return core(p.s, p.c, tab); }
  // The same with the table in global memory (the GEMM: 512 B of shared local memory more a work-group cost it one of the four
  // work-groups an Xe-core holds, 33,280 B x 4 > 128 KB); the 512 B stay in L1.
  SYCL_ESIMD_FUNCTION static esimd::simd<sycl::half, 128> dequant_g(Pc& p, const uint16_t* gtab) {
    esimd::simd<sycl::half, 8> ds = p.s.template bit_cast_view<sycl::half>();
    esimd::simd<uint32_t, 64> off = esimd::simd<uint32_t, 64>(p.c) << 1;
    esimd::simd<uint16_t, 64> w16;
    w16.template select<32, 1>(0) = esimd::gather<uint16_t, 32>(gtab, off.template select<32, 1>(0));
    w16.template select<32, 1>(32) = esimd::gather<uint16_t, 32>(gtab, off.template select<32, 1>(32));
    esimd::simd<int8_t, 128> q8 = w16.template bit_cast_view<int8_t>();
    esimd::simd<sycl::half, 128> w = q8;
    return w * vnni_cols(ds);
  }
};

template <Format F>
constexpr uint32_t table_bytes() {
  if constexpr (F == Format::IQ4_XS) return Dec<Format::IQ4_XS>::kTableBytes;
  else return 0;
}

// act16 layout (xmx's): row tiles of 8 rows x K16, 256 bytes each, row-major in the tile.
inline int64_t act16_index(int64_t row, int64_t k, int64_t kh) { return ((row / 8) * kh + k / 16) * 128 + (row % 8) * 16 + k % 16; }

// SITU: beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb) (ESIMD has no tanh: tanh x = 1 - 2 / (exp(2x) + 1)).
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 8> situ8(esimd::simd<float, 8> g, esimd::simd<float, 8> u, float beta, float lb) {
  if (beta <= 0) return g / (1.0f + esimd::exp(-g)) * u;  // SwiGLU (Qwen)
  const esimd::simd<float, 8> tg = 1.0f - 2.0f / (esimd::exp(g * (2.0f / beta)) + 1.0f);
  const esimd::simd<float, 8> sg = 1.0f / (1.0f + esimd::exp(-g));
  esimd::simd<float, 8> lu = u;
  if (lb > 0) {
    const esimd::simd<float, 8> tu = 1.0f - 2.0f / (esimd::exp(u * (2.0f / lb)) + 1.0f);
    lu = tu * lb;
  }
  return beta * tg * sg * lu;
}

// ---------------------------------------------------------------------------------------------------------------------
// Grouping the (token, slot) pairs by expert.
//   tl[0] = number of tiles, tl[1] = rows used (segments start at multiples of 8); from tl[4], four ints a tile: expert,
//   first row, rows holding pairs. An expert's pairs fill its segment in token order (stable, so results do not depend on
//   scheduling); a segment is cut into tiles of T rows. rop[p] = pair p's row.
void group(sycl::queue& q, const int32_t* ids, const int32_t* slot_of, int64_t P, int64_t E, int T, int32_t* tl, int32_t* rop, int32_t* src = nullptr, int n_used = 1, bool classes = false) {
  // classes (T = 128): the tiles come in two runs, tiles of more than 64 rows first (tl[2] of them), then the tails of up to 64 rows (tl[3]),
  // which the GEMM runs as tiles of 64 rows (a tile costs ~3.6 us of dequantization and 0.1 us a row)
  // 128 items: item i counts the pairs of its contiguous chunk per expert (hist[i][e], 16 bits), item e then turns column e of the
  // table into the chunks' starts within expert e and the expert's count, one item lays out the segments and tiles, and item i
  // places its chunk's pairs: stable, deterministic, no atomics. The table holds 128 experts at a time (up to kMaxExperts experts,
  // in ranges of 128: each range counted twice, once for the layout and once for the placement).
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint16_t, 1> hist(sycl::range<1>(kExperts * kExperts), h);
    sycl::local_accessor<int32_t, 1> cnt(sycl::range<1>(kMaxExperts), h), start(sycl::range<1>(kMaxExperts), h);
    const int32_t p_n = int32_t(P), e_n = int32_t(E), chunk = int32_t((P + kExperts - 1) / kExperts);
    h.parallel_for(sycl::nd_range<1>(kExperts, kExperts), [=](sycl::nd_item<1> it) {
      const int lid = int(it.get_local_id(0));
      const int p0 = lid * chunk, p1 = sycl::min(p0 + chunk, p_n);
      for (int base = 0; base < e_n; base += kExperts) {
        for (int e = 0; e < kExperts; ++e) hist[lid * kExperts + e] = 0;
        for (int p = p0; p < p1; ++p) {
          const int e = (slot_of ? slot_of[ids[p]] : ids[p]) - base;
          if (e >= 0 && e < kExperts) hist[lid * kExperts + e] += 1;
        }
        sycl::group_barrier(it.get_group());
        if (base + lid < e_n) {
          int run = 0;
          for (int i = 0; i < kExperts; ++i) run += hist[i * kExperts + lid];
          cnt[base + lid] = run;
        }
        sycl::group_barrier(it.get_group());
      }
      if (lid == 0) {
        int nt = 0, row = 0, n_big = 0;
        for (int e = 0; e < e_n; ++e) {
          const int c = cnt[e];
          start[e] = row;
          if (!classes)
            for (int t0 = 0; t0 < c; t0 += T) {
              tl[4 + 4 * nt] = e;
              tl[5 + 4 * nt] = row + t0;
              tl[6 + 4 * nt] = sycl::min(T, c - t0);
              ++nt;
            }
          row += (c + 7) / 8 * 8;
        }
        if (classes)
          for (int pass = 0; pass < 2; ++pass) {
            for (int e = 0; e < e_n; ++e)
              for (int t0 = 0; t0 < cnt[e]; t0 += T) {
                const int v = sycl::min(T, cnt[e] - t0);
                if ((v > T / 2 ? 0 : 1) != pass) continue;
                tl[4 + 4 * nt] = e;
                tl[5 + 4 * nt] = start[e] + t0;
                tl[6 + 4 * nt] = v;
                ++nt;
              }
            if (pass == 0) n_big = nt;
          }
        tl[2] = n_big;
        tl[3] = nt - n_big;
        // no tiles: a tile of no rows at index 0, which the GEMM's work-groups fall back on (Gemm: "the last tile")
        if (nt == 0) tl[4] = tl[5] = tl[6] = 0;
        tl[0] = nt;
        tl[1] = row;
      }
      sycl::group_barrier(it.get_group());
      for (int p = p0; p < p1; ++p)
        if ((slot_of ? slot_of[ids[p]] : ids[p]) < 0) rop[p] = -1;
      for (int base = 0; base < e_n; base += kExperts) {
        for (int e = 0; e < kExperts; ++e) hist[lid * kExperts + e] = 0;
        for (int p = p0; p < p1; ++p) {
          const int e = (slot_of ? slot_of[ids[p]] : ids[p]) - base;
          if (e >= 0 && e < kExperts) hist[lid * kExperts + e] += 1;
        }
        sycl::group_barrier(it.get_group());
        if (base + lid < e_n) {  // column prefix: the chunk's start within the expert
          int run = 0;
          for (int i = 0; i < kExperts; ++i) {
            const int c = hist[i * kExperts + lid];
            hist[i * kExperts + lid] = uint16_t(run);
            run += c;
          }
        }
        sycl::group_barrier(it.get_group());
        for (int p = p0; p < p1; ++p) {
          const int ee = slot_of ? slot_of[ids[p]] : ids[p], e = ee - base;
          if (e < 0 || e >= kExperts) continue;
          rop[p] = start[ee] + int(hist[lid * kExperts + e]);
          if (src) src[rop[p]] = p / n_used;  // the row's token (the fused gather)
          hist[lid * kExperts + e] += 1;
        }
        sycl::group_barrier(it.get_group());
      }
    });
  });
}

// The same grouping for a few pairs (P <= kExperts: decode's 1 to 16 tokens), in one work-group of P items instead of the
// 128 x 128 histogram: item p holds its expert in shared local memory, counts the pairs of its expert and those before it
// (its rank in the segment), and sums the padded segment sizes and tile counts of the experts below its own. Same layout,
// same order (an expert's pairs in pair order, segments by ascending slot) as `group`.
void group_few(sycl::queue& q, const int32_t* ids, const int32_t* slot_of, int64_t P, int T, int32_t* tl, int32_t* rop) {
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<int32_t, 1> es(sycl::range<1>(kExperts), h), rows(sycl::range<1>(kExperts), h), tiles(sycl::range<1>(kExperts), h);
    const int32_t p_n = int32_t(P);
    h.parallel_for(sycl::nd_range<1>(kExperts, kExperts), [=](sycl::nd_item<1> it) {
      const int p = int(it.get_local_id(0));
      const int e = p < p_n ? (slot_of ? slot_of[ids[p]] : ids[p]) : -1;
      es[p] = e;
      sycl::group_barrier(it.get_group());
      int cnt = 0, rank = 0;
      for (int q2 = 0; q2 < p_n; ++q2) {
        const int eq = es[q2] == e ? 1 : 0;
        cnt += eq;
        rank += q2 < p ? eq : 0;
      }
      const bool first = e >= 0 && rank == 0;
      rows[p] = first ? (cnt + 7) / 8 * 8 : 0;
      tiles[p] = first ? (cnt + T - 1) / T : 0;
      sycl::group_barrier(it.get_group());
      int start = 0, tstart = 0, rtot = 0, ttot = 0;
      for (int q2 = 0; q2 < p_n; ++q2) {
        const int lower = es[q2] < e ? 1 : 0;
        start += lower * rows[q2];
        tstart += lower * tiles[q2];
        rtot += rows[q2];
        ttot += tiles[q2];
      }
      if (e < 0) {
        if (p < p_n) rop[p] = -1;
      } else {
        rop[p] = start + rank;
        if (first)
          for (int j = 0; j < tiles[p]; ++j) {
            tl[4 + 4 * (tstart + j)] = e;
            tl[5 + 4 * (tstart + j)] = start + j * T;
            tl[6 + 4 * (tstart + j)] = sycl::min(T, cnt - j * T);
          }
      }
      if (p == 0) {
        tl[0] = ttot;
        tl[1] = rtot;
        if (ttot == 0) tl[4] = tl[5] = tl[6] = 0;  // as group()'s
      }
    });
  });
}

// x[p / n_used][:] (fp32) of every pair p into its sorted row of `a` (act16 layout, width k).
struct Gather {
  const float* x;
  const int32_t* rop;
  sycl::half* a;
  int32_t n_used, k;
  void operator()(sycl::id<2> id) const SYCL_ESIMD_KERNEL {
    const int p = int(id[0]), j = int(id[1]);
    const int row = rop[p], kh = k / 16;
    if (row < 0) return;
    esimd::simd<float, 64> v = esimd::block_load<float, 64>(x + int64_t(p / n_used) * k + j * 64);
    esimd::simd<sycl::half, 64> hv = v;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      esimd::block_store<sycl::half, 16>(a + act16_index(row, (j * 4 + i) * 16, kh), hv.template select<16, 1>(i * 16));
  }
};

// x (fp32 token rows) as fp16 rows, the fused-gather GEMM's operand.
struct CastRows {
  const float* x;
  sycl::half* o;
  int32_t n;
  void operator()(sycl::id<2> id) const SYCL_ESIMD_KERNEL {
    const int64_t t = int64_t(id[0]), j = int64_t(id[1]);
    esimd::simd<float, 128> v = esimd::block_load<float, 128>(x + t * n + j * 128);
    esimd::block_store<sycl::half, 128>(o + t * n + j * 128, esimd::simd<sycl::half, 128>(v));
  }
};

// out[t][:] = sum_i w[t][i] y[rop[t n_used + i]][:], in the order i = 0 .. n_used - 1 (the reference's). The token's rows and
// weights are loaded at once and the rows' loads go out four at a time, ahead of the sums (a chain of load, branch and sum
// per expert cost ~7 us at one token).
struct Combine {
  const sycl::half* y;
  const float* w;
  const int32_t* rop;
  float* out;
  const float* cold;  // or null
  int32_t n_used, n;
  void operator()(sycl::id<2> id) const SYCL_ESIMD_KERNEL {
    const int t = int(id[0]), j = int(id[1]);
    esimd::simd<float, 128> acc = 0;
    if (n_used <= 16) {
      const esimd::simd<uint32_t, 16> off(0, 4);
      const esimd::simd<int32_t, 16> idx(0, 1);
      const esimd::simd_mask<16> m = idx < n_used;
      const esimd::simd<int32_t, 16> ro = esimd::gather<int32_t, 16>(rop + t * n_used, off, m, -1);
      const esimd::simd<float, 16> wv = esimd::gather<float, 16>(w + t * n_used, off, m, 0.0f);
      for (int i0 = 0; i0 < n_used; i0 += 4) {
        esimd::simd<sycl::half, 128> yv[4];
        int32_t rows[4];
        float ws[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = i0 + k < 15 ? i0 + k : 15;
          rows[k] = i0 + k < n_used ? int32_t(ro[i]) : -1;
          ws[k] = wv[i];
          yv[k] = esimd::block_load<sycl::half, 128>(y + int64_t(rows[k] > 0 ? rows[k] : 0) * n + j * 128);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k)
          if (rows[k] >= 0) acc += ws[k] * esimd::simd<float, 128>(yv[k]);
      }
    } else {
      for (int i = 0; i < n_used; ++i) {
        const float wt = w[t * n_used + i];
        const int row = rop[t * n_used + i];
        if (row < 0) continue;
        acc += wt * esimd::simd<float, 128>(esimd::block_load<sycl::half, 128>(y + int64_t(row) * n + j * 128));
      }
    }
    if (cold) acc += esimd::block_load<float, 128>(cold + int64_t(t) * n + j * 128);
    esimd::block_store<float, 128>(out + int64_t(t) * n + j * 128, acc);
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// Decode: a grouped GEMV over row tiles of 8. A work-group is one tile and one column unit; its S threads split K and
// reduce through shared local memory. GU: the unit is a gate group and its up group, the epilogue SITU into fp16 rows of
// `out_h` (width n_ff); down: fp32 rows of `out_y`. Each thread streams its slice's records double-buffered in registers
// (the next step's loads go out before this step's dpas); the row count of the tile picks the dpas repeat count.
template <Format F, bool GU, int S, int CG, bool SA>
struct Gemv {
  static constexpr int REC = Fd<F>::REC;
  const sycl::half* a;
  const uint8_t* data;
  uint64_t expert_bytes;
  const int32_t* tl;
  const float* scale;  // per expert, or null
  sycl::half* out_h;
  sycl::half* out_y;
  int32_t kst, n_out;  // K / 64; down's N
  int32_t n_ff;        // GU: the output width
  float beta, lb;
  const uint8_t* cdata = nullptr;  // slots from ncut on live here (Layer::cache_base), at e - ncut records of expert_bytes
  int32_t ncut = 0x7fffffff;

  template <int RC>
  SYCL_ESIMD_FUNCTION void run(int u, int sl, int e, int row0, int valid) const {
    const int ns = kst / S, s0 = sl * ns;
    constexpr uint32_t tab = S * CG * 256;  // the format's table in shared local memory, after the reduction's buffers
    const uint8_t* eb = e < ncut ? data + uint64_t(e) * expert_bytes : cdata + uint64_t(e - ncut) * expert_bytes;
    const sycl::half* ap = a + int64_t(row0 / 8) * (4 * int64_t(kst)) * 128 + (row0 % 8) * 16;
    esimd::simd<uint8_t, REC> bufA[CG], bufB[CG];
    esimd::simd<float, 8 * RC> acc[CG][4];
#pragma unroll
    for (int c = 0; c < CG; ++c)
#pragma unroll
      for (int h = 0; h < 4; ++h) acc[c][h] = 0;
    auto ld = [&](esimd::simd<uint8_t, REC>(&buf)[CG], int s) SYCL_ESIMD_FUNCTION {
      const uint8_t* p = eb + (int64_t(u) * kst + s) * CG * REC;
#pragma unroll
      for (int c = 0; c < CG; ++c) buf[c] = esimd::block_load<uint8_t, REC>(p + c * REC);
    };
    auto compute = [&](esimd::simd<uint8_t, REC>(&buf)[CG], int s) SYCL_ESIMD_FUNCTION {
      const sycl::half* as = ap + 4 * int64_t(s) * 128;
      if constexpr (SA) {
#pragma unroll
        for (int c = 0; c < CG; ++c) {
          esimd::simd<uint8_t, 32> sb = buf[c].template select<32, 1>(0);
          esimd::simd<float, 32> sc = Dec<F>::scales(sb);
          const esimd::simd<sycl::half, 16 * RC> A0 = esimd::block_load<sycl::half, 16 * RC>(as), A1 = esimd::block_load<sycl::half, 16 * RC>(as + 128),
                                                 A2 = esimd::block_load<sycl::half, 16 * RC>(as + 256), A3 = esimd::block_load<sycl::half, 16 * RC>(as + 384);
          esimd::simd<float, 8 * RC> r0 = xmxd::dpas<8, RC, float>(Dec<F>::bits(buf[c].template select<64, 1>(32)), A0);
          esimd::simd<float, 8 * RC> r1 = xmxd::dpas<8, RC, float>(Dec<F>::bits(buf[c].template select<64, 1>(96)), A1);
          esimd::simd<float, 8 * RC> r2 = xmxd::dpas<8, RC, float>(Dec<F>::bits(buf[c].template select<64, 1>(160)), A2);
          esimd::simd<float, 8 * RC> r3 = xmxd::dpas<8, RC, float>(Dec<F>::bits(buf[c].template select<64, 1>(224)), A3);
          { esimd::simd<float, 8> sv0 = sc.template select<8, 1>(0); acc[c][0] += r0 * sv0.template replicate<RC>(); }
          { esimd::simd<float, 8> sv1 = sc.template select<8, 1>(8); acc[c][1] += r1 * sv1.template replicate<RC>(); }
          { esimd::simd<float, 8> sv2 = sc.template select<8, 1>(16); acc[c][2] += r2 * sv2.template replicate<RC>(); }
          { esimd::simd<float, 8> sv3 = sc.template select<8, 1>(24); acc[c][3] += r3 * sv3.template replicate<RC>(); }
        }
        return;
      }
      // one K16 piece at a time: its activation tile once for the unit's column groups
      {
        const esimd::simd<sycl::half, 16 * RC> A = esimd::block_load<sycl::half, 16 * RC>(as);
#pragma unroll
        for (int c = 0; c < CG; ++c) acc[c][0] = xmxd::dpas<8, RC, float>(acc[c][0], Dec<F>::template piece<0>(buf[c], tab), A);
      }
      {
        const esimd::simd<sycl::half, 16 * RC> A = esimd::block_load<sycl::half, 16 * RC>(as + 128);
#pragma unroll
        for (int c = 0; c < CG; ++c) acc[c][1] = xmxd::dpas<8, RC, float>(acc[c][1], Dec<F>::template piece<1>(buf[c], tab), A);
      }
      {
        const esimd::simd<sycl::half, 16 * RC> A = esimd::block_load<sycl::half, 16 * RC>(as + 256);
#pragma unroll
        for (int c = 0; c < CG; ++c) acc[c][2] = xmxd::dpas<8, RC, float>(acc[c][2], Dec<F>::template piece<2>(buf[c], tab), A);
      }
      {
        const esimd::simd<sycl::half, 16 * RC> A = esimd::block_load<sycl::half, 16 * RC>(as + 384);
#pragma unroll
        for (int c = 0; c < CG; ++c) acc[c][3] = xmxd::dpas<8, RC, float>(acc[c][3], Dec<F>::template piece<3>(buf[c], tab), A);
      }
    };
    ld(bufA, s0);
    for (int i = 0; i < ns; i += 2) {
      if (i + 1 < ns) ld(bufB, s0 + i + 1);
      compute(bufA, s0 + i);
      if (i + 1 < ns) {
        if (i + 2 < ns) ld(bufA, s0 + i + 2);
        compute(bufB, s0 + i + 1);
      }
    }
    esimd::simd<float, 8 * RC> tot[CG];
#pragma unroll
    for (int c = 0; c < CG; ++c) tot[c] = acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    if constexpr (S > 1) {
#pragma unroll
      for (int c = 0; c < CG; ++c) esimd::slm_block_store<float, 8 * RC>((sl * CG + c) * 256, tot[c]);
      esimd::barrier();
      if (sl != 0) return;
#pragma unroll
      for (int c = 0; c < CG; ++c)
#pragma unroll
        for (int s = 1; s < S; ++s) tot[c] += esimd::slm_block_load<float, 8 * RC>((s * CG + c) * 256);
    }
    const float sc = scale ? scale[e] : 1.0f;
#pragma unroll
    for (int i = 0; i < RC; ++i) {
      if (i >= valid) break;
      const int row = row0 + i;
      if constexpr (GU) {
        const esimd::simd<float, 8> g = tot[0].template select<8, 1>(i * 8) * sc, up = tot[1].template select<8, 1>(i * 8) * sc;
        esimd::simd<sycl::half, 8> h = situ8(g, up, beta, lb);
        esimd::block_store<sycl::half, 8>(out_h + act16_index(row, u * 8, n_ff / 16), h);
      } else {
#pragma unroll
        for (int c = 0; c < CG; ++c)
          esimd::block_store<sycl::half, 8>(out_y + int64_t(row) * n_out + (u * CG + c) * 8,
                                            esimd::simd<sycl::half, 8>(tot[c].template select<8, 1>(i * 8) * sc));
      }
    }
  }

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    esimd::slm_init<S * CG * 256 + table_bytes<F>()>();
    const int tm = int(it.get_group(0)), u = int(it.get_group(1)), sl = int(it.get_local_id(0));
    if (tm >= tl[0]) return;
    if constexpr (table_bytes<F>() > 0) {
      Dec<F>::fill(sl, S, S * CG * 256);
      esimd::barrier();
    }
    const int e = tl[4 + 4 * tm], row0 = tl[5 + 4 * tm], valid = tl[6 + 4 * tm];
    if (valid <= 1) run<1>(u, sl, e, row0, valid);
    else if (valid <= 2) run<2>(u, sl, e, row0, valid);
    else run<4>(u, sl, e, row0, valid);
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// Prefill: a grouped fp16 GEMM. A work-group of WM x WN threads takes one tile of 16 WM rows of one expert and 32 WN
// output columns (4 WN column groups); a thread computes 16 x 32. Per K step the threads dequantize the group's records
// to fp16 B operands (a thread a piece: 8 columns x 16 K) and copy the activation pieces into shared local memory (two buffers:
// the next step's global loads go out before this step's dpas), then every thread reads its operands from there. Loads
// more than a step ahead and more accumulators were measured slower: the registers spill.
// Every branch here is one the whole work-group takes alike and the compiler can see as such (kernel arguments, constants):
// a branch on a loaded value or on the thread's id around the loop's loads, stores or barrier makes the compiler require
// the fused EU pairs split, which halves the threads an Xe-core runs (DECISIONS 2026-11-25, "the expert GEMM at half
// occupancy"). Work-groups past the list compute the last tile again (writing the same values twice), and partial tiles
// multiply their padding rows too.
// KS: K16 pieces a step (4: a whole record of 64 K, two 64 KB buffers, one work-group an Xe-core; 2: half a record, 32 KB,
// two). PF: each B piece loaded from shared memory ahead of the dpas of the one before. The engine runs KS 2 with PF.
template <Format F, bool GU, int WM, int WN, int CG, int KS, bool PF>
struct Gemm {
  static constexpr int NT = WM * WN, BT = WN * 4, AT = WM * 2, REC = Fd<F>::REC, SPR = 4 / KS;  // steps a record
  static constexpr int kBPieces = BT * KS, kAPieces = AT * KS;
  static constexpr int BP = kBPieces / NT, AP = kAPieces / NT;  // pieces a thread dequantizes / copies a step
  static constexpr uint32_t kBBuf = kBPieces * 256, kBuf = kBBuf + kAPieces * 256;
  static constexpr bool kGT = F == Format::IQ4_XS;  // its table in global memory (gtab)
  static constexpr uint32_t kTab = kGT ? 0 : table_bytes<F>();
  static_assert(kBPieces % NT == 0 && kAPieces % NT == 0, "the pieces of a step split evenly over the threads");
  static_assert(2 * kBuf <= 65536, "two buffers in a work-group's shared memory");
  const sycl::half* a;
  const uint8_t* data;
  uint64_t expert_bytes;
  const int32_t* tl;
  const float* scale;
  sycl::half* out_h;
  sycl::half* out_y;
  int32_t kst, n_out, n_ff;
  float beta, lb;
  // GU with `src`: the A operand is gathered from the fp16 token rows `x16` ([token][k]) through src (sorted row -> token)
  // instead of the sorted act16 copy `a` that the Gather kernel writes.
  const sycl::half* x16 = nullptr;
  const int32_t* src = nullptr;
  int32_t ntok = 0;
  const uint16_t* gtab = nullptr;  // IQ4_XS: the table in global memory (no shared local memory for it), when set
  int32_t tbase = 0, tcount = 1;   // the tiles tbase .. tbase + tcount - 1 of the list (the grid has tcount tile rows)
  const uint8_t* cdata = nullptr;
  int32_t ncut = 0x7fffffff;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    esimd::slm_init<2 * kBuf + kTab>();
    const int tid = int(it.get_local_linear_id()), wi = tid / WN, wj = tid % WN;
    const int tm = int(it.get_group(0)), tn = int(it.get_group(1));
    const int last = tcount - 1, t = tbase + (tm > last ? (last > 0 ? last : 0) : tm);  // past the list: the last tile again
    const int e = tl[4 + 4 * t], row0 = tl[5 + 4 * t], valid = tl[6 + 4 * t];
    const int nst = int(kst) * SPR, kh = 4 * int(kst);
    const uint8_t* eb = e < ncut ? data + uint64_t(e) * expert_bytes : cdata + uint64_t(e - ncut) * expert_bytes;
    constexpr uint32_t tab = 2 * kBuf;
    typename Dec<F>::Pc R[BP];
    esimd::simd<sycl::half, 128> Araw[AP];
    // gathered A (GU with src): the token rows of this thread's activation pieces, as element offsets into x16
    // (one 64-bit gather of 32 lanes a piece: lane 4 j + c is bytes 8 c .. 8 c + 7 of row j's 32 bytes)
    esimd::simd<uint32_t, 32> lane_off[AP];
    if constexpr (GU) {
      if (src) {
#pragma unroll
        for (int i = 0; i < AP; ++i) {
          esimd::simd<uint32_t, 8> tk = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(src) + row0 + ((tid + i * NT) / KS) * 8);
          tk = esimd::min<uint32_t>(tk, uint32_t(ntok - 1));
#pragma unroll
          for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) lane_off[i][j * 4 + c] = tk[j] * uint32_t(kh) * 32u + uint32_t(c) * 8u;
        }
      }
    }
    // step s: thread t dequantizes pieces t + i NT, column group p / KS of the work-group, K16 piece (s % SPR) KS + p % KS
    // of record s / SPR, and copies activation pieces t + i NT (8-row tile p / KS, the same K16 pieces)
    auto load = [&](int s) SYCL_ESIMD_FUNCTION {
      const int rb = s / SPR, hb = (s % SPR) * KS;
#pragma unroll
      for (int i = 0; i < BP; ++i) {
        const int p = tid + i * NT, g = tn * BT + p / KS;
        Dec<F>::load(R[i], eb + ((int64_t(g / CG) * kst + rb) * CG + g % CG) * REC, hb + p % KS);
      }
#pragma unroll
      for (int i = 0; i < AP; ++i) {
        const int p = tid + i * NT;
        if constexpr (GU) {
          if (src) {
            esimd::simd<uint64_t, 32> g8 = esimd::gather<uint64_t, 32>(reinterpret_cast<const uint64_t*>(x16), lane_off[i] + uint32_t(4 * rb + hb + p % KS) * 32u);
            Araw[i] = g8.template bit_cast_view<sycl::half>();
            continue;
          }
        }
        Araw[i] = esimd::block_load<sycl::half, 128>(a + (int64_t(row0 / 8 + p / KS) * kh + 4 * rb + hb + p % KS) * 128);
      }
    };
    auto store = [&](uint32_t buf) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int i = 0; i < BP; ++i) {
        if constexpr (kGT) esimd::slm_block_store<sycl::half, 128>(buf + (tid + i * NT) * 256, Dec<F>::dequant_g(R[i], gtab));
        else esimd::slm_block_store<sycl::half, 128>(buf + (tid + i * NT) * 256, Dec<F>::dequant(R[i], tab));
      }
#pragma unroll
      for (int i = 0; i < AP; ++i) esimd::slm_block_store<sycl::half, 128>(buf + kBBuf + (tid + i * NT) * 256, Araw[i]);
    };
    esimd::simd<float, 64> acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[r][c] = 0;
    if constexpr (kTab > 0) {
      Dec<F>::fill(tid, NT, tab);
      esimd::barrier();
    }
    load(0);
    store(0);
    esimd::barrier();
    // step b computes from buffer b % 2 while step b + 1's loads are out; they are stored into the other buffer after
    for (int b = 0; b < nst; ++b) {
      const uint32_t cur = (b & 1) * kBuf, nxt = kBuf - cur;
      if (b + 1 < nst) load(b + 1);
#pragma unroll
      for (int h = 0; h < KS; ++h) {
        esimd::simd<sycl::half, 128> A[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) A[r] = esimd::slm_block_load<sycl::half, 128>(cur + kBBuf + ((wi * 2 + r) * KS + h) * 256);
        if constexpr (PF) {
          esimd::simd<sycl::half, 128> B = esimd::slm_block_load<sycl::half, 128>(cur + ((wj * 4) * KS + h) * 256);
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            esimd::simd<sycl::half, 128> Bn;
            if (c + 1 < 4) Bn = esimd::slm_block_load<sycl::half, 128>(cur + ((wj * 4 + c + 1) * KS + h) * 256);
#pragma unroll
            for (int r = 0; r < 2; ++r) acc[r][c] = xmxd::dpas<8, 8, float>(acc[r][c], B, A[r]);
            B = Bn;
          }
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const esimd::simd<sycl::half, 128> B = esimd::slm_block_load<sycl::half, 128>(cur + ((wj * 4 + c) * KS + h) * 256);
#pragma unroll
            for (int r = 0; r < 2; ++r) acc[r][c] = xmxd::dpas<8, 8, float>(acc[r][c], B, A[r]);
          }
        }
      }
      if (b + 1 < nst) store(nxt);
      esimd::barrier();
    }
    const float sc = scale ? scale[e] : 1.0f;
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lr = (wi * 2 + r) * 8 + i;
        if (lr >= valid) continue;
        const int row = row0 + lr;
        if constexpr (GU) {
#pragma unroll
          for (int c = 0; c < 4; c += 2) {
            const esimd::simd<float, 8> g = acc[r][c].template select<8, 1>(i * 8) * sc, up = acc[r][c + 1].template select<8, 1>(i * 8) * sc;
            esimd::simd<sycl::half, 8> h = situ8(g, up, beta, lb);
            const int pu = (tn * BT + wj * 4 + c) / 2;
            esimd::block_store<sycl::half, 8>(out_h + act16_index(row, pu * 8, n_ff / 16), h);
          }
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c)
            esimd::block_store<sycl::half, 8>(out_y + int64_t(row) * n_out + (tn * BT + wj * 4 + c) * 8,
                                              esimd::simd<sycl::half, 8>(acc[r][c].template select<8, 1>(i * 8) * sc));
        }
      }
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// Repack: one work-item a record, from ggml's blocks (rows of the expert on the card) to the layouts above.

inline sycl::half half_of(const uint8_t* p) { return sycl::bit_cast<sycl::half>(uint16_t(p[0] | (p[1] << 8))); }
inline void put_half(uint8_t* p, sycl::half h) {
  const uint16_t b = sycl::bit_cast<uint16_t>(h);
  p[0] = uint8_t(b);
  p[1] = uint8_t(b >> 8);
}

template <Format F>
inline void build_record(const uint8_t* raw, uint64_t row_bytes, int64_t row0, int s, uint8_t* o, int n0 = 0, int n1 = 8);

template <>
inline void build_record<Format::NVFP4>(const uint8_t* raw, uint64_t row_bytes, int64_t row0, int s, uint8_t* o, int n0, int n1) {
  for (int n = n0; n < n1; ++n) {
    const uint8_t* blk = raw + uint64_t(row0 + n) * row_bytes + uint64_t(s) * 36;
    for (int h = 0; h < 4; ++h) {
      o[h * 8 + n] = blk[h] == 0x7f ? 0 : blk[h];
      for (int kg = 0; kg < 2; ++kg) {
        uint32_t d = 0;
        for (int q = 0; q < 4; ++q)
          for (int j = 0; j < 2; ++j) {
            const int k = 8 * kg + 2 * q + j;
            const uint8_t byte = blk[4 + h * 8 + (k & 7)];
            const uint32_t code = k < 8 ? (byte & 15) : (byte >> 4);
            d |= code << (4 * (j ? 4 + q : q));
          }
        uint8_t* w = o + 32 + (h * 16 + kg * 8 + n) * 4;
        w[0] = uint8_t(d);
        w[1] = uint8_t(d >> 8);
        w[2] = uint8_t(d >> 16);
        w[3] = uint8_t(d >> 24);
      }
    }
  }
}

template <>
inline void build_record<Format::Q8_0>(const uint8_t* raw, uint64_t row_bytes, int64_t row0, int s, uint8_t* o, int n0, int n1) {
  for (int n = n0; n < n1; ++n)
    for (int bb = 0; bb < 2; ++bb) {
      const uint8_t* blk = raw + uint64_t(row0 + n) * row_bytes + uint64_t(2 * s + bb) * 34;
      o[(bb * 8 + n) * 2] = blk[0];
      o[(bb * 8 + n) * 2 + 1] = blk[1];
      for (int hh = 0; hh < 2; ++hh)
        for (int kp = 0; kp < 8; ++kp)
          for (int j = 0; j < 2; ++j) o[32 + (bb * 2 + hh) * 128 + (kp * 8 + n) * 2 + j] = blk[2 + hh * 16 + 2 * kp + j];
    }
}

template <>
inline void build_record<Format::Q5_K>(const uint8_t* raw, uint64_t row_bytes, int64_t row0, int s, uint8_t* o, int n0, int n1) {
  const int sbk = s / 4, j64 = s % 4;
  for (int n = n0; n < n1; ++n) {
    const uint8_t* blk = raw + uint64_t(row0 + n) * row_bytes + uint64_t(sbk) * 176;
    const float d = float(half_of(blk)), dmin = float(half_of(blk + 2));
    const uint8_t *sc = blk + 4, *qh = blk + 16, *qs = blk + 48;
    for (int bb = 0; bb < 2; ++bb) {
      const int j = 2 * j64 + bb;
      int scv, mv;
      if (j < 4) {
        scv = sc[j] & 63;
        mv = sc[j + 4] & 63;
      } else {
        scv = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
        mv = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
      }
      put_half(o + bb * 32 + n * 2, sycl::half(d * float(scv)));
      put_half(o + bb * 32 + 16 + n * 2, sycl::half(dmin * float(mv)));
      for (int l = 0; l < 32; ++l) {
        const uint8_t byte = qs[32 * j64 + l];
        const int q = (bb == 0 ? (byte & 15) : (byte >> 4)) | (((qh[l] >> j) & 1) << 4);
        const int kin = 32 * bb + l, h = kin / 16, kk = kin % 16;
        uint8_t* nib = o + 64 + h * 64 + ((kk / 8) * 8 + n) * 4 + (kk % 8) / 2;
        if (kk % 2 == 0) *nib = uint8_t((*nib & 0xF0) | (q & 15));
        else *nib = uint8_t((*nib & 0x0F) | ((q & 15) << 4));
        uint8_t* hi = o + 64 + 256 + h * 16 + n * 2 + kk / 8;
        const int hb = kk % 8;
        *hi = uint8_t((*hi & ~(1 << hb)) | ((q >> 4) << hb));
      }
    }
  }
}

// ggml's get_scale_min_k4 of the K-quants' 12 scale bytes: sub-block j's scale and min.
inline void scale_min_k4(int j, const uint8_t* sc, int& scv, int& mv) {
  if (j < 4) {
    scv = sc[j] & 63;
    mv = sc[j + 4] & 63;
  } else {
    scv = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
    mv = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
  }
}

template <>
inline void build_record<Format::Q4_K>(const uint8_t* raw, uint64_t row_bytes, int64_t row0, int s, uint8_t* o, int n0, int n1) {
  const int sbk = s / 4, j64 = s % 4;
  for (int n = n0; n < n1; ++n) {
    const uint8_t* blk = raw + uint64_t(row0 + n) * row_bytes + uint64_t(sbk) * 144;
    const float d = float(half_of(blk)), dmin = float(half_of(blk + 2));
    const uint8_t *sc = blk + 4, *qs = blk + 16;
    for (int bb = 0; bb < 2; ++bb) {
      int scv, mv;
      scale_min_k4(2 * j64 + bb, sc, scv, mv);
      put_half(o + bb * 32 + n * 2, sycl::half(d * float(scv)));
      put_half(o + bb * 32 + 16 + n * 2, sycl::half(dmin * float(mv)));
      for (int l = 0; l < 32; ++l) {
        const uint8_t byte = qs[32 * j64 + l];
        const int q = bb == 0 ? (byte & 15) : (byte >> 4);
        const int kin = 32 * bb + l, h = kin / 16, kk = kin % 16;
        uint8_t* nib = o + 64 + h * 64 + ((kk / 8) * 8 + n) * 4 + (kk % 8) / 2;
        if (kk % 2 == 0) *nib = uint8_t((*nib & 0xF0) | q);
        else *nib = uint8_t((*nib & 0x0F) | (q << 4));
      }
    }
  }
}

// ggml's 6-bit value (0..63) of weight v (0..255) of a Q6_K superblock.
inline int q6_code(const uint8_t* blk, int v) {
  const int half = v / 128, r = v % 128, sg = r / 32, l = r % 32;
  const uint8_t* ql = blk + 64 * half;
  const uint8_t* qh = blk + 128 + 32 * half;
  const int lo = (sg % 2 == 0 ? ql[l] : ql[l + 32]) >> (sg >= 2 ? 4 : 0) & 15;
  return lo | (((qh[l] >> (2 * sg)) & 3) << 4);
}

template <>
inline void build_record<Format::Q6_K>(const uint8_t* raw, uint64_t row_bytes, int64_t row0, int s, uint8_t* o, int n0, int n1) {
  const int sbk = s / 4, j64 = s % 4;
  for (int n = n0; n < n1; ++n) {
    const uint8_t* blk = raw + uint64_t(row0 + n) * row_bytes + uint64_t(sbk) * 210;
    const float d = float(half_of(blk + 208));
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    for (int h = 0; h < 4; ++h) {
      put_half(o + h * 16 + n * 2, sycl::half(d * float(sc[4 * j64 + h])));
      for (int kk = 0; kk < 16; ++kk) {
        const int q = q6_code(blk, 64 * j64 + 16 * h + kk);
        uint8_t* nib = o + 64 + h * 64 + ((kk / 8) * 8 + n) * 4 + (kk % 8) / 2;
        if (kk % 2 == 0) *nib = uint8_t((*nib & 0xF0) | (q & 15));
        else *nib = uint8_t((*nib & 0x0F) | ((q & 15) << 4));
        uint8_t* hi = o + 64 + 256 + h * 32 + ((kk / 8) * 8 + n) * 2;
        const int sh = 2 * (kk % 8);
        uint16_t w = uint16_t(hi[0] | (hi[1] << 8));
        w = uint16_t((w & ~(3 << sh)) | ((q >> 4) << sh));
        hi[0] = uint8_t(w);
        hi[1] = uint8_t(w >> 8);
      }
    }
  }
}

template <>
inline void build_record<Format::IQ4_XS>(const uint8_t* raw, uint64_t row_bytes, int64_t row0, int s, uint8_t* o, int n0, int n1) {
  const int sbk = s / 4, j64 = s % 4;
  for (int n = n0; n < n1; ++n) {
    const uint8_t* blk = raw + uint64_t(row0 + n) * row_bytes + uint64_t(sbk) * 136;
    const float d = float(half_of(blk));
    const uint16_t sh = uint16_t(blk[2] | (blk[3] << 8));
    const uint8_t *sl = blk + 4, *qs = blk + 8;
    for (int bb = 0; bb < 2; ++bb) {
      const int ib = 2 * j64 + bb;
      const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
      put_half(o + bb * 16 + n * 2, sycl::half(d * float(ls - 32)));
      for (int e = 0; e < 32; ++e) {
        const uint8_t byte = qs[16 * ib + e % 16];
        const int q = e < 16 ? (byte & 15) : (byte >> 4);
        const int k = 32 * bb + e, h = k / 16, kk = k % 16;
        uint8_t* b = o + 32 + h * 64 + (kk / 2) * 8 + n;
        if (kk % 2 == 0) *b = uint8_t((*b & 0xF0) | q);
        else *b = uint8_t((*b & 0x0F) | (q << 4));
      }
    }
  }
}

// `count` experts from raw (device, expert x at raw + x * raw_stride) into dst (expert x at dst + x * dst_stride).
template <Format F>
void repack_group(sycl::queue& q, const uint8_t* raw, uint64_t raw_stride, uint64_t row_bytes, int64_t k, int64_t n, int cg,
                  bool interleave, uint8_t* dst, uint64_t dst_stride, int count, bool by_n = false) {
  const int kst = int(k / kStepK), nrec = int(n / 8) * kst, n_i = int(n);
  constexpr int REC = Fd<F>::REC;
  if (by_n) {
    // a work-item a record and output column (the columns write disjoint bytes of the record): the destination is cleared first
    q.memset(dst, 0, size_t(count) * dst_stride);
    q.parallel_for(sycl::range<2>(size_t(count), size_t(nrec) * 8), [=](sycl::id<2> id) {
      const int x = int(id[0]), rec = int(id[1] / 8), col = int(id[1] % 8);
      const int c = rec % cg, t = rec / cg, s = t % kst, u = t / kst, cgi = u * cg + c;
      const int64_t row0 = interleave ? (cgi % 2 == 0 ? 8 * (cgi / 2) : n_i / 2 + 8 * (cgi / 2)) : 8 * int64_t(cgi);
      build_record<F>(raw + uint64_t(x) * raw_stride, row_bytes, row0, s, dst + uint64_t(x) * dst_stride + uint64_t(rec) * REC, col, col + 1);
    });
    return;
  }
  q.parallel_for(sycl::range<2>(size_t(count), size_t(nrec)), [=](sycl::id<2> id) {
    const int x = int(id[0]), rec = int(id[1]);
    const int c = rec % cg, t = rec / cg, s = t % kst, u = t / kst, cgi = u * cg + c;
    const int64_t row0 = interleave ? (cgi % 2 == 0 ? 8 * (cgi / 2) : n_i / 2 + 8 * (cgi / 2)) : 8 * int64_t(cgi);
    uint8_t* o = dst + uint64_t(x) * dst_stride + uint64_t(rec) * REC;
    for (int i = 0; i < REC; ++i) o[i] = 0;
    build_record<F>(raw + uint64_t(x) * raw_stride, row_bytes, row0, s, o);
  });
}

void repack_dispatch(sycl::queue& q, Format f, const uint8_t* raw, uint64_t raw_stride, uint64_t row_bytes, int64_t k, int64_t n, int cg, bool interleave,
                     uint8_t* dst, uint64_t dst_stride, int count, bool by_n = false) {
  switch (f) {
    case Format::NVFP4: return repack_group<Format::NVFP4>(q, raw, raw_stride, row_bytes, k, n, cg, interleave, dst, dst_stride, count, by_n);
    case Format::Q5_K: return repack_group<Format::Q5_K>(q, raw, raw_stride, row_bytes, k, n, cg, interleave, dst, dst_stride, count, by_n);
    case Format::Q8_0: return repack_group<Format::Q8_0>(q, raw, raw_stride, row_bytes, k, n, cg, interleave, dst, dst_stride, count, by_n);
    case Format::Q4_K: return repack_group<Format::Q4_K>(q, raw, raw_stride, row_bytes, k, n, cg, interleave, dst, dst_stride, count, by_n);
    case Format::Q6_K: return repack_group<Format::Q6_K>(q, raw, raw_stride, row_bytes, k, n, cg, interleave, dst, dst_stride, count, by_n);
    case Format::IQ4_XS: return repack_group<Format::IQ4_XS>(q, raw, raw_stride, row_bytes, k, n, cg, interleave, dst, dst_stride, count, by_n);
  }
}

Format format_for(gguf::Type t, bool gate_up) {
  if (t == gguf::Type::NVFP4) return Format::NVFP4;
  if (t == gguf::Type::Q5_K) return Format::Q5_K;  // gate_up (Inkling's layers 20-23) and down (Qwen's)
  if (gate_up && t == gguf::Type::Q4_K) return Format::Q4_K;
  if (gate_up && t == gguf::Type::IQ4_XS) return Format::IQ4_XS;
  if (!gate_up && t == gguf::Type::Q8_0) return Format::Q8_0;
  if (!gate_up && t == gguf::Type::Q6_K) return Format::Q6_K;
  throw std::runtime_error(std::string("moe: unsupported expert type ") + gguf::type_name(t) + (gate_up ? " for gate_up" : " for down"));
}

uint64_t align(uint64_t x, uint64_t a = 256) { return (x + a - 1) / a * a; }

}  // namespace

struct Scratch {
  int64_t slab = 0, n_used = 0, n_embd = 0, n_ff = 0, rows = 0, max_tiles = 0;
  int32_t* tl = nullptr;
  int32_t* rop = nullptr;
  int32_t* src = nullptr;  // sorted row -> token (the GEMM's gathered A operand)
  sycl::half* a = nullptr;  // sorted activations, width n_embd, act16 layout
  sycl::half* h = nullptr;  // SITU output, width n_ff
  sycl::half* y = nullptr;  // down's outputs [row][n_embd], fp16: the same memory as `a`, dead once gate_up has read it
  uint16_t* iq_tab = nullptr;       // IQ4_XS's byte-pair table (256 words) for the GEMM
  const sycl::half* x16 = nullptr;  // set by ffn for the fused-gather GEMM: the slab's token rows as fp16 (inside `a`)
  int64_t ntok = 0;
  uint64_t bytes = 0;
};

void rebase(sycl::queue&, Layer& L, uint8_t* new_base) {
  L.base = new_base;
  L.gate_up_scale = L.gate_up_scale_offset ? reinterpret_cast<const float*>(new_base + L.gate_up_scale_offset) : nullptr;
  L.down_scale = L.down_scale_offset ? reinterpret_cast<const float*>(new_base + L.down_scale_offset) : nullptr;
  L.slot_of = L.slot_of_offset ? reinterpret_cast<const int32_t*>(new_base + L.slot_of_offset) : nullptr;
}

uint64_t cache_bytes(const Layer& L, int64_t n) { return align(uint64_t(n) * L.gate_up.expert_bytes) + uint64_t(n) * L.down.expert_bytes; }

void set_cache(Layer& L, uint8_t* base, int64_t n) {
  L.cache_base = n > 0 ? base : nullptr;
  L.n_cache = n > 0 ? n : 0;
  L.cache_gu_off = 0;
  L.cache_dn_off = align(uint64_t(n) * L.gate_up.expert_bytes);
}

uint8_t* slot_gate_up(const Layer& L, int64_t s) {
  return s < L.n_hot ? L.base + L.gate_up.offset + uint64_t(s) * L.gate_up.expert_bytes : L.cache_base + L.cache_gu_off + uint64_t(s - L.n_hot) * L.gate_up.expert_bytes;
}

uint8_t* slot_down(const Layer& L, int64_t s) {
  return s < L.n_hot ? L.base + L.down.offset + uint64_t(s) * L.down.expert_bytes : L.cache_base + L.cache_dn_off + uint64_t(s - L.n_hot) * L.down.expert_bytes;
}

namespace {
// `up_raw`, when given, makes gate_up_raw the gate matrix alone (n_ff rows) and up_raw the up matrix (the same shape and format).
Layer upload_impl(sycl::queue& q, const ref::Weight& gate_up_raw, uint64_t gate_up_stride, const ref::Weight* up_raw, uint64_t up_stride,
                  const float* gate_up_scale, const ref::Weight& down_raw, uint64_t down_stride, const float* down_scale, int64_t n_expert,
                  const std::vector<bool>* hot, bool plan_only = false) {
  const bool split = up_raw != nullptr;
  Layer L;
  L.n_expert = n_expert;
  std::vector<int32_t> hot_ids, slot(size_t(n_expert), -1);
  for (int64_t e = 0; e < n_expert; ++e)
    if (!hot || (*hot)[size_t(e)]) {
      slot[size_t(e)] = int32_t(hot_ids.size());
      hot_ids.push_back(int32_t(e));
    }
  const bool all_hot = int64_t(hot_ids.size()) == n_expert;
  const int64_t n_hot = int64_t(hot_ids.size());
  L.n_hot = n_hot;
  L.n_embd = gate_up_raw.k;
  L.n_ff = split ? gate_up_raw.n : gate_up_raw.n / 2;
  if (split && (up_raw->k != gate_up_raw.k || up_raw->n != gate_up_raw.n || up_raw->type != gate_up_raw.type))
    throw std::runtime_error("moe: the up matrix's shape or type differs from the gate's");
  if (down_raw.k != L.n_ff || down_raw.n != L.n_embd) throw std::runtime_error("moe: down's shape does not match gate_up's");
  if (n_hot > kMaxExperts) throw std::runtime_error("moe: more than 256 experts on the card in a layer");
  if (L.n_embd % kStepK || L.n_ff % kStepK) throw std::runtime_error("moe: K must be a multiple of 64");
  L.gate_up = Table{format_for(gate_up_raw.type, true), gate_up_raw.k, 2 * L.n_ff, 2, 0, 0};
  L.down = Table{format_for(down_raw.type, false), down_raw.k, down_raw.n, down_raw.type == gguf::Type::Q8_0 ? 1 : 2, 0, 0};
  auto expert_bytes = [](const Table& t) { return uint64_t(t.n / 8) * uint64_t(t.k / kStepK) * uint64_t(record_bytes(t.format)); };
  L.gate_up.expert_bytes = expert_bytes(L.gate_up);
  L.down.expert_bytes = expert_bytes(L.down);
  uint64_t off = 0;
  L.gate_up.offset = off;
  off = align(off + uint64_t(n_hot) * L.gate_up.expert_bytes);
  L.down.offset = off;
  off = align(off + uint64_t(n_hot) * L.down.expert_bytes);
  if (gate_up_scale) {
    L.gate_up_scale_offset = off;
    off = align(off + uint64_t(n_hot) * 4);
  }
  if (down_scale) {
    L.down_scale_offset = off;
    off = align(off + uint64_t(n_hot) * 4);
  }
  if (!all_hot) {
    L.slot_of_offset = off;
    off = align(off + uint64_t(n_expert) * 4);
  }
  L.bytes = off;
  if (plan_only) return L;  // the tables' layout only: base stays null until rebase() points the layer at a region of the engine's
  uint8_t* base = sycl::malloc_device<uint8_t>(size_t(std::max<uint64_t>(L.bytes, 256)), q);
  if (!base) throw std::runtime_error("moe: out of device memory for a layer's experts");
  rebase(q, L, base);
  auto put_scales = [&](const float* sc, uint64_t at) {
    std::vector<float> v(size_t(n_hot), 0.0f);
    for (int64_t i = 0; i < n_hot; ++i) v[size_t(i)] = sc[hot_ids[size_t(i)]];
    q.memcpy(L.base + at, v.data(), v.size() * 4).wait();
  };
  if (gate_up_scale) put_scales(gate_up_scale, L.gate_up_scale_offset);
  if (down_scale) put_scales(down_scale, L.down_scale_offset);
  if (!all_hot) q.memcpy(L.base + L.slot_of_offset, slot.data(), slot.size() * 4).wait();

  // Staging: a few experts at a time through the card, repacked there.
  // `up`: the second matrix of a split gate_up, staged after the first within each expert's (merged) stride
  auto one = [&](const ref::Weight& raw, uint64_t stride0, const ref::Weight* up, uint64_t up_stride_, const Table& t, bool interleave) {
    constexpr int G = 8;
    const uint64_t stride = up ? 2 * stride0 : stride0;  // the staged expert: gate rows, then up rows, as the merged tensor's
    uint8_t* stage = sycl::malloc_device<uint8_t>(size_t(stride) * G, q);
    if (!stage) throw std::runtime_error("moe: out of device memory for staging");
    for (int64_t e0 = 0; e0 < n_hot; e0 += G) {
      const int cnt = int(std::min<int64_t>(G, n_hot - e0));
      for (int i = 0; i < cnt; ++i) {
        const uint64_t ex = uint64_t(hot_ids[size_t(e0 + i)]);
        q.memcpy(stage + uint64_t(i) * stride, raw.data + ex * stride0, size_t(stride0));
        if (up) q.memcpy(stage + uint64_t(i) * stride + stride0, up->data + ex * up_stride_, size_t(stride0));
      }
      q.wait();
      uint8_t* dst = L.base + t.offset + uint64_t(e0) * t.expert_bytes;
      repack_dispatch(q, t.format, stage, stride, raw.row_bytes, t.k, t.n, t.cg, interleave, dst, t.expert_bytes, cnt);
      q.wait();
    }
    sycl::free(stage, q);
  };
  one(gate_up_raw, gate_up_stride, up_raw, up_stride, L.gate_up, true);
  one(down_raw, down_stride, nullptr, 0, L.down, false);
  q.wait();
  return L;
}

}  // namespace

Layer upload(sycl::queue& q, const ref::Weight& gate_up_raw, uint64_t gate_up_stride, const float* gate_up_scale,
             const ref::Weight& down_raw, uint64_t down_stride, const float* down_scale, int64_t n_expert, const std::vector<bool>* hot) {
  return upload_impl(q, gate_up_raw, gate_up_stride, nullptr, 0, gate_up_scale, down_raw, down_stride, down_scale, n_expert, hot);
}

Layer upload_split(sycl::queue& q, const ref::Weight& gate_raw, uint64_t gate_stride, const ref::Weight& up_raw, uint64_t up_stride,
                   const ref::Weight& down_raw, uint64_t down_stride, int64_t n_expert, const std::vector<bool>* hot) {
  return upload_impl(q, gate_raw, gate_stride, &up_raw, up_stride, nullptr, down_raw, down_stride, nullptr, n_expert, hot);
}

Layer plan_split(sycl::queue& q, const ref::Weight& gate_raw, const ref::Weight& up_raw, const ref::Weight& down_raw, int64_t n_expert,
                 const std::vector<bool>& set) {
  return upload_impl(q, gate_raw, 0, &up_raw, 0, nullptr, down_raw, 0, nullptr, n_expert, &set, true);
}

struct ColdStager::Impl {
  sycl::queue q;
  rt::CopyEngine& ce;
  int G, R;
  size_t gu_bytes, slot_bytes;
  std::vector<uint8_t*> host, dev;
  std::vector<sycl::event> rep;
  std::vector<int> fence;
  int next = 0;
  Impl(sycl::queue& main_q, rt::CopyEngine& c, int g, int r, size_t gu, size_t dn)
      : q(main_q.get_context(), main_q.get_device(), sycl::property_list{sycl::property::queue::in_order{}}),
        ce(c),
        G(g),
        R(r),
        gu_bytes(align(gu * size_t(g))),
        slot_bytes(align(gu * size_t(g)) + align(dn * size_t(g))),
        host(size_t(r)),
        dev(size_t(r)),
        rep(size_t(r)),
        fence(size_t(r), -1) {
    for (int i = 0; i < R; ++i) {
      host[size_t(i)] = sycl::malloc_host<uint8_t>(slot_bytes, q);
      dev[size_t(i)] = sycl::malloc_device<uint8_t>(slot_bytes, q);
      if (!host[size_t(i)] || !dev[size_t(i)]) throw std::runtime_error("moe: out of memory for the cold stager's ring");
    }
  }
  ~Impl() {
    q.wait();
    for (int i = 0; i < R; ++i) sycl::free(host[size_t(i)], q), sycl::free(dev[size_t(i)], q);
  }
};

ColdStager::ColdStager(sycl::queue& q, rt::CopyEngine& ce, size_t max_gu_stride, size_t max_down_stride, int group, int ring)
    : p_(std::make_unique<Impl>(q, ce, group, ring, max_gu_stride, max_down_stride)) {}
ColdStager::~ColdStager() = default;
uint64_t ColdStager::ring_bytes() const { return uint64_t(p_->slot_bytes) * uint64_t(p_->R); }

sycl::event ColdStager::stage(const Layer& L, uint8_t* dst, const ref::Weight& gate_raw, const ref::Weight& down_raw, uint64_t gate_stride,
                              uint64_t down_stride, const std::vector<ExpertSrc>& src, const int32_t* slot_of_pinned, sycl::event region_free) {
  Impl& m = *p_;
  region_free.wait();
  static const int skip = env_int("EKLOW_STAGER_SKIP", 0);  // timing only: 1 no host copy, 2 no repack, 4 no DMA
  static const bool byn = env_int("EKLOW_STAGER_BYN", 1) != 0;
  if (L.slot_of_offset) m.ce.copy(dst + L.slot_of_offset, slot_of_pinned, size_t(L.n_expert) * 4);
  const uint64_t gu_stride = 2 * gate_stride;
  const int64_t n = int64_t(src.size());
  sycl::event last;
  int g = 0;
  for (int64_t e0 = 0; e0 < n; e0 += m.G, ++g) {
    const int s = g % m.R, cnt = int(std::min<int64_t>(m.G, n - e0));
    m.rep[size_t(s)].wait();                                     // the device slot's last repack
    if (m.fence[size_t(s)] >= 0) m.ce.wait(m.fence[size_t(s)]);  // and the host slot's last copy
    uint8_t* h = m.host[size_t(s)];
    uint8_t* d = m.dev[size_t(s)];
    auto task = [&](int lo, int hi) {
      for (int i = lo; i < hi; ++i) {
        const ExpertSrc& x = src[size_t(e0 + i)];
        std::memcpy(h + uint64_t(i) * gu_stride, x.gate, gate_stride);
        std::memcpy(h + uint64_t(i) * gu_stride + gate_stride, x.up, gate_stride);
        std::memcpy(h + m.gu_bytes + uint64_t(i) * down_stride, x.down, down_stride);
      }
    };
    if (!(skip & 1)) {
    const int nt = std::min(cnt, 4);
    std::vector<std::thread> th;
    for (int t = 1; t < nt; ++t) th.emplace_back(task, cnt * t / nt, cnt * (t + 1) / nt);
    task(0, cnt / nt);
    for (auto& t : th) t.join();
    }
    if (!(skip & 4)) {
      m.ce.copy(d, h, size_t(cnt) * gu_stride);
      m.ce.copy(d + m.gu_bytes, h + m.gu_bytes, size_t(cnt) * down_stride);
    }
    const int f = m.ce.fence();
    m.fence[size_t(s)] = f;
    m.q.ext_oneapi_submit_barrier({m.ce.event(f)});
    if (!(skip & 2)) {
    repack_dispatch(m.q, L.gate_up.format, d, gu_stride, gate_raw.row_bytes, L.gate_up.k, L.gate_up.n, L.gate_up.cg, true,
                    dst + L.gate_up.offset + uint64_t(e0) * L.gate_up.expert_bytes, L.gate_up.expert_bytes, cnt, byn);
    repack_dispatch(m.q, L.down.format, d + m.gu_bytes, down_stride, down_raw.row_bytes, L.down.k, L.down.n, L.down.cg, false,
                    dst + L.down.offset + uint64_t(e0) * L.down.expert_bytes, L.down.expert_bytes, cnt, byn);
    }
    last = m.rep[size_t(s)] = m.q.ext_oneapi_submit_barrier();
  }
  if (n == 0) {
    const int f = m.ce.fence();
    last = m.q.ext_oneapi_submit_barrier({m.ce.event(f)});
  }
  return last;
}

sycl::event ColdStager::stage_one(const Layer& L, uint8_t* gu_dst, uint8_t* dn_dst, const ref::Weight& gate_raw, const ref::Weight& down_raw, uint64_t gate_stride,
                                  uint64_t down_stride, const ExpertSrc& x) {
  Impl& m = *p_;
  static const bool byn = env_int("EKLOW_STAGER_BYN", 1) != 0;
  const int s = m.next++ % m.R;
  m.rep[size_t(s)].wait();
  if (m.fence[size_t(s)] >= 0) m.ce.wait(m.fence[size_t(s)]);
  uint8_t* h = m.host[size_t(s)];
  uint8_t* d = m.dev[size_t(s)];
  const uint64_t gu_stride = 2 * gate_stride;
  std::memcpy(h, x.gate, gate_stride);
  std::memcpy(h + gate_stride, x.up, gate_stride);
  std::memcpy(h + m.gu_bytes, x.down, down_stride);
  m.ce.copy(d, h, size_t(gu_stride));
  m.ce.copy(d + m.gu_bytes, h + m.gu_bytes, size_t(down_stride));
  const int f = m.ce.fence();
  m.fence[size_t(s)] = f;
  m.q.ext_oneapi_submit_barrier({m.ce.event(f)});
  repack_dispatch(m.q, L.gate_up.format, d, gu_stride, gate_raw.row_bytes, L.gate_up.k, L.gate_up.n, L.gate_up.cg, true, gu_dst, L.gate_up.expert_bytes, 1, byn);
  repack_dispatch(m.q, L.down.format, d + m.gu_bytes, down_stride, down_raw.row_bytes, L.down.k, L.down.n, L.down.cg, false, dn_dst, L.down.expert_bytes, 1, byn);
  return m.rep[size_t(s)] = m.q.ext_oneapi_submit_barrier();
}

uint64_t expert_card_bytes(gguf::Type gate_up, gguf::Type down, int64_t n_embd, int64_t n_ff) {
  auto bytes = [](Format f, int64_t k, int64_t n) { return uint64_t(n / 8) * uint64_t(k / kStepK) * uint64_t(record_bytes(f)); };
  return bytes(format_for(gate_up, true), n_embd, 2 * n_ff) + bytes(format_for(down, false), n_ff, n_embd);
}

void free_layer(sycl::queue& q, Layer& L) {
  q.wait();
  if (L.base) sycl::free(L.base, q);
  L = Layer{};
}

int64_t scratch_slab() { return env_int("EKLOW_MOE_SLAB", kSlabTokens); }

Scratch* reserve(sycl::queue& q, int64_t max_tokens, int64_t n_used, int64_t n_embd, int64_t n_ff) {
  auto* s = new Scratch;
  s->slab = std::min<int64_t>(std::max<int64_t>(max_tokens, 1), scratch_slab());
  s->n_used = n_used;
  s->n_embd = n_embd;
  s->n_ff = n_ff;
  const int64_t P = s->slab * n_used;
  s->rows = P + 8 * std::min<int64_t>(kExperts * 2, P) + 128;  // segments padded to 8 rows, and the last tile's slack
  s->max_tiles = P / kGemvRows + kExperts * 2 + 1;
  auto dev = [&](size_t bytes) {
    void* p = sycl::malloc_device(bytes, q);
    if (!p) throw std::runtime_error("moe: out of device memory for the scratch");
    s->bytes += bytes;
    return p;
  };
  s->tl = static_cast<int32_t*>(dev(size_t(4 + 4 * s->max_tiles) * 4));
  s->rop = static_cast<int32_t*>(dev(size_t(P) * 4));
  s->src = static_cast<int32_t*>(dev(size_t(s->rows) * 4));
  s->iq_tab = static_cast<uint16_t*>(dev(512));
  {
    uint16_t t[256];
    for (int b = 0; b < 256; ++b) t[b] = uint16_t(uint8_t(xmx::fmt::kIq4Values[b & 15]) | (uint16_t(uint8_t(xmx::fmt::kIq4Values[b >> 4])) << 8));
    q.memcpy(s->iq_tab, t, 512).wait();
  }
  // a and h in one block, which lendable() hands out whole
  s->a = static_cast<sycl::half*>(dev(size_t(s->rows * n_embd + s->rows * n_ff) * 2));
  s->h = s->a + s->rows * n_embd;
  s->y = s->a;  // (DECISIONS 2026-11-24, "Inkling speed, second round")
  return s;
}

void free_scratch(sycl::queue& q, Scratch* s) {
  if (!s) return;
  q.wait();
  sycl::free(s->tl, q);
  sycl::free(s->rop, q);
  sycl::free(s->src, q);
  sycl::free(s->iq_tab, q);
  sycl::free(s->a, q);
  delete s;
}

std::pair<void*, size_t> lendable(const Scratch& s) { return {s.a, size_t(s.rows * (s.n_embd + s.n_ff)) * 2}; }

uint64_t scratch_bytes(const Scratch& s) { return s.bytes; }

namespace {

template <Format F, int CG, int S, bool SA>
void gemv_gu_s(sycl::queue& q, const Layer& L, Scratch& s, int64_t max_tiles, float beta, float lb) {
  const Table& t = L.gate_up;
  const int64_t units = t.n / 8 / CG;
  Gemv<F, true, S, CG, SA> k{s.a, L.base + t.offset, t.expert_bytes, s.tl, L.gate_up_scale, s.h, nullptr, int32_t(t.k / kStepK), int32_t(t.n), int32_t(L.n_ff), beta, lb, L.n_cache ? L.cache_base + L.cache_gu_off : nullptr, L.n_cache ? int32_t(L.n_hot) : 0x7fffffff};
  q.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(max_tiles) * S, size_t(units)), sycl::range<2>(S, 1)), k);
}

template <Format F, int CG, int S, bool SA>
void gemv_down_s(sycl::queue& q, const Layer& L, Scratch& s, int64_t max_tiles) {
  const Table& t = L.down;
  const int64_t units = t.n / 8 / CG;
  Gemv<F, false, S, CG, SA> k{s.h, L.base + t.offset, t.expert_bytes, s.tl, L.down_scale, nullptr, s.y, int32_t(t.k / kStepK), int32_t(t.n), 0, 0, 0, L.n_cache ? L.cache_base + L.cache_dn_off : nullptr, L.n_cache ? int32_t(L.n_hot) : 0x7fffffff};
  q.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(max_tiles) * S, size_t(units)), sycl::range<2>(S, 1)), k);
}

// K splits of the GEMVs (threads a work-group): gate_up's K is 36 steps (Inkling) / 32 (Qwen), down's 18 / 8 (Q8_0's records are bigger: 3 threads and
// one column group each). NVFP4 runs scale-after (Gemv::compute); the others dequantize with their scales first. EKLOW_MOE_GU_S / EKLOW_MOE_DOWN_S
// (a test of more threads a unit: each thread's chain of record steps is the kernel's latency) pick the split where it divides K.
inline int env_split(const char* name, int dflt) {
  const char* e = std::getenv(name);
  return e ? std::atoi(e) : dflt;
}
template <Format F, int CG>
void gemv_gu(sycl::queue& q, const Layer& L, Scratch& s, int64_t max_tiles, float beta, float lb) {
  static const int want = env_split("EKLOW_MOE_GU_S", 4);
  const int kst = int(L.gate_up.k / kStepK);
  if (want == 16 && kst % 16 == 0) return gemv_gu_s<F, CG, 16, F == Format::NVFP4>(q, L, s, max_tiles, beta, lb);
  if (want == 8 && kst % 8 == 0) return gemv_gu_s<F, CG, 8, F == Format::NVFP4>(q, L, s, max_tiles, beta, lb);
  gemv_gu_s<F, CG, 4, F == Format::NVFP4>(q, L, s, max_tiles, beta, lb);
}

// down's K is 18 steps for Inkling (3 threads) and 8 for Qwen (4).
template <Format F, int CG>
void gemv_down(sycl::queue& q, const Layer& L, Scratch& s, int64_t max_tiles) {
  static const int want = env_split("EKLOW_MOE_DOWN_S", 4);
  const int kst = int(L.down.k / kStepK);
  if constexpr (F == Format::NVFP4 || F == Format::Q8_0) {
    gemv_down_s<F, CG, 3, F == Format::NVFP4>(q, L, s, max_tiles);
  } else {
    if (want == 8 && kst % 8 == 0) return gemv_down_s<F, CG, 8, false>(q, L, s, max_tiles);
    if (want == 2 && kst % 2 == 0) return gemv_down_s<F, CG, 2, false>(q, L, s, max_tiles);
    gemv_down_s<F, CG, 4, false>(q, L, s, max_tiles);
  }
}

// The formats of a layer's tables, to the kernels.
void run_gemv_gu(sycl::queue& q, const Layer& L, Scratch& s, int64_t tiles, float beta, float lb) {
  switch (L.gate_up.format) {
    case Format::NVFP4: return gemv_gu<Format::NVFP4, 2>(q, L, s, tiles, beta, lb);
    case Format::Q5_K: return gemv_gu<Format::Q5_K, 2>(q, L, s, tiles, beta, lb);
    case Format::Q4_K: return gemv_gu<Format::Q4_K, 2>(q, L, s, tiles, beta, lb);
    case Format::IQ4_XS: return gemv_gu<Format::IQ4_XS, 2>(q, L, s, tiles, beta, lb);
    default: throw std::runtime_error("moe: gate_up format");
  }
}
void run_gemv_down(sycl::queue& q, const Layer& L, Scratch& s, int64_t tiles) {
  switch (L.down.format) {
    case Format::NVFP4: return gemv_down<Format::NVFP4, 2>(q, L, s, tiles);
    case Format::Q8_0: return gemv_down<Format::Q8_0, 1>(q, L, s, tiles);
    case Format::Q5_K: return gemv_down<Format::Q5_K, 2>(q, L, s, tiles);
    case Format::Q6_K: return gemv_down<Format::Q6_K, 2>(q, L, s, tiles);
    default: throw std::runtime_error("moe: down format");
  }
}

template <Format F, int CG, int WM, int KS, bool PF>
void gemm_gu(sycl::queue& q, const Layer& L, Scratch& s, int64_t tbase, int64_t max_tiles, float beta, float lb) {
  const Table& t = L.gate_up;
  constexpr int WN = 4;
  Gemm<F, true, WM, WN, CG, KS, PF> k{s.a, L.base + t.offset, t.expert_bytes, s.tl, L.gate_up_scale, s.h, nullptr, int32_t(t.k / kStepK), int32_t(t.n), int32_t(L.n_ff), beta, lb, s.x16, s.x16 ? s.src : nullptr, int32_t(s.ntok), s.iq_tab, int32_t(tbase), int32_t(max_tiles), L.n_cache ? L.cache_base + L.cache_gu_off : nullptr, L.n_cache ? int32_t(L.n_hot) : 0x7fffffff};
  q.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(max_tiles) * WM, size_t(t.n / 8 / 4 / WN) * WN), sycl::range<2>(WM, WN)), k);
}

template <Format F, int CG, int WM, int KS, bool PF>
void gemm_down(sycl::queue& q, const Layer& L, Scratch& s, int64_t tbase, int64_t max_tiles) {
  const Table& t = L.down;
  constexpr int WN = 4;
  Gemm<F, false, WM, WN, CG, KS, PF> k{s.h, L.base + t.offset, t.expert_bytes, s.tl, L.down_scale, nullptr, s.y, int32_t(t.k / kStepK), int32_t(t.n), 0, 0, 0, nullptr, nullptr, 0, s.iq_tab, int32_t(tbase), int32_t(max_tiles), L.n_cache ? L.cache_base + L.cache_dn_off : nullptr, L.n_cache ? int32_t(L.n_hot) : 0x7fffffff};
  q.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(max_tiles) * WM, size_t(t.n / 8 / 4 / WN) * WN), sycl::range<2>(WM, WN)), k);
}

}  // namespace

namespace {

// EKLOW_MOE_PROFILE=1: every stage of ffn waits and is timed; profile_print() reports the sums.
double g_prof[6] = {};
double g_dev[6] = {};  // the card's time of each stage (queue with profiling), ms
double g_flops[4] = {};  // useful gate_up, useful down, tile-padded gate_up, tile-padded down (FLOP)
double g_tiles = 0;
const char* const kProfNames[6] = {"group", "gather", "gate_up", "down", "combine", "calls"};

// One stage of ffn, timed when profiling: by the host's clock around waits, and, on a queue with profiling enabled, by the card's
// own timestamps of barriers on either side (g_dev; the stages' waits and launch gaps are not in it).
template <class F>
void prof_stage(sycl::queue& q, bool prof, int i, F&& f) {
  if (!prof) return f();
  q.wait();
  const bool dev = q.has_property<sycl::property::queue::enable_profiling>();
  sycl::event b0;
  if (dev) b0 = q.ext_oneapi_submit_barrier();
  const auto t0 = std::chrono::steady_clock::now();
  f();
  sycl::event b1;
  if (dev) b1 = q.ext_oneapi_submit_barrier();
  q.wait();
  g_prof[i] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (dev) g_dev[i] += double(b1.get_profiling_info<sycl::info::event_profiling::command_end>() - b0.get_profiling_info<sycl::info::event_profiling::command_end>()) * 1e-6;
}

template <int WM, int KS, bool PF>
void gemms(sycl::queue& q, const Layer& L, Scratch& s, int which, int64_t tbase, int64_t tiles, float beta, float lb, bool prof) {
  auto stage = [&](int i, auto&& f) { prof_stage(q, prof, i, f); };
  if (which == 0) stage(2, [&] {
    switch (L.gate_up.format) {
      case Format::NVFP4: return gemm_gu<Format::NVFP4, 2, WM, KS, PF>(q, L, s, tbase, tiles, beta, lb);
      case Format::Q5_K: return gemm_gu<Format::Q5_K, 2, WM, KS, PF>(q, L, s, tbase, tiles, beta, lb);
      case Format::Q4_K: return gemm_gu<Format::Q4_K, 2, WM, KS, PF>(q, L, s, tbase, tiles, beta, lb);
      case Format::IQ4_XS: return gemm_gu<Format::IQ4_XS, 2, WM, KS, PF>(q, L, s, tbase, tiles, beta, lb);
      default: throw std::runtime_error("moe: gate_up format");
    }
  });
  if (which == 1) stage(3, [&] {
    switch (L.down.format) {
      case Format::NVFP4: return gemm_down<Format::NVFP4, 2, WM, KS, PF>(q, L, s, tbase, tiles);
      case Format::Q8_0: return gemm_down<Format::Q8_0, 1, WM, KS, PF>(q, L, s, tbase, tiles);
      case Format::Q5_K: return gemm_down<Format::Q5_K, 2, WM, KS, PF>(q, L, s, tbase, tiles);
      case Format::Q6_K: return gemm_down<Format::Q6_K, 2, WM, KS, PF>(q, L, s, tbase, tiles);
      default: throw std::runtime_error("moe: down format");
    }
  });
}

}  // namespace

void profile_print(bool print) {
  for (int i = 0; print && i < 6; ++i) std::printf("    %-8s %9.3f ms\n", kProfNames[i], i == 5 ? g_prof[i] : g_prof[i] / std::max(1.0, g_prof[5]));
  if (print && g_prof[5] > 0 && g_prof[2] > 0)
    std::printf("    gate_up %.1f TFLOPS (%.1f over the tiles' padded rows), down %.1f (%.1f), %.0f tiles a call\n", g_flops[0] / g_prof[2] / 1e9, g_flops[2] / g_prof[2] / 1e9,
                g_flops[1] / g_prof[3] / 1e9, g_flops[3] / g_prof[3] / 1e9, g_tiles / g_prof[5]);
  if (print && g_dev[2] > 0)
    std::printf("    on the card (timestamps): group %.3f gather %.3f gate_up %.3f down %.3f combine %.3f ms a call; gate_up %.1f TFLOPS (%.1f padded), down %.1f (%.1f)\n", g_dev[0] / g_prof[5], g_dev[1] / g_prof[5],
                g_dev[2] / g_prof[5], g_dev[3] / g_prof[5], g_dev[4] / g_prof[5], g_flops[0] / g_dev[2] / 1e9, g_flops[2] / g_dev[2] / 1e9, g_flops[1] / g_dev[3] / 1e9, g_flops[3] / g_dev[3] / 1e9);
  for (double& v : g_dev) v = 0;
  for (double& v : g_flops) v = 0;
  g_tiles = 0;
  for (double& v : g_prof) v = 0;
}

void ffn(sycl::queue& q, const Layer& L, const float* x, int64_t n_tok, const int32_t* ids, const float* w, int64_t n_used,
         float situ_beta, float situ_linear_beta, Scratch& s, float* out, const float* cold_rows) {
  if (n_used != s.n_used || L.n_embd != s.n_embd || L.n_ff != s.n_ff) throw std::runtime_error("moe: scratch shape differs from the layer's");
  // Tokens above which the GEMM beats the GEMVs (measured on layers 6 and 20, DECISIONS 2026-11-24, "Inkling M2: the experts")
  const int64_t gemm_min = env_int("EKLOW_MOE_GEMM_MIN", L.gate_up.format == Format::NVFP4 ? 448 : 256);
  const int wm = int(env_int("EKLOW_MOE_WM", kGemmWM));  // test hook: the row tile of the GEMM (1, 2, 4 or 8 x 16 rows)
  const bool prof = env_int("EKLOW_MOE_PROFILE", 0) != 0;
  auto stage = [&](int i, auto&& f) { prof_stage(q, prof, i, f); };
  for (int64_t t0 = 0; t0 < n_tok; t0 += s.slab) {
    const int64_t tc = std::min(s.slab, n_tok - t0), P = tc * n_used;
    const bool use_gemm = tc > gemm_min;
    const bool fuse = use_gemm && P > kExperts && env_int("EKLOW_MOE_FUSE", 1) != 0;  // the GEMM gathers its A rows itself
    const bool classes = use_gemm && P > kExperts && wm == 8 && env_int("EKLOW_MOE_TAILS", 0) != 0;  // tails of up to 64 rows as tiles of 64
    int64_t n_big = 0, n_tail = 0;
    const int T = use_gemm ? 16 * wm : kGemvRows;
    // at most one partial tile an expert on the card; the work-groups past the list repeat its last tile
    int64_t tiles = std::max<int64_t>(1, std::min<int64_t>(P, (P + T - 1) / T + L.n_hot + L.n_cache));
    stage(0, [&] {
      if (P <= kExperts) group_few(q, ids + t0 * n_used, L.slot_of, P, T, s.tl, s.rop);
      else group(q, ids + t0 * n_used, L.slot_of, P, L.n_hot + L.n_cache, T, s.tl, s.rop, fuse ? s.src : nullptr, int(n_used), classes);
    });
    // The GEMM's grid is the exact tile count, read back (a wait on the queue a call): work-groups past the list would
    // repeat a tile (Gemm), 20% of the hot experts' work at 4,096 tokens and more of the cold set's, whose bound counts
    // every pair (prefill 1,035 -> 902 tok/s without the read).
    if (use_gemm) {
      int32_t hdr[4] = {};
      q.memcpy(hdr, s.tl, 16).wait();
      const int32_t nt = hdr[0];
      n_big = classes ? hdr[2] : nt;
      n_tail = classes ? hdr[3] : 0;
      tiles = std::max<int64_t>(1, nt);
      if (prof) {
        g_tiles += double(tiles);
        g_flops[0] += 2.0 * double(P) * double(L.gate_up.k) * double(L.gate_up.n);
        g_flops[1] += 2.0 * double(P) * double(L.down.k) * double(L.down.n);
        const double padded = classes ? double(n_big) * T + double(n_tail) * T / 2 : double(tiles) * T;
        g_flops[2] += 2.0 * padded * double(L.gate_up.k) * double(L.gate_up.n);
        g_flops[3] += 2.0 * padded * double(L.down.k) * double(L.down.n);
      }
    }
    if (fuse) {
      stage(1, [&] { q.parallel_for(sycl::range<2>(size_t(tc), size_t(L.n_embd / 128)), CastRows{x + t0 * L.n_embd, s.a, int32_t(L.n_embd)}); });
      s.x16 = s.a;
      s.ntok = tc;
    } else stage(1, [&] {
      q.parallel_for(sycl::range<2>(size_t(P), size_t(L.n_embd / 64)), Gather{x + t0 * L.n_embd, s.rop, s.a, int32_t(n_used), int32_t(L.n_embd)});
    });
    if (!use_gemm) {
      stage(2, [&] { run_gemv_gu(q, L, s, tiles, situ_beta, situ_linear_beta); });
      stage(3, [&] { run_gemv_down(q, L, s, tiles); });
    } else {
      // both gate_up runs before either down run: down's output overwrites the fp16 token rows the gate_up tiles gather from
      for (int which = 0; which < 2; ++which) {
        if (classes) {  // the tiles of more than 64 rows, then the tails as tiles of 64 rows
          if (n_big > 0) gemms<8, 2, true>(q, L, s, which, 0, n_big, situ_beta, situ_linear_beta, prof);
          if (n_tail > 0) gemms<4, 2, true>(q, L, s, which, n_big, n_tail, situ_beta, situ_linear_beta, prof);
        } else {
          switch (wm) {
            case 1: gemms<1, 2, true>(q, L, s, which, 0, tiles, situ_beta, situ_linear_beta, prof); break;
            case 2: gemms<2, 2, true>(q, L, s, which, 0, tiles, situ_beta, situ_linear_beta, prof); break;
            case 4: gemms<4, 2, true>(q, L, s, which, 0, tiles, situ_beta, situ_linear_beta, prof); break;
            default: gemms<8, 2, true>(q, L, s, which, 0, tiles, situ_beta, situ_linear_beta, prof);
          }
        }
      }
    }
    s.x16 = nullptr;
    stage(4, [&] {
      q.parallel_for(sycl::range<2>(size_t(tc), size_t(L.n_embd / 128)), Combine{s.y, w + t0 * n_used, s.rop, out + t0 * L.n_embd, cold_rows ? cold_rows + t0 * L.n_embd : nullptr, int32_t(n_used), int32_t(L.n_embd)});
    });
  }
  g_prof[5] += 1;
}

}  // namespace eklow::moe
