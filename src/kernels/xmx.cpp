#include "kernels/xmx.hpp"
#include "kernels/xmx_fmt.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <stdexcept>

namespace eklow::xmx {

std::vector<sycl::event>* g_event_log = nullptr;

namespace esimd = sycl::ext::intel::esimd;
namespace xmxd = sycl::ext::intel::esimd::xmx;
using xmxd::dpas_argument_type;

namespace {

constexpr int kTileBytes = 128;   // weight tile: 32 K x 8 N nibbles
constexpr int kATileBytes = 256;  // activation tile: 8 rows x 32 K bytes

// Tiles of one 8-column group run contiguously along K, so a decode thread's consecutive blocks are adjacent.
inline int64_t tile_at(int64_t b, int64_t g, int64_t kb) { return g * kb + b; }

// The GLU of one gate and up value: gelu_tanh(gate) * up (GeGLU), or silu(gate) * up (SwiGLU, Qwen).
inline float glu_value(float g, float u, bool silu) {
  if (silu) return g / (1.0f + sycl::exp(-g)) * u;
  return 0.5f * g * (1.0f + sycl::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
}

}  // namespace

uint64_t weight_tile_bytes(int64_t k, int64_t n) { return uint64_t(n / 8 * (k / 32) * kTileBytes); }
uint64_t weight_scale_bytes(int64_t k, int64_t n) { return uint64_t(n / 8 * (k / 32) * 8 * sizeof(sycl::half)); }

void repack_q4_0_into(sycl::queue& q, const ref::Weight& raw, bool interleave, const Weight& w) {
  if (raw.type != gguf::Type::Q4_0) throw std::runtime_error("xmx: repack_q4_0 needs a Q4_0 matrix");
  if (raw.k % 32 || raw.n % 8) throw std::runtime_error("xmx: Q4_0 matrix shape not a multiple of 32 x 8");
  if (interleave && raw.n % 16) throw std::runtime_error("xmx: interleaved halves not a multiple of 8 rows");
  if (w.k != raw.k || w.n != raw.n || !w.tiles || !w.scales) throw std::runtime_error("xmx: repack target does not match the matrix");
  const int64_t half_rows = raw.n / 2;
  const int64_t kb = raw.k / 32, ng = raw.n / 8;
  const uint8_t* src = raw.data;
  const uint64_t row_bytes = raw.row_bytes;
  uint8_t* tiles = w.tiles;
  sycl::half* scales = w.scales;
  // One work-item per tile: the eight columns' blocks in, one 128-byte tile and its eight scales out.
  q.parallel_for(sycl::range<2>(size_t(ng), size_t(kb)), [=](sycl::id<2> id) {
    const int64_t g = int64_t(id[0]), b = int64_t(id[1]);
    uint32_t words[32] = {};
    uint16_t sc[8];
    for (int n = 0; n < 8; ++n) {
      const int64_t row = interleave ? (g % 2) * half_rows + (g / 2) * 8 + n : g * 8 + n;
      const uint8_t* blk = src + uint64_t(row) * row_bytes + uint64_t(b) * 18;
      sc[n] = uint16_t(blk[0] | blk[1] << 8);
      // Tile word (k / 8) * 8 + n holds the eight nibbles k = 8 kg .. 8 kg + 7 of column n, low nibble first: kg 0 and 1
      // are the low nibbles of the block's bytes 0..7 and 8..15, kg 2 and 3 their high nibbles; the s4 form flips bit 3.
      uint64_t lo8, hi8;
      __builtin_memcpy(&lo8, blk + 2, 8);
      __builtin_memcpy(&hi8, blk + 10, 8);
      auto low_nibbles = [](uint64_t x) {
        x &= 0x0F0F0F0F0F0F0F0FULL;
        x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
        x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
        return uint32_t((x | (x >> 16)) & 0xFFFFFFFFULL) ^ 0x88888888u;
      };
      words[n] = low_nibbles(lo8);
      words[8 + n] = low_nibbles(hi8);
      words[16 + n] = low_nibbles(lo8 >> 4);
      words[24 + n] = low_nibbles(hi8 >> 4);
    }
    // Whole 16-byte stores: a tile is 128 bytes and its eight scales 16.
    auto* dst = reinterpret_cast<sycl::uint4*>(tiles + tile_at(b, g, kb) * kTileBytes);
    for (int i = 0; i < 8; ++i) dst[i] = sycl::uint4(words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
    auto* sdst = reinterpret_cast<sycl::uint4*>(scales + tile_at(b, g, kb) * 8);
    *sdst = sycl::uint4(sc[0] | uint32_t(sc[1]) << 16, sc[2] | uint32_t(sc[3]) << 16, sc[4] | uint32_t(sc[5]) << 16, sc[6] | uint32_t(sc[7]) << 16);
  });
}

Weight repack_q4_0(sycl::queue& q, const ref::Weight& raw, bool interleave) {
  Weight w{raw.k, raw.n, nullptr, nullptr};
  w.tiles = sycl::malloc_device<uint8_t>(size_t(weight_tile_bytes(raw.k, raw.n)), q);
  w.scales = sycl::malloc_device<sycl::half>(size_t(weight_scale_bytes(raw.k, raw.n) / sizeof(sycl::half)), q);
  if (!w.tiles || !w.scales) throw std::runtime_error("xmx: out of device memory repacking weights");
  repack_q4_0_into(q, raw, interleave, w);
  q.wait();
  return w;
}

namespace {

constexpr int64_t tile_bytes(WeightFormat f) {
  return fmt::is_new_format(f) ? fmt::geo(f).tile_bytes : f == WeightFormat::Q4_0 ? kTileBytes : f == WeightFormat::Q8_0 ? 256 : 512;
}

// The B-operand index of element (k, n) of a 16-K half: (k/2)*16 + n*2 + k%2.
inline int64_t vnni(int64_t k, int64_t n) { return (k / 2) * 16 + n * 2 + k % 2; }

}  // namespace

Weight repack(sycl::queue& q, const ref::Weight& raw) {
  if (raw.type == gguf::Type::Q4_0) return repack_q4_0(q, raw);
  if (raw.k % 32 || raw.n % 8) throw std::runtime_error("xmx: matrix shape not a multiple of 32 x 8");
  const bool q8 = raw.type == gguf::Type::Q8_0;
  if (!q8 && raw.type != gguf::Type::F16 && raw.type != gguf::Type::BF16 && raw.type != gguf::Type::F32)
    throw std::runtime_error("xmx: no repack for this weight type");
  Weight w{raw.k, raw.n, nullptr, nullptr, q8 ? WeightFormat::Q8_0 : WeightFormat::F16};
  const int64_t kb = raw.k / 32, ng = raw.n / 8;
  w.tiles = sycl::malloc_device<uint8_t>(size_t(ng * kb * tile_bytes(w.format)), q);
  if (q8) w.scales = sycl::malloc_device<sycl::half>(size_t(ng * kb * 8), q);
  if (!w.tiles || (q8 && !w.scales)) throw std::runtime_error("xmx: out of device memory repacking weights");
  const uint8_t* src = raw.data;
  const uint64_t row_bytes = raw.row_bytes;
  const gguf::Type type = raw.type;
  uint8_t* tiles = w.tiles;
  sycl::half* scales = w.scales;
  // One work-item per (tile, column): its 32 K of one column.
  q.parallel_for(sycl::range<3>(size_t(ng), size_t(kb), 8), [=](sycl::id<3> id) {
    const int64_t g = int64_t(id[0]), b = int64_t(id[1]), n = int64_t(id[2]);
    const uint8_t* row = src + uint64_t(g * 8 + n) * row_bytes;
    if (q8) {
      // A Q8_0 block: the fp16 scale, then 32 int8.
      const uint8_t* blk = row + uint64_t(b) * 34;
      int8_t* t = reinterpret_cast<int8_t*>(tiles + tile_at(b, g, kb) * 256);
      for (int k = 0; k < 32; ++k) t[(k / 16) * 128 + vnni(k % 16, n)] = int8_t(blk[2 + k]);
      scales[tile_at(b, g, kb) * 8 + n] = sycl::bit_cast<sycl::half>(uint16_t(blk[0] | blk[1] << 8));
      return;
    }
    sycl::half* t = reinterpret_cast<sycl::half*>(tiles + tile_at(b, g, kb) * 512);
    for (int k = 0; k < 32; ++k) {
      const int64_t i = b * 32 + k;
      float v;
      if (type == gguf::Type::F32) {
        uint32_t u;
        __builtin_memcpy(&u, row + i * 4, 4);
        v = sycl::bit_cast<float>(u);
      } else {
        const uint16_t u = uint16_t(row[i * 2] | row[i * 2 + 1] << 8);
        v = type == gguf::Type::F16 ? float(sycl::bit_cast<sycl::half>(u)) : sycl::bit_cast<float>(uint32_t(u) << 16);
      }
      t[(k / 16) * 128 + vnni(k % 16, n)] = sycl::half(v);
    }
  });
  q.wait();
  return w;
}

Weight rows_of(const Weight& w, int64_t n0, int64_t n) {
  if (n0 % 8 || n % 8 || n0 + n > w.n) throw std::runtime_error("xmx: rows_of outside the matrix");
  const int64_t kb = w.k / 32;
  Weight v = w;
  v.n = n;
  v.tiles = w.tiles + (n0 / 8) * kb * tile_bytes(w.format);
  if (w.scales && fmt::is_new_format(w.format)) {
    const fmt::Geo g = fmt::geo(w.format);
    v.scales = reinterpret_cast<sycl::half*>(reinterpret_cast<uint8_t*>(w.scales) + (n0 / 8) * (kb / g.rec_tiles) * g.rec_bytes);
  } else if (w.scales) {
    v.scales = w.scales + (n0 / 8) * kb * 8;
  }
  return v;
}

void free_weight(sycl::queue& q, Weight& w) {
  if (w.tiles) sycl::free(w.tiles, q);
  if (w.scales) sycl::free(w.scales, q);
  w.tiles = nullptr;
  w.scales = nullptr;
}

Activations alloc_activations(sycl::queue& q, int64_t max_m, int64_t k) {
  if (k % 32) throw std::runtime_error("xmx: activation width not a multiple of 32");
  Activations a;
  a.k = k;
  a.capacity = (max_m + 255) / 256 * 256 * k;
  a.q = sycl::malloc_device<int8_t>(size_t(a.capacity), q);
  a.s = sycl::malloc_device<float>(size_t(a.capacity / 32), q);
  a.h = sycl::malloc_device<sycl::half>(size_t(a.capacity), q);
  if (!a.q || !a.s || !a.h) throw std::runtime_error("xmx: out of device memory for activations");
  return a;
}

void free_activations(sycl::queue& q, Activations& a) {
  if (a.q) sycl::free(a.q, q);
  if (a.s) sycl::free(a.s, q);
  if (a.h) sycl::free(a.h, q);
  a.q = nullptr;
  a.s = nullptr;
  a.h = nullptr;
}

void quantize(sycl::queue& q, const float* x, int64_t m, Activations& a, bool fp16) {
  set_rows(a, m, a.k, fp16);
  const int64_t m_pad = a.m_pad, kb = a.k / 32, k = a.k;
  if (a.fp16) {
    sycl::half* hd = a.h;
    q.parallel_for(sycl::range<2>(size_t(m), size_t(k)), [=](sycl::id<2> id) {
      const int64_t r = int64_t(id[0]), c = int64_t(id[1]);
      hd[act16_index(r, c, k / 16)] = sycl::half(x[r * k + c]);
    });
    return;
  }
  int8_t* qd = a.q;
  float* sd = a.s;
  const sycl::event ev = q.parallel_for(sycl::range<2>(size_t(m_pad), size_t(kb)), [=](sycl::id<2> id) {
     const int64_t r = int64_t(id[0]), b = int64_t(id[1]);
     int8_t* dst = qd + ((r / 8) * kb + b) * kATileBytes + (r % 8) * 32;
     float* sc = sd + ((r / 8) * kb + b) * 8 + r % 8;
     if (r >= m) {
       for (int j = 0; j < 32; ++j) dst[j] = 0;
       *sc = 0;
       return;
     }
     float v[32], amax = 0;
     for (int j = 0; j < 32; ++j) {
       v[j] = x[r * k + b * 32 + j];
       amax = sycl::fmax(amax, sycl::fabs(v[j]));
     }
     *sc = quantize_run(v, amax, dst);
   });
  if (g_event_log) g_event_log->push_back(ev);
}

void set_rows(Activations& a, int64_t m, int64_t k, bool fp16) {
  if (k % 32) throw std::runtime_error("xmx: activation width not a multiple of 32");
  a.fp16 = fp16 || m > kFp16Rows;
  const int64_t m_pad = a.fp16 ? (m + 255) / 256 * 256 : (m + 31) / 32 * 32;
  if (m_pad * k > a.capacity) throw std::runtime_error("xmx: activation buffer too small");
  a.m = m;
  a.m_pad = m_pad;
  a.k = k;
}

namespace {

// The fp16 GEMM: a work-group of WM x WN threads computes (16 WM) x (32 WN) of the output, each
// thread 16 x 32 (two 8-row tiles by four 8-column tiles). Per Q4_0 block the threads share out
// the group's weight tiles (dequantized to fp16 VNNI B operands, per K half) and activation tiles,
// writing them to one of two shared-memory buffers: each thread issues its global loads for block
// b+1 before block b's dpas and stores them after, so their latency hides behind the dpas.
// (DECISIONS 2026-10-24, "fp16 GEMM": 48-52 TFLOPS on the 12B's shapes, against 23-37 TOPS for
// the int8 GEMM, whose per-block scaling the vector units cannot keep up with.)
template <int WM, int WN, WeightFormat F = WeightFormat::Q4_0>
struct Gemm16Kernel {
  static constexpr int NT = WM * WN, BT = WN * 4, AT = WM * 2;  // threads; weight / activation 8-tiles
  static constexpr bool kNew = fmt::is_new_format(F);  // the Qwen formats: dequantization in xmx_fmt.hpp (GemmDec)
  static constexpr int DW = kNew ? fmt::GemmMetaOf<F>::DW : F == WeightFormat::Q4_0 ? 16 : F == WeightFormat::Q8_0 ? 32 : 64;  // dwords of a (tile, K half) piece
  static constexpr int kBPieces = BT * 2, kAPieces = AT * 2;     // per block: (tile, K half) pieces
  static constexpr int BP = (kBPieces + NT - 1) / NT, AP = (kAPieces + NT - 1) / NT;
  static constexpr uint32_t kBBuf = kBPieces * 256, kBuf = kBBuf + kAPieces * 256;
  const sycl::half* a;
  const uint8_t* bt;
  const sycl::half* bs;
  float* out;
  int32_t kb, ng, m, n;
  sycl::half* glu = nullptr;  // GeGLU epilogue: fp16 activations of width n/2 instead of out
  bool silu = false;  // the GLU epilogue's activation: silu(gate) * up instead of gelu_tanh(gate) * up
  // hc's mix epilogue (hcmixed set): the weight is the up matrix, 4 streams x S features (rows [stream][feature]); the work-group's column
  // groups are remapped so that a thread's four column tiles are one 8-feature group of the four streams, and the epilogue is
  //   mixed[row][f] = 0.25 sum_s x[row][s][f] inv[row][s] gamma[s][f] sigmoid(acc_s[f])
  // (x [m][n] fp32, inv [m][4], gamma [n]) instead of storing the gates.
  const float* hx = nullptr;
  const float* hinv = nullptr;
  const float* hgamma = nullptr;
  float* hmixed = nullptr;
  const sycl::half* hxn = nullptr;  // when set: the normed streams as pack_x's fp16 tiles (K 4 S) instead of x, inv and gamma (a thirdless read)

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr uint32_t kTable = F == WeightFormat::IQ4_XS ? fmt::kIqTableBytes : 0;  // IQ4_XS: its byte-pair table after the two buffers
    esimd::slm_init<2 * kBuf + kTable>();
    const int tid = int(it.get_local_linear_id()), wi = tid / WN, wj = tid % WN;
    if constexpr (F == WeightFormat::IQ4_XS) {
      fmt::Dec<F>::fill_table(tid, NT, 2 * kBuf);
      esimd::barrier();  // the first store already reads the table
    }
    const int tm = int(it.get_group(0)), tn = int(it.get_group(1));
    const uint8_t* bt = this->bt;
    const sycl::half* bs = this->bs;
    const int rt0 = tm * AT, row0 = tm * WM * 16;  // first 8-row activation tile / first row of the work-group
    const int kbl = kb;  // blocks to run
    esimd::simd<uint32_t, DW> D[BP];
    esimd::simd<sycl::half, 8> S[BP];
    typename fmt::GemmMetaOf<F>::type Mt[BP];
    const uint8_t* const meta_g = reinterpret_cast<const uint8_t*>(bs);
    esimd::simd<sycl::half, 128> Araw[AP];
    auto load = [&](int b) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int i = 0; i < BP; ++i) {
        const int p = tid + i * NT, h = p % 2, jj = p / 2;
        const int g = hmixed ? (jj % 4) * (ng / 4) + tn * WN + jj / 4 : tn * BT + jj;  // hc: tile c of thread wj = stream c, feature group tn WN + wj
        if (p >= kBPieces) break;
        D[i] = esimd::block_load<uint32_t, DW>(reinterpret_cast<const uint32_t*>(bt + tile_at(b, g, kb) * (8 * DW) + h * (4 * DW)));
        if constexpr (kNew)
          fmt::GemmDec<F>::load_meta(Mt[i], meta_g + int64_t(g) * (kb / fmt::GemmMetaOf<F>::REC_T) * fmt::geo(F).rec_bytes, b, h);
        else if constexpr (F != WeightFormat::F16)
          S[i] = esimd::block_load<sycl::half, 8>(bs + tile_at(b, g, kb) * 8);
      }
#pragma unroll
      for (int i = 0; i < AP; ++i) {
        const int p = tid + i * NT, rt = rt0 + p / 2, h = p % 2;
        if (p >= kAPieces) break;
        Araw[i] = esimd::block_load<sycl::half, 128>(a + (int64_t(rt) * (2 * kb) + 2 * b + h) * 128);
      }
    };
    auto store = [&](uint32_t buf, int bblk) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int i = 0; i < BP; ++i) {
        const int p = tid + i * NT;
        if (p >= kBPieces) break;
        if constexpr (F == WeightFormat::F16) {
          esimd::slm_block_store<uint32_t, 64>(buf + p * 256, D[i]);
          continue;
        }
        if constexpr (kNew) {
          esimd::slm_block_store<sycl::half, 128>(buf + p * 256, fmt::GemmDec<F>::dequant(D[i], Mt[i], bblk, p % 2, 2 * kBuf));
          continue;
        }
        esimd::simd<sycl::half, 16> sc2;
        sc2.select<8, 2>(0) = S[i];
        sc2.select<8, 2>(1) = S[i];
        if constexpr (F == WeightFormat::Q8_0) {
          // Already in B-operand order: each int8 times its column's scale.
          const esimd::simd<int8_t, 128> q8 = D[i].template bit_cast_view<int8_t>();
          esimd::slm_block_store<sycl::half, 128>(buf + p * 256, esimd::simd<sycl::half, 128>(q8) * sc2.replicate<8>());
          continue;
        } else if constexpr (F == WeightFormat::Q4_0) {
          // One dword holds a column's 8 nibbles of one K octet, each the s4 value; flipping bit 3
          // gives back the Q4_0 nibble q (value q - 8). Each pair of nibbles becomes a VNNI word, q
          // as the fp16 1024 + q (exponent bits 0x6400 over the low mantissa).
          esimd::simd<uint32_t, 16> Dq = D[i] ^ 0x88888888u;
          esimd::simd<uint32_t, 64> W;
#pragma unroll
          for (int g2 = 0; g2 < 2; ++g2)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const esimd::simd<uint32_t, 8> t = esimd::simd<uint32_t, 8>(Dq.template select<8, 1>(g2 * 8)) >> (8 * q);
              W.select<8, 1>((g2 * 4 + q) * 8) = (t & 0xF) | ((t << 12) & 0xF0000) | 0x64006400u;
            }
          esimd::simd<sycl::half, 128> Wh = W.template bit_cast_view<sycl::half>();
          Wh = (Wh - sycl::half(1032)) * sc2.replicate<8>();
          esimd::slm_block_store<sycl::half, 128>(buf + p * 256, Wh);
        }
      }
#pragma unroll
      for (int i = 0; i < AP; ++i)
        if (tid + i * NT < kAPieces) esimd::slm_block_store<sycl::half, 128>(buf + kBBuf + (tid + i * NT) * 256, Araw[i]);
    };
    esimd::simd<float, 64> acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[r][c] = 0;
    load(0);
    store(0, 0);
    esimd::barrier();
    for (int b = 0; b < kbl; ++b) {
      const uint32_t cur = (b & 1) * kBuf, nxt = kBuf - cur;
      if (b + 1 < kb) load(b + 1);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        esimd::simd<sycl::half, 128> A[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) A[r] = esimd::slm_block_load<sycl::half, 128>(cur + kBBuf + ((wi * 2 + r) * 2 + h) * 256);
        // The next B tile is loaded before the current dpas, so its SLM latency hides behind it.
        esimd::simd<sycl::half, 128> B = esimd::slm_block_load<sycl::half, 128>(cur + (wj * 4 * 2 + h) * 256);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          esimd::simd<sycl::half, 128> Bn;
          if (c + 1 < 4) Bn = esimd::slm_block_load<sycl::half, 128>(cur + ((wj * 4 + c + 1) * 2 + h) * 256);
#pragma unroll
          for (int r = 0; r < 2; ++r) acc[r][c] = xmxd::dpas<8, 8, float>(acc[r][c], B, A[r]);
          B = Bn;
        }
      }
      if (b + 1 < kb) store(nxt, b + 1);
      esimd::barrier();
    }
    const int row_tile0 = row0 / 8 + wi * 2;
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = (row_tile0 + r) * 8 + i;
        if (row >= m) continue;
        if (hmixed) {
          const int S = n / 4, f0 = (tn * WN + wj) * 8;
          if (hxn) {
            const int64_t khx = n / 16;  // K16 pieces of a row of the tiles (K = 4 S = n)
            esimd::simd<float, 8> o = 0;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int64_t k = int64_t(c) * S + f0;
              const esimd::simd<float, 8> xv = esimd::block_load<sycl::half, 8>(hxn + ((int64_t(row) / 8) * khx + k / 16) * 128 + (row % 8) * 16 + k % 16);
              const esimd::simd<float, 8> g = acc[r][c].template select<8, 1>(i * 8);
              o += xv * (1.0f / (1.0f + esimd::exp(-g)));
            }
            esimd::block_store<float, 8>(hmixed + int64_t(row) * S + f0, o * 0.25f);
            continue;
          }
          const esimd::simd<float, 4> iv4 = esimd::block_load<float, 4>(hinv + int64_t(row) * 4);
          esimd::simd<float, 8> o = 0;
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const esimd::simd<float, 8> xv = esimd::block_load<float, 8>(hx + int64_t(row) * n + c * S + f0);
            const esimd::simd<float, 8> gm = esimd::block_load<float, 8>(hgamma + c * S + f0);
            const esimd::simd<float, 8> g = acc[r][c].template select<8, 1>(i * 8);
            o += xv * iv4[c] * gm * (1.0f / (1.0f + esimd::exp(-g)));
          }
          esimd::block_store<float, 8>(hmixed + int64_t(row) * S + f0, o * 0.25f);
          continue;
        }
        if (glu) {
          // Column tiles 0 and 2 are gate, 1 and 3 the matching up (an interleaved repack).
#pragma unroll
          for (int c = 0; c < 4; c += 2) {
            const esimd::simd<float, 8> g = acc[r][c].template select<8, 1>(i * 8), u = acc[r][c + 1].template select<8, 1>(i * 8);
            // tanh(x) = 1 - 2 / (exp(2x) + 1); ESIMD has no tanh.
            esimd::simd<float, 8> h;
            if (silu) {
              h = g / (1.0f + esimd::exp(-g)) * u;
            } else {
              const esimd::simd<float, 8> x2 = 2.0f * 0.7978845608028654f * (g + 0.044715f * g * g * g);
              h = 0.5f * g * (2.0f - 2.0f / (esimd::exp(x2) + 1.0f)) * u;
            }
            const int col = ((tn * WN + wj) * 2 + c / 2) * 8;
            esimd::block_store<sycl::half, 8>(glu + act16_index(row, col, n / 32), esimd::simd<sycl::half, 8>(h));
          }
          continue;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c)
          esimd::block_store<float, 8>(out + int64_t(row) * n + ((tn * WN + wj) * 4 + c) * 8, acc[r][c].template select<8, 1>(i * 8));
      }
  }
};

template <WeightFormat F>
void gemm16_f(sycl::queue& q, const Activations& a, const Weight& w, float* out, sycl::half* glu, bool silu, const HcMixArgs* hc = nullptr) {
  // At 1,024 rows the 256 x 128 tile leaves the narrow matrices (N 3,840) with 4 x 30
  // work-groups, under two waves of the 64 the card holds at once; the 128 x 128 tile doubles
  // the groups with the same per-thread work.
  constexpr int64_t kMinGroups = 256;
  if ((a.m_pad / 256) * (w.n / 128) < kMinGroups) {
    constexpr int WM = 8, WN = 4;
    if (a.m_pad % (16 * WM) || w.n % (32 * WN)) throw std::runtime_error("xmx: fp16 GEMM tile does not divide the problem");
    Gemm16Kernel<WM, WN, F> k{a.h, w.tiles, w.scales, out, int32_t(a.k / 32), int32_t(w.n / 8), int32_t(a.m), int32_t(w.n), glu};
    k.silu = silu;
    if (hc) k.hx = hc->x, k.hinv = hc->inv, k.hgamma = hc->gamma, k.hmixed = hc->mixed, k.hxn = hc->xn;
    if (hc) k.hx = hc->x, k.hinv = hc->inv, k.hgamma = hc->gamma, k.hmixed = hc->mixed, k.hxn = hc->xn;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(a.m_pad / 16), size_t(w.n / 32)), sycl::range<2>(WM, WN)), k);
    return;
  }
  constexpr int WM = 16, WN = 4;
  if (a.m_pad % (16 * WM) || w.n % (32 * WN)) throw std::runtime_error("xmx: fp16 GEMM tile does not divide the problem");
  Gemm16Kernel<WM, WN, F> k{a.h, w.tiles, w.scales, out, int32_t(a.k / 32), int32_t(w.n / 8), int32_t(a.m), int32_t(w.n), glu};
  k.silu = silu;
  if (hc) k.hx = hc->x, k.hinv = hc->inv, k.hgamma = hc->gamma, k.hmixed = hc->mixed, k.hxn = hc->xn;
  q.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(a.m_pad / 16), size_t(w.n / 32)), sycl::range<2>(WM, WN)), k);
}

// hc's mix: the up matrix (Q8_0I, fp16 activations) with the gate, sigmoid, product and mean over the streams as the epilogue.
void gemm16_hcmix(sycl::queue& q, const Activations& a, const Weight& w, const HcMixArgs& hc) {
  gemm16_f<WeightFormat::Q8_0I>(q, a, w, nullptr, nullptr, false, &hc);
}

void gemm16(sycl::queue& q, const Activations& a, const Weight& w, float* out, sycl::half* glu = nullptr, bool silu = false) {
  switch (w.format) {
    case WeightFormat::Q8_0: return gemm16_f<WeightFormat::Q8_0>(q, a, w, out, glu, silu);
    case WeightFormat::F16: return gemm16_f<WeightFormat::F16>(q, a, w, out, glu, silu);
    case WeightFormat::Q4_0: return gemm16_f<WeightFormat::Q4_0>(q, a, w, out, glu, silu);
    case WeightFormat::Q8_0I: return gemm16_f<WeightFormat::Q8_0I>(q, a, w, out, glu, silu);
    case WeightFormat::Q4_K: return gemm16_f<WeightFormat::Q4_K>(q, a, w, out, glu, silu);
    case WeightFormat::Q5_K: return gemm16_f<WeightFormat::Q5_K>(q, a, w, out, glu, silu);
    case WeightFormat::Q6_K: return gemm16_f<WeightFormat::Q6_K>(q, a, w, out, glu, silu);
    case WeightFormat::IQ4_XS: return gemm16_f<WeightFormat::IQ4_XS>(q, a, w, out, glu, silu);
    default: throw std::runtime_error("xmx: no fp16 GEMM for this weight format");
  }
}

// Column-group schedule for 2-32 rows (decode of several sequences): one work-group of T threads
// per (row group of up to 32 rows, 8-column group), the T threads splitting K and merging their
// partials in shared local memory, so no partial buffer and no second kernel. Each weight tile is
// read once per row group and applied to all its rows.
template <int RT, int T>
void gemv(sycl::queue& q, const Activations& a, const Weight& w, float* out) {
  const int64_t kb = a.k / 32, ng = w.n / 8, m = a.m, n = w.n;
  const int64_t row_groups = (a.m + RT * 8 - 1) / (RT * 8);
  const int64_t per = (kb + T - 1) / T;
  const int8_t* aq = a.q;
  const float* as = a.s;
  const uint8_t* bt = w.tiles;
  const sycl::half* bs = w.scales;
  q.parallel_for(sycl::nd_range<3>(sycl::range<3>(size_t(ng), size_t(row_groups), size_t(T)), sycl::range<3>(1, 1, size_t(T))),
                 [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
                   if constexpr (T > 1) esimd::slm_init<T * RT * 256>();
                   const int64_t rg = int64_t(it.get_global_id(1)), g = int64_t(it.get_global_id(0));
                   const int t = int(it.get_local_id(2));
                   esimd::simd<float, 64> acc[RT];
#pragma unroll
                   for (int r = 0; r < RT; ++r) acc[r] = 0;
                   const int64_t b0 = int64_t(t) * per, b1 = std::min(kb, b0 + per);
                   for (int64_t b = b0; b < b1; ++b) {
                     const int64_t wt = tile_at(b, g, kb);
                     esimd::simd<uint8_t, kTileBytes> B = esimd::block_load<uint8_t, kTileBytes>(bt + wt * kTileBytes);
                     esimd::simd<sycl::half, 8> h = esimd::block_load<sycl::half, 8>(bs + wt * 8);
                     esimd::simd<float, 8> sb = h;
#pragma unroll
                     for (int r = 0; r < RT; ++r) {
                       const int64_t at = (rg * RT + r) * kb + b;
                       esimd::simd<uint8_t, kATileBytes> A =
                           esimd::block_load<uint8_t, kATileBytes>(reinterpret_cast<const uint8_t*>(aq) + at * kATileBytes);
                       esimd::simd<float, 8> sa = esimd::block_load<float, 8>(as + at * 8);
                       esimd::simd<int, 64> ci =
                           xmxd::dpas<8, 8, int, uint8_t, uint8_t, dpas_argument_type::s4, dpas_argument_type::s8>(B, A);
                       esimd::simd<float, 64> cf = ci;
#pragma unroll
                       for (int i = 0; i < 8; ++i) {
                         float sc = sa[i];
                         acc[r].template select<8, 1>(i * 8) += cf.template select<8, 1>(i * 8) * (sb * sc);
                       }
                     }
                   }
                   if constexpr (T > 1) {
                     #pragma unroll
                     for (int r = 0; r < RT; ++r) esimd::slm_block_store<float, 64>(t * RT * 256 + r * 256, acc[r]);
                     esimd::barrier();
                     // Thread t adds the T partials of the group's rows t, t + T, ... (L in rows).
                     for (int L = t; L < RT * 8; L += T) {
                       const int64_t row = rg * RT * 8 + L;
                       if (row >= m) break;
                       const int r = L / 8, i = L % 8;
                       esimd::simd<float, 8> sum = 0;
                       for (int u = 0; u < T; ++u) sum += esimd::slm_block_load<float, 8>(u * RT * 256 + r * 256 + i * 32);
                       esimd::block_store<float, 8>(out + row * n + g * 8, sum);
                     }
                   } else {
                     // T = 1: the thread owns all of K, so acc[r] is already the group's full partial.
                     for (int L = 0; L < RT * 8; ++L) {
                       const int64_t row = rg * RT * 8 + L;
                       if (row >= m) break;
                       const int r = L / 8, i = L % 8;
                       esimd::block_store<float, 8>(out + row * n + g * 8, acc[r].template select<8, 1>(i * 8));
                     }
                   }
                 });
}

// The flat grid of the old code ran about 8192 threads per GEMV whatever the shape; with one
// work-group of T threads per 8-column group a comparable count is kept only if T follows the
// group count, so matmul() derives it from the matrix's shape: at 4096 the widest matrix
// (gate|up, 3840 groups) drops to T = 1 and the narrowest (480 groups) rises to 8. One value
// cannot win for one row and several: 4096 suits the one-row GEMVs (ab.sh decode
// +2.8/+2.0/+2.2 vs +1.9/+2.0/+2.2 at 8192 and -1.9/-1.7/-1.8 at 16384), but the wide two-row
// GEMVs want 8192 (gate|up 2 rows: T = 2, 291 GB/s, vs T = 1 at 232). Measured on fiona
// 2026-10-26.
constexpr int64_t kThreads1 = 4096;  // one row (gemv1)
constexpr int64_t kThreadsN = 8192;  // 2-32 rows (gemv<RT, T>)

// The one-row GEMV (decode of a single sequence): K is split over the T threads of one work-group
// per 8-column group, the partials merged in shared local memory, so no partial buffer and no
// second kernel. dpas with repeat count 1 reads only row 0's 32 activation bytes per block instead
// of a whole 8-row tile. For T = 1 the thread owns all of K and stores straight to out.
template <int T>
void gemv1(sycl::queue& q, const Activations& a, const Weight& w, float* out) {
  const int64_t kb = a.k / 32, ng = w.n / 8, n = w.n;
  const int64_t per = (kb + T - 1) / T;
  const int8_t* aq = a.q;
  const float* as = a.s;
  const uint8_t* bt = w.tiles;
  const sycl::half* bs = w.scales;
  q.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(ng), size_t(T)), sycl::range<2>(1, size_t(T))),
                 [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                   if constexpr (T > 1) esimd::slm_init<T * 32>();
                   const int64_t g = int64_t(it.get_global_id(0));
                   const int t = int(it.get_local_id(1));
                   esimd::simd<float, 8> acc = 0;
                   const int64_t b0 = int64_t(t) * per, b1 = std::min(kb, b0 + per);
                   int64_t b = b0;
                   // Four blocks per step: the group's tiles run contiguously along K, so the four
                   // come from one 512-byte load and their scales from one 64-byte load, and every
                   // load is issued before the first dpas, so each thread keeps the reads in flight.
                   for (; b + 4 <= b1; b += 4) {
                     esimd::simd<uint8_t, 4 * kTileBytes> B4 =
                         esimd::block_load<uint8_t, 4 * kTileBytes>(bt + tile_at(b, g, kb) * kTileBytes);
                     esimd::simd<sycl::half, 32> h4 = esimd::block_load<sycl::half, 32>(bs + tile_at(b, g, kb) * 8);
                     esimd::simd<uint8_t, 32> A[4];
                     float sa[4];
#pragma unroll
                     for (int u = 0; u < 4; ++u) {
                       A[u] = esimd::block_load<uint8_t, 32>(reinterpret_cast<const uint8_t*>(aq) + (b + u) * kATileBytes);
                       sa[u] = as[(b + u) * 8];
                     }
#pragma unroll
                     for (int u = 0; u < 4; ++u) {
                       const esimd::simd<uint8_t, kTileBytes> B = B4.template select<kTileBytes, 1>(u * kTileBytes);
                       const esimd::simd<float, 8> sb = h4.template select<8, 1>(u * 8);
                       esimd::simd<int, 8> ci =
                           xmxd::dpas<8, 1, int, uint8_t, uint8_t, dpas_argument_type::s4, dpas_argument_type::s8>(B, A[u]);
                       esimd::simd<float, 8> cf = ci;
                       acc += cf * (sb * sa[u]);
                     }
                   }
                   for (; b < b1; ++b) {
                     const int64_t wt = tile_at(b, g, kb);
                     esimd::simd<uint8_t, kTileBytes> B = esimd::block_load<uint8_t, kTileBytes>(bt + wt * kTileBytes);
                     esimd::simd<sycl::half, 8> h = esimd::block_load<sycl::half, 8>(bs + wt * 8);
                     esimd::simd<float, 8> sb = h;
                     esimd::simd<uint8_t, 32> A = esimd::block_load<uint8_t, 32>(reinterpret_cast<const uint8_t*>(aq) + b * kATileBytes);
                     const float sa = as[b * 8];
                     esimd::simd<int, 8> ci =
                         xmxd::dpas<8, 1, int, uint8_t, uint8_t, dpas_argument_type::s4, dpas_argument_type::s8>(B, A);
                     esimd::simd<float, 8> cf = ci;
                     acc += cf * (sb * sa);
                   }
                   if constexpr (T > 1) {
                     esimd::slm_block_store<float, 8>(t * 32, acc);
                     esimd::barrier();
                     if (t == 0) {
                       esimd::simd<float, 8> sum = 0;
                       for (int i = 0; i < T; ++i) sum += esimd::slm_block_load<float, 8>(i * 32);
                       esimd::block_store<float, 8>(out + g * 8, sum);
                     }
                   } else {
                     esimd::block_store<float, 8>(out + g * 8, acc);
                   }
                 });
}

// The dispatcher's switch over T, one template instantiation per T per row count.
void gemv1_d(int T, sycl::queue& q, const Activations& a, const Weight& w, float* out) {
  switch (T) {
    case 1: gemv1<1>(q, a, w, out); break;
    case 2: gemv1<2>(q, a, w, out); break;
    case 4: gemv1<4>(q, a, w, out); break;
    case 8: gemv1<8>(q, a, w, out); break;
    case 16: gemv1<16>(q, a, w, out); break;
    default: gemv1<32>(q, a, w, out); break;
  }
}

template <int RT>
void gemv_d(int T, sycl::queue& q, const Activations& a, const Weight& w, float* out) {
  switch (T) {
    case 1: gemv<RT, 1>(q, a, w, out); break;
    case 2: gemv<RT, 2>(q, a, w, out); break;
    case 4: gemv<RT, 4>(q, a, w, out); break;
    case 8: gemv<RT, 8>(q, a, w, out); break;
    case 16: gemv<RT, 16>(q, a, w, out); break;
    default: gemv<RT, 32>(q, a, w, out); break;
  }
}

void geglu_quant(sycl::queue& q, const float* scratch, int64_t m, int64_t n, Activations& out, bool silu);

}  // namespace

void matmul(sycl::queue& q, const Activations& a, const Weight& w, float* out) {
  if (a.k != w.k) throw std::runtime_error("xmx: activation and weight widths differ");
  if (w.n % 32) throw std::runtime_error("xmx: output width not a multiple of 32");
  const int64_t row_tiles = (a.m + 7) / 8;
  if (a.fp16) {
    gemm16(q, a, w, out);
    return;
  }
  if (row_tiles > 4) throw std::runtime_error("xmx: int8 activations of more than 32 rows");
  if (fmt::is_new_format(w.format)) return fmt::gemv_any(q, a, w, out);
  if (w.format != WeightFormat::Q4_0) throw std::runtime_error("xmx: Q8_0 and F16 weights need fp16 activations (quantize with fp16)");
  // T = the largest power of two <= the row-count's thread target / ng, clamped to [1, 32].
  const int64_t ng = w.n / 8;
  const int64_t threads = a.m == 1 ? kThreads1 : kThreadsN;
  int T = 1;
  while (T < 32 && 2 * T <= threads / ng) T *= 2;
  if (a.m == 1) gemv1_d(T, q, a, w, out);
  else if (row_tiles <= 1) gemv_d<1>(T, q, a, w, out);
  else if (row_tiles <= 2) gemv_d<2>(T, q, a, w, out);
  else gemv_d<4>(T, q, a, w, out);
}

void matmul_hcmix(sycl::queue& q, const Activations& a, const Weight& w, const HcMixArgs& hc) {
  if (!a.fp16 || a.k != w.k || w.format != WeightFormat::Q8_0I) throw std::runtime_error("xmx: hc mix epilogue needs fp16 activations and a Q8_0I weight");
  gemm16_hcmix(q, a, w, hc);
}

void matmul_geglu(sycl::queue& q, const Activations& a, const Weight& w, Activations& out, float* scratch, Glu act) {
  const int64_t m = a.m, n = w.n / 2;
  // A work-group of 8 work-items covers 64 output columns; the shuffles below only combine the 4
  // of a 32-block, so any width a multiple of 64 works (the 26B's experts are 704 wide).
  if (n % 64) throw std::runtime_error("xmx: GeGLU width not a multiple of 64");
  set_rows(out, m, n);
  if (a.fp16) {
    if (!out.fp16) throw std::runtime_error("xmx: GeGLU input and output forms differ");
    return gemm16(q, a, w, nullptr, out.h, act == Glu::Silu);
  }
  matmul(q, a, w, scratch);
  geglu_quant(q, scratch, m, n, out, act == Glu::Silu);
}

namespace {

// GeGLU over m rows of interleaved gate|up (fp32, [m][2n]) into int8 `out` (n wide).
void geglu_quant(sycl::queue& q, const float* scratch, int64_t m, int64_t n, Activations& out, bool silu) {
  // Eight columns per work-item, gate and up from the interleaved tiles; the four work-items of a
  // 32-block share its max through sub-group shuffles.
  int8_t* aq = out.q;
  float* as = out.s;
  const int32_t N = int32_t(n), kb = N / 32;
  const float* gu = scratch;
  q.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(m), size_t(n / 8)), sycl::range<2>(1, 8)),
                 [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(8)]] {
                   const int32_t r = int32_t(it.get_global_id(0)), c0 = int32_t(it.get_global_id(1)) * 8;
                   const float* src = gu + r * 2 * N + c0 * 2;
                   float v[8], amax = 0;
                   for (int i = 0; i < 8; ++i) {
                     const float g = src[i], u = src[8 + i];
                     v[i] = glu_value(g, u, silu);
                     amax = sycl::fmax(amax, sycl::fabs(v[i]));
                   }
                   auto sg = it.get_sub_group();
                   amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
                   amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
                   const float d = quantize_run(v, amax, aq + act_index(r, c0, kb));
                   if (c0 % 32 == 0) as[act_scale_index(r, c0, kb)] = d;
                 });
}

}  // namespace

}  // namespace eklow::xmx

// ---- fp32 matrices on the matrix units: fp16 hi/lo split of both operands ----------------------------------------------------------------

namespace eklow::xmx {

F32Split alloc_f32_split(sycl::queue& q, int64_t max_rows, int64_t n, int64_t k) {
  if (n % 128 || k % 32) throw std::runtime_error("xmx: f32 split shape (N a multiple of 128, K of 32)");
  F32Split s;
  s.n = n;
  s.k = k;
  s.w = Weight{3 * k, n, nullptr, nullptr, WeightFormat::F16};
  s.w.tiles = sycl::malloc_device<uint8_t>(size_t(n / 8 * (3 * k / 32) * 512), q);
  s.a.k = 3 * k;
  s.a.capacity = (max_rows + 255) / 256 * 256 * 3 * k;
  s.a.h = sycl::malloc_device<sycl::half>(size_t(s.a.capacity), q);
  if (!s.w.tiles || !s.a.h) throw std::runtime_error("xmx: out of device memory for the f32 split");
  return s;
}

void free_f32_split(sycl::queue& q, F32Split& s) {
  if (s.w.tiles) sycl::free(s.w.tiles, q);
  if (s.a.h) sycl::free(s.a.h, q);
  s = F32Split{};
}

// out[m][n] = x[m][k] . w[n][k]^T in about 22 bits of each operand: with x = xh + xl, w = wh + wl (fp16 high part and fp16 rounding of the rest) the
// products xh wh + xl wh + xh wl, as one fp16 GEMM over K' = 3 K ([xh | xl | xh] against [wh | wh | wl]), fp32 accumulation. The weight's tiles are
// rebuilt on every call (n x 3k halves, a few us) so that no layer keeps a copy.
void matmul_f32_split(sycl::queue& q, F32Split& s, const float* w, const float* x, int64_t m, float* out) {
  const int64_t n = s.n, k = s.k, kb = 3 * k / 32, kh = 3 * k / 16;
  uint8_t* tiles = s.w.tiles;
  q.parallel_for(sycl::range<3>(size_t(n / 8), size_t(k / 32), 8), [=](sycl::id<3> id) {
    const int64_t g = int64_t(id[0]), b = int64_t(id[1]), c = int64_t(id[2]);
    const float* row = w + (g * 8 + c) * k + b * 32;
    for (int part = 0; part < 3; ++part) {
      sycl::half* t = reinterpret_cast<sycl::half*>(tiles + tile_at(part * (k / 32) + b, g, kb) * 512);
      for (int kk = 0; kk < 32; ++kk) {
        const float v = row[kk];
        const sycl::half hi = sycl::half(v);
        t[(kk / 16) * 128 + vnni(kk % 16, c)] = part == 2 ? sycl::half(v - float(hi)) : hi;
      }
    }
  });
  set_rows(s.a, m, 3 * k, true);
  sycl::half* ah = s.a.h;
  q.parallel_for(sycl::range<2>(size_t(s.a.m_pad), size_t(k / 16)), [=](sycl::id<2> id) {
    const int64_t r = int64_t(id[0]), c = int64_t(id[1]);
    sycl::half hi[16], lo[16];
    for (int j = 0; j < 16; ++j) {
      const float v = r < m ? x[r * k + c * 16 + j] : 0.0f;
      hi[j] = sycl::half(v);
      lo[j] = sycl::half(v - float(hi[j]));
    }
    for (int part = 0; part < 3; ++part) {
      sycl::half* dst = ah + ((r / 8) * kh + part * (k / 16) + c) * 128 + (r % 8) * 16;
      const sycl::half* src = part == 1 ? lo : hi;
      for (int j = 0; j < 16; ++j) dst[j] = src[j];
    }
  });
  gemm16_f<WeightFormat::F16>(q, s.a, s.w, out, nullptr, false);
}

}  // namespace eklow::xmx
