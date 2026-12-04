#include "kernels/attention.hpp"

#include "rt/device.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

namespace eklow::attn {

// EKLOW speed work: when set, attend appends each of its kernels' events here (eklow-attn-test, eklow-engine-run-inkling).
std::vector<sycl::event>* g_event_log = nullptr;

namespace {
inline void log_ev(sycl::event e) {
  if (g_event_log) g_event_log->push_back(e);
}
}  // namespace


namespace esimd = sycl::ext::intel::esimd;
namespace xmxd = sycl::ext::intel::esimd::xmx;

// Tiles per prefill work-group: with 16 loaders, 64 threads, two of which fill an Xe-core's 128
// thread slots; the K/V block and the scores in shared local memory stay under 64 KB, of which an
// Xe-core holds two (it allocates power-of-two sizes from 128 KB; measured 2026-10-24).
TileList::TileList(int64_t head_dim) : per_group(head_dim >= 512 ? 6 : 12) {}

void TileList::add_chunk(int32_t base, int64_t n_tok, int64_t last_pos, int64_t group, int64_t n_head_kv, int64_t window, int64_t first_key,
                         int64_t last_key) {
  const int64_t rows = n_tok * group;
  const bool ranged = last_key >= 0;
  if (!ranged) last_key = last_pos;
  chunks.insert(chunks.end(), {base, n_tok, rows, size(), last_key, first_key});
  for (int64_t g = 0; g < n_head_kv; ++g) {
    const int64_t first = size();
    for (int64_t r0 = 0; r0 < rows; r0 += 8) desc.insert(desc.end(), {base, int32_t(rows), int32_t(r0), int32_t(g)});
    for (int64_t t = first; t < size(); t += per_group) groups.insert(groups.end(), {int32_t(t), int32_t(std::min(per_group, size() - t))});
  }
  // A tile's rows span at most 8 consecutive positions.
  max_keys = std::max(max_keys, window > 0 && !ranged ? std::min(window + 7, last_pos + 1) : last_key - first_key + 1);
}

std::vector<int32_t> TileList::packed() const {
  std::vector<int32_t> p(desc);
  p.insert(p.end(), groups.begin(), groups.end());
  return p;
}

namespace {

constexpr int kRows = 8, kKeys = 16, kSlice = 64;
// The running maximum starts finite so that a row with no key yet in a block gets weight
// exp(-inf - kNegBig) = 0 and correction exp(0) = 1 rather than NaN.
constexpr float kNegBig = -1e30f;

template <class T>
T* grow(sycl::queue& q, T*& p, size_t& have, size_t need, const char* what = "attention scratch") {
  if (need > have) {
    if (p) {
      q.wait();
      sycl::free(p, q);
    }
    have = std::max(need, have * 2);
    eklow::rt::note_alloc(what, have * sizeof(T));
    p = sycl::malloc_device<T>(have, q);
    if (!p) throw std::runtime_error("attention: out of device memory for scratch");
  }
  return p;
}

inline int32_t part_stride(int32_t d) { return kRows * d + 2 * kRows; }

constexpr int64_t kPerSplitMax = 8;

// How many splits a decode-style launch cuts its keys into: enough threads to fill the card (a tile has P threads), short splits
// (kPerSplitMax blocks at most past 4k keys), at least 1. Shared by the launch and by reserve(), which sizes the partials by it.
inline int64_t split_count(int64_t n_tiles, int64_t max_keys, int64_t P) {
  // At least 4 blocks a split for Bolt's 256- and 512-wide heads (as measured 2026-10-24); 2 for Inkling's 128-wide ones
  // (P 2), whose one-token step over a 1,024-key window otherwise ran 256 threads: 105 -> 77 us a call (1 block: 76).
  const int64_t min_per = P <= 2 ? 2 : 4;
  const int64_t max_blocks = max_keys / kKeys + 2;
  const int64_t per_split = std::clamp<int64_t>(max_blocks / 32, min_per, std::max(min_per, kPerSplitMax));
  return std::clamp<int64_t>((8192 + n_tiles * P - 1) / (n_tiles * P), 1, std::max<int64_t>(1, max_blocks / per_split));
}

// A K tile (8 positions x 16 dims) as an fp16 B operand: `at` is its element offset (fp16
// elements, or the int8 bytes in the same places), `sat` the offset of its 8 scales.
template <bool Q8>
inline esimd::simd<sycl::half, 128> k_tile(const void* base, const sycl::half* scales, int32_t at, int32_t sat) SYCL_ESIMD_FUNCTION {
  if constexpr (!Q8) {
    return esimd::block_load<sycl::half, 128>(static_cast<const sycl::half*>(base) + at);
  } else {
    const esimd::simd<int8_t, 128> q = esimd::block_load<int8_t, 128>(static_cast<const int8_t*>(base) + at);
    const esimd::simd<sycl::half, 8> sc = esimd::block_load<sycl::half, 8>(scales + sat);
    // Element (dim d, position n) is at (d/2)*16 + n*2 + d%2: the scale of n, twice, eight times.
    esimd::simd<sycl::half, 16> pat;
    pat.select<8, 2>(0) = sc;
    pat.select<8, 2>(1) = sc;
    return esimd::simd<sycl::half, 128>(q) * pat.replicate<8>();
  }
}

// A V tile (16 positions x 8 dims); `sat` the offset of its 16 positions' scales.
template <bool Q8>
inline esimd::simd<sycl::half, 128> v_tile(const void* base, const sycl::half* scales, int32_t at, int32_t sat) SYCL_ESIMD_FUNCTION {
  if constexpr (!Q8) {
    return esimd::block_load<sycl::half, 128>(static_cast<const sycl::half*>(base) + at);
  } else {
    const esimd::simd<int8_t, 128> q = esimd::block_load<int8_t, 128>(static_cast<const int8_t*>(base) + at);
    const esimd::simd<sycl::half, 16> sc = esimd::block_load<sycl::half, 16>(scales + sat);
    // Element (position k, dim n) is at (k/2)*16 + n*2 + k%2: row r of 16 alternates the scales
    // of positions 2r and 2r+1.
    esimd::simd<sycl::half, 128> pat;
#pragma unroll
    for (int r = 0; r < 8; ++r) pat.select<16, 1>(16 * r) = sc.template replicate_vs_w_hs<8, 0, 2, 1>(2 * r);
    return esimd::simd<sycl::half, 128>(q) * pat;
  }
}

// Bytes of one cache element.
template <bool Q8>
constexpr int kElem = Q8 ? 1 : 2;

// Inkling's relative-position bias (DECISIONS 2026-11-24, M2): a score of row r (position p) against key j gains
// R[r] . table[p - j] for p - j < extent. The 16 products of a score are one dpas (K = 16) of the row's R (A operand,
// fp16) against 8 distances of the table (B operand), so a thread's rows get the bias of every distance their block of
// 16 keys spans from 3 dpas of repeat count RPT, instead of 16 MACs a score on the vector units. The table is kept
// reversed, in u = extent + 31 - d, in VNNI tiles of 8 consecutive u with 4 tiles of zeros on each side: a row's 16
// keys then are 16 consecutive u (ascending with the key), distances past the extent read zeros, and clamping the tile
// index into the table needs no branch. A thread's rows are RPT consecutive rows (at most 2 tokens, whose positions
// differ by at most 1, as consecutive tokens of a chunk do): their windows start at most 1 apart, and 3 tiles (24
// values) cover every 16-key window.
constexpr int kBiasPad = 32;
constexpr int kBiasRows = 4;
struct BiasArgs {
  const sycl::half* rt = nullptr;   // R tiles [tile][8 rows][16] fp16, the A operands
  const sycl::half* tv = nullptr;   // the table's tiles
  const float* sink = nullptr;      // [n_tok][n_head]
  int32_t n_tiles = 0, extent = 0;  // tiles of tv, the table's extent
  const float* table = nullptr;     // the table, fp32 [extent][16]
  const sycl::half* tv8 = nullptr;  // the segment path's: the table at 8 alignments (bias_table8)
};

// out[i][k]: the bias of the thread's row i against key key0 + k. pr: the rows' positions (padding rows carry pmin),
// pmin and pmax over the valid rows.
template <int RPT>
inline void row_bias(esimd::simd<float, 16>* out, const esimd::simd<sycl::half, 16 * RPT>& A, const BiasArgs& ba, const int32_t* pr,
                     int32_t pmin, int32_t pmax, int32_t key0) SYCL_ESIMD_FUNCTION {
  const int32_t u0 = ba.extent + kBiasPad - 1;
  const int32_t ustart = u0 - pmax + key0, uend = u0 - pmin + key0 + 15;
  if (uend < kBiasPad) {  // every distance is past the extent
#pragma unroll
    for (int i = 0; i < RPT; ++i) out[i] = 0;
    return;
  }
  const int32_t tb = ustart >> 3;
  esimd::simd<float, 8 * RPT> C[3];
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int32_t t = std::min(std::max(tb + q, 0), ba.n_tiles - 1);
    const esimd::simd<sycl::half, 128> B = esimd::block_load<sycl::half, 128>(ba.tv + t * 128);
    C[q] = xmxd::dpas<8, RPT, float>(esimd::simd<float, 8 * RPT>(0), B, A);
  }
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    esimd::simd<float, 24> w;
    w.select<8, 1>(0) = C[0].template select<8, 1>(i * 8);
    w.select<8, 1>(8) = C[1].template select<8, 1>(i * 8);
    w.select<8, 1>(16) = C[2].template select<8, 1>(i * 8);
    out[i] = w.select<16, 1>(u0 - pr[i] + key0 - tb * 8);
  }
}

// The thread's softmax state for Inkling's layers (B): per row the running maximum and sum start at the sink (the sink
// is a key of that logit and a zero value), the positions the bias needs, and the row's R as the A operand.
template <int RPT>
struct BiasRows {
  const sycl::half* a_src = nullptr;  // the rows' R, loaded as the bias needs it (from the cache) rather than kept in registers
  int32_t pr[RPT], pmin = std::numeric_limits<int32_t>::max(), pmax = -1;
  // hi: the rows' last keys (-1 for padding rows); sink_at(i): the row's sink; first: this thread's work holds the
  // sink (the first split).
  template <class SinkAt>
  void init(const int32_t* hi, const BiasArgs& ba, const sycl::half* a_src, bool first, float* m, float* l, SinkAt sink_at) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
      pr[i] = hi[i];
      if (hi[i] >= 0) {
        pmin = std::min(pmin, hi[i]), pmax = std::max(pmax, hi[i]);
        if (first) m[i] = sink_at(i), l[i] = 1;
      }
    }
    if (pmax < 0) return;
#pragma unroll
    for (int i = 0; i < RPT; ++i)
      if (pr[i] < 0) pr[i] = pmin;
    this->a_src = a_src;
    (void)ba;
  }
  // The bias of rows i0 .. i0 + NR - 1 against the 16 keys from key0 (zero for a thread without rows).
  template <int NR>
  void group(const BiasArgs& ba, int32_t key0, int i0, esimd::simd<float, 16>* out) SYCL_ESIMD_FUNCTION {
    if (pmax < 0) {
#pragma unroll
      for (int i = 0; i < NR; ++i) out[i] = 0;
      return;
    }
    const esimd::simd<sycl::half, 16 * NR> a = esimd::block_load<sycl::half, 16 * NR>(a_src + 16 * i0);
    row_bias<NR>(out, a, ba, pr + i0, pmin, pmax, key0);
  }
};

// Index arithmetic below is in 32 bits with the query group size a template parameter: DG2 has no
// integer division, and 64-bit divisions by runtime values were library calls that cost more than
// a decode step's whole attention.
// R: the tokens carry their own first keys (Tokens::lo). Without, the kernel is the one decode runs, which reading
// them cost registers (int8 global decode +6%, 2026-10-27).
template <int D, int G, bool Q8, int S, bool R = false, bool BI = false>
struct Flash {
  static constexpr int P = D / S;          // threads per tile
  static constexpr int RPT = kRows / P;    // rows each thread runs the softmax for
  static constexpr int DC = S / 16;        // Q.K^T steps per slice
  static constexpr int DG = S / 8;         // P.V output tiles per slice
  static_assert(kRows % P == 0);
  // Shared local memory: partial scores [P][2 key halves][8 rows][8 keys] fp32, the probability
  // tile [8 rows][16 keys] fp16, the correction per row, and at the end m and l per row.
  static constexpr uint32_t kScores = 0, kProbs = P * 512, kCorr = kProbs + 256, kM = kCorr + 32, kL = kM + 32,
                            kSlm = kL + 32;

  const sycl::half* qt;
  const int32_t* tiles;
  const int32_t *slot_of, *pos_of;  // pos_of: the last key each token sees, Tokens::hi or its position
  const void *kc, *vc;
  const sycl::half *ks, *vs;
  const int32_t* table;
  int32_t pages, window, n_head_kv, n_head, splits;
  float* out;
  float* part;
  const int32_t* lo_of = nullptr;  // Tokens::lo
  BiasArgs ba = {};  // BI: Inkling's bias and sink

  // The physical page (this K/V head's part of it) holding position `key`, as a page index.
  int32_t head_page(int32_t slot, int32_t kvh, int32_t key) const SYCL_ESIMD_FUNCTION {
    const int32_t logical = key / int32_t(kPage);
    const int32_t phys = table ? table[slot * pages + logical] : slot * pages + logical % pages;
    return phys * n_head_kv + kvh;
  }

  // Thread j's tiles of block b, as element offsets: K at ka + dc * 128 (keys 0-7) and
  // + (D/16 + dc) * 128 (keys 8-15) with scales at ksa + dc * 8 and + (D/16 + dc) * 8; V at
  // va + g * 128 with its scales at vsa + (g / 2) * 16.
  struct Offs {
    int32_t ka, va, ksa, vsa;
  };
  Offs tiles_of(int32_t b, int32_t slot, int32_t kvh, int j) const SYCL_ESIMD_FUNCTION {
    const int32_t key0 = b * kKeys, in_page = key0 % int32_t(kPage), hp = head_page(slot, kvh, key0);
    const int32_t at = hp * int32_t(kPage * D), sat = hp * int32_t(kPage * D / 16);
    return {at + ((in_page / 8) * (D / 16) + j * DC) * 128, at + ((in_page / 16) * (D / 8) + j * DG) * 128,
            sat + ((in_page / 8) * (D / 16) + j * DC) * 8, sat + ((in_page / 16) * (D / 16) + j * DG / 2) * 16};
  }

  // Each tile is consumed by a dpas right after its load, so loads straight from VRAM leave the
  // thread waiting on every one: the next block's tiles are prefetched into L1 a block ahead.
  void prefetch(int32_t b, int32_t slot, int32_t kvh, int j) const SYCL_ESIMD_FUNCTION {
    constexpr auto cached = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr int W = 128 * kElem<Q8> / 4;  // dwords of a tile
    const Offs o = tiles_of(b, slot, kvh, j);
    const auto* k8 = static_cast<const uint8_t*>(kc);
    const auto* v8 = static_cast<const uint8_t*>(vc);
#pragma unroll
    for (int dc = 0; dc < DC; ++dc) {
      esimd::prefetch<uint32_t, W>(reinterpret_cast<const uint32_t*>(k8 + (o.ka + dc * 128) * kElem<Q8>), cached);
      esimd::prefetch<uint32_t, W>(reinterpret_cast<const uint32_t*>(k8 + (o.ka + (D / 16 + dc) * 128) * kElem<Q8>), cached);
    }
#pragma unroll
    for (int g = 0; g < DG; ++g) esimd::prefetch<uint32_t, W>(reinterpret_cast<const uint32_t*>(v8 + (o.va + g * 128) * kElem<Q8>), cached);
  }

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int j = int(it.get_local_id(1));
    const int32_t tile = int32_t(it.get_group(1)), s = int32_t(it.get_global_id(0));
    const int32_t base = tiles[tile * 4], rows = tiles[tile * 4 + 1], r0 = tiles[tile * 4 + 2], kvh = tiles[tile * 4 + 3];
    const int32_t t_first = base + r0 / G, t_last = base + (std::min(r0 + kRows, rows) - 1) / G;
    const int32_t slot = slot_of[t_first];
    const int32_t lo = R ? lo_of[t_first] : window > 0 ? std::max(0, pos_of[t_first] - window + 1) : 0;
    const int32_t blo = lo / kKeys, nblk = pos_of[t_last] / kKeys - blo + 1;
    const int32_t per = (nblk + splits - 1) / splits;
    const int32_t b0 = blo + s * per, b1 = std::min(blo + nblk, b0 + per);

    // This thread's softmax rows: each one's last visible key, first visible key minus one, and
    // running max and sum.
    int32_t hi[RPT], wlo[RPT];
    float m[RPT], l[RPT];
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
      const int32_t r = r0 + j * RPT + i;
      hi[i] = r < rows ? pos_of[base + r / G] : -1;
      wlo[i] = R && r < rows ? lo_of[base + r / G] - 1 : window > 0 ? hi[i] - window : -1;
      m[i] = kNegBig;
      l[i] = 0;
    }
    BiasRows<RPT> br;
    if constexpr (BI)
      br.init(hi, ba, ba.rt + tile * 128 + j * 16 * RPT, s == 0, m, l, [&](int i) SYCL_ESIMD_FUNCTION {
        const int32_t r = r0 + j * RPT + i;
        return ba.sink[(base + r / G) * n_head + kvh * G + r % G];
      });
    esimd::simd<float, 64> O[DG];
#pragma unroll
    for (int g = 0; g < DG; ++g) O[g] = 0;
    const sycl::half* qs = qt + tile * (kRows * D) + j * DC * 128;
    if (b0 < b1) prefetch(b0, slot, kvh, j);
    for (int32_t b = b0; b < b1; ++b) {
      const int32_t key0 = b * kKeys;
      if (b + 1 < b1) prefetch(b + 1, slot, kvh, j);
      const Offs o = tiles_of(b, slot, kvh, j);
      esimd::simd<float, 64> S0 = 0, S1 = 0;
#pragma unroll
      for (int dc = 0; dc < DC; ++dc) {
        esimd::simd<sycl::half, 128> A = esimd::block_load<sycl::half, 128>(qs + dc * 128);
        esimd::simd<sycl::half, 128> B0 = k_tile<Q8>(kc, ks, o.ka + dc * 128, o.ksa + dc * 8);
        esimd::simd<sycl::half, 128> B1 = k_tile<Q8>(kc, ks, o.ka + (D / 16 + dc) * 128, o.ksa + (D / 16 + dc) * 8);
        S0 = xmxd::dpas<8, 8, float>(S0, B0, A);
        S1 = xmxd::dpas<8, 8, float>(S1, B1, A);
      }
      esimd::slm_block_store<float, 64>(kScores + j * 512, S0);
      esimd::slm_block_store<float, 64>(kScores + j * 512 + 256, S1);
      esimd::barrier();
      {
        esimd::simd<float, 8 * RPT> s0 = 0, s1 = 0;
#pragma unroll
        for (int t = 0; t < P; ++t) {
          s0 += esimd::slm_block_load<float, 8 * RPT>(kScores + t * 512 + j * RPT * 32);
          s1 += esimd::slm_block_load<float, 8 * RPT>(kScores + t * 512 + 256 + j * RPT * 32);
        }
        const esimd::simd<int, 16> key(key0, 1);
        esimd::simd<float, 16> bg[kBiasRows];
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
          esimd::simd<float, 16> sc;
          if constexpr (BI)
            if (i % kBiasRows == 0) br.template group<kBiasRows>(ba, key0, i, bg);
          sc.select<8, 1>(0) = s0.template select<8, 1>(i * 8);
          sc.select<8, 1>(8) = s1.template select<8, 1>(i * 8);
          if constexpr (BI) sc += bg[i % kBiasRows];
          sc.merge(sc, esimd::simd<float, 16>(-std::numeric_limits<float>::infinity()), (key <= hi[i]) & (key > wlo[i]));
          const float mx = std::max(m[i], esimd::hmax<float>(sc));
          const esimd::simd<float, 16> p = esimd::exp(sc - mx);
          const float corr = esimd::exp(m[i] - mx);
          l[i] = l[i] * corr + esimd::reduce<float>(p, std::plus<>());
          m[i] = mx;
          esimd::slm_block_store<sycl::half, 16>(kProbs + (j * RPT + i) * 32, esimd::simd<sycl::half, 16>(p));
          esimd::slm_scalar_store<float>(kCorr + (j * RPT + i) * 4, corr);
        }
      }
      esimd::barrier();
      const esimd::simd<sycl::half, 128> Pa = esimd::slm_block_load<sycl::half, 128>(kProbs);
      const esimd::simd<float, 8> corr = esimd::slm_block_load<float, 8>(kCorr);
      esimd::simd<float, 64> cr;
#pragma unroll
      for (int i = 0; i < kRows; ++i) cr.select<8, 1>(i * 8) = corr[i];
#pragma unroll
      for (int g = 0; g < DG; ++g) {
        esimd::simd<sycl::half, 128> B = v_tile<Q8>(vc, vs, o.va + g * 128, o.vsa + (g / 2) * 16);
        O[g] = xmxd::dpas<8, 8, float>(O[g] * cr, B, Pa);
      }
    }
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
      esimd::slm_scalar_store<float>(kM + (j * RPT + i) * 4, m[i]);
      esimd::slm_scalar_store<float>(kL + (j * RPT + i) * 4, l[i]);
    }
    esimd::barrier();
    const esimd::simd<float, 8> L = esimd::slm_block_load<float, 8>(kL);
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int32_t r = r0 + i;
      if (r >= rows) break;
      if (splits == 1) {
        float* dst = out + ((base + r / G) * n_head + kvh * G + r % G) * D + j * S;
        const float inv = 1.0f / L[i];
#pragma unroll
        for (int g = 0; g < DG; ++g) esimd::block_store<float, 8>(dst + g * 8, O[g].template select<8, 1>(i * 8) * inv);
      } else {
        float* dst = part + (tile * splits + s) * part_stride(D) + i * D + j * S;
#pragma unroll
        for (int g = 0; g < DG; ++g) esimd::block_store<float, 8>(dst + g * 8, O[g].template select<8, 1>(i * 8));
      }
    }
    if (splits > 1 && j == 0) {
      float* ml = part + (tile * splits + s) * part_stride(D) + kRows * D;
      esimd::block_store<float, 8>(ml, esimd::slm_block_load<float, 8>(kM));
      esimd::block_store<float, 8>(ml + 8, L);
    }
  }
};

// The prefill kernel (the sliding layers; the global layers run long chunks in segments, below): a work-group per
// group of QT tiles of one chunk and K/V head. Its NC compute
// threads (P per tile, a 64-dimension slice each) run the tile loop of Flash over one shared copy
// of each 16-key block of K and V in shared local memory; L loader threads keep the next block's
// pieces in their registers and store them while the compute threads are past the point of
// reading the old ones. Per block, between the two barriers of the score exchange: K of block b+1
// (block b's Q.K^T is done) and V of block b (block b-1's P.V is done).
template <int D, int G, int QT, bool Q8, bool BI = false>
struct FlashGroup {
  static constexpr int P = D / kSlice, NC = QT * P, L = 16, NT = NC + L;
  static constexpr int RPT = kRows / P, DC = kSlice / 16, DG = kSlice / 8;
  static constexpr int kBlockBytes = kKeys * D * 2;            // one block of K, or of V
  static constexpr int LP = kBlockBytes / 256 / L;             // 256-byte pieces of each per loader
  static constexpr int LT = D / 8 / L;                         // int8: tiles of each per loader
  static constexpr uint32_t kK = 0, kV = kBlockBytes, kScores = 2 * kBlockBytes, kProbs = kScores + NC * 512,
                            kCorr = kProbs + QT * 256, kM = kCorr + QT * 32, kL = kM + QT * 32, kSlm = kL + QT * 32;
  static_assert(kSlm <= 65536, "shared local memory");

  const sycl::half* qt;
  const int32_t* tiles;
  const int32_t* groups;
  const int32_t *slot_of, *pos_of;  // as Flash's
  const void *kc, *vc;
  const sycl::half *ks, *vs;
  const int32_t* table;
  int32_t pages, window, n_head_kv, n_head;
  float* out;
  const int32_t* lo_of = nullptr;
  BiasArgs ba = {};

  int32_t head_page(int32_t slot, int32_t kvh, int32_t key) const SYCL_ESIMD_FUNCTION {
    const int32_t logical = key / int32_t(kPage);
    const int32_t phys = table ? table[slot * pages + logical] : slot * pages + logical % pages;
    return phys * n_head_kv + kvh;
  }
  // Block b's K (or, with v, V) tiles of this K/V head, one contiguous run of D/8 tiles: their
  // element offset, and that of their scales.
  int32_t block(int32_t b, int32_t slot, int32_t kvh, bool v) const SYCL_ESIMD_FUNCTION {
    const int32_t key0 = b * kKeys, in_page = key0 % int32_t(kPage);
    return head_page(slot, kvh, key0) * int32_t(kPage * D) + (v ? (in_page / 16) * (D / 8) : (in_page / 8) * (D / 16)) * 128;
  }
  int32_t block_scales(int32_t b, int32_t slot, int32_t kvh, bool v) const SYCL_ESIMD_FUNCTION {
    const int32_t key0 = b * kKeys, in_page = key0 % int32_t(kPage);
    return head_page(slot, kvh, key0) * int32_t(kPage * D / 16) + (v ? (in_page / 16) * (D / 16) * 16 : (in_page / 8) * (D / 16) * 8);
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int tid = int(it.get_local_id(0));
    const int32_t grp = int32_t(it.get_group(0)), t0 = groups[2 * grp], nt = groups[2 * grp + 1];
    const int32_t base = tiles[t0 * 4], rows = tiles[t0 * 4 + 1], kvh = tiles[t0 * 4 + 3];
    const int32_t t_first = base + tiles[t0 * 4 + 2] / G;
    const int32_t t_last = base + (std::min(tiles[(t0 + nt - 1) * 4 + 2] + kRows, rows) - 1) / G;
    const int32_t slot = slot_of[t_first];
    const int32_t lo = lo_of ? lo_of[t_first] : window > 0 ? std::max(0, pos_of[t_first] - window + 1) : 0;
    const int32_t b0 = lo / kKeys, b1 = pos_of[t_last] / kKeys + 1;

    // Two loops with the same barriers: the loaders' registers and the compute threads' are never
    // live together, which a shared loop made the compiler spill.
    if (tid >= NC && Q8) {
      // int8: each loader holds LT tiles of K and of V with their scales, and dequantizes them
      // into the fp16 layout of shared memory as it stores them.
      const int l = tid - NC;
      esimd::simd<int8_t, 128> raw[2][LT];
      esimd::simd<sycl::half, 16> sc[2][LT];
      auto load = [&](int32_t b, bool v, int into) SYCL_ESIMD_FUNCTION {
        const int32_t at = block(b, slot, kvh, v), sat = block_scales(b, slot, kvh, v);
#pragma unroll
        for (int i = 0; i < LT; ++i) {
          const int t = l + i * L;
          raw[into][i] = esimd::block_load<int8_t, 128>(static_cast<const int8_t*>(v ? vc : kc) + at + t * 128);
          if (v) sc[into][i] = esimd::block_load<sycl::half, 16>(vs + sat + (t / 2) * 16);
          else sc[into][i].template select<8, 1>(0) = esimd::block_load<sycl::half, 8>(ks + sat + t * 8);
        }
      };
      auto store = [&](uint32_t region, int from, bool v) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int i = 0; i < LT; ++i) {
          esimd::simd<sycl::half, 128> pat;
          if (v) {
#pragma unroll
            for (int r = 0; r < 8; ++r) pat.select<16, 1>(16 * r) = sc[from][i].template replicate_vs_w_hs<8, 0, 2, 1>(2 * r);
          } else {
            esimd::simd<sycl::half, 16> p16;
            p16.select<8, 2>(0) = sc[from][i].template select<8, 1>(0);
            p16.select<8, 2>(1) = sc[from][i].template select<8, 1>(0);
            pat = p16.replicate<8>();
          }
          esimd::slm_block_store<sycl::half, 128>(region + (l + i * L) * 256, esimd::simd<sycl::half, 128>(raw[from][i]) * pat);
        }
      };
      load(b0, false, 0);
      store(kK, 0, false);
      esimd::barrier();
      for (int32_t b = b0; b < b1; ++b) {
        load(b, true, 1);
        if (b + 1 < b1) load(b + 1, false, 0);
        esimd::barrier();
        store(kV, 1, true);
        if (b + 1 < b1) store(kK, 0, false);
        esimd::barrier();
      }
      esimd::barrier();
      return;
    }
    if (tid >= NC) {
      const int l = tid - NC;
      esimd::simd<uint32_t, 64> buf[2][LP];
      auto load = [&](int32_t b, bool v, int into) SYCL_ESIMD_FUNCTION {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(static_cast<const sycl::half*>(v ? vc : kc) + block(b, slot, kvh, v));
#pragma unroll
        for (int i = 0; i < LP; ++i) buf[into][i] = esimd::block_load<uint32_t, 64>(src + (l + i * L) * 64);
      };
      auto store = [&](uint32_t region, int from) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int i = 0; i < LP; ++i) esimd::slm_block_store<uint32_t, 64>(region + (l + i * L) * 256, buf[from][i]);
      };
      load(b0, false, 0);
      store(kK, 0);
      esimd::barrier();
      for (int32_t b = b0; b < b1; ++b) {
        load(b, true, 1);
        if (b + 1 < b1) load(b + 1, false, 0);
        esimd::barrier();
        store(kV, 1);
        if (b + 1 < b1) store(kK, 0);
        esimd::barrier();
      }
      esimd::barrier();
      return;
    }

    const int qi = tid / P, j = tid % P;
    const bool active = qi < nt;
    const int32_t tile = t0 + (active ? qi : 0), r0 = tiles[tile * 4 + 2];
    int32_t hi[RPT], wlo[RPT];
    float m[RPT], l_[RPT];
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
      const int32_t r = r0 + j * RPT + i;
      hi[i] = active && r < rows ? pos_of[base + r / G] : -1;
      wlo[i] = lo_of && active && r < rows ? lo_of[base + r / G] - 1 : window > 0 ? hi[i] - window : -1;
      m[i] = kNegBig;
      l_[i] = 0;
    }
    BiasRows<RPT> br;
    if constexpr (BI)
      br.init(hi, ba, ba.rt + tile * 128 + j * 16 * RPT, true, m, l_, [&](int i) SYCL_ESIMD_FUNCTION {
        const int32_t r = r0 + j * RPT + i;
        return ba.sink[(base + r / G) * n_head + kvh * G + r % G];
      });
    esimd::simd<float, 64> O[DG];
#pragma unroll
    for (int g = 0; g < DG; ++g) O[g] = 0;
    const sycl::half* qs = qt + tile * (kRows * D) + j * DC * 128;
    const uint32_t sc_at = kScores + (qi * P + j) * 512, pr_at = kProbs + qi * 256, co_at = kCorr + qi * 32;
    esimd::barrier();
    for (int32_t b = b0; b < b1; ++b) {
      if (active) {
        esimd::simd<float, 64> S0 = 0, S1 = 0;
#pragma unroll
        for (int dc = 0; dc < DC; ++dc) {
          const esimd::simd<sycl::half, 128> A = esimd::block_load<sycl::half, 128>(qs + dc * 128);
          const esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(kK + (j * DC + dc) * 256);
          const esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(kK + (D / 16 + j * DC + dc) * 256);
          S0 = xmxd::dpas<8, 8, float>(S0, B0, A);
          S1 = xmxd::dpas<8, 8, float>(S1, B1, A);
        }
        esimd::slm_block_store<float, 64>(sc_at, S0);
        esimd::slm_block_store<float, 64>(sc_at + 256, S1);
      }
      esimd::barrier();
      if (active) {
        esimd::simd<float, 8 * RPT> s0 = 0, s1 = 0;
#pragma unroll
        for (int t = 0; t < P; ++t) {
          s0 += esimd::slm_block_load<float, 8 * RPT>(kScores + (qi * P + t) * 512 + j * RPT * 32);
          s1 += esimd::slm_block_load<float, 8 * RPT>(kScores + (qi * P + t) * 512 + 256 + j * RPT * 32);
        }
        const esimd::simd<int, 16> key(b * kKeys, 1);
        esimd::simd<float, 16> bg[kBiasRows];
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
          esimd::simd<float, 16> sc;
          if constexpr (BI)
            if (i % kBiasRows == 0) br.template group<kBiasRows>(ba, b * kKeys, i, bg);
          sc.select<8, 1>(0) = s0.template select<8, 1>(i * 8);
          sc.select<8, 1>(8) = s1.template select<8, 1>(i * 8);
          if constexpr (BI) sc += bg[i % kBiasRows];
          sc.merge(sc, esimd::simd<float, 16>(-std::numeric_limits<float>::infinity()), (key <= hi[i]) & (key > wlo[i]));
          const float mx = std::max(m[i], esimd::hmax<float>(sc));
          const esimd::simd<float, 16> p = esimd::exp(sc - mx);
          const float corr = esimd::exp(m[i] - mx);
          l_[i] = l_[i] * corr + esimd::reduce<float>(p, std::plus<>());
          m[i] = mx;
          esimd::slm_block_store<sycl::half, 16>(pr_at + (j * RPT + i) * 32, esimd::simd<sycl::half, 16>(p));
          esimd::slm_scalar_store<float>(co_at + (j * RPT + i) * 4, corr);
        }
      }
      esimd::barrier();
      if (active) {
        const esimd::simd<sycl::half, 128> Pa = esimd::slm_block_load<sycl::half, 128>(pr_at);
        const esimd::simd<float, 8> corr = esimd::slm_block_load<float, 8>(co_at);
        esimd::simd<float, 64> cr;
#pragma unroll
        for (int i = 0; i < kRows; ++i) cr.select<8, 1>(i * 8) = corr[i];
#pragma unroll
        for (int g = 0; g < DG; ++g) {
          const esimd::simd<sycl::half, 128> B = esimd::slm_block_load<sycl::half, 128>(kV + (j * DG + g) * 256);
          O[g] = xmxd::dpas<8, 8, float>(O[g] * cr, B, Pa);
        }
      }
    }
    if (active)
#pragma unroll
      for (int i = 0; i < RPT; ++i) esimd::slm_scalar_store<float>(kL + qi * 32 + (j * RPT + i) * 4, l_[i]);
    esimd::barrier();
    if (!active) return;
    const esimd::simd<float, 8> Lr = esimd::slm_block_load<float, 8>(kL + qi * 32);
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int32_t r = r0 + i;
      if (r >= rows) break;
      float* dst = out + ((base + r / G) * n_head + kvh * G + r % G) * D + j * kSlice;
      const float inv = 1.0f / Lr[i];
#pragma unroll
      for (int g = 0; g < DG; ++g) esimd::block_store<float, 8>(dst + g * 8, O[g].template select<8, 1>(i * 8) * inv);
    }
  }
};

// Long prefill on the global layers (head 512) in segments of kSeg keys (DECISIONS 2026-10-27, "global prefill
// attention as two GEMMs"). FlashGroup runs Q.K^T, the softmax and P.V per 16-key block, exchanging the partial
// scores of a 512-wide head through shared local memory with two barriers a block; each step waits on the one
// before it, and it holds ~10 TFLOPS where the GEMM's loop shape runs the same loads and dpas at 40-90. Here a
// chunk's attention over each segment of keys is two GEMMs in the shape of xmx.cpp's fp16 GEMM (work-groups of
// 16 x 4 threads, 256 x 128 outputs, each thread 16 x 32; 32-deep K blocks staged in shared local memory, the
// next block's loads issued before this block's dpas), the cache's int8 tiles dequantized as they are staged:
// - SegQK: S = Q K^T for 256 rows x 128 keys; its epilogue masks keys past each row's position, takes each
//   row's maximum over the 128 keys and its running maximum, and writes P = exp(S - m) (fp16, in the A layout),
//   that maximum and the row's sum over the 128 keys;
// - a combining step: per row, the segment's maximum, the factor for the running output (alpha) and for each
//   128 keys' probabilities (beta), and the running sum;
// - SegPV: O = alpha O + (beta P) V for 256 rows x 128 dimensions, the probabilities scaled by beta as they
//   are staged; the running output stays in fp32 in device memory between segments.
// Then the output is divided by the sums. Rows are a chunk's (token, head) pairs of one K/V head, in the tile
// order of the TileList; the probabilities of a segment take 2 bytes per row and key (64 MB for a 2,048-token
// chunk of the 26B, one K/V head at a time), the running output 2 KB per row. Measured on the 26B's shape at 131k
// keys (eklow-attn-test): Q.K^T ~35 TFLOPS, P.V ~29, the whole ~31 (FlashGroup 10.3); 4,096-key segments gave 5%
// more for twice the probabilities' memory, 1,024 10% less. P.V as 64 rows x all 512 dimensions, reading each
// row's probabilities once instead of four times, ran slower (-10%).
// Head 256, group 8 (Qwen3.6, int8 and fp16 K/V), same path: 4,096-key segments 27.5 TFLOPS at 16k-256k keys, 2,048-key
// ones 24-25.6 (2026-11-01), against the flash kernel's 13.4; the probabilities of a 2,048-token chunk (16,384 rows) take 128 MB.
constexpr int kSeg = 4096, kSegTiles = kSeg / 128;
// Chunks of fewer tokens (decode, short prompts) keep the flash kernels.
constexpr int64_t kSegMinTokens = 64;

// Statistics of one K/V head's segments over a chunk, per row of R (padded to 256): tile maxima and sums and the
// tiles' factors [tile][row], the output's factor, running maximum and sum [row], and the running output [row][D].
// A chunk's K/V heads run one after the other on the same buffers, so that they do not grow with the heads.
// The tiles are of TS keys (the template's of SegQK): 128, or 32 (each thread's own, for head 128). With TS 32 there is no beta:
// SegPV computes each tile's factor from its maximum and the row's new one (beta_tiles 0), so that the statistics of all 8 of
// Inkling's K/V heads fit the lent memory beside their probabilities.
struct SegStats {
  float *mt, *lt, *beta, *alpha, *mrun, *lrun, *orun;
  static size_t floats(int64_t R, int64_t D, int64_t tiles = kSegTiles, int64_t beta_tiles = kSegTiles) {
    return size_t(R * (2 * tiles + beta_tiles + 3 + D));
  }
  SegStats(float* s, int64_t R, int64_t tiles = kSegTiles, int64_t beta_tiles = kSegTiles) {
    mt = s, lt = mt + tiles * R, beta = lt + tiles * R, alpha = beta + beta_tiles * R;
    mrun = alpha + R, lrun = mrun + R, orun = lrun + R;
  }
};

// A launch runs K/V heads h0 .. h0 + (its grid's first dimension) - 1, head h0 + hh with its probabilities at p + hh * p_stride
// and its statistics at + hh * st_stride.
template <int D, int G, bool Q8>
struct SegQK {
  static constexpr int WM = 16, WN = 4, KB = D / 32;
  // Per K block: B pieces (16 key tiles x 2 K halves) then A pieces (32 row tiles x 2 K halves), 256 bytes each;
  // two such buffers, then the epilogue's per-row partial maxima and sums [4 column threads][256 rows].
  static constexpr uint32_t kBBuf = 32 * 256, kBuf = kBBuf + 64 * 256, kRed = 2 * kBuf, kSlm = kRed + 2 * 4 * 256 * 4;
  const sycl::half* qt;  // the chunk's Q tiles; K/V head h's at + h * tph tiles
  const int32_t *slot_of, *pos_of, *table;  // pos_of as Flash's
  const void* kc;
  const sycl::half* ks;
  sycl::half* p;
  float *mt, *lt;
  const float* mrun;
  int32_t pages, n_head_kv, base, rows, tph, R, seg0, kend, first, h0;
  const int32_t* lo_of = nullptr;
  int32_t p_stride = 0, st_stride = 0;

  void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int wi = int(it.get_local_id(1)), wj = int(it.get_local_id(2)), tid = wi * WN + wj;
    const int32_t tm = int32_t(it.get_group(1)), tn = int32_t(it.get_group(2)), hh = int32_t(it.get_group(0)), h = h0 + hh;
    sycl::half* const p = this->p + hh * p_stride;
    float* const mt = this->mt + hh * st_stride;
    float* const lt = this->lt + hh * st_stride;
    const float* const mrun = this->mrun + hh * st_stride;
    // Every thread stages one A piece (row tile tid / 2, K half tid % 2) and threads below 32 one B piece (the
    // work-group's key tile tid / 2, K half tid % 2) of each block.
    const int32_t a_tile = tm * 32 + tid / 2;
    const bool a_ok = a_tile < tph;
    const sycl::half* a_src = qt + (h * tph + (a_ok ? a_tile : 0)) * (kRows * D) + (tid % 2) * 128;
    const int32_t key0 = seg0 + tn * 128 + (tid / 2) * 8;
    const bool b_ok = tid < 32 && key0 < kend;
    int32_t k_at = 0, k_sat = 0;
    if (b_ok) {
      const int32_t in_page = key0 % int32_t(kPage), hp = table[slot_of[base] * pages + key0 / int32_t(kPage)] * n_head_kv + h;
      k_at = hp * int32_t(kPage * D) + ((in_page / 8) * (D / 16) + tid % 2) * 128;
      k_sat = hp * int32_t(kPage * D / 16) + ((in_page / 8) * (D / 16) + tid % 2) * 8;
    }
    esimd::simd<sycl::half, 128> Araw;
    esimd::simd<uint32_t, 32 * kElem<Q8>> Braw;
    esimd::simd<sycl::half, 8> Bsc;
    auto load = [&](int kb) SYCL_ESIMD_FUNCTION {
      if (a_ok) Araw = esimd::block_load<sycl::half, 128>(a_src + kb * 256);
      else Araw = 0;
      if (b_ok) {
        Braw = esimd::block_load<uint32_t, 32 * kElem<Q8>>(
            reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(kc) + (k_at + kb * 256) * kElem<Q8>));
        if constexpr (Q8) Bsc = esimd::block_load<sycl::half, 8>(ks + k_sat + kb * 16);
      }
    };
    auto store = [&](uint32_t buf) SYCL_ESIMD_FUNCTION {
      esimd::slm_block_store<sycl::half, 128>(buf + kBBuf + tid * 256, Araw);
      if (tid < 32) {
        esimd::simd<sycl::half, 128> B = 0;
        if (b_ok) {
          if constexpr (Q8) {
            // Element (dim d, position n) is at (d/2)*16 + n*2 + d%2: the scale of n, twice, eight times.
            esimd::simd<sycl::half, 16> pat;
            pat.select<8, 2>(0) = Bsc;
            pat.select<8, 2>(1) = Bsc;
            const esimd::simd<int8_t, 128> q8 = Braw.template bit_cast_view<int8_t>();
            B = esimd::simd<sycl::half, 128>(q8) * pat.replicate<8>();
          } else {
            B = Braw.template bit_cast_view<sycl::half>();
          }
        }
        esimd::slm_block_store<sycl::half, 128>(buf + tid * 256, B);
      }
    };
    esimd::simd<float, 64> acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[r][c] = 0;
    load(0);
    store(0);
    esimd::barrier();
    for (int kb = 0; kb < KB; ++kb) {
      const uint32_t cur = (kb & 1) * kBuf, nxt = kBuf - cur;
      if (kb + 1 < KB) load(kb + 1);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        esimd::simd<sycl::half, 128> A[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) A[r] = esimd::slm_block_load<sycl::half, 128>(cur + kBBuf + ((wi * 2 + r) * 2 + hh) * 256);
        esimd::simd<sycl::half, 128> B = esimd::slm_block_load<sycl::half, 128>(cur + (wj * 4 * 2 + hh) * 256);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          esimd::simd<sycl::half, 128> Bn;
          if (c + 1 < 4) Bn = esimd::slm_block_load<sycl::half, 128>(cur + ((wj * 4 + c + 1) * 2 + hh) * 256);
#pragma unroll
          for (int r = 0; r < 2; ++r) acc[r][c] = xmxd::dpas<8, 8, float>(acc[r][c], B, A[r]);
          B = Bn;
        }
      }
      if (kb + 1 < KB) store(nxt);
      esimd::barrier();
    }

    // Epilogue: this thread's rows are tm*256 + (wi*2 + r)*8 + i, its keys seg0 + tn*128 + (wj*4 + c)*8 + n.
    const int32_t key_t = seg0 + tn * 128 + wj * 32;
    esimd::simd<int32_t, 64> kpat;
#pragma unroll
    for (int i = 0; i < 8; ++i) kpat.select<8, 1>(i * 8) = esimd::simd<int32_t, 8>(0, 1);
    esimd::simd<float, 8> m[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int32_t row0 = (tm * 32 + wi * 2 + r) * 8;
      esimd::simd<int32_t, 64> pos, lov = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int32_t row = row0 + i, t = base + row / G;
        pos.select<8, 1>(i * 8) = row < rows ? pos_of[t] : -1;
        if (lo_of && row < rows) lov.select<8, 1>(i * 8) = lo_of[t];
      }
      // Keys past the row's last visible one (its own position, unless the tokens carry ranges) or the last written
      // one, and keys before its first visible one, are out.
      pos = esimd::min(pos, esimd::simd<int32_t, 64>(kend - 1));
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const esimd::simd<int32_t, 64> key = kpat + (key_t + c * 8);
        acc[r][c].merge(esimd::simd<float, 64>(-std::numeric_limits<float>::infinity()), (key > pos) | (key < lov));
      }
      esimd::simd<float, 64> t = esimd::max(esimd::max(acc[r][0], acc[r][1]), esimd::max(acc[r][2], acc[r][3]));
#pragma unroll
      for (int i = 0; i < 8; ++i) m[r][i] = esimd::hmax<float>(esimd::simd<float, 8>(t.template select<8, 1>(i * 8)));
      esimd::slm_block_store<float, 8>(kRed + (wj * 256 + (wi * 2 + r) * 8) * 4, m[r]);
    }
    esimd::barrier();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int32_t row0 = (tm * 32 + wi * 2 + r) * 8;
      m[r] = first ? esimd::simd<float, 8>(kNegBig) : esimd::block_load<float, 8>(mrun + row0);
#pragma unroll
      for (int w = 0; w < 4; ++w) m[r] = esimd::max(m[r], esimd::slm_block_load<float, 8>(kRed + (w * 256 + (wi * 2 + r) * 8) * 4));
      esimd::simd<float, 64> mb;
#pragma unroll
      for (int i = 0; i < 8; ++i) mb.select<8, 1>(i * 8) = float(m[r][i]);
      esimd::simd<float, 64> s = 0;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc[r][c] = esimd::exp(acc[r][c] - mb);
        s += acc[r][c];
      }
      esimd::simd<float, 8> l;
#pragma unroll
      for (int i = 0; i < 8; ++i) l[i] = esimd::reduce<float>(esimd::simd<float, 8>(s.template select<8, 1>(i * 8)), std::plus<>());
      esimd::slm_block_store<float, 8>(kRed + 4096 + (wj * 256 + (wi * 2 + r) * 8) * 4, l);
      // P in the A layout of P.V: per 8 rows, tiles of 16 keys.
#pragma unroll
      for (int q2 = 0; q2 < 2; ++q2) {
        esimd::simd<sycl::half, 128> pt;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          pt.select<8, 1>(i * 16) = esimd::simd<sycl::half, 8>(acc[r][2 * q2].template select<8, 1>(i * 8));
          pt.select<8, 1>(i * 16 + 8) = esimd::simd<sycl::half, 8>(acc[r][2 * q2 + 1].template select<8, 1>(i * 8));
        }
        esimd::block_store<sycl::half, 128>(p + ((tm * 32 + wi * 2 + r) * (kSeg / 16) + tn * 8 + wj * 2 + q2) * 128, pt);
      }
    }
    esimd::barrier();
    if (wj != 0) return;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int32_t row0 = (tm * 32 + wi * 2 + r) * 8;
      esimd::simd<float, 8> l = 0;
#pragma unroll
      for (int w = 0; w < 4; ++w) l += esimd::slm_block_load<float, 8>(kRed + 4096 + (w * 256 + (wi * 2 + r) * 8) * 4);
      esimd::block_store<float, 8>(mt + tn * R + row0, m[r]);
      esimd::block_store<float, 8>(lt + tn * R + row0, l);
    }
  }
};

// SegQK for head 128 (Inkling's full layers, DECISIONS 2026-11-26). Its K is 4 blocks of 32, so the general kernel's pipeline
// of staged blocks, four barriers and one work-group a core was latency without work to hide it. Here:
// - the work-group's 128 keys x 128 dimensions are staged once (32 KB: 16 key tiles x 8 depth tiles of 256 bytes, two a
//   thread) behind one barrier, so that two work-groups share a core, and each thread loads its Q pieces from global memory
//   (L1 serves the 4 threads of a row tile, and answers sooner than shared memory);
// - no dpas sits under control flow on loaded values (that turns EU fusion off for the whole kernel: half the threads), and
//   the epilogue works on 8-lane slices a row (64-lane temporaries beside the 64 accumulator registers spilled 1.9-9 KB);
// - BAND: the work-groups whose keys come within the bias's extent of the chunk's rows (the host launches them apart): the
//   bias is added on the matrix units straight into the scores, one dpas a distinct position among a tile's 8 rows (at
//   most 4: 3 heads a token) with R's other rows zeroed, against the table's 8 consecutive distances from that position,
//   which `tv8` (the table at each of the 8 alignments) gives as one load; then keys past each row's position are masked.
//   Without BAND every key of the work-group is before every row's extent, so neither the bias nor a mask applies.
// Rows, keys, P's layout and the statistics (each thread's 32 keys, TS 32) are SegQK's; tn0 offsets the key tiles.
template <int G, bool Q8, bool BAND>
struct SegQK128 {
  static constexpr int D = 128, WM = 16, WN = 4;
  static constexpr uint32_t kSlm = 16 * 8 * 256;
  const sycl::half* qt;
  const int32_t *slot_of, *pos_of, *table;
  const void* kc;
  const sycl::half* ks;
  sycl::half* p;
  float *mt, *lt;
  int32_t pages, n_head_kv, base, rows, tph, R, seg0, kend, h0, tn0;
  int32_t p_stride = 0, st_stride = 0;
  const sycl::half* rt = nullptr;   // BAND: the chunk's R tiles, K/V head h's at + h * tph tiles
  const sycl::half* tv8 = nullptr;  // BAND: the table's tiles at alignment o at + o * n_tiles tiles
  int32_t n_tiles = 0, extent = 0;

  void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int wi = int(it.get_local_id(1)), wj = int(it.get_local_id(2)), tid = wi * WN + wj;
    const int32_t tm = int32_t(it.get_group(1)), tn = tn0 + int32_t(it.get_group(2)), hh = int32_t(it.get_group(0)), h = h0 + hh;
    sycl::half* const p = this->p + hh * p_stride;
    float* const mt = this->mt + hh * st_stride;
    float* const lt = this->lt + hh * st_stride;
    // Stage pieces tid * 2 and tid * 2 + 1: key tile j / 8 (8 keys), depth tile j % 8 (16 dimensions).
    const int32_t slot = slot_of[base];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int32_t j = tid * 2 + e, kt = j >> 3, dc = j & 7, key0 = seg0 + tn * 128 + kt * 8;
      esimd::simd<sycl::half, 128> B = 0;
      if (key0 < kend) {
        const int32_t in_page = key0 % int32_t(kPage), hp = table[slot * pages + key0 / int32_t(kPage)] * n_head_kv + h;
        const int32_t at = hp * int32_t(kPage * D) + ((in_page / 8) * (D / 16) + dc) * 128;
        if constexpr (Q8) {
          const esimd::simd<sycl::half, 8> sc = esimd::block_load<sycl::half, 8>(ks + hp * int32_t(kPage * D / 16) + ((in_page / 8) * (D / 16) + dc) * 8);
          esimd::simd<sycl::half, 16> pat;
          pat.select<8, 2>(0) = sc;
          pat.select<8, 2>(1) = sc;
          const esimd::simd<int8_t, 128> q8 = esimd::block_load<int8_t, 128>(static_cast<const int8_t*>(kc) + at);
          B = esimd::simd<sycl::half, 128>(q8) * pat.replicate<8>();
        } else {
          B = esimd::block_load<sycl::half, 128>(static_cast<const sycl::half*>(kc) + at);
        }
      }
      esimd::slm_block_store<sycl::half, 128>(uint32_t(kt * 8 + dc) * 256, B);
    }
    esimd::simd<float, 64> acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[r][c] = 0;
    const int32_t rt0 = tm * 32 + wi * 2;
    // Row tiles past the head's (padding) read the head's last tile: their rows are past `rows` and never kept.
    const int32_t ta = std::min(rt0, tph - 1), tb = std::min(rt0 + 1, tph - 1);
    const sycl::half* a0 = qt + (h * tph + ta) * (kRows * D);
    const sycl::half* a1 = qt + (h * tph + tb) * (kRows * D);
    esimd::barrier();
#pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
      esimd::simd<sycl::half, 128> A[2];
      A[0] = esimd::block_load<sycl::half, 128>(a0 + dc * 128);
      A[1] = esimd::block_load<sycl::half, 128>(a1 + dc * 128);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const esimd::simd<sycl::half, 128> B = esimd::slm_block_load<sycl::half, 128>(uint32_t((wj * 4 + c) * 8 + dc) * 256);
#pragma unroll
        for (int r = 0; r < 2; ++r) acc[r][c] = xmxd::dpas<8, 8, float>(acc[r][c], B, A[r]);
      }
    }

    // Epilogue: this thread's rows are (rt0 + r)*8 + i, its keys key_t + c*8 + n.
    const int32_t key_t = seg0 + tn * 128 + wj * 32;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int32_t row0 = (rt0 + r) * 8;
      if constexpr (BAND) {
        int32_t pr[8], pmin = std::numeric_limits<int32_t>::max();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int32_t row = row0 + i;
          pr[i] = row < rows ? pos_of[base + row / G] : -1;
          pmin = pr[i] >= 0 ? std::min(pmin, pr[i]) : pmin;
        }
        pmin = pmin == std::numeric_limits<int32_t>::max() ? 0 : pmin;
        esimd::simd<sycl::half, 128> A = esimd::block_load<sycl::half, 128>(rt + (h * tph + (r ? tb : ta)) * 128);
        const int32_t u0 = extent + kBiasPad - 1;
        // Rolled (a constant trip count keeps EU fusion): unrolled, the 16 table loads were all issued ahead and spilled 9.6 KB.
#pragma unroll 1
        for (int sft = 0; sft < 4; ++sft) {
          const int32_t ps = pmin + sft;
          esimd::simd<sycl::half, 128> As;
#pragma unroll
          for (int i = 0; i < 8; ++i) As.select<16, 1>(i * 16) = A.select<16, 1>(i * 16) * sycl::half(pr[i] == ps ? 1.0f : 0.0f);
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int32_t U = u0 - ps + key_t + c * 8;  // the table position of key key_t + c*8 for a row at ps
            const int32_t t = std::min(std::max(U >> 3, 0), n_tiles - 1);
            const esimd::simd<sycl::half, 128> Bt = esimd::block_load<sycl::half, 128>(tv8 + ((U & 7) * n_tiles + t) * 128);
            acc[r][c] = xmxd::dpas<8, 8, float>(acc[r][c], Bt, As);
          }
        }
        // keys past the row's position (and past the last written one) are out; padding rows (-1) lose every key
        const esimd::simd<int32_t, 8> kio(0, 1);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const esimd::simd<int32_t, 8> key = kio + (key_t + c * 8);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            esimd::simd<float, 8> v = acc[r][c].template select<8, 1>(i * 8);
            v.merge(esimd::simd<float, 8>(-std::numeric_limits<float>::infinity()), key > std::min(pr[i], kend - 1));
            acc[r][c].template select<8, 1>(i * 8) = v;
          }
        }
      }
      esimd::simd<float, 8> m, l;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const esimd::simd<float, 8> a0 = acc[r][0].template select<8, 1>(i * 8), a1 = acc[r][1].template select<8, 1>(i * 8),
                                    a2 = acc[r][2].template select<8, 1>(i * 8), a3 = acc[r][3].template select<8, 1>(i * 8);
        esimd::simd<float, 8> t = esimd::max(esimd::max(a0, a1), esimd::max(a2, a3));
        m[i] = std::max(esimd::hmax<float>(t), kNegBig);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float mi = m[i];
        esimd::simd<float, 8> sum = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const esimd::simd<float, 8> e = esimd::exp(esimd::simd<float, 8>(acc[r][c].template select<8, 1>(i * 8)) - mi);
          acc[r][c].template select<8, 1>(i * 8) = e;
          sum += e;
        }
        l[i] = esimd::reduce<float>(sum, std::plus<>());
      }
#pragma unroll
      for (int q2 = 0; q2 < 2; ++q2) {
        esimd::simd<sycl::half, 128> pt;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          pt.select<8, 1>(i * 16) = esimd::simd<sycl::half, 8>(acc[r][2 * q2].template select<8, 1>(i * 8));
          pt.select<8, 1>(i * 16 + 8) = esimd::simd<sycl::half, 8>(acc[r][2 * q2 + 1].template select<8, 1>(i * 8));
        }
        esimd::block_store<sycl::half, 128>(p + ((rt0 + r) * (kSeg / 16) + tn * 8 + wj * 2 + q2) * 128, pt);
      }
      esimd::block_store<float, 8>(mt + (tn * 4 + wj) * R + row0, m);
      esimd::block_store<float, 8>(lt + (tn * 4 + wj) * R + row0, l);
    }
  }
};

// The table [extent][16] fp32 at each of the 8 alignments, for SegQK128's bias: copy o's tile t holds u = 8 t + o + n, n < 8
// (u as bias_table's: d = extent + kBiasPad - 1 - u, zero past the table), in the B layout (k / 2) * 16 + n * 2 + k % 2.
size_t bias_table8_halves(int64_t extent) { return 8 * bias_table_halves(extent); }
void bias_table8(sycl::queue& q, const float* table, int64_t extent, sycl::half* out) {
  const int32_t ext = int32_t(extent), nt = int32_t((extent + 2 * kBiasPad) / 8);
  log_ev(q.parallel_for(sycl::range<1>(bias_table8_halves(extent)), [=](sycl::id<1> id) {
    const int32_t e = int32_t(id[0]), o = e / (nt * 128), t = (e / 128) % nt, w = e % 128, k = (w / 16) * 2 + w % 2, n = (w % 16) / 2;
    const int32_t d = ext + kBiasPad - 1 - (t * 8 + o + n);
    out[e] = sycl::half(d >= 0 && d < ext ? table[d * 16 + k] : 0.0f);
  }));
}

template <int D, bool Q8, int TS = 128>
struct SegPV {
  static constexpr int WM = 16, WN = 4;
  // Per 32-key block: B pieces (16 dimension tiles x 2 key halves) then A pieces (32 row tiles x 2 key halves).
  static constexpr uint32_t kBBuf = 32 * 256, kBuf = kBBuf + 64 * 256, kSlm = 2 * kBuf;
  const sycl::half* p;
  const float *beta, *alpha;
  float* orun;
  const int32_t *slot_of, *table;
  const void* vc;
  const sycl::half* vs;
  int32_t pages, n_head_kv, base, rows, R, seg0, kend, nb, first, h0;
  int32_t p_stride = 0, st_stride = 0;  // as SegQK's
  const float *mt = nullptr, *mrun = nullptr;  // TS 32

  void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int wi = int(it.get_local_id(1)), wj = int(it.get_local_id(2)), tid = wi * WN + wj;
    const int32_t tm = int32_t(it.get_group(1)), tn = int32_t(it.get_group(2)), hh = int32_t(it.get_group(0)), h = h0 + hh;
    const sycl::half* const p = this->p + hh * p_stride;
    const float* const beta = this->beta + hh * st_stride;
    const float* const alpha = this->alpha + hh * st_stride;
    float* const orun = this->orun + hh * st_stride;
    const float* const mt = this->mt + hh * st_stride;
    const float* const mrun = this->mrun + hh * st_stride;
    const int32_t slot = slot_of[base];
    // Every thread stages one A piece (row tile tid / 2, keys 16 * (tid % 2) of the block) and threads below
    // 32 one B piece (dimension tile tn*16 + tid / 2, keys 16 * (tid % 2) of the block).
    const int32_t a_tile = tm * 32 + tid / 2;
    const sycl::half* a_src = p + (a_tile * (kSeg / 16) + tid % 2) * 128;
    const float* a_beta = (TS == 32 ? mt : beta) + a_tile * 8;  // TS 32: the tiles' maxima, beta = exp(mt - mrun)
    esimd::simd<float, 8> m_new = 0;
    if constexpr (TS == 32) m_new = esimd::block_load<float, 8>(mrun + a_tile * 8);
    const int32_t dt = tn * 16 + tid / 2;
    esimd::simd<sycl::half, 128> Araw;
    esimd::simd<float, 8> Abeta;
    esimd::simd<uint32_t, 32 * kElem<Q8>> Braw;
    esimd::simd<sycl::half, 16> Bsc;
    int32_t nv = 0;  // positions of the B piece before kend
    auto load = [&](int b) SYCL_ESIMD_FUNCTION {
      Araw = esimd::block_load<sycl::half, 128>(a_src + b * 256);
      Abeta = esimd::block_load<float, 8>(a_beta + (b / (TS / 32)) * R);
      if constexpr (TS == 32) Abeta = esimd::exp(Abeta - m_new);
      const int32_t key0 = seg0 + b * 32 + (tid % 2) * 16;
      nv = tid < 32 ? std::clamp(kend - key0, 0, 16) : 0;
      if (nv > 0) {
        const int32_t in_page = key0 % int32_t(kPage), hp = table[slot * pages + key0 / int32_t(kPage)] * n_head_kv + h;
        const int32_t at = hp * int32_t(kPage * D) + ((in_page / 16) * (D / 8) + dt) * 128;
        Braw = esimd::block_load<uint32_t, 32 * kElem<Q8>>(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(vc) + at * kElem<Q8>));
        if constexpr (Q8) Bsc = esimd::block_load<sycl::half, 16>(vs + hp * int32_t(kPage * D / 16) + ((in_page / 16) * (D / 16) + dt / 2) * 16);
      }
    };
    auto store = [&](uint32_t buf) SYCL_ESIMD_FUNCTION {
      esimd::simd<sycl::half, 128> sb;
#pragma unroll
      for (int i = 0; i < 8; ++i) sb.select<16, 1>(i * 16) = sycl::half(Abeta[i]);
      esimd::slm_block_store<sycl::half, 128>(buf + kBBuf + tid * 256, Araw * sb);
      if (tid < 32) {
        esimd::simd<sycl::half, 128> B = 0;
        if (nv > 0) {
          // Element (position k, dim n) is at (k/2)*16 + n*2 + k%2. Positions from kend on are stale (or never
          // written), and their probabilities zero; they are zeroed here so that no NaN there reaches the sum.
          if constexpr (Q8) {
            esimd::simd<sycl::half, 16> sc = Bsc;
            sc.merge(esimd::simd<sycl::half, 16>(0), esimd::simd<int32_t, 16>(0, 1) >= nv);
            esimd::simd<sycl::half, 128> pat;
#pragma unroll
            for (int r = 0; r < 8; ++r) pat.select<16, 1>(16 * r) = sc.template replicate_vs_w_hs<8, 0, 2, 1>(2 * r);
            const esimd::simd<int8_t, 128> q8 = Braw.template bit_cast_view<int8_t>();
            B = esimd::simd<sycl::half, 128>(q8) * pat;
          } else {
            if (nv < 16) {
              // Row r of the tile (8 dwords) holds positions 2r and 2r+1 of each dimension: clear the halves past
              // nv with a scalar mask a row, which needs no more registers than the tile.
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                const uint32_t keep = (2 * r < nv ? 0xFFFFu : 0u) | (2 * r + 1 < nv ? 0xFFFF0000u : 0u);
                Braw.template select<8, 1>(8 * r) = Braw.template select<8, 1>(8 * r) & keep;
              }
            }
            B = Braw.template bit_cast_view<sycl::half>();
          }
        }
        esimd::slm_block_store<sycl::half, 128>(buf + tid * 256, B);
      }
    };
    esimd::simd<float, 64> acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[r][c] = 0;
    load(0);
    store(0);
    esimd::barrier();
    for (int b = 0; b < nb; ++b) {
      const uint32_t cur = (b & 1) * kBuf, nxt = kBuf - cur;
      if (b + 1 < nb) load(b + 1);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        esimd::simd<sycl::half, 128> A[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) A[r] = esimd::slm_block_load<sycl::half, 128>(cur + kBBuf + ((wi * 2 + r) * 2 + hh) * 256);
        esimd::simd<sycl::half, 128> B = esimd::slm_block_load<sycl::half, 128>(cur + (wj * 4 * 2 + hh) * 256);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          esimd::simd<sycl::half, 128> Bn;
          if (c + 1 < 4) Bn = esimd::slm_block_load<sycl::half, 128>(cur + ((wj * 4 + c + 1) * 2 + hh) * 256);
#pragma unroll
          for (int r = 0; r < 2; ++r) acc[r][c] = xmxd::dpas<8, 8, float>(acc[r][c], B, A[r]);
          B = Bn;
        }
      }
      if (b + 1 < nb) store(nxt);
      esimd::barrier();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int32_t row = (tm * 32 + wi * 2 + r) * 8 + i;
        if (row >= rows) break;
        const float a = first ? 0.0f : alpha[row];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          float* o = orun + row * D + tn * 128 + (wj * 4 + c) * 8;
          esimd::simd<float, 8> v = acc[r][c].template select<8, 1>(i * 8);
          if (!first) v += a * esimd::block_load<float, 8>(o);
          esimd::block_store<float, 8>(o, v);
        }
      }
  }
};

// One chunk's attention over the global cache in segments; qt holds its Q tiles (K/V head h's at + h * tph). The K/V heads
// run one after the other on the scratch's buffers, or, when the scratch has lent memory that holds several heads' (Inkling's
// full layers: their P.V alone would be 12 work-groups a head at 1,024-token chunks), that many in each launch. BI: Inkling's
// bias (ba: the chunk's R tiles) and sink, which starts each row's softmax (m = sink, l = 1).
template <int D, int G, bool Q8, bool BI = false>
void run_segments(sycl::queue& q, const sycl::half* qt, const Tokens& tok, const Cache& c, int64_t n_head, const int64_t* ch, float* out,
                  Scratch& scratch, const BiasArgs& ba = {}) {
  const int32_t base = int32_t(ch[0]), rows = int32_t(ch[2]), kend = int32_t(ch[4] + 1), kfirst = int32_t(ch[5]) / 32 * 32;
  const int32_t H2 = int32_t(c.n_head_kv), tph = (rows + 7) / 8, R = (rows + 255) / 256 * 256, H = int32_t(n_head);
  const int32_t* last = tok.hi ? tok.hi : tok.pos;
  const int32_t first_pos = int32_t(ch[4] - ch[1] + 1);  // the chunk's tokens are consecutive positions (BI)
  const sycl::half* tv8 = ba.tv8;
  constexpr int TS = D == 128 ? 32 : 128, NT = kSeg / TS, NB = TS == 32 ? 0 : NT;  // the statistics' tiles: keys, count, betas
  const size_t p_halves = size_t(R) * kSeg, st_floats = SegStats::floats(R, D, NT, NB);
  const size_t head_bytes = p_halves * sizeof(sycl::half) + st_floats * sizeof(float);
  int32_t NH = 1;
  sycl::half* P;
  float* stat;
  if (scratch.lent && scratch.lent_bytes >= head_bytes) {
    NH = int32_t(std::min<size_t>(size_t(H2), scratch.lent_bytes / head_bytes));
    P = static_cast<sycl::half*>(scratch.lent);
    stat = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch.lent) + size_t(NH) * p_halves * sizeof(sycl::half));
  } else {
    P = grow(q, scratch.p, scratch.p_halves, p_halves, "attention segment probabilities");
    stat = grow(q, scratch.stat, scratch.stat_floats, st_floats, "attention segment statistics");
  }
  const SegStats st(stat, R, NT, NB);
  const int32_t ps = int32_t(p_halves), ss = int32_t(st_floats);
  const float* sink = ba.sink;
  for (int32_t h0 = 0; h0 < H2; h0 += NH) {
    const int32_t nh = std::min(NH, H2 - h0);
    for (int32_t s0 = kfirst; s0 < kend; s0 += kSeg) {
      const int32_t kseg = std::min(kSeg, kend - s0), nk = (kseg + 127) / 128, nb = (kseg + 31) / 32, first = s0 == kfirst;
      const int32_t nt = (kseg + TS - 1) / TS;
      const sycl::nd_range<3> qk_range(sycl::range<3>(size_t(nh), size_t(R / 16), size_t(nk * 4)), sycl::range<3>(1, 16, 4));
      if constexpr (D == 128) {
        // Key tiles [0, band) are before every row's extent (no bias, no mask); [band, nk) come within it (BAND).
        const int64_t x = int64_t(first_pos) - ba.extent + 1 - s0 - 127;
        const int32_t band = int32_t(std::min<int64_t>(nk, x <= 0 ? 0 : (x + 127) / 128));
        auto go = [&](auto qk, int32_t t0, int32_t t1) {
          if (t1 <= t0) return;
          qk.tn0 = t0;
          qk.p_stride = ps, qk.st_stride = ss;
          qk.rt = ba.rt, qk.tv8 = tv8, qk.n_tiles = ba.n_tiles, qk.extent = ba.extent;
          log_ev(q.parallel_for(sycl::nd_range<3>(sycl::range<3>(size_t(nh), size_t(R / 16), size_t((t1 - t0) * 4)), sycl::range<3>(1, 16, 4)), qk));
        };
        go(SegQK128<G, Q8, false>{qt, tok.slot, last, c.table, c.k, c.ks, P, st.mt, st.lt, int32_t(c.pages), H2, base, rows, tph, R, s0, kend, h0, 0}, 0, band);
        go(SegQK128<G, Q8, true>{qt, tok.slot, last, c.table, c.k, c.ks, P, st.mt, st.lt, int32_t(c.pages), H2, base, rows, tph, R, s0, kend, h0, 0}, band, nk);
      } else {
        SegQK<D, G, Q8> qk{qt, tok.slot, last, c.table, c.k, c.ks, P, st.mt, st.lt, st.mrun, int32_t(c.pages),
                                   H2, base,     rows,    tph,     R,   s0,   kend, first, h0};
        qk.lo_of = tok.lo;
        qk.p_stride = ps, qk.st_stride = ss;
        log_ev(q.parallel_for(qk_range, qk));
      }
      log_ev(q.parallel_for(sycl::range<2>(size_t(nh), size_t(R)), [=](sycl::id<2> id) {
        const int32_t hh = int32_t(id[0]), row = int32_t(id[1]);
        const SegStats sh(st.mt + hh * ss, R, NT, NB);
        float m_old = first ? kNegBig : sh.mrun[row], l_old = first ? 0.0f : sh.lrun[row];
        if constexpr (BI)
          if (first && row < rows) m_old = sink[(base + row / G) * H + (h0 + hh) * G + row % G], l_old = 1.0f;
        float mn = m_old;
        for (int32_t t = 0; t < nt; ++t) mn = sycl::fmax(mn, sh.mt[t * R + row]);
        const float a = sycl::exp(m_old - mn);
        float l = a * l_old;
        for (int32_t t = 0; t < nt; ++t) {
          const float b = sycl::exp(sh.mt[t * R + row] - mn);
          if constexpr (NB > 0) sh.beta[t * R + row] = b;
          l += b * sh.lt[t * R + row];
        }
        sh.mrun[row] = mn, sh.lrun[row] = l, sh.alpha[row] = a;
      }));
      SegPV<D, Q8, TS> pv{P, st.beta, st.alpha, st.orun, tok.slot, c.table, c.v, c.vs, int32_t(c.pages), H2, base, rows, R, s0, kend, nb, first, h0};
      pv.p_stride = ps, pv.st_stride = ss;
      pv.mt = st.mt, pv.mrun = st.mrun;
      log_ev(q.parallel_for(sycl::nd_range<3>(sycl::range<3>(size_t(nh), size_t(R / 16), size_t(D / 32)), sycl::range<3>(1, 16, 4)), pv));
    }
    log_ev(q.parallel_for(sycl::range<3>(size_t(nh), size_t(rows), size_t(D)), [=](sycl::id<3> id) {
      const int32_t hh = int32_t(id[0]), row = int32_t(id[1]), d = int32_t(id[2]);
      const SegStats sh(st.mt + hh * ss, R, NT, NB);
      out[((base + row / G) * H + (h0 + hh) * G + row % G) * D + d] = sh.orun[row * D + d] / sh.lrun[row];
    }));
  }
}

template <int D, int G, bool Q8, bool BI = false>
void run(sycl::queue& q, const float* Q, const Tokens& tok, const TileList& list, const int32_t* tiles, const Cache& c,
         int64_t n_head, float scale, float* out, Scratch& scratch, const Bias* bias = nullptr) {
  // The 256-dim decode slices 32 dims per thread: at 64, Flash's P.V output (8 x 64 floats)
  // spilled 928 B; at 32 it fits the 128-register budget and the tile gets twice the threads.
  constexpr int S = D == 256 ? 32 : kSlice;
  constexpr int P = Flash<D, G, Q8, S>::P, QT = D >= 512 ? 6 : 12;
  const int64_t n_tiles = list.size();
  if (list.per_group != QT) throw std::runtime_error("attention: tile list grouped for another head size");
  const int32_t H = int32_t(n_head);
  const int32_t* last = tok.hi ? tok.hi : tok.pos;  // the last key each token sees
  // Query tiles in fp16, the A operands of Q.K^T: [tile][D/16][8 rows][16].
  sycl::half* qt = grow(q, scratch.q, scratch.q_halves, size_t(n_tiles * kRows * D), "attention query tiles");
  log_ev(q.parallel_for(sycl::range<3>(size_t(n_tiles), kRows, D), [=](sycl::id<3> id) {
    const int32_t tile = int32_t(id[0]), i = int32_t(id[1]), d = int32_t(id[2]);
    const int32_t base = tiles[tile * 4], rows = tiles[tile * 4 + 1], r = tiles[tile * 4 + 2] + i, kvh = tiles[tile * 4 + 3];
    float v = 0;
    if (r < rows) v = Q[((base + r / G) * H + kvh * G + r % G) * D + d] * scale;
    qt[tile * kRows * D + (d / 16) * 128 + i * 16 + d % 16] = sycl::half(v);
  }));
  BiasArgs ba = {};
  if constexpr (BI) {
    if (tok.lo || tok.hi) throw std::runtime_error("attention: the bias takes causal tokens only");
    // R as the A operands of the bias dpas: [tile][8 rows][16] fp16.
    sycl::half* rt = grow(q, scratch.rt, scratch.rt_halves, size_t(n_tiles * kRows * 16), "attention R tiles");
    const float* R = bias->R;
    log_ev(q.parallel_for(sycl::range<3>(size_t(n_tiles), kRows, 16), [=](sycl::id<3> id) {
      const int32_t tile = int32_t(id[0]), i = int32_t(id[1]), k = int32_t(id[2]);
      const int32_t base = tiles[tile * 4], rows = tiles[tile * 4 + 1], r = tiles[tile * 4 + 2] + i, kvh = tiles[tile * 4 + 3];
      rt[(tile * kRows + i) * 16 + k] = sycl::half(r < rows ? R[((base + r / G) * H + kvh * G + r % G) * 16 + k] : 0.0f);
    }));
    const sycl::half* tv = bias->table_tiles;
    if (!tv) {
      tv = grow(q, scratch.tv, scratch.tv_halves, bias_table_halves(bias->extent), "attention bias table");
      bias_table(q, bias->table, bias->extent, scratch.tv);
    }
    ba = BiasArgs{rt, tv, bias->sink, int32_t((bias->extent + 2 * kBiasPad) / 8), int32_t(bias->extent)};
    ba.table = bias->table;
  }
  // Enough threads to fill the card: when there are few tiles (decode), split each tile's keys.
  // Each block costs a thread several microseconds of load latency, so short splits win, but every
  // split adds partials to merge. Up to 4k keys the splits are as measured on 2026-10-24 (at least
  // 4 blocks, at most 32 splits); beyond, at most kPerSplitMax blocks a split, with the two-level
  // merge below (2026-10-26: global8 decode at 16k keys 470 -> 302 us; kPerSplitMax 4 gave 366).
  auto split = [&](const sycl::half* qt, const int32_t* tiles, int64_t n_tiles, int64_t max_keys) {
    const int64_t splits = split_count(n_tiles, max_keys, P);
    int32_t sp = int32_t(splits);
    float* part = splits > 1 ? grow(q, scratch.part, scratch.part_floats, size_t(n_tiles * splits * part_stride(D)), "attention split partials") : nullptr;
    float* const part_in = part;
    const sycl::nd_range<2> nd(sycl::range<2>(size_t(splits), size_t(n_tiles * P)), sycl::range<2>(1, P));
    if constexpr (BI) {
      Flash<D, G, Q8, S, false, true> k{qt, tiles, tok.slot, last, c.k, c.v, c.ks, c.vs, c.table, int32_t(c.pages), int32_t(c.window),
                                        int32_t(c.n_head_kv), H, sp, out, part};
      k.ba = ba;
      log_ev(q.parallel_for(nd, k));
    } else if (tok.lo) {
      Flash<D, G, Q8, S, true> k{qt, tiles, tok.slot, last, c.k, c.v, c.ks, c.vs, c.table, int32_t(c.pages), int32_t(c.window),
                                 int32_t(c.n_head_kv), H, sp, out, part};
      k.lo_of = tok.lo;
      log_ev(q.parallel_for(nd, k));
    } else {
      log_ev(q.parallel_for(nd, Flash<D, G, Q8, S>{qt, tiles, tok.slot, last, c.k, c.v, c.ks, c.vs, c.table, int32_t(c.pages), int32_t(c.window),
                                            int32_t(c.n_head_kv), H, sp, out, part}));
    }
    if (splits == 1) return;
    // Each work-item of the merge below loops over every split, which at 128 splits was half of
    // the decode time: past 8 splits, first fold each group of 8 consecutive splits into one
    // partial in the same layout (the same rescaling as the merge), level by level between the two partial
    // buffers, then merge those. Dimensions run fastest across work-items so that the partials are read in
    // 128-byte runs (with the splits fastest, the fold was 92 us of a 750 us decode step at 128k keys).
    for (bool to2 = true; sp > 8; to2 = !to2) {
      const int32_t sp2 = (sp + 7) / 8;
      float* dst = to2 ? grow(q, scratch.part2, scratch.part2_floats, size_t(n_tiles) * sp2 * part_stride(D), "attention folded partials") : part_in;
      const float* src = part;
      log_ev(q.parallel_for(sycl::range<3>(size_t(n_tiles) * kRows, size_t(sp2), D), [=](sycl::id<3> id) {
        const int32_t tile = int32_t(id[0]) / kRows, i = int32_t(id[0]) % kRows, g = int32_t(id[1]), d = int32_t(id[2]);
        const int32_t rows = tiles[tile * 4 + 1], r = tiles[tile * 4 + 2] + i;
        if (r >= rows) return;
        const float* p = src + tile * sp * part_stride(D);
        float* o2 = dst + (tile * sp2 + g) * part_stride(D);
        float mg = kNegBig, lg = 0, o = 0;
        for (int32_t s = g * 8; s < g * 8 + 8 && s < sp; ++s)
          if (p[s * part_stride(D) + kRows * D + kRows + i] > 0) mg = sycl::fmax(mg, p[s * part_stride(D) + kRows * D + i]);
        for (int32_t s = g * 8; s < g * 8 + 8 && s < sp; ++s) {
          const float* ps = p + s * part_stride(D);
          const float ls = ps[kRows * D + kRows + i];
          if (ls == 0) continue;
          const float w = sycl::exp(ps[kRows * D + i] - mg);
          lg += ls * w;
          o += ps[i * D + d] * w;
        }
        o2[i * D + d] = o;
        if (d == 0) o2[kRows * D + i] = mg, o2[kRows * D + kRows + i] = lg;
      }));
      sp = sp2;
      part = dst;
    }
    log_ev(q.parallel_for(sycl::range<3>(size_t(n_tiles), kRows, D), [=](sycl::id<3> id) {
      const int32_t tile = int32_t(id[0]), i = int32_t(id[1]), d = int32_t(id[2]);
      const int32_t base = tiles[tile * 4], rows = tiles[tile * 4 + 1], r = tiles[tile * 4 + 2] + i, kvh = tiles[tile * 4 + 3];
      if (r >= rows) return;
      const float* p = part + tile * sp * part_stride(D);
      float mx = kNegBig;
      for (int32_t s = 0; s < sp; ++s)
        if (p[s * part_stride(D) + kRows * D + kRows + i] > 0) mx = sycl::fmax(mx, p[s * part_stride(D) + kRows * D + i]);
      float lsum = 0, o = 0;
      for (int32_t s = 0; s < sp; ++s) {
        const float* ps = p + s * part_stride(D);
        const float ls = ps[kRows * D + kRows + i];
        if (ls == 0) continue;  // a split with no keys for this row
        const float w = sycl::exp(ps[kRows * D + i] - mx);
        lsum += ls * w;
        o += ps[i * D + d] * w;
      }
      out[((base + r / G) * H + kvh * G + r % G) * D + d] = o / lsum;
    }));
  };
  // The global layers' long chunks: attention in segments, each chunk on its own; the step's other chunks
  // (decode tokens beside a prefill) each through the split kernel, their tiles being a contiguous run.
  // Inkling's full layers (BI) the same way (DECISIONS 2026-11-26), the bias in Q.K^T's epilogue and the sink in the combining.
  if constexpr (D == 512 || (D == 256 && G == 8) || (D == 128 && G == 3 && BI)) {
    bool any = false;
    for (size_t i = 0; i < list.chunks.size(); i += 6) any |= list.chunks[i + 1] >= kSegMinTokens;
    static const bool no_segments = BI && std::getenv("EKLOW_ATTN_NO_SEGMENTS");  // Inkling's full layers on FlashGroup, to compare
    if (any && c.window == 0 && c.table && !no_segments) {
      if constexpr (BI && D == 128) {
        sycl::half* t8 = grow(q, scratch.tv8, scratch.tv8_halves, bias_table8_halves(ba.extent), "attention bias table at 8 alignments");
        bias_table8(q, ba.table, ba.extent, t8);
        ba.tv8 = t8;
      }
      for (size_t i = 0; i < list.chunks.size(); i += 6) {
        const int64_t* ch = &list.chunks[i];
        BiasArgs bc = ba;
        if constexpr (BI) bc.rt = ba.rt + ch[3] * kRows * 16;
        if (ch[1] >= kSegMinTokens) run_segments<D, G, Q8, BI>(q, qt + ch[3] * kRows * D, tok, c, n_head, ch, out, scratch, bc);
        else split(qt + ch[3] * kRows * D, tiles + 4 * ch[3], c.n_head_kv * ((ch[2] + 7) / 8), ch[4] - ch[5] + 1);
      }
      return;
    }
  }
  // Enough groups to fill the card (a prefill chunk): the group kernel, one pass over the keys.
  if (list.n_groups() * FlashGroup<D, G, QT, Q8, BI>::NT >= 8192) {
    FlashGroup<D, G, QT, Q8, BI> k{qt,   tiles, tiles + 4 * n_tiles, tok.slot, last, c.k, c.v, c.ks, c.vs, c.table, int32_t(c.pages),
                                   int32_t(c.window), int32_t(c.n_head_kv), H, out};
    k.lo_of = tok.lo;
    k.ba = ba;
    constexpr int NT = FlashGroup<D, G, QT, Q8, BI>::NT;
    q.parallel_for(sycl::nd_range<1>(size_t(list.n_groups() * NT), NT), k);
    return;
  }
  split(qt, tiles, n_tiles, list.max_keys);
}


}  // namespace

void attend(sycl::queue& q, const float* Q, const Tokens& tok, const TileList& list, const int32_t* packed, const Cache& c,
            int64_t n_head, float scale, float* out, Scratch& scratch) {
  if (list.size() == 0) return;
  const int64_t group = n_head / c.n_head_kv;
  if (c.head_dim == 256 && group == 2) {
    if (c.int8()) run<256, 2, true>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
    else run<256, 2, false>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
  } else if (c.head_dim == 128 && group == 4) {
    // The DFlash drafts' layers (src/model/dflash2_fast.cpp): 32 query heads over 8 K/V heads of 128, a ring in fp16 (the sliding
    // layers) or, for the full layer of a plain DFlash draft, in int8.
    if (c.int8()) run<128, 4, true>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
    else run<128, 4, false>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
  } else if (c.head_dim == 128 && group == 8 && !c.int8()) {
    // RadixArk's Qwen 4 DFlash 2 draft (src/model/dflash2_fast.cpp): 16 query heads over 2 K/V heads of 128, a ring in fp16.
    run<128, 8, false>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
  } else if (c.head_dim == 128 && group == 3 && !c.int8()) {
    // Inkling 2 Mini's layers without the bias (the speed reference of the Bias overload): 24 query heads over 8 K/V heads of 128.
    run<128, 3, false>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
  } else if (c.head_dim == 128 && group == 2 && !c.int8()) {
    // Qwen3-Reranker-0.6B's (src/model/rerank_qwen3.hpp): 16 query heads over 8 K/V heads of 128, an fp16 cache of one pass.
    run<128, 2, false>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
  } else if (c.head_dim == 256 && group == 4 && !c.int8()) {
    // 8 query heads over 2 K/V heads of 256 in fp16: Bolt's sliding layers (a ring) and Qwen3.5-0.8B's (vega's reader,
    // src/vega/reader.hpp: a cache of one prompt).
    run<256, 4, false>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
  } else if (c.head_dim == 512 && group == 16) {
    if (c.int8()) run<512, 16, true>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
    else run<512, 16, false>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
  } else if (c.head_dim == 512 && group == 8) {
    // The 26B's global layers: 2 K/V heads, 8 query heads each.
    if (c.int8()) run<512, 8, true>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
    else run<512, 8, false>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
  } else if (c.head_dim == 512 && group == 4) {
    // EmbeddingGemma 2's global layers (1 K/V head, 4 query heads, an fp16 cache of the pass) and Bolt's (2 K/V heads, 8
    // query heads), whose cache may be int8.
    if (c.int8()) run<512, 4, true>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
    else run<512, 4, false>(q, Q, tok, list, packed, c, n_head, scale, out, scratch);
  } else throw std::runtime_error("attention: no kernel for head_dim " + std::to_string(c.head_dim) + ", group " + std::to_string(group));
}

size_t bias_table_halves(int64_t extent) { return size_t((extent + 2 * kBiasPad) * 16); }

void bias_table(sycl::queue& q, const float* table, int64_t extent, sycl::half* out) {
  if (extent % 8) throw std::runtime_error("attention: the bias table's extent is not a multiple of 8");
  const int32_t ext = int32_t(extent);
  // Tile t holds u = 8 t + n, d = extent + 31 - u; element (k, n) at (k / 2) * 16 + n * 2 + k % 2.
  q.parallel_for(sycl::range<1>(bias_table_halves(extent)), [=](sycl::id<1> id) {
    const int32_t e = int32_t(id[0]), t = e / 128, w = e % 128, k = (w / 16) * 2 + w % 2, n = (w % 16) / 2, u = t * 8 + n;
    const int32_t d = ext + kBiasPad - 1 - u;
    out[e] = sycl::half(d >= 0 && d < ext ? table[d * 16 + k] : 0.0f);
  });
}

void attend(sycl::queue& q, const float* Q, const Tokens& tok, const TileList& list, const int32_t* packed, const Cache& c,
            int64_t n_head, float scale, const Bias& bias, float* out, Scratch& scratch) {
  if (list.size() == 0) return;
  if (c.head_dim != 128 || n_head != 3 * c.n_head_kv || bias.n_rel != 16)
    throw std::runtime_error("attention: the bias is written for head 128, group 3, 16 values a head");
  if (c.int8()) run<128, 3, true, true>(q, Q, tok, list, packed, c, n_head, scale, out, scratch, &bias);
  else run<128, 3, false, true>(q, Q, tok, list, packed, c, n_head, scale, out, scratch, &bias);
}

void reserve(sycl::queue& q, Scratch& s, int64_t max_tiles, int64_t max_chunk_rows, int64_t n_head_kv, int64_t head_dim, int64_t group,
             int64_t max_keys, int64_t bias_extent) {
  // Every buffer is written once (zeroed) so that the driver has committed it before anyone reads the card's free memory.
  auto fill = [&](auto* p, size_t n) {
    if (p && n) q.memset(p, 0, n * sizeof(*p));
  };
  grow(q, s.q, s.q_halves, size_t(max_tiles * kRows * head_dim));
  fill(s.q, s.q_halves);
  if (bias_extent > 0) {
    grow(q, s.rt, s.rt_halves, size_t(max_tiles * kRows * 16));
    grow(q, s.tv, s.tv_halves, bias_table_halves(bias_extent));
    grow(q, s.tv8, s.tv8_halves, bias_table8_halves(bias_extent));
    fill(s.tv8, s.tv8_halves);
    fill(s.rt, s.rt_halves);
    fill(s.tv, s.tv_halves);
  }
  if (max_keys > 0) {
    // The split launch's partials at the largest shape it can see: any tile count up to max_tiles, keys up to max_keys. P is the
    // threads a tile takes (head 256: 8, else D / 64); the first fold level goes to part2, later ones back to part.
    const int64_t P = head_dim == 256 ? 8 : head_dim / kSlice, stride = part_stride(int32_t(head_dim));
    int64_t most = 0, most2 = 0;
    for (int64_t t = 1; t <= max_tiles; ++t) {
      const int64_t sp = split_count(t, max_keys, P);
      if (sp > 1) most = std::max(most, t * sp * stride);
      if (sp > 8) most2 = std::max(most2, t * ((sp + 7) / 8) * stride);
    }
    if (most) grow(q, s.part, s.part_floats, size_t(most)), fill(s.part, s.part_floats);
    if (most2) grow(q, s.part2, s.part2_floats, size_t(most2)), fill(s.part2, s.part2_floats);
  }
  if (head_dim == 512 || (head_dim == 256 && group == 8)) {
    const int64_t R = (max_chunk_rows + 255) / 256 * 256;
    grow(q, s.p, s.p_halves, size_t(R * kSeg));
    grow(q, s.stat, s.stat_floats, SegStats::floats(R, head_dim));
    fill(s.p, s.p_halves);
    fill(s.stat, s.stat_floats);
  }
  q.wait();
}

void write(sycl::queue& q, const float* K, const float* V, const Tokens& tok, const Cache& cache) {
  const Cache c = cache;
  const Tokens t = tok;
  const int32_t D = int32_t(c.head_dim), Hkv = int32_t(c.n_head_kv), pages = int32_t(c.pages);
  // Where element (position n of its page, dim d) of head page hp goes, in elements.
  auto k_at = [=](int32_t hp, int32_t n, int32_t d) {
    return hp * int32_t(kPage) * D + ((n / 8) * (D / 16) + d / 16) * 128 + ((d % 16) / 2) * 16 + (n % 8) * 2 + d % 2;
  };
  auto v_at = [=](int32_t hp, int32_t n, int32_t d) {
    return hp * int32_t(kPage) * D + ((n / 16) * (D / 8) + d / 8) * 128 + ((n % 16) / 2) * 16 + (d % 8) * 2 + n % 2;
  };
  auto head_page = [=](int32_t i, int32_t h, int32_t& n) {
    const int32_t pos = t.pos[i], logical = pos / int32_t(kPage), slot = t.slot[i];
    n = pos % int32_t(kPage);
    const int32_t phys = c.table ? c.table[slot * pages + logical] : slot * pages + logical % pages;
    return phys * Hkv + h;
  };
  if (!c.int8()) {
    q.parallel_for(sycl::range<3>(size_t(t.n), size_t(Hkv), size_t(D)), [=](sycl::id<3> id) {
      const int32_t i = int32_t(id[0]), h = int32_t(id[1]), d = int32_t(id[2]);
      int32_t n;
      const int32_t hp = head_page(i, h, n), src = (i * Hkv + h) * D + d;
      static_cast<sycl::half*>(c.k)[k_at(hp, n, d)] = sycl::half(K[src]);
      static_cast<sycl::half*>(c.v)[v_at(hp, n, d)] = sycl::half(V[src]);
    });
    return;
  }
  // int8: a work-item per 16 dimensions, which share a scale.
  q.parallel_for(sycl::range<3>(size_t(t.n), size_t(Hkv), size_t(D / 16)), [=](sycl::id<3> id) {
    const int32_t i = int32_t(id[0]), h = int32_t(id[1]), d0 = int32_t(id[2]) * 16;
    int32_t n;
    const int32_t hp = head_page(i, h, n), src = (i * Hkv + h) * D + d0, sat = hp * int32_t(kPage) * (D / 16);
    for (int which = 0; which < 2; ++which) {
      const float* x = (which ? V : K) + src;
      float amax = 0;
      for (int e = 0; e < 16; ++e) amax = sycl::fmax(amax, sycl::fabs(x[e]));
      const float scale = amax / 127.0f, inv = scale != 0 ? 1.0f / scale : 0.0f;
      int8_t* dst = static_cast<int8_t*>(which ? c.v : c.k);
      for (int e = 0; e < 16; ++e) dst[which ? v_at(hp, n, d0 + e) : k_at(hp, n, d0 + e)] = int8_t(sycl::round(x[e] * inv));
      if (which) c.vs[sat + ((n / 16) * (D / 16) + d0 / 16) * 16 + n % 16] = sycl::half(scale);
      else c.ks[sat + ((n / 8) * (D / 16) + d0 / 16) * 8 + n % 8] = sycl::half(scale);
    }
  });
}

}  // namespace eklow::attn
