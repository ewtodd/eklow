// DeltaNet's scan in the chunkwise (WY / UT-transform) form on the matrix units, for prefill steps (see gdn.hpp's Scratch).
//
// The recurrence per value head (state S [128 v][128 k], per token: S *= eg; d = beta (v - S k); S += d k^T; o = S q) over a
// chunk of 64 tokens, with cg the inclusive cumulative log decay inside the chunk and A the strictly lower matrix
// A[i][j] = beta_i (k_i . k_j) exp(cg_i - cg_j):
//   (I + A) [W | U] = [beta exp(cg) k | beta v]                    (forward substitution; W [64][128 k], U [64][128 v])
//   Vn = U - W S^T                                                  (the chunk's corrections, [64][128 v])
//   o  = (q exp(cg)) S^T + (Q K^T . exp(cg_i - cg_j), j <= i) Vn    (q is already scaled)
//   S  = exp(cg_63) S + Vn^T (k exp(cg_63 - cg))
// Two kernels per round of chunks. prep (a work-group of 32 threads per chunk and head, no dependence between chunks) builds A with
// dpas, solves for W and U in registers (a thread a column slice of 8: the rows of W are 64 registers), and writes the operands the
// scan kernel multiplies, as fp16 dpas tiles (B operand layouts, or the accumulator's for U):
//   rec[W]  B tiles (t tile, k step): B(kdim, t) = W[t][kdim]       64 tiles
//   rec[Q]  the same for q exp(cg)                                  64 tiles
//   rec[A]  B tiles (t tile, s step of 16): B(s, t) = (Q K^T . decay)[t][s], lower triangle        32 tiles
//   rec[K]  B tiles (t step of 16, kdim tile): B(t, kdim) = k exp(cg_63 - cg)[t][kdim]            64 tiles
//   rec[U]  C tiles (v tile, t tile) of U^T: C(v, t) = U[t][v]       128 tiles of 64
// scan carries the state as C tiles (8 value rows x 8 keys) a thread, a thread 8 value rows (the work of different value rows is
// independent given W, U, ...), chunk after chunk of the round: everything on the state is a dpas. The state's fp16 copy feeds the
// dpas; the state itself stays fp32.
#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "kernels/gdn.hpp"

namespace eklow::gdn {

namespace esimd = sycl::ext::intel::esimd;
namespace xmxd = sycl::ext::intel::esimd::xmx;

namespace {

using esimd::simd;
using half = sycl::half;

constexpr int kOffW = 0, kOffQ = 8192, kOffA = 16384, kOffK = 20480, kOffU = 28672;
static_assert(kOffU + 8192 == kChunkRecHalves);

// Tasks of the prep kernel's first stage: a (t tile, step j of two s tiles) with 2j <= a.
constexpr int kTasks = 20;
constexpr int kTaskA[kTasks] = {0, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
constexpr int kTaskJ[kTasks] = {0, 0, 0, 1, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3};

// A operand (8 rows x 16 halves) from fp32 rows r0 + r (clamped to `last`) of a matrix with row stride ld, columns ks * 16.
SYCL_ESIMD_FUNCTION inline simd<half, 128> load_a(const float* base, int64_t ld, int r0, int ks, int last) {
  simd<half, 128> A;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int row = std::min(r0 + r, last);
    A.template select<16, 1>(r * 16) = simd<half, 16>(esimd::block_load<float, 16>(base + int64_t(row) * ld + ks * 16));
  }
  return A;
}

// B operand (16 k x 8 n) with B(k, n) = M[r0 + n][ks * 16 + k]: eight rows of 16, transposed at dword level.
SYCL_ESIMD_FUNCTION inline simd<half, 128> load_b_nk(const float* base, int64_t ld, int r0, int ks, int last) {
  simd<half, 128> R, B;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int row = std::min(r0 + r, last);
    R.template select<16, 1>(r * 16) = simd<half, 16>(esimd::block_load<float, 16>(base + int64_t(row) * ld + ks * 16));
  }
  auto Rd = R.template bit_cast_view<uint32_t>();
  auto Bd = B.template bit_cast_view<uint32_t>();
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) Bd.template select<8, 1>(kp * 8) = Rd.template select<8, 8>(kp);
  return B;
}

// A operand (8 rows m x 16 k) from two C tiles (8 x 8 floats: columns k 0..7 and 8..15).
SYCL_ESIMD_FUNCTION inline simd<half, 128> to_a(const simd<float, 64>& t0, const simd<float, 64>& t1) {
  simd<half, 64> h0 = t0, h1 = t1;
  simd<half, 128> A;
  auto Ad = A.template bit_cast_view<uint32_t>();
  auto d0 = h0.template bit_cast_view<uint32_t>();
  auto d1 = h1.template bit_cast_view<uint32_t>();
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    Ad.template select<4, 1>(m * 8) = d0.template select<4, 1>(m * 4);
    Ad.template select<4, 1>(m * 8 + 4) = d1.template select<4, 1>(m * 4);
  }
  return A;
}

// B operand (16 k x 8 n) from two C tiles (8 rows x 8 columns each) whose rows are n and columns k (0..7, 8..15).
SYCL_ESIMD_FUNCTION inline simd<half, 128> c_to_b(const simd<float, 64>& t0, const simd<float, 64>& t1) {
  simd<half, 64> h0 = t0, h1 = t1;
  simd<half, 128> B;
  auto Bd = B.template bit_cast_view<uint32_t>();
  auto d0 = h0.template bit_cast_view<uint32_t>();
  auto d1 = h1.template bit_cast_view<uint32_t>();
#pragma unroll
  for (int kp = 0; kp < 4; ++kp) {
    Bd.template select<8, 1>(kp * 8) = d0.template select<8, 4>(kp);
    Bd.template select<8, 1>((kp + 4) * 8) = d1.template select<8, 4>(kp);
  }
  return B;
}

struct Prep {
  static constexpr int kThreads = 32, kSlm = kChunkTokens * kChunkTokens * 2 + kThreads * 1024;
  const SlotStep* slots;
  const float *in, *gb;
  half* rec;
  float* glast;
  int32_t wc, round, n_slots, dbg;

  void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int e = int(it.get_group(0)), h = int(it.get_group(1)), tid = int(it.get_local_id(2));
    const int si = e / wc;
    if (si >= n_slots) return;
    const SlotStep st = slots[si];
    const int c = round * wc + e % wc;
    if (c * kChunkTokens >= st.n) return;
    const int nv = std::min(kChunkTokens, st.n - c * kChunkTokens), last = nv - 1;
    const int64_t row0 = int64_t(st.tok0) + int64_t(c) * kChunkTokens;
    const int kh = h % kKeyHeads;
    const float* qb = in + row0 * kChannels + kh * kHead;
    const float* kb = in + row0 * kChannels + kQk + kh * kHead;
    const float* vb = in + row0 * kChannels + 2 * kQk + h * kHead;
    half* rp = rec + (int64_t(e) * kValueHeads + h) * kChunkRecHalves;

    // exp(g), beta of the chunk's tokens (padding: no decay, beta 0), and the inclusive cumulative log decay
    const simd<int32_t, 64> idx(0, 1);
    const simd<uint32_t, 64> goff = simd<uint32_t, 64>(esimd::min(idx, simd<int32_t, 64>(last))) * uint32_t(64 * 4);
    simd<float, 64> egv = esimd::gather<float, 64>(gb + row0 * 64 + h, goff);
    simd<float, 64> betav = esimd::gather<float, 64>(gb + row0 * 64 + 32 + h, goff);
    egv.merge(simd<float, 64>(1.0f), idx >= nv);
    betav.merge(simd<float, 64>(0.0f), idx >= nv);
    const simd<float, 64> lg = esimd::log(esimd::max(egv, simd<float, 64>(1e-30f)));
    simd<float, 64> cgv;
    {
      float acc = 0;
#pragma unroll
      for (int i = 0; i < kChunkTokens; ++i) {
        acc += lg[i];
        cgv[i] = acc;
      }
    }
    const simd<float, 64> ecg = esimd::exp(cgv);

    // Stage 1: A (strictly lower, beta_i k_i.k_j exp(cg_i - cg_j)) into shared memory as fp16, and the B tiles of the intra-chunk
    // matrix Q K^T . decay, a task (t tile a, two s tiles 2j, 2j + 1) at a time.
    const simd<int32_t, 64> mi = idx >> 3, ni = idx & 7;
    for (int task = tid; task < kTasks; task += kThreads) {
      if (dbg & 1) break;
      const int a = kTaskA[task], j = kTaskJ[task];
      simd<float, 64> ckk0 = 0, ckk1 = 0, cqk0 = 0, cqk1 = 0;
#pragma clang loop unroll(disable)
      for (int ks = 0; ks < 8; ++ks) {
        const simd<half, 128> Ak = load_a(kb, kChannels, a * 8, ks, last), Aq = load_a(qb, kChannels, a * 8, ks, last);
        const simd<half, 128> B0 = load_b_nk(kb, kChannels, 2 * j * 8, ks, last), B1 = load_b_nk(kb, kChannels, (2 * j + 1) * 8, ks, last);
        ckk0 = xmxd::dpas<8, 8, float>(ckk0, B0, Ak);
        ckk1 = xmxd::dpas<8, 8, float>(ckk1, B1, Ak);
        cqk0 = xmxd::dpas<8, 8, float>(cqk0, B0, Aq);
        cqk1 = xmxd::dpas<8, 8, float>(cqk1, B1, Aq);
      }
      const simd<float, 8> cgt8 = cgv.template select<8, 1>(a * 8), bt8 = betav.template select<8, 1>(a * 8);
      const simd<float, 64> cgt = cgt8.template replicate_vs_w_hs<8, 1, 8, 0>(0), bt = bt8.template replicate_vs_w_hs<8, 1, 8, 0>(0);
      const simd<int32_t, 64> ti = a * 8 + mi;
#pragma unroll
      for (int b2 = 0; b2 < 2; ++b2) {
        const int b = 2 * j + b2;
        const simd<float, 8> cgs8 = cgv.template select<8, 1>(b * 8);
        const simd<float, 64> cgs = cgs8.template replicate<8>();
        const simd<float, 64> dec = esimd::exp(esimd::min(cgt - cgs, simd<float, 64>(0.0f)));
        const simd<int32_t, 64> si2 = b * 8 + ni;
        simd<float, 64> kk = (b2 ? ckk1 : ckk0) * bt * dec, qk = (b2 ? cqk1 : cqk0) * dec;
        kk.merge(simd<float, 64>(0.0f), si2 >= ti);  // strictly lower
        qk.merge(simd<float, 64>(0.0f), si2 > ti);
        if (b2) cqk1 = qk;
        else cqk0 = qk;
        if (b <= a) {
          simd<half, 64> kh = kk;
#pragma unroll
          for (int m = 0; m < 8; ++m) esimd::slm_block_store<half, 8>(uint32_t((a * 8 + m) * kChunkTokens + b * 8) * 2, kh.template select<8, 1>(m * 8));
        }
      }
      esimd::block_store<half, 128>(rp + kOffA + (a * 4 + j) * 128, c_to_b(cqk0, cqk1));
    }
    esimd::barrier();

    // Stage 2: the forward substitution (I + A) [W | U] = X on a column slice of 8 (threads 0-15: W's kdim columns, 16-31: U's v
    // columns), blockwise: block rows b of 8 tokens, the blocks below b through dpas (K = 16: two blocks) on the fp16 copy of the
    // solved rows kept in shared local memory ([64][8] a thread), the 8x8 block itself by 28 fused multiply-adds.
    if (dbg & 8) return;
    const bool isu = tid >= 16;
    const int sl = tid & 15;
    const float* src = (isu ? vb : kb) + sl * 8;
    const simd<float, 64> scale = isu ? betav : betav * ecg;
    const uint32_t wbase = kChunkTokens * kChunkTokens * 2 + uint32_t(tid) * 1024;  // after A: this thread's 64 rows of 8 halves
    {
      const simd<half, 128> z = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) esimd::slm_block_store<half, 128>(wbase + i * 256, z);
    }
    simd<int32_t, 128> lane16 = simd<int32_t, 128>(0, 1) & 15;
#pragma clang loop unroll(disable)
    for (int b = 0; b < ((dbg & 2) ? 0 : 8); ++b) {
      simd<float, 64> acc = 0;
#pragma clang loop unroll(disable)
      for (int cp = 0; cp < (b + 1) / 2; ++cp) {
        simd<half, 128> A, B;
#pragma unroll
        for (int r = 0; r < 8; ++r) A.template select<16, 1>(r * 16) = esimd::slm_block_load<half, 16>(uint32_t((b * 8 + r) * kChunkTokens + cp * 16) * 2);
        if (2 * cp + 1 >= b) A.merge(simd<half, 128>(0), lane16 >= 8);  // the pair's second block is b itself: unsolved
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
          B.template select<8, 2>(kp * 16) = esimd::slm_block_load<half, 8>(wbase + uint32_t(cp * 16 + 2 * kp) * 16);
          B.template select<8, 2>(kp * 16 + 1) = esimd::slm_block_load<half, 8>(wbase + uint32_t(cp * 16 + 2 * kp + 1) * 16);
        }
        acc = xmxd::dpas<8, 8, float>(acc, B, A);
      }
      simd<float, 8> x[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = std::min(b * 8 + r, last);
        x[r] = esimd::block_load<float, 8>(src + int64_t(row) * kChannels) * float(scale[b * 8 + r]) - acc.template select<8, 1>(r * 8);
      }
#pragma unroll
      for (int r = 1; r < 8; ++r) {
        const simd<float, 8> arow = simd<float, 8>(esimd::slm_block_load<half, 8>(uint32_t((b * 8 + r) * kChunkTokens + b * 8) * 2));
        simd<float, 8> s0 = 0, s1 = 0;
#pragma unroll
        for (int j = 0; j < r; ++j) {
          if (j & 1) s1 += x[j] * float(arow[j]);
          else s0 += x[j] * float(arow[j]);
        }
        x[r] -= s0 + s1;
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) esimd::slm_block_store<half, 8>(wbase + uint32_t(b * 8 + r) * 16, simd<half, 8>(x[r]));
    }

    if (dbg & 4) return;
    if (!isu) {
      // W and q exp(cg) as B tiles: this thread's 8 columns are half of a k step (dwords 4 * (sl & 1) .. +3 of each row's 8)
      const int j = sl >> 1, hf = sl & 1;
#pragma clang loop unroll(disable)
      for (int a = 0; a < 8; ++a) {
        simd<uint32_t, 32> pw, pq;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          simd<half, 8> wh = esimd::slm_block_load<half, 8>(wbase + uint32_t(a * 8 + n) * 16);
          pw.template select<4, 8>(n) = wh.template bit_cast_view<uint32_t>();
          const int row = std::min(a * 8 + n, last);
          simd<half, 8> qh = esimd::block_load<float, 8>(qb + int64_t(row) * kChannels + sl * 8) * float(ecg[a * 8 + n]);
          pq.template select<4, 8>(n) = qh.template bit_cast_view<uint32_t>();
        }
        esimd::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(rp + kOffW + (a * 8 + j) * 128 + hf * 64), pw);
        esimd::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(rp + kOffQ + (a * 8 + j) * 128 + hf * 64), pq);
      }
    } else {
      // U^T as C tiles (v tile sl), and k exp(cg_63 - cg) as B tiles (kdim tile sl)
#pragma clang loop unroll(disable)
      for (int tt = 0; tt < 8; ++tt) {
        simd<half, 64> Cu;
#pragma unroll
        for (int t = 0; t < 8; ++t) Cu.template select<8, 8>(t) = esimd::slm_block_load<half, 8>(wbase + uint32_t(tt * 8 + t) * 16);
        esimd::block_store<half, 64>(rp + kOffU + (sl * 8 + tt) * 64, Cu);
      }
      const simd<float, 64> kscale = esimd::exp(simd<float, 64>(float(cgv[kChunkTokens - 1])) - cgv);
#pragma clang loop unroll(disable)
      for (int ts = 0; ts < 4; ++ts) {
        simd<half, 16 * 8> R;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          const int row = std::min(ts * 16 + r, last);
          R.template select<8, 1>(r * 8) = simd<half, 8>(esimd::block_load<float, 8>(kb + int64_t(row) * kChannels + sl * 8) * float(kscale[ts * 16 + r]));
        }
        simd<half, 128> B;
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
          B.template select<8, 2>(kp * 16) = R.template select<8, 1>(2 * kp * 8);
          B.template select<8, 2>(kp * 16 + 1) = R.template select<8, 1>((2 * kp + 1) * 8);
        }
        esimd::block_store<half, 128>(rp + kOffK + (ts * 16 + sl) * 128, B);
      }
    }
    if (tid == 0) glast[e * kValueHeads + h] = float(ecg[kChunkTokens - 1]);
  }
};

// The scan kernel: a work-group of kThreads threads a (slot, head, kThreads * 8 * kVt value rows), a thread kVt tiles of 8 value rows. Its
// state lives in shared local memory as C tiles (8 value rows x 8 keys, fp32; 4 KB a value tile: the register file is 4 KB). Per chunk,
// per pair of t tiles j (4 of them): the dpas of the state's fp16 copy (converted a k step at a time) with W and q exp(cg), giving
// S W^T and S (q exp(cg))^T; Vn^T = U^T - S W^T becomes A operand j (kept in shared memory); o = S (q exp(cg))^T + the intra-chunk
// sum over A operands 0..j. Then the state: S = exp(cg_63) S + Vn^T k', four key tiles at a time. A B tile (W, q, A, k') is
// loaded once for the kVt value tiles of a thread: the operands' traffic through the cache (not the matrix units) bounds the scan.
// Loops are rolled: the code of a chunk is small (the instruction cache is not large).
struct ChunkScan {
  static constexpr int kVt = 1, kThreads = 8, kRows = 8 * kVt, kSlmThread = kVt * (4096 + 4 * 256);
  const SlotStep* slots;
  const half* rec;
  const float* glast;
  float* ssm;        // this layer, slot 0
  int64_t ssm_slot;  // floats between slots
  float* o;          // [rows][4096]
  int32_t wc, round, dbg;

  void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
    esimd::slm_init<kThreads * kSlmThread>();
    const int si = int(it.get_group(0)), h = int(it.get_group(1)), vs = int(it.get_global_id(2)), tid = int(it.get_local_id(2));
    if ((dbg & 256) && h >= 16) return;
    if ((dbg & 512) && (h >= 8 || vs >= 4)) return;
    const SlotStep st = slots[si];
    const int total_chunks = (st.n + kChunkTokens - 1) / kChunkTokens, c0 = round * wc;
    if (c0 >= total_chunks) return;
    const int nchunk = std::min(wc, total_chunks - c0);
    float* sp = ssm + int64_t(st.slot) * ssm_slot + (int64_t(h) * kHead + vs * kRows) * kHead;
    const uint32_t sb = uint32_t(tid) * kSlmThread;  // this thread's state in shared local memory: tile (vt, kt) at sb + (vt * 16 + kt) * 256; A operands after
    const uint32_t ab = sb + kVt * 4096;
    // The next chunk's operands (the W, q, A and k tiles: 224 of 256 bytes, a thread's 56 / kThreads) are prefetched while this one runs.
    auto prefetch_chunk = [&](int cl2) SYCL_ESIMD_FUNCTION {
      constexpr auto cached = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
      const half* p = rec + (int64_t(si * wc + cl2) * kValueHeads + h) * kChunkRecHalves + (tid * (224 / kThreads)) * 128;
#pragma unroll
      for (int i = 0; i < 224 / kThreads; ++i) esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t*>(p + i * 128), cached);
    };
#pragma clang loop unroll(disable)
    for (int v = 0; v < kRows; ++v) {
      simd<float, 128> row = esimd::block_load<float, 128>(sp + v * kHead);
#pragma unroll
      for (int kt = 0; kt < 16; ++kt) esimd::slm_block_store<float, 8>(sb + ((v / 8) * 16 + kt) * 256 + (v % 8) * 32, row.template select<8, 1>(kt * 8));
    }
#pragma clang loop unroll(disable)
    for (int cl = 0; cl < nchunk; ++cl) {
      const int e = si * wc + cl, c = c0 + cl, nv = std::min(kChunkTokens, st.n - c * kChunkTokens);
      const half* rp = rec + (int64_t(e) * kValueHeads + h) * kChunkRecHalves;
      const float eg = glast[e * kValueHeads + h];
      float* ob = o + (int64_t(st.tok0) + int64_t(c) * kChunkTokens) * kInner + int64_t(h) * kHead + vs * kRows;
      if (cl + 1 < nchunk && !(dbg & 128)) prefetch_chunk(cl + 1);

#pragma clang loop unroll(disable)
      for (int j = 0; j < 4; ++j) {
        simd<float, 64> P[kVt][2], Q[kVt][2];
#pragma unroll
        for (int vt = 0; vt < kVt; ++vt) P[vt][0] = P[vt][1] = Q[vt][0] = Q[vt][1] = 0;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          simd<half, 128> A[kVt];
#pragma unroll
          for (int vt = 0; vt < kVt; ++vt)
            A[vt] = to_a(esimd::slm_block_load<float, 64>(sb + (vt * 16 + 2 * ks) * 256), esimd::slm_block_load<float, 64>(sb + (vt * 16 + 2 * ks + 1) * 256));
          const half* w = rp + kOffW + ((2 * j) * 8 + ks) * 128;
          const simd<half, 128> w0 = ldb(w, dbg), w1 = ldb(w + 8 * 128, dbg);
#pragma unroll
          for (int vt = 0; vt < kVt; ++vt) {
            P[vt][0] = xmxd::dpas<8, 8, float>(P[vt][0], w0, A[vt]);
            P[vt][1] = xmxd::dpas<8, 8, float>(P[vt][1], w1, A[vt]);
          }
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          simd<half, 128> A[kVt];
#pragma unroll
          for (int vt = 0; vt < kVt; ++vt)
            A[vt] = to_a(esimd::slm_block_load<float, 64>(sb + (vt * 16 + 2 * ks) * 256), esimd::slm_block_load<float, 64>(sb + (vt * 16 + 2 * ks + 1) * 256));
          const half* qq = rp + kOffQ + ((2 * j) * 8 + ks) * 128;
          const simd<half, 128> q0 = ldb(qq, dbg), q1 = ldb(qq + 8 * 128, dbg);
#pragma unroll
          for (int vt = 0; vt < kVt; ++vt) {
            Q[vt][0] = xmxd::dpas<8, 8, float>(Q[vt][0], q0, A[vt]);
            Q[vt][1] = xmxd::dpas<8, 8, float>(Q[vt][1], q1, A[vt]);
          }
        }
        simd<float, 64> O[kVt][2];
#pragma unroll
        for (int vt = 0; vt < kVt; ++vt) {
          const half* up = rp + kOffU + ((vs * kVt + vt) * 8 + 2 * j) * 64;
          const simd<float, 64> v0 = simd<float, 64>(esimd::block_load<half, 64>(up)) - P[vt][0], v1 = simd<float, 64>(esimd::block_load<half, 64>(up + 64)) - P[vt][1];
          esimd::slm_block_store<half, 128>(ab + (vt * 4 + j) * 256, to_a(v0, v1));
          O[vt][0] = Q[vt][0], O[vt][1] = Q[vt][1];
        }
#pragma clang loop unroll(disable)
        for (int jj = 0; jj <= ((dbg & 2) ? -1 : j); ++jj) {
          const simd<half, 128> b0 = ldb(rp + kOffA + ((2 * j) * 4 + jj) * 128, dbg), b1 = ldb(rp + kOffA + ((2 * j + 1) * 4 + jj) * 128, dbg);
#pragma unroll
          for (int vt = 0; vt < kVt; ++vt) {
            const simd<half, 128> AV = esimd::slm_block_load<half, 128>(ab + (vt * 4 + jj) * 256);
            O[vt][0] = xmxd::dpas<8, 8, float>(O[vt][0], b0, AV);
            O[vt][1] = xmxd::dpas<8, 8, float>(O[vt][1], b1, AV);
          }
        }
        // a column t of a tile is eight contiguous values of row t
#pragma unroll
        for (int vt = 0; vt < kVt; ++vt)
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            if ((2 * j) * 8 + t < nv) esimd::block_store<float, 8>(ob + vt * 8 + int64_t((2 * j) * 8 + t) * kInner, simd<float, 8>(O[vt][0].template select<8, 8>(t)));
            if ((2 * j + 1) * 8 + t < nv) esimd::block_store<float, 8>(ob + vt * 8 + int64_t((2 * j + 1) * 8 + t) * kInner, simd<float, 8>(O[vt][1].template select<8, 8>(t)));
          }
      }
      // the state: S = exp(cg_63) S + Vn^T k', two key tiles at a time for each value tile
#pragma clang loop unroll(disable)
      for (int kg = 0; kg < ((dbg & 1) ? 0 : 8); ++kg) {
        simd<float, 64> a[kVt][2];
#pragma unroll
        for (int vt = 0; vt < kVt; ++vt)
#pragma unroll
          for (int ki = 0; ki < 2; ++ki) a[vt][ki] = esimd::slm_block_load<float, 64>(sb + (vt * 16 + kg * 2 + ki) * 256) * eg;
#pragma clang loop unroll(disable)
        for (int ts = 0; ts < 4; ++ts) {
          const half* kp = rp + kOffK + (ts * 16 + kg * 2) * 128;
          const simd<half, 128> k0 = ldb(kp, dbg), k1 = ldb(kp + 128, dbg);
#pragma unroll
          for (int vt = 0; vt < kVt; ++vt) {
            const simd<half, 128> AV = esimd::slm_block_load<half, 128>(ab + (vt * 4 + ts) * 256);
            a[vt][0] = xmxd::dpas<8, 8, float>(a[vt][0], k0, AV);
            a[vt][1] = xmxd::dpas<8, 8, float>(a[vt][1], k1, AV);
          }
        }
#pragma unroll
        for (int vt = 0; vt < kVt; ++vt)
#pragma unroll
          for (int ki = 0; ki < 2; ++ki) esimd::slm_block_store<float, 64>(sb + (vt * 16 + kg * 2 + ki) * 256, a[vt][ki]);
      }
    }
#pragma clang loop unroll(disable)
    for (int v = 0; v < kRows; ++v) {
      simd<float, 128> row;
#pragma unroll
      for (int kt = 0; kt < 16; ++kt) row.template select<8, 1>(kt * 8) = esimd::slm_block_load<float, 8>(sb + ((v / 8) * 16 + kt) * 256 + (v % 8) * 32);
      esimd::block_store<float, 128>(sp + v * kHead, row);
    }
  }

  static SYCL_ESIMD_FUNCTION simd<half, 128> ldb(const half* p, int dbg = 0) {
    if (dbg & 64) return simd<half, 128>(half(0.01f), dbg);
    constexpr auto cached = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
    return esimd::block_load<half, 128>(p, cached);
  }
};

}  // namespace

bool chunked_ok(const Plan& p, const Scratch& s) {
  static const bool on = [] {
    const char* e = std::getenv("EKLOW_GDN_SCAN");
    return e && std::strcmp(e, "chunk") == 0;
  }();
  return on && p.plain && s.rec && p.n_slots > 0 && p.n_slots <= kChunkEntries && p.max_n >= kChunkMinTokens;
}

sycl::event scan_chunked(sycl::queue& q, const Cache& c, int layer, const Plan& p, const Scratch& s, int stages) {
  static const int dbg = std::getenv("EKLOW_GDN_DBG") ? std::atoi(std::getenv("EKLOW_GDN_DBG")) : 0;
  const int wc = std::max(1, kChunkEntries / p.n_slots);
  const int nchunks = (p.max_n + kChunkTokens - 1) / kChunkTokens, rounds = (nchunks + wc - 1) / wc;
  sycl::event ev;
  for (int r = 0; r < rounds; ++r) {
    if (stages & 1) {
      Prep pk{p.dev, s.in, s.gb, s.rec, s.glast, wc, r, p.n_slots, dbg};
      q.parallel_for(sycl::nd_range<3>(sycl::range<3>(size_t(kChunkEntries), kValueHeads, Prep::kThreads), sycl::range<3>(1, 1, Prep::kThreads)), pk);
    }
    if (!(stages & 2)) continue;
    ChunkScan sk{p.dev, s.rec, s.glast, c.ssm + int64_t(layer) * c.ssm_floats_per_layer(), int64_t(c.n_layers) * c.ssm_floats_per_layer(), s.o, wc, r, dbg};
    ev = q.parallel_for(sycl::nd_range<3>(sycl::range<3>(size_t(p.n_slots), kValueHeads, kHead / ChunkScan::kRows), sycl::range<3>(1, 1, ChunkScan::kThreads)), sk);
  }
  return ev;
}

}  // namespace eklow::gdn
