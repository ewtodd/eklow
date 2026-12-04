// DeltaNet's scan in the chunkwise (WY / UT-transform) form on the matrix units, for prefill steps (see gdn.hpp's Scratch).
//
// The recurrence per value head (state S [128 v][128 k], per token: S *= eg; d = beta (v - S k); S += d k^T; o = S q) over a
// chunk of 64 tokens, with cg the inclusive cumulative log decay inside the chunk and A the strictly lower matrix
// A[i][j] = beta_i (k_i . k_j) exp(cg_i - cg_j):
//   (I + A) [W | U] = [beta exp(cg) k | beta v]                    (forward substitution; W [64][128 k], U [64][128 v])
//   Vn = U - W S^T                                                  (the chunk's corrections, [64][128 v])
//   o  = (q exp(cg)) S^T + (Q K^T . exp(cg_i - cg_j), j <= i) Vn    (q is already scaled)
//   S  = exp(cg_63) S + Vn^T (k exp(cg_63 - cg))
// Two kernels per round of chunks. prep (a work-group of 16 threads per chunk and head, no dependence between chunks) builds A
// with dpas, solves for W and U in registers (a thread a column slice of 16: the rows of W are 64 registers), and writes the
// operands the scan kernel multiplies, as fp16 dpas tiles (the layouts are the dpas B operand's, or the accumulator's for U):
//   rec[W]  B tiles (t tile, k step): B(kdim, t) = W[t][kdim]       64 tiles
//   rec[Q]  the same for q exp(cg)                                  64 tiles
//   rec[A]  B tiles (t tile, s step of 16): B(s, t) = (Q K^T . decay)[t][s], lower triangle        32 tiles
//   rec[K]  B tiles (t step of 16, kdim tile): B(t, kdim) = k exp(cg_63 - cg)[t][kdim]            64 tiles
//   rec[U]  C tiles (v tile, t tile) of U^T: C(v, t) = U[t][v]       128 tiles of 64
// scan carries the state in registers as C tiles (8 value rows x 8 keys), a thread a head and 8 value rows (the work of
// different value rows is independent given W, U, ...), chunk after chunk of the round: everything on the state is a dpas.
// The state's fp16 copy feeds the dpas; the state itself stays fp32.
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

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
  static constexpr int kThreads = 16, kSlm = kChunkTokens * kChunkTokens * 2;
  const SlotStep* slots;
  const float *in, *gb;
  half* rec;
  float* glast;
  int32_t wc, round, n_slots;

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

    // Stage 1: A (strictly lower, beta_i k_i.k_j exp(cg_i - cg_j)) into shared memory as fp16, and the B tiles of the intra-chunk
    // matrix Q K^T . decay, a task (t tile a, two s tiles 2j, 2j + 1) at a time.
    const simd<int32_t, 64> mi = idx >> 3, ni = idx & 7;
    for (int task = tid; task < kTasks; task += kThreads) {
      const int a = kTaskA[task], j = kTaskJ[task];
      simd<float, 64> ckk0 = 0, ckk1 = 0, cqk0 = 0, cqk1 = 0;
#pragma unroll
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

    // Stage 2: the forward substitution on a column slice (threads 0-7: W's 16 kdim columns, 8-15: U's 16 v columns).
    const bool isu = tid >= 8;
    const int sl = tid & 7;
    const float* src = (isu ? vb : kb) + sl * 16;
    const simd<float, 64> ecg = esimd::exp(cgv);
    const simd<float, 64> scale = isu ? betav : betav * ecg;
    simd<float, 16> W[kChunkTokens];
#pragma unroll
    for (int i = 0; i < kChunkTokens; ++i) {
      const int row = std::min(i, last);
      simd<float, 16> x = esimd::block_load<float, 16>(src + int64_t(row) * kChannels) * float(scale[i]);
      if (i > 0) {
        const simd<float, 64> arow = simd<float, 64>(esimd::slm_block_load<half, 64>(uint32_t(i * kChunkTokens) * 2));
        simd<float, 16> a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#pragma unroll
        for (int j = 0; j < i; ++j) {
          const float aj = arow[j];
          if (j % 4 == 0) a0 += W[j] * aj;
          else if (j % 4 == 1) a1 += W[j] * aj;
          else if (j % 4 == 2) a2 += W[j] * aj;
          else a3 += W[j] * aj;
        }
        x -= (a0 + a1) + (a2 + a3);
      }
      W[i] = x;
    }

    if (!isu) {
      // W as B tiles, then q exp(cg) as B tiles
#pragma unroll
      for (int a = 0; a < 8; ++a) {
        simd<half, 128> Bw, Bq;
        auto Bwd = Bw.template bit_cast_view<uint32_t>();
        auto Bqd = Bq.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          simd<half, 16> wh = W[a * 8 + n];
          Bwd.template select<8, 8>(n) = wh.template bit_cast_view<uint32_t>();
          const int row = std::min(a * 8 + n, last);
          simd<half, 16> qh = esimd::block_load<float, 16>(qb + int64_t(row) * kChannels + sl * 16) * float(ecg[a * 8 + n]);
          Bqd.template select<8, 8>(n) = qh.template bit_cast_view<uint32_t>();
        }
        esimd::block_store<half, 128>(rp + kOffW + (a * 8 + sl) * 128, Bw);
        esimd::block_store<half, 128>(rp + kOffQ + (a * 8 + sl) * 128, Bq);
      }
    } else {
      // U^T as C tiles, and k exp(cg_63 - cg) as B tiles (kdim tiles 2 sl, 2 sl + 1)
#pragma unroll
      for (int vt = 0; vt < 2; ++vt)
#pragma unroll
        for (int tt = 0; tt < 8; ++tt) {
          simd<half, 64> Cu;
#pragma unroll
          for (int t = 0; t < 8; ++t) Cu.template select<8, 8>(t) = simd<half, 8>(W[tt * 8 + t].template select<8, 1>(vt * 8));
          esimd::block_store<half, 64>(rp + kOffU + ((sl * 2 + vt) * 8 + tt) * 64, Cu);
        }
      const float cl = cgv[kChunkTokens - 1];
      const simd<float, 64> kscale = esimd::exp(simd<float, 64>(cl) - cgv);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int kt = sl * 2 + kk;
#pragma unroll
        for (int ts = 0; ts < 4; ++ts) {
          simd<half, 16 * 8> R;
#pragma unroll
          for (int r = 0; r < 16; ++r) {
            const int row = std::min(ts * 16 + r, last);
            R.template select<8, 1>(r * 8) = simd<half, 8>(esimd::block_load<float, 8>(kb + int64_t(row) * kChannels + kt * 8) * float(kscale[ts * 16 + r]));
          }
          simd<half, 128> B;
#pragma unroll
          for (int kp = 0; kp < 8; ++kp) {
            B.template select<8, 2>(kp * 16) = R.template select<8, 1>(2 * kp * 8);
            B.template select<8, 2>(kp * 16 + 1) = R.template select<8, 1>((2 * kp + 1) * 8);
          }
          esimd::block_store<half, 128>(rp + kOffK + (ts * 16 + kt) * 128, B);
        }
      }
    }
    if (tid == 0) glast[e * kValueHeads + h] = float(ecg[kChunkTokens - 1]);
  }
};

// The scan kernel: a thread a (slot, head, 8 value rows), the state as 16 C tiles (8 value rows x 8 keys), for the round's chunks
// of its slot in order.
struct ChunkScan {
  const SlotStep* slots;
  const half* rec;
  const float* glast;
  float* ssm;        // this layer, slot 0
  int64_t ssm_slot;  // floats between slots
  float* o;          // [rows][4096]
  int32_t wc, round;

  void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
    const int si = int(it.get_group(0)), h = int(it.get_group(1)), vs = int(it.get_global_id(2));
    const SlotStep st = slots[si];
    const int total_chunks = (st.n + kChunkTokens - 1) / kChunkTokens, c0 = round * wc;
    if (c0 >= total_chunks) return;
    const int nchunk = std::min(wc, total_chunks - c0);
    float* sp = ssm + int64_t(st.slot) * ssm_slot + (int64_t(h) * kHead + vs * 8) * kHead;
    simd<float, 64> S[16];
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      simd<float, 128> row = esimd::block_load<float, 128>(sp + v * kHead);
#pragma unroll
      for (int kt = 0; kt < 16; ++kt) S[kt].template select<8, 1>(v * 8) = row.template select<8, 1>(kt * 8);
    }
    for (int cl = 0; cl < nchunk; ++cl) {
      const int e = si * wc + cl, c = c0 + cl, nv = std::min(kChunkTokens, st.n - c * kChunkTokens);
      const half* rp = rec + (int64_t(e) * kValueHeads + h) * kChunkRecHalves;
      const float eg = glast[e * kValueHeads + h];
      float* ob = o + (int64_t(st.tok0) + int64_t(c) * kChunkTokens) * kInner + int64_t(h) * kHead + vs * 8;

      simd<half, 128> AS[8];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) AS[ks] = to_a(S[2 * ks], S[2 * ks + 1]);

      // o's part from the state: q exp(cg) S^T
      simd<float, 64> O[8];
#pragma unroll
      for (int tt = 0; tt < 8; ++tt) {
        simd<float, 64> acc = 0;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) acc = xmxd::dpas<8, 8, float>(acc, esimd::block_load<half, 128>(rp + kOffQ + (tt * 8 + ks) * 128), AS[ks]);
        O[tt] = acc;
      }
      // the corrections Vn^T = U^T - S W^T, two t tiles at a time, and their contribution to o
      simd<half, 128> AV[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simd<float, 64> vn[2];
#pragma unroll
        for (int tl = 0; tl < 2; ++tl) {
          const int tt = 2 * j + tl;
          simd<float, 64> acc = 0;
#pragma unroll
          for (int ks = 0; ks < 8; ++ks) acc = xmxd::dpas<8, 8, float>(acc, esimd::block_load<half, 128>(rp + kOffW + (tt * 8 + ks) * 128), AS[ks]);
          vn[tl] = simd<float, 64>(esimd::block_load<half, 64>(rp + kOffU + (vs * 8 + tt) * 64)) - acc;
        }
        AV[j] = to_a(vn[0], vn[1]);
#pragma unroll
        for (int tt = 2 * j; tt < 8; ++tt) O[tt] = xmxd::dpas<8, 8, float>(O[tt], esimd::block_load<half, 128>(rp + kOffA + (tt * 4 + j) * 128), AV[j]);
      }
      // o: a column t of a tile is eight contiguous values of row t
#pragma unroll
      for (int tt = 0; tt < 8; ++tt)
#pragma unroll
        for (int t = 0; t < 8; ++t)
          if (tt * 8 + t < nv) esimd::block_store<float, 8>(ob + int64_t(tt * 8 + t) * kInner, simd<float, 8>(O[tt].template select<8, 8>(t)));
      // the state: S = exp(cg_63) S + Vn^T k'
#pragma unroll
      for (int kt = 0; kt < 16; ++kt) {
        simd<float, 64> acc = S[kt] * eg;
#pragma unroll
        for (int ts = 0; ts < 4; ++ts) acc = xmxd::dpas<8, 8, float>(acc, esimd::block_load<half, 128>(rp + kOffK + (ts * 16 + kt) * 128), AV[ts]);
        S[kt] = acc;
      }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      simd<float, 128> row;
#pragma unroll
      for (int kt = 0; kt < 16; ++kt) row.template select<8, 1>(kt * 8) = S[kt].template select<8, 1>(v * 8);
      esimd::block_store<float, 128>(sp + v * kHead, row);
    }
  }
};

}  // namespace

bool chunked_ok(const Plan& p, const Scratch& s) {
  static const bool off = [] {
    const char* e = std::getenv("EKLOW_GDN_SCAN");
    return e && std::strcmp(e, "seq") == 0;
  }();
  return !off && p.plain && s.rec && p.n_slots > 0 && p.n_slots <= kChunkEntries && p.max_n >= kChunkMinTokens;
}

sycl::event scan_chunked(sycl::queue& q, const Cache& c, int layer, const Plan& p, const Scratch& s, int stages) {
  const int wc = std::max(1, kChunkEntries / p.n_slots);
  const int nchunks = (p.max_n + kChunkTokens - 1) / kChunkTokens, rounds = (nchunks + wc - 1) / wc;
  sycl::event ev;
  for (int r = 0; r < rounds; ++r) {
    if (stages & 1) {
      Prep pk{p.dev, s.in, s.gb, s.rec, s.glast, wc, r, p.n_slots};
      q.parallel_for(sycl::nd_range<3>(sycl::range<3>(size_t(kChunkEntries), kValueHeads, Prep::kThreads), sycl::range<3>(1, 1, Prep::kThreads)), pk);
    }
    if (!(stages & 2)) continue;
    ChunkScan sk{p.dev, s.rec, s.glast, c.ssm + int64_t(layer) * c.ssm_floats_per_layer(), int64_t(c.n_layers) * c.ssm_floats_per_layer(), s.o, wc, r};
    ev = q.parallel_for(
        sycl::nd_range<3>(sycl::range<3>(size_t(p.n_slots), kValueHeads, kHead / 8), sycl::range<3>(1, 1, 1)),
        sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, sk);
  }
  return ev;
}

}  // namespace eklow::gdn
