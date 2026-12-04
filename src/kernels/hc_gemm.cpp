// The hyper-connection mix's up-projection with its epilogue in the GEMM (src/kernels/hc.hpp, prefill rows): a copy of
// xmx.cpp's Gemm16Kernel for the Q8_0I format (the shared kernel is not touched) whose work-groups own, for every 8 elements of
// the block's input, the four streams' columns: a thread's four column tiles are the four streams of one 8-element block
// (the weight tile of tile slot c, block ib is column group c * 256 + ib of the stream-major `up` matrix, so the weights
// need no repack). The epilogue then forms mixed[r][i] = mean over streams of xn[s][i] sigmoid(gate[s][i]) with xn = x inv gamma
// in registers: the gate matrix (32 KB a row) is neither written nor read back.
#include <sycl/ext/intel/esimd.hpp>

#include <stdexcept>

#include "kernels/hc.hpp"
#include "kernels/xmx_fmt.hpp"

namespace eklow::hc {

namespace esimd = sycl::ext::intel::esimd;
namespace xmxd = sycl::ext::intel::esimd::xmx;

namespace {

using xmx::WeightFormat;
constexpr WeightFormat F = WeightFormat::Q8_0I;

inline int64_t tile_at(int64_t b, int64_t g, int64_t kb) { return g * kb + b; }

template <int WM, int WN>
struct UpMixKernel {
  static constexpr int NT = WM * WN, BT = WN * 4, AT = WM * 2;  // threads; weight / activation 8-tiles
  static constexpr int DW = xmx::fmt::GemmMetaOf<F>::DW;
  static constexpr int kBPieces = BT * 2, kAPieces = AT * 2;
  static constexpr int BP = (kBPieces + NT - 1) / NT, AP = (kAPieces + NT - 1) / NT;
  static constexpr uint32_t kBBuf = kBPieces * 256, kBuf = kBBuf + kAPieces * 256;
  static constexpr int kBlocks = kEmbd / 8;  // 8-element blocks of a stream: 256
  const sycl::half* a;
  const uint8_t* bt;
  const sycl::half* bs;
  const float *x, *gamma, *inv;
  float* mixed;
  int32_t kb, m;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    esimd::slm_init<2 * kBuf>();
    const int tid = int(it.get_local_linear_id()), wi = tid / WN, wj = tid % WN;
    const int tm = int(it.get_group(0)), tn = int(it.get_group(1));
    const uint8_t* bt = this->bt;
    const int rt0 = tm * AT, row0 = tm * WM * 16;
    const int kbl = kb;
    esimd::simd<uint32_t, DW> D[BP];
    typename xmx::fmt::GemmMetaOf<F>::type Mt[BP];
    const uint8_t* const meta_g = reinterpret_cast<const uint8_t*>(bs);
    esimd::simd<sycl::half, 128> Araw[AP];
    auto load = [&](int b) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int i = 0; i < BP; ++i) {
        const int p = tid + i * NT, lt = p / 2, h = p % 2;
        if (p >= kBPieces) break;
        const int g = (lt % 4) * kBlocks + tn * WN + lt / 4;  // tile slot lt = 4 wj + c: stream c, block tn WN + wj
        D[i] = esimd::block_load<uint32_t, DW>(reinterpret_cast<const uint32_t*>(bt + tile_at(b, g, kb) * (8 * DW) + h * (4 * DW)));
        xmx::fmt::GemmDec<F>::load_meta(Mt[i], meta_g + int64_t(g) * (kb / xmx::fmt::GemmMetaOf<F>::REC_T) * xmx::fmt::geo(F).rec_bytes, b, h);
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
        esimd::slm_block_store<sycl::half, 128>(buf + p * 256, xmx::fmt::GemmDec<F>::dequant(D[i], Mt[i], bblk, p % 2, 2 * kBuf));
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
    // The epilogue: this thread's 16 rows, the 8 elements of block ib in every stream.
    const int ib = tn * WN + wj, row_tile0 = row0 / 8 + wi * 2;
    esimd::simd<float, 8> gm[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) gm[c] = esimd::block_load<float, 8>(gamma + c * kEmbd + ib * 8);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = (row_tile0 + r) * 8 + i;
        if (row >= m) continue;
        esimd::simd<float, 8> sum = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const esimd::simd<float, 8> xv = esimd::block_load<float, 8>(x + int64_t(row) * kDim + c * kEmbd + ib * 8);
          const esimd::simd<float, 8> g = acc[r][c].template select<8, 1>(i * 8);
          sum += xv * inv[row * kStreams + c] * gm[c] * (1.0f / (1.0f + esimd::exp(-g)));
        }
        esimd::block_store<float, 8>(mixed + int64_t(row) * kEmbd + ib * 8, sum * 0.25f);
      }
  }
};

template <int WM, int WN>
void launch(sycl::queue& q, const xmx::Activations& a, const xmx::Weight& w, const float* x, const float* gamma, const float* inv, float* mixed) {
  if (a.m_pad % (16 * WM) || w.n % (32 * WN)) throw std::runtime_error("hc: up GEMM tile does not divide the problem");
  UpMixKernel<WM, WN> k{a.h, w.tiles, w.scales, x, gamma, inv, mixed, int32_t(a.k / 32), int32_t(a.m)};
  // the work-group (tn) of WN threads owns the column groups of blocks tn WN .. tn WN + WN - 1 of every stream: the grid is over blocks
  q.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(a.m_pad / 16), size_t(UpMixKernel<WM, WN>::kBlocks)), sycl::range<2>(WM, WN)), k);
}

}  // namespace

void up_mix(sycl::queue& q, const xmx::Activations& a, const xmx::Weight& up, const float* x, const float* gamma, const float* inv, float* mixed) {
  if (up.format != F || up.n != kDim || a.k != kRank || !a.fp16) throw std::runtime_error("hc: up_mix needs the fp16 activations and the Q8_0I up matrix");
  // The same tile choice as xmx's fp16 GEMM (matmul): 16 x 4 threads, 8 x 4 where that leaves under 256 work-groups.
  if ((a.m_pad / 256) * (up.n / 128) < 256) launch<8, 4>(q, a, up, x, gamma, inv, mixed);
  else launch<16, 4>(q, a, up, x, gamma, inv, mixed);
}

}  // namespace eklow::hc
