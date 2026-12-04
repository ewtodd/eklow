// eklow-hc-test: the hyper-connection kernels (src/kernels/hc.*) against a double-precision CPU reference, on random
// weights and on the real file's, at decode (1-8 rows) and prefill (up to 4,096 rows), with timings.
//   eklow-hc-test [--no-real] [--iters N] [--rows-prefill N]
#include "common.hpp"

#include "kernels/hc.hpp"
#include "rt/device.hpp"

using namespace q4t;
using namespace eklow;

namespace {

struct RefW {  // dequantized
  std::vector<float> down, up, gamma;  // down [rows_in][8192], up [8192][256]
  int64_t down_rows;
};

struct RefOut {
  std::vector<double> mixed, inject, xc;
};

// One row, in double: the combine of the previous block, then the mix (build_hc_mix).
void ref_row(const RefW& w, bool head, const float* x, const float* block, const float* injp, double* mixed, double* inject, double* xc) {
  const int S = hc::kStreams, E = hc::kEmbd, D = hc::kDim;
  std::vector<double> xn(D);
  for (int s = 0; s < S; ++s) {
    for (int i = 0; i < E; ++i) {
      double v = x[s * E + i];
      if (block) v += double(block[i]) * 2.0 * sigmoid(injp[s]);
      xc[s * E + i] = v;
    }
    double ss = 0;
    for (int i = 0; i < E; ++i) ss += xc[s * E + i] * xc[s * E + i];
    const double inv = 1.0 / std::sqrt(ss / E + double(hc::kEps));
    for (int i = 0; i < E; ++i) xn[s * E + i] = xc[s * E + i] * inv * double(w.gamma[s * E + i]);
  }
  std::vector<double> lo(hc::kRank), gate(D);
  for (int j = 0; j < w.down_rows; ++j) {
    double a = 0;
    const float* wr = &w.down[size_t(j) * D];
    for (int k = 0; k < D; ++k) a += double(wr[k]) * xn[k];
    a *= 0.25;
    if (j < hc::kRank) lo[j] = silu(a);
    else inject[j - hc::kRank] = a;
  }
  for (int j = 0; j < D; ++j) {
    double a = 0;
    const float* wr = &w.up[size_t(j) * hc::kRank];
    for (int k = 0; k < hc::kRank; ++k) a += double(wr[k]) * lo[k];
    gate[j] = a;
  }
  for (int i = 0; i < E; ++i) {
    double a = 0;
    for (int s = 0; s < S; ++s) a += xn[s * E + i] * sigmoid(gate[s * E + i]);
    mixed[i] = a * 0.25;
  }
}

struct Case {
  std::string name;
  std::vector<uint8_t> down_q8, up_q8;
  std::vector<float> gamma;
  bool head;
};

// returns false on failure
bool run_case(sycl::queue& q, const Case& c, int iters, int prefill_rows, double tol_decode, double tol_prefill) {
  RefW w;
  const int64_t drows = c.head ? hc::kRank : hc::kDownRows;
  w.down_rows = drows;
  w.down = dequant_q8_0(c.down_q8.data(), drows, hc::kDim);
  w.up = dequant_q8_0(c.up_q8.data(), hc::kDim, hc::kRank);
  w.gamma = c.gamma;
  std::printf("%s\n", c.name.c_str());
  hc::Mixer m = hc::make_mixer(q, c.down_q8.data(), c.up_q8.data(), c.gamma.data(), c.head);
  const int max_rows = std::max(prefill_rows, hc::kDecodeRows);
  hc::Scratch sc = hc::alloc_scratch(q, max_rows, true);
  bool ok = true;

  auto check_rows = [&](int rows, bool pre, bool timing, double tol) {
    std::vector<float> x = randn(size_t(rows) * hc::kDim, 11 + rows, 1.5f), blk = randn(size_t(rows) * hc::kEmbd, 12 + rows, 3.f),
                       injp = randn(size_t(rows) * hc::kStreams, 13 + rows, 1.f);
    // one stream much larger than the others, as residuals are
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < hc::kEmbd; ++i) x[size_t(r) * hc::kDim + 2 * hc::kEmbd + i] *= 20.f;
    float *dx = dev_copy(q, x), *db = dev_copy(q, blk), *di = dev_copy(q, injp);
    float *dxo = sycl::malloc_device<float>(size_t(rows) * hc::kDim, q), *dmix = sycl::malloc_device<float>(size_t(rows) * hc::kEmbd, q),
          *dinj = sycl::malloc_device<float>(size_t(rows) * 4, q);
    hc::Pre pre_s{db, di, dxo};
    const hc::Pre* pp = pre ? &pre_s : nullptr;
    q.memset(dmix, 0xff, size_t(rows) * hc::kEmbd * 4).wait();
    hc::mix(q, m, dx, pp, rows, sc, dmix, c.head ? nullptr : dinj);
    q.wait();
    auto mixed = host_copy(q, dmix, size_t(rows) * hc::kEmbd);
    auto inj = host_copy(q, dinj, size_t(rows) * 4);
    auto xo = host_copy(q, dxo, size_t(rows) * hc::kDim);
    // rows to check: all of up to 16, else 12 spread out
    std::vector<int> pick;
    if (rows <= 16) for (int r = 0; r < rows; ++r) pick.push_back(r);
    else for (int j = 0; j < 12; ++j) pick.push_back(int(int64_t(j) * (rows - 1) / 11));
    std::vector<double> rm, ri, rx, gm, gi, gx;
    for (int r : pick) {
      std::vector<double> mm(hc::kEmbd), ii(4, 0.0), xx(hc::kDim);
      ref_row(w, c.head, &x[size_t(r) * hc::kDim], pre ? &blk[size_t(r) * hc::kEmbd] : nullptr, pre ? &injp[size_t(r) * 4] : nullptr,
              mm.data(), ii.data(), xx.data());
      rm.insert(rm.end(), mm.begin(), mm.end());
      for (int i = 0; i < hc::kEmbd; ++i) gm.push_back(mixed[size_t(r) * hc::kEmbd + i]);
      if (!c.head) for (int i = 0; i < 4; ++i) ri.push_back(ii[i]), gi.push_back(inj[size_t(r) * 4 + i]);
      if (pre) {
        rx.insert(rx.end(), xx.begin(), xx.end());
        for (int i = 0; i < hc::kDim; ++i) gx.push_back(xo[size_t(r) * hc::kDim + i]);
      }
    }
    std::vector<float> gmf(gm.begin(), gm.end()), gif(gi.begin(), gi.end()), gxf(gx.begin(), gx.end());
    const Err em = compare(gmf.data(), rm.data(), rm.size());
    char nm[96];
    std::snprintf(nm, sizeof nm, "rows %d%s: mixed", rows, pre ? " +combine" : "");
    print_err(nm, em);
    ok &= em.bad == 0 && em.rms_err / em.rms_ref < tol;
    if (!c.head) {
      const Err ei = compare(gif.data(), ri.data(), ri.size());
      print_err("   inject", ei);
      ok &= ei.bad == 0 && ei.rms_err / std::max(ei.rms_ref, 1e-9) < tol;
    }
    if (pre) {
      const Err ex = compare(gxf.data(), rx.data(), rx.size());
      print_err("   x after combine", ex);
      ok &= ex.bad == 0 && ex.rms_err / ex.rms_ref < 1e-6;
    }
    if (timing) {
      for (int i = 0; i < 5; ++i) hc::mix(q, m, dx, pp, rows, sc, dmix, c.head ? nullptr : dinj);
      q.wait();
      double t0 = now_us();
      for (int i = 0; i < iters; ++i) hc::mix(q, m, dx, pp, rows, sc, dmix, c.head ? nullptr : dinj);
      q.wait();
      const double thr = (now_us() - t0) / iters;
      double lat = 0;
      for (int i = 0; i < 20; ++i) {
        const double a = now_us();
        hc::mix(q, m, dx, pp, rows, sc, dmix, c.head ? nullptr : dinj);
        q.wait();
        lat += now_us() - a;
      }
      std::printf("   time: %.1f us a call back to back, %.1f us submit-to-done\n", thr, lat / 20);
      {
        std::vector<sycl::event> ev;
        hc::g_event_log = &ev;
        hc::mix(q, m, dx, pp, rows, sc, dmix, c.head ? nullptr : dinj);
        q.wait();
        hc::g_event_log = nullptr;
        std::printf("   kernels (us):");
        for (auto& e : ev)
          std::printf(" %.1f", double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0);
        std::printf("\n");
      }
    }
    for (void* p : {static_cast<void*>(dx), static_cast<void*>(db), static_cast<void*>(di), static_cast<void*>(dxo),
                    static_cast<void*>(dmix), static_cast<void*>(dinj)})
      sycl::free(p, q);
  };
  for (int rows : {1, 2, 3, 5, 8, 16}) check_rows(rows, rows % 2 == 1, rows == 1 || rows == 8 || rows == 16, tol_decode);
  check_rows(1, false, true, tol_decode);
  for (int rows : {17, 100, prefill_rows}) check_rows(rows, rows != 100, rows == prefill_rows || rows == 100, tol_prefill);
  hc::free_scratch(q, sc);
  hc::free_mixer(q, m);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  bool real = true;
  int iters = 200, prefill_rows = 4096;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--no-real") real = false;
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--rows-prefill" && i + 1 < argc) prefill_rows = std::atoi(argv[++i]);
  }
  sycl::queue q(rt::pick_device(), sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  bool ok = true;
  {
    Case c;
    c.name = "random weights, mixer";
    c.head = false;
    auto d = randn(size_t(hc::kDownRows) * hc::kDim, 1, 0.044f), u = randn(size_t(hc::kDim) * hc::kRank, 2, 0.1f);
    c.down_q8 = quantize_q8_0(d.data(), hc::kDownRows, hc::kDim);
    c.up_q8 = quantize_q8_0(u.data(), hc::kDim, hc::kRank);
    c.gamma = randn(hc::kDim, 3, 0.3f);
    for (auto& g : c.gamma) g += 1.0f;
    ok &= run_case(q, c, iters, prefill_rows, 2e-5, 2e-3);
    c.name = "random weights, output mixer (head)";
    c.head = true;
    c.down_q8.resize(size_t(hc::kRank) * (hc::kDim / 32) * 34);
    ok &= run_case(q, c, iters, prefill_rows, 2e-5, 2e-3);
  }
  if (real) {
    std::unique_ptr<model::Qwen4Model> m(open_model());
    if (m) {
      for (const char* spec : {"blk.0.hc_attn", "blk.3.hc_ffn", "blk.39.hc_attn", "output_hc"}) {
        const std::string b = spec;
        const bool head = b == "output_hc";
        auto* tn = m->tensor(head ? "output_hc_norm.weight" : b + "_norm.weight");
        auto* td = m->tensor(head ? "output_hc_down.weight" : b + "_down_inject.weight");
        auto* tu = m->tensor(head ? "output_hc_up.weight" : b + "_up.weight");
        if (!tn || !td || !tu || td->type != gguf::Type::Q8_0) { std::printf("%s: tensors missing or not Q8_0\n", spec); ok = false; continue; }
        Case c;
        c.name = std::string("real tensors: ") + spec;
        c.head = head;
        c.down_q8.assign(td->data, td->data + td->nbytes);
        c.up_q8.assign(tu->data, tu->data + tu->nbytes);
        c.gamma.assign(reinterpret_cast<const float*>(tn->data), reinterpret_cast<const float*>(tn->data) + hc::kDim);
        ok &= run_case(q, c, iters, prefill_rows, 2e-5, 2e-3);
      }
    }
  }
  std::printf("%s\n", ok ? "hc: all within tolerance" : "hc: FAILED");
  return ok ? 0 : 1;
}
