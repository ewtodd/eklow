#include "engine/engine_qwen4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

#include "core/json_value.hpp"
#include "kernels/dflash.hpp"
#include "kernels/fast.hpp"
#include "kernels/step_ops.hpp"
#include "kernels/kcopy.hpp"
#include "kernels/qwen4_fast.hpp"
#include "kernels/qwen_fast.hpp"
#include "kernels/ref.hpp"
#include "rt/device.hpp"

namespace eklow::engine::qwen4 {

namespace ik = eklow::step;

namespace {

[[noreturn]] void missing(const char* what) {
  throw std::runtime_error(std::string("qwen4 engine: ") + what +
                           " is not wired: it is a kernel of branch qwen4/kernels (src/kernels/hc.*, qsa.*, ple.*), not yet in this tree");
}

struct MissingExtras final : Extras {
  void ple(sycl::queue&, int, const Rows&, float*) override { missing("the n-gram embedding (ple)"); }
  void hc_mix(sycl::queue&, int, bool, const float*, int64_t, float*, float*) override { missing("the hyper-connections' mix (hc_mix)"); }
  void hc_combine(sycl::queue&, const float*, const float*, int64_t, float*) override { missing("the hyper-connections' combine (hc_combine)"); }
  void hc_head(sycl::queue&, const float*, int64_t, float*) override { missing("the output's hyper-connection mix (hc_head)"); }
  void attention(sycl::queue&, int, const Rows&, const float*, const float*, float*) override {
    missing("the QSA attention");
  }
};

// Q0's name for the FFN side of a layer's second use of a name.
std::string nm(const char* base, int il, bool ffn = false) { return std::string(base) + "-" + std::to_string(il) + (ffn ? "#1" : ""); }

}  // namespace

std::unique_ptr<Extras> missing_extras() { return std::make_unique<MissingExtras>(); }

float* Engine::dev(int64_t n) {
  auto* p = sycl::malloc_device<float>(size_t(std::max<int64_t>(n, 1)), q_);
  if (!p) throw std::runtime_error("qwen4 engine: out of device memory");
  owned_.push_back(p);
  if (n * 4 >= (int64_t(8) << 20)) idle_regions_.push_back({p, size_t(n) * 4});  // a step buffer: idle between steps (idle_workspace)
  return p;
}

std::vector<std::pair<void*, size_t>> Engine::idle_workspace() const {
  std::vector<std::pair<void*, size_t>> r = idle_regions_;
  for (const xmx::Activations* a : {&act_, &act_ssm_}) {
    r.push_back({a->q, size_t(a->capacity)});
    r.push_back({a->h, size_t(a->capacity) * 2});
  }
  r.push_back({gscratch_.in, size_t(gscratch_.max_rows) * (gdn::kChannels + 64 + gdn::kInner) * 4});
  std::stable_sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  return r;
}

cpu::QType Engine::cpu_type(gguf::Type t) {
  switch (t) {
    case gguf::Type::Q8_0: return cpu::QType::Q8_0;
    case gguf::Type::Q5_K: return cpu::QType::Q5_K;
    case gguf::Type::Q4_K: return cpu::QType::Q4_K;
    case gguf::Type::Q6_K: return cpu::QType::Q6_K;
    case gguf::Type::IQ4_XS: return cpu::QType::IQ4_XS;
    default: throw std::runtime_error(std::string("qwen4 engine: no CPU kernel for experts of type ") + gguf::type_name(t));
  }
}

namespace {

// A tensor of any float type (F32, BF16, F16) as fp32 values, on the host.
std::vector<float> as_f32(const gguf::Tensor& t) {
  const size_t n = size_t(t.elements());
  std::vector<float> out(n);
  if (t.type == gguf::Type::F32) {
    std::memcpy(out.data(), t.data, n * sizeof(float));
  } else if (t.type == gguf::Type::BF16) {
    for (size_t i = 0; i < n; ++i) {
      const uint32_t b = uint32_t(t.data[2 * i] | t.data[2 * i + 1] << 8) << 16;
      std::memcpy(&out[i], &b, 4);
    }
  } else if (t.type == gguf::Type::Q8_0) {  // dense Q8_0 vectors of few rows (ssm_beta_alpha): exact in fp32
    const uint64_t rb = model::row_bytes(t.type, int64_t(t.ne[0]));
    for (uint64_t r = 0; r < t.ne[1]; ++r) model::dequantize_row(t.type, t.data + r * rb, int64_t(t.ne[0]), &out[size_t(r * t.ne[0])]);
  } else {
    throw std::runtime_error(t.name + ": expected F32, BF16 or Q8_0");
  }
  return out;
}

}  // namespace

Engine::Engine(sycl::queue& q, const model::Qwen4Model& m, const Config& cfg, std::unique_ptr<Extras> extras)
    : q_(q), c_(cfg), cfg_(m.config()), m_(m), extras_(extras ? std::move(extras) : missing_extras()) {
  if (c_.max_chunk > c_.max_batch) throw std::runtime_error("qwen4 engine: max_chunk above max_batch");
  if (c_.max_group < c_.max_batch) c_.max_group = c_.max_batch;
  if (c_.n_slots < 1 || c_.n_slots > 8) throw std::runtime_error("qwen4 engine: 1 to 8 slots");
  const int64_t NLt = cfg_.n_layer + (c_.mtp ? 1 : 0);  // the trunk and, with Config::mtp, the MTP block as layer n_layer
  const int64_t E = cfg_.n_embd, H = cfg_.n_head, HK = cfg_.n_head_kv, D = cfg_.head_dim, NL = cfg_.n_layer, B = c_.max_batch;
  const int64_t HD = H * D, KD = HK * D, HCD = cfg_.hc_dim(), CD = cfg_.conv_dim(), INNER = cfg_.ssm_inner;
  if (cfg_.ssm_k_heads != gdn::kKeyHeads || cfg_.ssm_v_heads != gdn::kValueHeads || cfg_.ssm_head_dim != gdn::kHead || cfg_.ssm_conv != gdn::kConvTaps ||
      CD != gdn::kChannels || INNER != gdn::kInner)
    throw std::runtime_error("qwen4 engine: the DeltaNet layers' shape is not the gdn kernels'");
  if (cfg_.n_expert > 256 || cfg_.n_expert % 32) throw std::runtime_error("qwen4 engine: unsupported expert count");
  length_.assign(size_t(c_.n_slots), 0);
  pending_.assign(size_t(c_.n_slots), 0);
  rope_delta_.assign(size_t(c_.n_slots), 0);
  accepted_.assign(size_t(c_.n_slots), -1);
  // EKLOW_PLACEMENT_LOG: the card's free memory at the constructor's stages (what the side models, the Extras, the dense weights and the workspace took)
  const bool mem_log = std::getenv("EKLOW_PLACEMENT_LOG") != nullptr;
  auto mem = [&](const char* what) {
    if (!mem_log) return;
    if (const std::optional<uint64_t> f = rt::free_memory(q_.get_device())) std::fprintf(stderr, "engine memory: %.0f MB free %s\n", double(*f) / 1e6, what);
  };
  mem("at the engine's start (after the side models and the Extras)");
  auto need = [&](const std::string& name) -> const gguf::Tensor& {
    const gguf::Tensor* t = m.tensor(name);
    if (!t) throw std::runtime_error(m.gguf().path() + ": missing tensor " + name);
    return *t;
  };
  auto up_f32 = [&](const std::vector<float>& h) {
    float* d = dev(int64_t(h.size()));
    q_.memcpy(d, h.data(), h.size() * sizeof(float)).wait();
    weight_bytes_ += h.size() * sizeof(float);
    return static_cast<const float*>(d);
  };
  auto vec = [&](const std::string& name) { return up_f32(as_f32(need(name))); };

  // Matrices go through one staging buffer and are repacked for the matrix units (Q8_0 as Q8_0I); stacked matrices read the same input.
  uint64_t staging_bytes = need("output.weight").nbytes;
  for (int l = 0; l < NLt; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    for (const char* n : {"attn_qkv_gate.weight", "ssm_out.weight", "attn_output.weight", "ffn_down_shexp.weight"})
      if (const gguf::Tensor* t = m.tensor(b + n)) staging_bytes = std::max(staging_bytes, t->nbytes);
    if (m.tensor(b + "attn_q.weight"))
      staging_bytes = std::max(staging_bytes, need(b + "attn_q.weight").nbytes + need(b + "attn_k.weight").nbytes + need(b + "attn_v.weight").nbytes);
    staging_bytes = std::max(staging_bytes, need(b + "ffn_gate_shexp.weight").nbytes + need(b + "ffn_up_shexp.weight").nbytes);
  }
  auto* staging = sycl::malloc_device<uint8_t>(staging_bytes, q_);
  if (!staging) throw std::runtime_error("qwen4 engine: out of device memory for weight staging");
  auto matrix = [&](const std::vector<const gguf::Tensor*>& parts, bool interleave = false) {
    uint64_t at = 0;
    int64_t n = 0;
    for (const gguf::Tensor* t : parts) {
      if (t->type != parts[0]->type || t->ne[0] != parts[0]->ne[0])
        throw std::runtime_error(m.gguf().path() + ": stacked matrices of different types or widths (" + t->name + ")");
      q_.memcpy(staging + at, t->data, t->nbytes);
      at += t->nbytes;
      n += int64_t(t->ne[1]);
      weight_bytes_ += t->nbytes;
    }
    q_.wait();
    const ref::Weight raw{parts[0]->type, int64_t(parts[0]->ne[0]), n, staging, parts[0]->nbytes / parts[0]->ne[1]};
    xmx::WeightFormat fmt;
    if (!xmx::format_of(raw.type, fmt)) throw std::runtime_error(m.gguf().path() + ": " + parts[0]->name + " is not a matrix-unit format");
    xmx::Weight w = xmx::repack_format(q_, raw, fmt, interleave);
    q_.wait();
    owned_.push_back(w.tiles);
    if (w.scales) owned_.push_back(w.scales);
    return w;
  };

  head_w_ = matrix({&need("output.weight")});
  mem("the LM head (Q8_0)");
  act_head_ = xmx::alloc_activations(q_, xmx::kFp16Rows, E);
  embd_ = &need("token_embd.weight");
  emb_host_ = sycl::malloc_host<float>(size_t(B * E), q_);
  if (!emb_host_) throw std::runtime_error("qwen4 engine: out of pinned host memory for the embedding rows");
  owned_.push_back(emb_host_);
  {
    std::vector<float> inv(size_t(cfg_.n_rot / 2));
    for (int i = 0; i < cfg_.n_rot / 2; ++i) inv[size_t(i)] = float(std::pow(double(cfg_.rope_base), -2.0 * i / double(cfg_.n_rot)));
    inv_freq_ = dev(int64_t(inv.size()));
    q_.memcpy(inv_freq_, inv.data(), inv.size() * 4).wait();
    std::copy(cfg_.rope_sections, cfg_.rope_sections + 4, rope_sections_);
  }

  int n_gdn = 0;
  for (int l = 0; l < NLt; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    Layer L;
    L.recurrent = (l < NL && cfg_.recurrent[size_t(l)]);
    if (L.recurrent) {
      L.gdn_index = n_gdn++;
      L.qkvz = matrix({&need(b + "attn_qkv_gate.weight")});
      L.ba = up_f32(as_f32(need(b + "ssm_beta_alpha.weight")));
      L.ssm_out = matrix({&need(b + "ssm_out.weight")});
      const std::vector<float> conv = as_f32(need(b + "ssm_conv1d.weight"));
      float* raw = dev(int64_t(conv.size()));
      q_.memcpy(raw, conv.data(), conv.size() * 4).wait();
      float* cw = gdn::repack_conv_w(q_, raw);
      owned_.push_back(cw);
      L.gdn_w.conv_w = cw;
      L.gdn_w.ssm_a = vec(b + "ssm_a");
      L.gdn_w.dt_bias = vec(b + "ssm_dt.bias");
      L.gdn_w.norm_w = vec(b + "ssm_norm.weight");
      L.gdn_w.eps = cfg_.eps;
    } else {
      L.qkv = matrix({&need(b + "attn_q.weight"), &need(b + "attn_k.weight"), &need(b + "attn_v.weight")});
      L.o = matrix({&need(b + "attn_output.weight")});
      L.q_norm = vec(b + "attn_q_norm.weight");
      L.k_norm = vec(b + "attn_k_norm.weight");
    }
    L.router = vec(b + "ffn_gate_inp.weight");
    L.shexp_gu = matrix({&need(b + "ffn_gate_shexp.weight"), &need(b + "ffn_up_shexp.weight")}, true);
    L.shexp_dn = matrix({&need(b + "ffn_down_shexp.weight")});
    L.shexp_gate = vec(b + "ffn_gate_inp_shexp.weight");
    layers_.push_back(std::move(L));
  }
  mem("the 40 trunk layers' dense weights (DeltaNet and attention projections, shared experts, routers)");
  if (c_.mtp) {
    // the MTP block's own tensors (llama.cpp's graph_mtp): eh_proj [2 n_embd -> n_embd] over [enorm(e); hnorm_s(h_s)] a stream, the norms
    const std::string b = "blk." + std::to_string(NL) + ".nextn.";
    mtp_eh_ = matrix({&need(b + "eh_proj.weight")});
    mtp_enorm_ = vec(b + "enorm.weight");
    mtp_hnorm_ = vec(b + "hnorm.weight");
    mtp_len_.assign(size_t(c_.n_slots), 0);
    mtp_ok_.assign(size_t(c_.n_slots), 1);
    mtp_carry_.assign(size_t(c_.n_slots), nullptr);
    mtp_has_carry_.assign(size_t(c_.n_slots), 0);
    mtp_chain_.assign(size_t(c_.n_slots), 0);
    mtp_fresh_.assign(size_t(c_.n_slots), 0);
    for (int s = 0; s < c_.n_slots; ++s) mtp_carry_[size_t(s)] = dev(HCD);
    mtp_chain_h_.resize(size_t(c_.n_slots)), mtp_carry_next_.resize(size_t(c_.n_slots));
    for (int s = 0; s < c_.n_slots; ++s) mtp_chain_h_[size_t(s)] = dev(HCD), mtp_carry_next_[size_t(s)] = dev(HCD);
    {
      const int64_t ch = int64_t(dflash::topk_chunks(cfg_.n_vocab)) * 16 * c_.max_logits;
      tk_sids_ = sycl::malloc_device<int32_t>(size_t(ch), q_), tk_svals_ = sycl::malloc_device<float>(size_t(ch), q_);
      tk_ids_ = sycl::malloc_device<int32_t>(size_t(16 * c_.max_logits), q_), tk_vals_ = sycl::malloc_device<float>(size_t(16 * c_.max_logits), q_);
      for (void* p : {static_cast<void*>(tk_sids_), static_cast<void*>(tk_svals_), static_cast<void*>(tk_ids_), static_cast<void*>(tk_vals_)}) owned_.push_back(p);
    }
    mx_ = dev(B * HCD);
    mh_ = dev(B * HCD);
    min_ = dev(B * 2 * E);   // [rows * hc][2 n_embd]: B rows
  }
  mem("after the dense weights");
  sycl::free(staging, q_);
  gcache_ = gdn::alloc_cache(q_, n_gdn, c_.n_slots, c_.max_pending);
  gbook_.assign(size_t(c_.n_slots), gdn::SlotBook{});
  for (int s = 0; s < c_.n_slots; ++s) gdn::reset_slot(q_, gcache_, s);
  q_.wait();

  // Workspace.
  const int64_t G = c_.max_group;  // rows of a layer-major group: the streams and the step's index arrays hold all of them
  x_ = dev(G * HCD);
  xalt_ = dev(c_.mtp ? kFuseRows * HCD : G * HCD);  // without the MTP block's buffers (mh_) the prefill rows' second stream buffer is its own
  rcount_ = sycl::malloc_device<int32_t>(16, q_);
  if (!rcount_) throw std::runtime_error("qwen4 engine: out of device memory");
  q_.memset(rcount_, 0, 16 * sizeof(int32_t)).wait();
  owned_.push_back(rcount_);
  if (const char* v = std::getenv("EKLOW_MTP_VOCAB")) c_.mtp_vocab = std::atoll(v);  // experiments: the draft's head over the first N ids
  if (const char* o = std::getenv("EKLOW_Q4_OPT")) {
    std::stringstream ss(o);
    for (std::string t; std::getline(ss, t, ',');) {
      if (t.empty()) continue;
      const bool on = t[0] != '-';
      const std::string n = (t[0] == '-' || t[0] == '+') ? t.substr(1) : t;
      if (n == "hc_fuse") opt_.hc_fuse = on;
      else if (n == "hc_prefill_fuse") opt_.hc_prefill_fuse = on;
      else if (n == "shared_early") opt_.shared_early = on;
      else if (n == "q8_threads") opt_.q8_threads = on;
      else if (n == "route_pack") opt_.route_pack = on;
      else if (n == "router_fused") opt_.router_fused = on;
      else if (n == "up4") opt_.up4 = on;
      else throw std::runtime_error("EKLOW_Q4_OPT: unknown option " + n);
    }
    xmx::g_q8_threads1 = opt_.q8_threads ? 16384 : 4096;
    hc::g_up4 = opt_.up4;
  }
  cur_ = dev(B * E);
  inj_ = dev(B * cfg_.hc);
  o_ = dev(B * E);
  f_ = dev(B * E);
  fm_ = dev(B * E);
  sh_ = dev(B * E);
  sg_ = dev(B);
  e0_ = dev(B * E);
  // The layer-local buffers that never live together share memory (DECISIONS 2026-12-04, qwen4/opt-prefill; ~100 KB a row less): a DeltaNet layer has qkvz_, the
  // scan's scratch (in, gb, o); an attention layer has qkv_ (in qkvz_'s place) and att_ (in the scan input's); the dumps' zbuf_ is used before the scan or after the
  // block. The dense-attention ablation's fp32 Q/G/K/V exist only when it is asked for.
  {
    const int64_t GR = B + int64_t(c_.n_slots) * c_.max_pending;
    if (B * (2 * HD + 2 * KD) > B * (CD + INNER) || std::max(B * HD, B * INNER) > GR * gdn::kChannels) throw std::runtime_error("qwen4 engine: the shared layer buffers are too small for this model");
    gscratch_ = gdn::alloc_scratch(q_, GR);
    if (const char* rx = std::getenv("EKLOW_ROUTER_XMX"); B > 16 && rx && std::atoi(rx) != 0) rsplit_ = xmx::alloc_f32_split(q_, B, cfg_.n_expert, E);
    qkvz_ = dev(B * (CD + INNER));
    qkv_ = qkvz_;
    att_ = zbuf_ = gscratch_.in;
    ba_ = dev(B * 2 * cfg_.ssm_v_heads);
    if (std::getenv("EKLOW_QWEN4_DENSE_ATTN")) Q_ = dev(B * HD), G_ = dev(B * HD), K_ = dev(B * KD), V_ = dev(B * KD);
  }
  lg_ = dev(B * cfg_.n_expert);
  wts_ = dev(B * cfg_.n_expert_used);
  rows_ = dev(c_.max_logits * (HCD + E));
  logits_ = dev(c_.max_logits * cfg_.n_vocab);
  sh_gu_ = dev(xmx::kFp16Rows * 2 * cfg_.n_ff_shexp);
  for (auto [p, n] : {std::pair{&ids_, B * cfg_.n_expert_used}, {&tok_, G}, {&slot_, G}, {&pos_, G}, {&pos3_, 3 * G}, {&lrows_, c_.max_logits}}) {
    *p = sycl::malloc_device<int32_t>(size_t(n), q_);
    if (!*p) throw std::runtime_error("qwen4 engine: out of device memory");
    owned_.push_back(*p);
  }
  up_host_ = sycl::malloc_host<int32_t>(size_t(5 * G + c_.max_logits), q_);
  if (!up_host_) throw std::runtime_error("qwen4 engine: out of pinned host memory");
  owned_.push_back(up_host_);
  act_ = xmx::alloc_activations(q_, B, std::max<int64_t>({E, HD, INNER}));
  act_ssm_ = xmx::alloc_activations(q_, B, INNER);
  act_sh_ = xmx::alloc_activations(q_, B, cfg_.n_ff_shexp);
  moe_scratch_ = moe::reserve(q_, B, cfg_.n_expert_used, E, cfg_.n_ff_exp);
  if (const char* s = std::getenv("EKLOW_COLD_STAGE")) stage_cold_ = std::atoi(s) != 0;
  if (const char* s = std::getenv("EKLOW_COLD_CARD_MIN")) cold_card_min_ = std::atoll(s);
  if (c_.max_batch <= cold_card_min_) stage_cold_ = false;  // no step would use it
  if (const char* s = std::getenv("EKLOW_EXPERT_CACHE")) c_.expert_cache = std::atoi(s) != 0, c_.expert_cache_static = std::atoi(s) == 2;
  if (c_.expert_cache_static) c_.expert_cache = true;
  if (const char* s = std::getenv("EKLOW_CACHE_EVERY")) c_.cache_every = std::atoi(s);
  if (const char* s = std::getenv("EKLOW_CACHE_SWAPS")) c_.cache_swaps = std::atoi(s);
  mem("after the workspace, before the experts");
  place_experts(m);
  mem("after the experts");
  if (n_cold_ > 0) {
    const int64_t NU = cfg_.n_expert_used;
    hx_ = sycl::malloc_host<float>(size_t(B * E), q_);
    hrows_ = sycl::malloc_host<float>(size_t(B * E), q_);
    hids_ = sycl::malloc_host<int32_t>(size_t(B * NU), q_);
    hw_ = sycl::malloc_host<float>(size_t(B * NU), q_);
    if (!hx_ || !hrows_ || !hids_ || !hw_) throw std::runtime_error("qwen4 engine: out of pinned host memory");
    for (void* p : {static_cast<void*>(hx_), static_cast<void*>(hrows_), static_cast<void*>(hids_), static_cast<void*>(hw_)}) owned_.push_back(p);
    pool_ = std::make_unique<cpu::Pool>(c_.cpu_threads, 3000);
  }
  // EKLOW_COLD_VERIFY=1: every layer's staged cold set against moe::upload_split of the same experts, byte for byte
  if (stage_cold_ && std::getenv("EKLOW_COLD_VERIFY")) {
    const int64_t NE = cfg_.n_expert;
    int bad = 0, n = 0;
    for (size_t li = 0; li < layers_.size(); ++li) {
      const Layer& S = layers_[li];
      if (S.cold_set.bytes == 0) continue;
      int64_t e0 = 0;
      while (S.cold_slot_host[e0] != 0) ++e0;
      std::vector<bool> cold(static_cast<size_t>(NE), false);
      for (int64_t e = 0; e < NE; ++e) cold[size_t(e)] = S.cold_slot_host[e] >= 0;
      ref::Weight gw = S.gate_w, uw = S.gate_w, dw = S.down_w;
      gw.data = S.cold_src[0].gate - uint64_t(e0) * S.gate_stride;
      uw.data = S.cold_src[0].up - uint64_t(e0) * S.gate_stride;
      dw.data = S.cold_src[0].down - uint64_t(e0) * S.down_stride;
      moe::Layer want = moe::upload_split(q_, gw, S.gate_stride, uw, S.gate_stride, dw, S.down_stride, NE, &cold);
      stager_->stage(S.cold_set, staging_[0], S.gate_w, S.down_w, S.gate_stride, S.down_stride, S.cold_src, S.cold_slot_host, sycl::event{}).wait();
      std::vector<uint8_t> a(want.bytes), b(S.cold_set.bytes);
      q_.memcpy(a.data(), want.base, a.size()).wait();
      q_.memcpy(b.data(), staging_[0], b.size()).wait();
      uint64_t diff = 0;
      for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) diff += a[i] != b[i];
      ++n;
      if (want.bytes != S.cold_set.bytes || diff) {
        ++bad;
        std::fprintf(stderr, "cold verify: layer %zu: %llu vs %llu bytes, %llu differ\n", li, (unsigned long long)want.bytes, (unsigned long long)S.cold_set.bytes, (unsigned long long)diff);
      }
      moe::free_layer(q_, want);
    }
    std::fprintf(stderr, "cold verify: %d of %d staged cold sets differ from upload_split's\n", bad, n);
  }
  // EKLOW_COLD_BENCH=1: how fast the cold sets stage on an idle card (host copy + DMA + repack), layer after layer
  if (stage_cold_ && std::getenv("EKLOW_COLD_BENCH")) {
    for (int rep = 0; rep < 2; ++rep) {
      double total = 0;
      uint64_t bytes = 0;
      const auto t0 = std::chrono::steady_clock::now();
      for (const Layer& S : layers_) {
        if (S.cold_set.bytes == 0) continue;
        stager_->stage(S.cold_set, staging_[0], S.gate_w, S.down_w, S.gate_stride, S.down_stride, S.cold_src, S.cold_slot_host, sycl::event{}).wait();
        bytes += S.cold_set.bytes;
      }
      total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "cold bench: %d sets, %.2f GB repacked in %.3f s (%.2f GB/s, %.1f ms a set)\n", int(std::count_if(layers_.begin(), layers_.end(), [](const Layer& l) { return l.cold_set.bytes > 0; })),
                   double(bytes) / 1e9, total, double(bytes) / 1e9 / total, total * 1e3 / 40.0);
    }
  }
}

Engine::~Engine() {
  if (staged_.valid()) staged_.wait();
  q_.wait();
  xmx::free_f32_split(q_, rsplit_);
  snaps_.clear();  // their pages go back to the Extras
  for (auto& L : layers_)
    if (L.experts.base) moe::free_layer(q_, L.experts);
  moe::free_scratch(q_, moe_scratch_);
  gdn::free_cache(q_, gcache_);

  for (void* p : owned_) sycl::free(p, q_);
}

void Engine::place_experts(const model::Qwen4Model& m) {
  const int64_t NLp = cfg_.n_layer;                       // the profile's rows: the trunk's
  const int64_t E = cfg_.n_embd, NE = cfg_.n_expert, F = cfg_.n_ff_exp, NL = cfg_.n_layer + (c_.mtp ? 1 : 0);
  struct Src {
    const gguf::Tensor *g, *u, *d;
    uint64_t gs, us, ds;
  };
  std::vector<Src> src;
  for (int l = 0; l < NL; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    const gguf::Tensor *g = m.tensor(b + "ffn_gate_exps.weight"), *u = m.tensor(b + "ffn_up_exps.weight"), *d = m.tensor(b + "ffn_down_exps.weight");
    if (!g || !u || !d) throw std::runtime_error(m.gguf().path() + ": missing experts of layer " + std::to_string(l));
    src.push_back({g, u, d, g->nbytes / uint64_t(NE), u->nbytes / uint64_t(NE), d->nbytes / uint64_t(NE)});
  }
  // Which experts go on the card: by the profile's counts (the busiest first across every layer) as long as the card's free memory
  // less the margin and the reserve holds them; without a profile the counts are all zero and the ties go by expert id, then layer,
  // so that every layer gets the same experts (Config::experts_per_layer caps them at that many).
  std::vector<std::vector<int64_t>> count(size_t(NL), std::vector<int64_t>(size_t(NE), 0));
  if (!c_.expert_profile.empty()) {
    std::ifstream in(c_.expert_profile);
    if (!in) throw std::runtime_error("qwen4 engine: cannot read " + c_.expert_profile);
    const json::Value doc = json::parse(std::string((std::istreambuf_iterator<char>(in)), {}));
    const json::Value* dec = doc.find("decode");
    const int64_t nrows = dec && dec->is_array() ? int64_t(dec->items().size()) : -1;
    if (nrows != NLp && !(c_.mtp && nrows == NLp + 1))
      throw std::runtime_error(c_.expert_profile + ": \"decode\" must hold one row per layer");
    int l = 0;
    for (const auto& row : dec->items()) {
      if (!row.is_array() || int64_t(row.items().size()) != NE) throw std::runtime_error(c_.expert_profile + ": a row is not one count per expert");
      int64_t e = 0;
      for (const auto& v : row.items()) count[size_t(l)][size_t(e++)] = std::atoll(v.int_digits().c_str());
      ++l;
    }
    // the MTP block has no row in a trunk-only profile: each of its experts counts as much as the trunk's average, so it is placed as a layer of average use
    if (c_.mtp && nrows == NLp) {
      int64_t sum = 0, n = 0;
      for (int ll = 0; ll < NLp; ++ll)
        for (int64_t e = 0; e < NE; ++e) sum += count[size_t(ll)][size_t(e)], ++n;
      for (int64_t e = 0; e < NE; ++e) count[size_t(NLp)][size_t(e)] = sum / std::max<int64_t>(n, 1);
    }
  }
  struct Cand {
    int64_t count;
    int layer, expert;
  };
  std::vector<Cand> cand;
  for (int l = 0; l < NL; ++l)
    for (int64_t e = 0; e < NE; ++e) cand.push_back({count[size_t(l)][size_t(e)], l, int(e)});
  std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
    if (a.count != b.count) return a.count > b.count;
    return a.expert != b.expert ? a.expert < b.expert : a.layer < b.layer;
  });
  const std::optional<uint64_t> fm = rt::free_memory(q_.get_device());
  if (!fm) throw std::runtime_error("qwen4 engine: the driver does not say how much memory is free");
  free_at_placement_ = *fm;
  uint64_t free_mem = *fm;
  if (const char* f = std::getenv("EKLOW_PLACEMENT_FREE_MB")) free_mem = std::min<uint64_t>(free_mem, uint64_t(std::atoll(f)) << 20);
  const uint64_t keep = c_.card_margin_bytes + c_.card_reserve_bytes;
  auto per = [&](int l) { return moe::expert_card_bytes(src[size_t(l)].g->type, src[size_t(l)].d->type, E, F) + 4096; };
  std::vector<std::vector<bool>> hot(size_t(NL), std::vector<bool>(size_t(NE), false));
  // With prefill's cold staging, two regions for the largest cold set and the stager's ring come out of the same memory, and the cold set's
  // size depends on the placement: grow the reserve until the placement it allows needs no more.
  uint64_t stage = 0, ring = 0;
  if (stage_cold_)
    for (const Src& s : src) ring = std::max(ring, uint64_t(kStageGroup) * kStageRing * (s.gs + s.us + s.ds + 1024));
  for (int round = 0; round < 8; ++round) {
    for (auto& row : hot) std::fill(row.begin(), row.end(), false);
    uint64_t budget = free_mem > keep + 2 * stage + ring ? free_mem - keep - 2 * stage - ring : 0;
    std::vector<int64_t> placed(size_t(NL), 0);
    for (const Cand& c : cand) {
      if (c_.experts_per_layer >= 0 && c_.expert_profile.empty() && placed[size_t(c.layer)] >= c_.experts_per_layer) continue;
      if (c_.experts_per_layer >= 0 && !c_.expert_profile.empty() && placed[size_t(c.layer)] >= c_.experts_per_layer) continue;
      // each layer's tables and the staging of its upload take a little more than its experts
      if (per(c.layer) > budget) continue;
      budget -= per(c.layer);
      hot[size_t(c.layer)][size_t(c.expert)] = true;
      ++placed[size_t(c.layer)];
    }
    if (!stage_cold_) break;
    uint64_t need = 0;
    for (int l = 0; l < int(NLp); ++l) need = std::max(need, uint64_t(std::count(hot[size_t(l)].begin(), hot[size_t(l)].end(), false)) * per(l) + (1 << 20));
    if (need <= stage) break;
    stage = need;
  }
  for (int l = 0; l < NL; ++l) {
    Layer& L = layers_[size_t(l)];
    const Src& sr = src[size_t(l)];
    const int64_t nh = std::count(hot[size_t(l)].begin(), hot[size_t(l)].end(), true);
    n_hot_ += nh;
    if (nh > 0) {
      L.experts = moe::upload_split(q_, ref::Weight{sr.g->type, E, F, sr.g->data, sr.gs / uint64_t(F)}, sr.gs,
                                    ref::Weight{sr.u->type, E, F, sr.u->data, sr.us / uint64_t(F)}, sr.us,
                                    ref::Weight{sr.d->type, F, E, sr.d->data, sr.ds / uint64_t(E)}, sr.ds, NE, &hot[size_t(l)]);
      q_.wait();
      weight_bytes_ += L.experts.bytes;
    } else {
      // every expert cold: a layer on the card with no experts would still allocate tables; the card side is skipped (ffn is not called)
    }
    L.cold_slot.assign(size_t(NE), -1);
    for (int64_t e = 0; e < NE; ++e) {
      if (hot[size_t(l)][size_t(e)]) continue;
      ++n_cold_;
      cpu::ExpertRef r;
      r.gu_type = cpu_type(sr.g->type);
      r.dn_type = cpu_type(sr.d->type);
      if (sr.u->type != sr.g->type) throw std::runtime_error("qwen4 engine: gate and up experts of different types");
      r.gu = sr.g->data + uint64_t(e) * sr.gs;
      r.up = sr.u->data + uint64_t(e) * sr.us;
      r.dn = sr.d->data + uint64_t(e) * sr.ds;
      r.gu_scale = r.dn_scale = 1.0f;
      L.cold_slot[size_t(e)] = int32_t(L.cold_ref.size());
      L.cold_ref.push_back(r);
      // touch the cold experts' pages now, so that a request does not wait on the page cache
      volatile uint8_t sink = 0;
      for (uint64_t o = 0; o < sr.gs; o += 4096) sink ^= r.gu[o];
      for (uint64_t o = 0; o < sr.us; o += 4096) sink ^= r.up[o];
      for (uint64_t o = 0; o < sr.ds; o += 4096) sink ^= r.dn[o];
      host_expert_bytes_ += sr.gs + sr.us + sr.ds;
    }
    // the cold set's layout, and its sources in the GGUF's mapping, for prefill steps that run the cold experts on the card
    if (stage_cold_ && l < int(NLp) && !L.cold_ref.empty()) {
      std::vector<bool> cold(static_cast<size_t>(NE));
      for (int64_t e = 0; e < NE; ++e) cold[size_t(e)] = !hot[size_t(l)][size_t(e)];
      L.gate_w = ref::Weight{sr.g->type, E, F, sr.g->data, sr.gs / uint64_t(F)};
      L.up_data = sr.u->data;
      L.down_w = ref::Weight{sr.d->type, F, E, sr.d->data, sr.ds / uint64_t(E)};
      L.gate_stride = sr.gs, L.down_stride = sr.ds;
      if (sr.us != sr.gs) throw std::runtime_error("qwen4 engine: gate and up experts of different sizes");
      L.cold_set = moe::plan_split(q_, L.gate_w, ref::Weight{sr.u->type, E, F, sr.u->data, sr.us / uint64_t(F)}, L.down_w, NE, cold);
      L.cold_slot_host = sycl::malloc_host<int32_t>(size_t(NE), q_);
      if (!L.cold_slot_host) throw std::runtime_error("qwen4 engine: out of pinned host memory");
      owned_.push_back(L.cold_slot_host);
      int32_t rank = 0;
      for (int64_t e = 0; e < NE; ++e) {
        L.cold_slot_host[e] = cold[size_t(e)] ? rank++ : -1;
        if (cold[size_t(e)]) L.cold_src.push_back({sr.g->data + uint64_t(e) * sr.gs, sr.u->data + uint64_t(e) * sr.us, sr.d->data + uint64_t(e) * sr.ds});
      }
    }
  }
  if (stage_cold_) {
    uint64_t region = 0, mg = 0, md = 0;
    for (const Layer& L : layers_)
      if (L.cold_set.bytes) region = std::max(region, L.cold_set.bytes), mg = std::max(mg, 2 * L.gate_stride), md = std::max(md, L.down_stride);
    if (region > 0) {
      for (auto& s : staging_) {
        s = sycl::malloc_device<uint8_t>(region, q_);
        if (!s) throw std::runtime_error("qwen4 engine: out of device memory for the cold experts' staging regions");
        owned_.push_back(s);
      }
      copy_ = std::make_unique<rt::CopyEngine>(q_);
      stager_ = std::make_unique<moe::ColdStager>(q_, *copy_, mg, md, kStageGroup, kStageRing);
      region_bytes_ = region;
      if (c_.expert_cache) {
        // The regions are idle while decoding: they hold each layer's extra slots (the same count in every layer that has cold experts, as many as fit; at most the layer's cold count)
        auto cacheable = [&](int l) {
          const Layer& L = layers_[size_t(l)];
          return l < int(NLp) && L.experts.base && L.cold_set.bytes > 0 && L.up_data;
        };
        auto fit = [&](const std::vector<int64_t>& want, bool apply) {
          int r = 0;
          uint64_t off = 0;
          for (int l = 0; l < int(NLp); ++l) {
            if (!cacheable(l)) continue;
            Layer& L = layers_[size_t(l)];
            const int64_t c = std::min<int64_t>(want[size_t(l)], NE - L.experts.n_hot);
            if (c <= 0) continue;
            const uint64_t need = (moe::cache_bytes(L.experts, c) + 255) / 256 * 256;
            if (off + need > region) ++r, off = 0;
            if (r >= 2 || need > region) return false;
            if (apply) moe::set_cache(L.experts, staging_[r] + off, c);
            off += need;
          }
          return true;
        };
        std::vector<int64_t> counts(size_t(NLp), 0);
        int64_t C = 0;
        if (c_.expert_cache_static) {
          // static extra hot experts: the profile's next candidates across the layers (the same set every time), as many as the regions hold
          double target = 0.98;
          for (int attempt = 0; attempt < 40 && C == 0; ++attempt, target *= 0.98) {
            std::fill(counts.begin(), counts.end(), 0);
            uint64_t left = uint64_t(double(2 * region) * target);
            for (const Cand& cd : cand) {
              if (cd.layer >= int(NLp) || hot[size_t(cd.layer)][size_t(cd.expert)] || !cacheable(cd.layer)) continue;
              const Layer& L = layers_[size_t(cd.layer)];
              if (counts[size_t(cd.layer)] >= NE - L.experts.n_hot) continue;
              const uint64_t b = moe::cache_bytes(L.experts, 1) + 256;
              if (b > left) break;
              left -= b;
              ++counts[size_t(cd.layer)];
            }
            if (fit(counts, false)) C = 1;
          }
        } else {
          for (int64_t c = 48; c >= 1 && C == 0; --c)
            if (fit(std::vector<int64_t>(size_t(NLp), c), false)) C = c, counts.assign(size_t(NLp), c);
        }
        if (C > 0) {
          fit(counts, true);
          cache_score_.assign(size_t(NLp), std::vector<double>(size_t(NE), 0.0));
          for (int l = 0; l < int(NLp); ++l) {
            Layer& L = layers_[size_t(l)];
            if (L.experts.n_cache == 0) continue;
            const Src& sr = src[size_t(l)];
            L.n_cache = L.experts.n_cache;
            L.slot_host.assign(size_t(NE), -1);
            L.owner.assign(size_t(L.experts.n_hot + L.n_cache), -1);
            int32_t s = 0;
            int64_t tot = 0;
            for (int64_t e = 0; e < NE; ++e) {
              tot += count[size_t(l)][size_t(e)];
              if (hot[size_t(l)][size_t(e)]) L.slot_host[size_t(e)] = s, L.owner[size_t(s)] = int32_t(e), ++s;
            }
            L.prior.assign(size_t(NE), 0.0);
            if (tot > 0)
              for (int64_t e = 0; e < NE; ++e) L.prior[size_t(e)] = 256.0 * double(count[size_t(l)][size_t(e)]) / double(tot);
            L.cold_ref.clear();
            for (int64_t e = 0; e < NE; ++e) {
              cpu::ExpertRef r;
              r.gu_type = cpu_type(sr.g->type);
              r.dn_type = cpu_type(sr.d->type);
              r.gu = sr.g->data + uint64_t(e) * sr.gs;
              r.up = sr.u->data + uint64_t(e) * sr.us;
              r.dn = sr.d->data + uint64_t(e) * sr.ds;
              r.gu_scale = r.dn_scale = 1.0f;
              L.cold_ref.push_back(r);
              L.cold_slot[size_t(e)] = L.slot_host[size_t(e)] >= 0 ? -1 : int32_t(e);
            }
            cache_slots_ += L.n_cache;
          }
          upd_host_ = sycl::malloc_host<SlotUpd>(16384, q_);
          if (!upd_host_) throw std::runtime_error("qwen4 engine: out of pinned host memory");
          owned_.push_back(upd_host_);
          cache_on_ = true;
          std::fprintf(stderr, "qwen4 engine: expert cache (%s): %lld slots in the staging regions\n", c_.expert_cache_static ? "static extra hot experts" : "dynamic", (long long)cache_slots_);
        }
      }
    } else {
      stage_cold_ = false;
    }
  }
  if (std::getenv("EKLOW_PLACEMENT_LOG")) {
    for (int l = 0; l < NL; ++l)
      std::fprintf(stderr, "placement layer %d: %lld hot, %lld cold\n", l, (long long)std::count(hot[size_t(l)].begin(), hot[size_t(l)].end(), true),
                   (long long)layers_[size_t(l)].cold_ref.size());
    if (const std::optional<uint64_t> f2 = rt::free_memory(q_.get_device()))
      std::fprintf(stderr, "placement: free %.0f MB at placement, %.0f MB now\n", double(free_at_placement_) / 1e6, double(*f2) / 1e6);
  }
}

void Engine::release(int slot) {
  if (c_.mtp) {
    mtp_len_[size_t(slot)] = 0, mtp_ok_[size_t(slot)] = 1, mtp_has_carry_[size_t(slot)] = 0, mtp_chain_[size_t(slot)] = 0, mtp_fresh_[size_t(slot)] = 0;
  }
  length_[size_t(slot)] = 0;
  pending_[size_t(slot)] = 0;
  accepted_[size_t(slot)] = -1;
  rope_delta_[size_t(slot)] = 0;
  gbook_[size_t(slot)] = gdn::SlotBook{};
  gdn::reset_slot(q_, gcache_, slot);
  extras_->release(slot);
}

namespace {
// The engine thread has nothing else to do while it waits for the card (the routing of a layer's cold experts, the end of a step, the logits):
// it polls the event instead of sleeping on it (a blocking wait costs a wake-up each time: 29 cold layers a step, 33.9 -> 30.9 ms a step on
// fiona in one session, no change in the next: not a default). EKLOW_COLD_SPIN=1 / 2 polls.
int spin_mode() {
  static const int on = [] {
    const char* e = std::getenv("EKLOW_COLD_SPIN");
    return e ? std::atoi(e) : 0;  // 0 sleeps (the default), 1 polls the cold routing, 2 polls the step end and the logits too
  }();
  return on;
}
void spin_wait_event(sycl::event e, int need = 1) {
  if (spin_mode() < need) return e.wait();
  while (e.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) _mm_pause();
  e.wait();  // (the completed event's bookkeeping)
}
}  // namespace

void Engine::cold(const Layer& L, int64_t T, sycl::event packed) {
  const int64_t E = cfg_.n_embd, NU = cfg_.n_expert_used, F = cfg_.n_ff_exp;
  static const bool timing = std::getenv("EKLOW_STEP_TIMING") != nullptr;
  static const bool skip_cold = std::getenv("EKLOW_SKIP_COLD") != nullptr;  // timing only: the cold experts are not run (the output is wrong)
  if (skip_cold) return;
  const auto tc0 = std::chrono::steady_clock::now();
  spin_wait_event(packed);
  const auto tc1 = std::chrono::steady_clock::now();
  if (cache_on_ && !c_.expert_cache_static && T <= kFuseRows) {  // the decode-sized steps' picks, hot and cold, count towards the cache's choices
    const size_t li = size_t(&L - layers_.data());
    if (li < cache_score_.size() && L.n_cache > 0)
      for (int64_t i = 0; i < T * NU; ++i) cache_score_[li][size_t(hids_[i])] += cache_inc_;
  }
  // the step's cold pairs by expert, so that each cold expert's weights are read once for all its tokens
  std::vector<std::vector<std::pair<int32_t, int32_t>>> by(L.cold_ref.size());
  bool any = false;
  for (int64_t t = 0; t < T; ++t)
    for (int64_t s = 0; s < NU; ++s) {
      const int32_t c = L.cold_slot[size_t(hids_[t * NU + s])];
      if (c < 0) continue;
      by[size_t(c)].push_back({int32_t(t), int32_t(s)});
      any = true;
    }
  if (!any) return;
  std::memset(hrows_, 0, size_t(T * E) * sizeof(float));
  if (T == 1) {
    // one token: its cold experts share the input, one pass over all of them
    std::vector<cpu::ExpertRef> refs;
    std::vector<float> wts;
    for (size_t c = 0; c < by.size(); ++c)
      for (const auto& pr : by[c]) refs.push_back(L.cold_ref[c]), wts.push_back(hw_[pr.second]);
    const size_t n = refs.size();
    if (cold_y_.size() < n * size_t(E)) cold_y_.resize(n * size_t(E));
    std::vector<float*> ys(n);
    for (size_t i = 0; i < n; ++i) ys[i] = cold_y_.data() + i * size_t(E);
    const float* x0 = hx_;
    cpu::experts_ffn(refs.data(), int(n), E, F, &x0, 1, ys.data(), 0.0f, 0.0f, *pool_);
    for (size_t i = 0; i < n; ++i)
      for (int64_t e = 0; e < E; ++e) hrows_[e] += wts[i] * ys[i][e];
  } else {
    // several tokens: every cold expert of the step on its own tokens, in one pass
    std::vector<cpu::ExpertRef> refs;
    std::vector<int> off{0};
    std::vector<const float*> xs;
    std::vector<std::pair<int32_t, int32_t>> who;  // each pair's (token, slot)
    for (size_t c = 0; c < by.size(); ++c) {
      if (by[c].empty()) continue;
      refs.push_back(L.cold_ref[c]);
      for (const auto& pr : by[c]) xs.push_back(hx_ + int64_t(pr.first) * E), who.push_back(pr);
      off.push_back(int(xs.size()));
    }
    const size_t n = xs.size();
    if (cold_y_.size() < n * size_t(E)) cold_y_.resize(n * size_t(E));
    std::vector<float*> ys(n);
    for (size_t i = 0; i < n; ++i) ys[i] = cold_y_.data() + i * size_t(E);
    cpu::experts_ffn_pairs(refs.data(), int(refs.size()), off.data(), E, F, xs.data(), ys.data(), 0.0f, 0.0f, *pool_);
    for (size_t i = 0; i < n; ++i) {
      const float w = hw_[int64_t(who[i].first) * NU + who[i].second];
      float* row = hrows_ + int64_t(who[i].first) * E;
      const float* y = ys[i];
      for (int64_t e = 0; e < E; ++e) row[e] += w * y[e];
    }
  }
  if (timing) {  // the card had finished the hot and shared experts when the CPU's rows were ready (the CPU was the last), or the CPU waited for it
    ++cold_layers_;
    if (card_done_.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete) ++cold_cpu_last_;
    else {
      const auto tw0 = std::chrono::steady_clock::now();
      card_done_.wait();
      cold_card_late_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
    }
  }
  // the card adds the rows straight from pinned host memory
  ref::add(q_, fm_, hrows_, T * E, fm_);
  if (timing) {
    const auto tc2 = std::chrono::steady_clock::now();
    cold_wait_ms_ += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    cold_cpu_ms_ += std::chrono::duration<double, std::milli>(tc2 - tc1).count();
  }
}

std::vector<float> Engine::step(const std::vector<Chunk>& chunks, const model::DumpSink* dump, const Teacher* teacher) {
  static const bool step_timing = std::getenv("EKLOW_STEP_TIMING") != nullptr;
  const auto t_step0 = std::chrono::steady_clock::now();
  const int64_t E = cfg_.n_embd, H = cfg_.n_head, HK = cfg_.n_head_kv, D = cfg_.head_dim, NU = cfg_.n_expert_used, V = cfg_.n_vocab;
  const int64_t HD = H * D, KD = HK * D, HC = cfg_.hc, NL = cfg_.n_layer, CD = cfg_.conv_dim(), INNER = cfg_.ssm_inner;

  Rows rows;
  std::vector<int32_t> pos32, logit_rows;
  std::vector<std::vector<int32_t>> rpos_chunks;  // per chunk [3][n]
  std::vector<std::pair<int, int64_t>> rd_after;  // per chunk: slot, rope_delta after it
  std::vector<gdn::SlotStep> gslots;
  std::vector<int64_t> in_step(size_t(c_.n_slots), 0);
  for (const auto& c : chunks) {
    if (c.slot < 0 || c.slot >= c_.n_slots) throw std::runtime_error("qwen4 engine: bad slot");
    if (c.start_pos != length_[size_t(c.slot)] + in_step[size_t(c.slot)]) throw std::runtime_error("qwen4 engine: chunk does not continue its slot");
    const int64_t n = int64_t(c.tokens.size());
    if (n > std::max(c_.max_chunk, c_.max_group)) throw std::runtime_error("qwen4 engine: chunk longer than max_chunk");
    if (n == 0) continue;
    try {
      model::check_image_spans(c.images, n);
    } catch (const std::exception& e) {
      throw std::runtime_error(std::string("qwen4 engine: ") + e.what());
    }
    const int64_t rd = c.rope_delta >= 0 ? c.rope_delta : rope_delta_[size_t(c.slot)];
    if (c.start_pos - rd < 0) throw std::runtime_error("qwen4 engine: bad rope_delta");
    if (c.verify && !c.images.empty()) throw std::runtime_error("qwen4 engine: a verify block holds no image rows");
    rd_after.push_back({c.slot, model::rope_delta_after(rd, c.images)});
    if (in_step[size_t(c.slot)] > 0) throw std::runtime_error("qwen4 engine: a slot twice in a step");
    if (pending_[size_t(c.slot)] > 0) throw std::runtime_error("qwen4 engine: a slot with an unresolved verify block steps: accept() first");
    if (c.verify && n > c_.max_pending) throw std::runtime_error("qwen4 engine: a verify block longer than max_pending");
    rows.chunks.push_back({c.slot, rows.n, n, c.start_pos, c.verify});
    for (int64_t i = 0; i < n; ++i) {
      rows.token.push_back(c.tokens[size_t(i)]);
      rows.slot.push_back(c.slot);
      rows.pos.push_back(c.start_pos + i);
      pos32.push_back(int32_t(c.start_pos + i));
    }
    {
      // the rotary positions (time, row, column) of this chunk's tokens
      std::vector<int32_t> rp(size_t(3 * n));
      model::mrope_positions(c.start_pos, n, rd, c.images, rp.data());
      rpos_chunks.push_back(std::move(rp));  // laid out as [3][rows.n] below
    }
    for (int64_t r = std::max<int64_t>(0, n - c.logits_rows); r < n; ++r) logit_rows.push_back(int32_t(rows.n + r));
    rows.n += n;
    in_step[size_t(c.slot)] += n;
  }
  int64_t T = rows.n;  // the rows the layers work on: the step's, or one sub-batch of a layer-major group
  const int64_t T_all = T, R = int64_t(logit_rows.size());
  // A group: one chunk (no images, verify rows, dumps or teacher) longer than max_batch runs layer-major in sub-batches of at most max_batch rows
  const bool group = T_all > c_.max_batch;
  if (group && (chunks.size() != 1 || chunks[0].verify || !chunks[0].images.empty() || dump || teacher || T_all > c_.max_group)) throw std::runtime_error("qwen4 engine: step larger than max_batch");
  if (!group)
    for (const auto& c : chunks)
      if (int64_t(c.tokens.size()) > c_.max_chunk) throw std::runtime_error("qwen4 engine: chunk longer than max_chunk");
  if (T == 0) return {};
  if (R > c_.max_logits) throw std::runtime_error("qwen4 engine: too many logits rows");
  if ((dump || teacher) && chunks.size() > 1) throw std::runtime_error("qwen4 engine: dumps and teachers take steps of one chunk");
  // room in the pool for the rows, or PoolFull with nothing changed
  extras_->reserve(rows.chunks);
  last_tokens_ = rows.token;
  last_spans_ = rows.chunks;
  if (c_.mtp)
    for (const auto& sp : rows.chunks) {
      if (mtp_fresh_[size_t(sp.slot)]) mtp_ok_[size_t(sp.slot)] = 0;  // the previous step was never fed: the draft's cells have a gap
      mtp_fresh_[size_t(sp.slot)] = 1;
    }
  // The step's sub-batches: one (everything, as one step), or for a group the chunk's rows cut into pieces of at most max_batch, each its own Rows (a chunk of one
  // slot at its own positions), arrays on the card (at its row offset in the group's) and DeltaNet plan; the layers run over each in turn.
  struct Sub {
    int64_t r0 = 0, n = 0;
    Rows rows;
    gdn::Plan plan;
  };
  std::vector<Sub> subs;
  {
    std::vector<kcopy::Seg> segs;
    size_t used = 0;
    auto put = [&](void* dst, const int32_t* src, size_t words) {
      if (words == 0) return;
      std::memcpy(up_host_ + used, src, words * 4);
      segs.push_back({dst, up_host_ + used, uint32_t(words)});
      used += words;
    };
    const int64_t nsub = group ? (T_all + c_.max_batch - 1) / c_.max_batch : 1;
    const int slot0 = rows.chunks[0].slot;
    for (int64_t k = 0; k < nsub; ++k) {
      Sub sb;
      sb.r0 = group ? k * c_.max_batch : 0;  // the pieces a prompt of separate steps would have: max_batch rows each, the rest in the last
      sb.n = group ? std::min<int64_t>(c_.max_batch, T_all - sb.r0) : T_all;
      if (group) {
        const int64_t r0 = sb.r0, n = sb.n;
        sb.rows.n = n;
        sb.rows.token.assign(rows.token.begin() + r0, rows.token.begin() + r0 + n);
        sb.rows.slot.assign(rows.slot.begin() + r0, rows.slot.begin() + r0 + n);
        sb.rows.pos.assign(rows.pos.begin() + r0, rows.pos.begin() + r0 + n);
        sb.rows.chunks.push_back({slot0, 0, n, chunks[0].start_pos + r0, false});
        sb.rows.rpos.resize(size_t(3 * n));
        for (int64_t c3 = 0; c3 < 3; ++c3) std::copy(rpos_chunks[0].begin() + c3 * T_all + r0, rpos_chunks[0].begin() + c3 * T_all + r0 + n, sb.rows.rpos.begin() + c3 * n);
      } else {
        sb.rows = rows;
        sb.rows.rpos.assign(size_t(3 * T_all), 0);
        int64_t at = 0;
        for (const auto& rc : rpos_chunks) {
          const int64_t n = int64_t(rc.size() / 3);
          for (int64_t c3 = 0; c3 < 3; ++c3) std::copy(rc.begin() + c3 * n, rc.begin() + (c3 + 1) * n, sb.rows.rpos.begin() + c3 * T_all + at);
          at += n;
        }
      }
      // a slot with accepted rows replays them first (the step applies the previous verify block's accept); a verify block leaves its rows pending
      std::vector<gdn::SlotStep> gs;
      for (const auto& sp : sb.rows.chunks) {
        gs.push_back(gbook_[size_t(sp.slot)].next(sp.slot, int32_t(sp.row0), int32_t(sp.n), accepted_[size_t(sp.slot)] >= 0 ? int32_t(accepted_[size_t(sp.slot)]) : -1,
                                                  sp.verify ? 0 : -1, c_.max_pending));
        accepted_[size_t(sp.slot)] = -1;
        pending_[size_t(sp.slot)] = sp.verify ? sp.n : 0;
      }
      const int64_t r0 = sb.r0, n = sb.n;
      put(tok_ + r0, sb.rows.token.data(), size_t(n));
      put(slot_ + r0, sb.rows.slot.data(), size_t(n));
      std::vector<int32_t> p32(static_cast<size_t>(n), 0);
      for (int64_t i = 0; i < n; ++i) p32[size_t(i)] = int32_t(sb.rows.pos[size_t(i)]);
      put(pos_ + r0, p32.data(), size_t(n));
      put(pos3_ + 3 * r0, sb.rows.rpos.data(), size_t(3 * n));
      sb.rows.slot_dev = slot_ + r0;
      sb.rows.pos_dev = pos_ + r0;
      sb.rows.rpos_dev = pos3_ + 3 * r0;
      sb.plan = gdn::make_plan(q_, gs);
      subs.push_back(std::move(sb));
    }
    put(lrows_, logit_rows.data(), size_t(R));
    for (size_t i = 0; i < segs.size(); i += kcopy::kMaxSegs) kcopy::copy_segs(q_, segs.data() + i, int(std::min<size_t>(segs.size() - i, kcopy::kMaxSegs)));
  }
  gdn::Plan plan = subs[0].plan;
  rows.slot_dev = subs[0].rows.slot_dev, rows.pos_dev = subs[0].rows.pos_dev, rows.rpos_dev = subs[0].rows.rpos_dev;  // a step of one sub-batch runs on `rows` itself
  if (subs.size() == 1) rows.rpos = subs[0].rows.rpos;

  auto emit = [&](const std::string& name, const float* p, std::vector<int64_t> ne) {
    if (!dump || !dump->wants(name)) return;
    int64_t n = 1;
    for (auto e : ne) n *= e;
    std::vector<float> host(static_cast<size_t>(n));
    q_.memcpy(host.data(), p, size_t(n) * sizeof(float)).wait();
    dump->put(name, host, ne);
  };
  // the teacher's tensor for `name`, into dst (n floats), if it has one
  auto forced = [&](const std::string& name, float* dst, int64_t n) {
    if (!teacher) return false;
    std::vector<float> v;
    if (!(*teacher)(name, v)) return false;
    if (int64_t(v.size()) != n) throw std::runtime_error("qwen4 engine: the teacher's " + name + " has " + std::to_string(v.size()) + " values, not " + std::to_string(n));
    q_.memcpy(dst, v.data(), v.size() * sizeof(float)).wait();
    return true;
  };
  auto has_teacher = [&](const std::string& name) {
    if (!teacher) return false;
    std::vector<float> v;
    return (*teacher)(name, v);
  };
  // fp32 matrices of few rows (the router, beta and alpha): a sub-group an output for steps of few tokens, the shared tiled kernel above
  constexpr int64_t kFewTokens = 16;
  auto mm32 = [&](const float* w, int64_t n, int64_t k, const float* x, float* out) {
    if (T <= kFewTokens) ik::matmul_f32(q_, w, n, k, x, k, T, out, n);
    else fast::matmul_f32(q_, w, n, k, x, T, out);
  };
  auto mm = [&](const xmx::Weight& w, const float* x, int64_t k, float* out) {
    act_.k = k;
    xmx::quantize(q_, x, T, act_);
    xmx::matmul(q_, act_, w, out);
  };

  // The embeddings: the rows' values (ggml's dequantization of the table's rows, on the host), then the hc streams.
  {
    const uint64_t rb = embd_->nbytes / embd_->ne[1];
    for (size_t ks = 0; ks < subs.size(); ++ks) {
      const Sub& sb = subs[ks];
      for (int64_t t = 0; t < sb.n; ++t) {
        if (sb.rows.token[size_t(t)] < 0 || sb.rows.token[size_t(t)] >= V) throw std::runtime_error("qwen4 engine: token id out of range");
        model::dequantize_row(embd_->type, embd_->data + uint64_t(sb.rows.token[size_t(t)]) * rb, E, emb_host_ + t * E);
      }
      {  // an image's rows stand in for the lookups of its span (llama.cpp feeds them unscaled, as it does the token rows)
        int64_t row = 0;
        for (const auto& c : chunks) {
          for (const model::ImageRows& im : c.images) std::memcpy(emb_host_ + (row + im.offset) * E, im.rows, size_t(im.n * E) * sizeof(float));
          row += int64_t(c.tokens.size());
        }
      }
      kcopy::copy(q_, e0_, emb_host_, size_t(sb.n * E) * sizeof(float));
      eklow::qwen4::replicate_streams(q_, e0_, sb.n, E, HC, x_ + sb.r0 * HC * E);
      if (subs.size() > 1) q_.wait();  // the next sub-batch's rows overwrite the pinned buffer the copying kernel reads
    }
    emit("model.input_embed", e0_, {E, T});
    emit("hc_init", x_, {E, HC, T});
  }

  // With a profile (set_profile) the host waits at every mark and adds the time since the last one under its name.
  auto t_mark = std::chrono::steady_clock::now();
  auto mark = [&](const char* name) {
    if (!profile_) return;
    static const bool host_only = std::getenv("EKLOW_HOST_PROFILE") != nullptr;  // the host's time in each stage, submitting without waiting for the card
    if (!host_only) q_.wait();
    const auto now = std::chrono::steady_clock::now();
    (*profile_)[name] += std::chrono::duration<double>(now - t_mark).count();
    t_mark = now;
  };
  mark("embed");
  const auto t_work0 = std::chrono::steady_clock::now();
  // Prefill's cold sets on the card: the first cold layer's set is staged now, each one's successor while it runs (start_stage)
  const bool card_cold = stage_cold_ && T > cold_card_min_;
  int cur_b = 0;
  double stage_wait_ms = 0;
  auto start_stage = [&](int from, int b) {
    for (int l2 = from; l2 < NL; ++l2) {
      const Layer& S = layers_[size_t(l2)];
      if (S.cold_set.bytes == 0) continue;
      const sycl::event free_ev = used_[b];
      staged_ = std::async(std::launch::async, [this, &S, b, free_ev] {
        return stager_->stage(S.cold_set, staging_[b], S.gate_w, S.down_w, S.gate_stride, S.down_stride, S.cold_src, S.cold_slot_host, free_ev);
      });
      return;
    }
  };
  cache_begin(card_cold, T);
  if (card_cold) start_stage(0, 0);
  // Decode-sized steps fold each block's combine into the next mix (hc_mix_fused): the streams ping-pong between x_ and xalt_, `pend` is the
  // block (with inj_) whose combine into xc is still to do. Dumps, teachers and taps want every combine as a stage of its own.
  // Prefill chunks too (opt hc_prefill_fuse), with the MTP draft's idle buffer mh_ as the second stream buffer (a step has no draft pass inside it; xalt_ without the draft): the combine pass over
  // the streams (0.7 ms a call at 4,096 rows) goes into the mix's first kernel (+0.34 ms there).
  float* const alt = T <= kFuseRows ? xalt_ : (opt_.hc_prefill_fuse ? (c_.mtp ? mh_ : xalt_) : nullptr);
  const bool fuse = opt_.hc_fuse && alt && !dump && !teacher && !tap_ && extras_->hc_fused();
  float* xc = x_;
  float* xo = alt;
  const float* pend = nullptr;
  auto mixin = [&](int il, bool ffn) {
    if (fuse && pend) {
      extras_->hc_mix_fused(q_, il, ffn, xc, xo, pend, inj_, T, cur_, inj_);
      std::swap(xc, xo);
      pend = nullptr;
    } else {
      extras_->hc_mix(q_, il, ffn, xc, T, cur_, inj_);
    }
  };
  for (int il = 0; il < NL; ++il) {
    const Layer& L = layers_[size_t(il)];
    for (size_t ks = 0; ks < subs.size(); ++ks) {
      if (subs.size() > 1) {
        const Sub& sub = subs[ks];
        T = sub.n, rows = sub.rows, plan = sub.plan, xc = x_ + sub.r0 * HC * E, xo = alt, pend = nullptr;  // each sub-batch's streams and pending combine are its own
      }
    // ---- the token mixer
    const bool forced_mix = has_teacher(nm("hc_mixed", il));
    if (cfg_.is_ple[size_t(il)] && !forced_mix) {
      if (pend) extras_->hc_combine(q_, pend, inj_, T, xc), pend = nullptr;
      if (ks > 0) q_.wait();  // the previous sub-batch's lookups copy from the same pinned buffer
      extras_->ple(q_, il, rows, xc);
    }
    mark("ple");
    if (!forced(nm("hc_mixed", il), cur_, T * E)) mixin(il, false);
    forced(nm("hc_inject", il), inj_, T * HC);
    emit(nm("hc_mixed", il), cur_, {E, T});
    emit(nm("hc_inject", il), inj_, {HC, T});
    mark("hc_mix");
    if (L.recurrent) {
      mm(L.qkvz, cur_, E, qkvz_);
      mm32(L.ba, 2 * cfg_.ssm_v_heads, E, cur_, ba_);
      if (dump) {
        eklow::qwen4::copy_cols(q_, qkvz_ + CD, CD + INNER, T, INNER, zbuf_);
        emit(nm("z", il), zbuf_, {INNER, T});
        eklow::qwen4::copy_cols(q_, ba_ + cfg_.ssm_v_heads, 2 * cfg_.ssm_v_heads, T, cfg_.ssm_v_heads, zbuf_);
        emit(nm("alpha", il), zbuf_, {cfg_.ssm_v_heads, T});
        eklow::qwen4::copy_cols(q_, ba_, 2 * cfg_.ssm_v_heads, T, cfg_.ssm_v_heads, zbuf_);
        emit(nm("beta", il), zbuf_, {1, cfg_.ssm_v_heads, T});
      }
      gdn::Inputs in;
      in.x = qkvz_;
      in.z = qkvz_ + CD;
      in.a = ba_ + cfg_.ssm_v_heads;
      in.b = ba_;
      in.ldx = in.ldz = CD + INNER;
      in.lda = in.ldb = 2 * cfg_.ssm_v_heads;
      gdn::step(q_, L.gdn_w, gcache_, L.gdn_index, plan, in, gscratch_, act_ssm_, dump ? gdn::Path::Split : gdn::Path::Auto);
      if (dump) emit(nm("attn_output", il), gscratch_.o, {cfg_.ssm_head_dim, cfg_.ssm_v_heads, T});
      xmx::matmul(q_, act_ssm_, L.ssm_out, o_);
      emit(nm("linear_attn_out", il), o_, {E, T});
      mark("gdn");
    } else {
      mm(L.qkv, cur_, E, qkv_);
      mark("attn_qkv");
      if (!forced(nm("attn_output", il), o_, T * E)) {
        // EKLOW_QWEN4_DENSE_ATTN=1 (an ablation for a chunk from position 0 that holds the whole sequence, whose picks are every cell when it has under
        // 2,048 positions): the attention in fp32 over fp32 K/V by the reference kernel, not QSA's int8 pages
        static const bool dense = std::getenv("EKLOW_QWEN4_DENSE_ATTN") != nullptr;
        if (dense && chunks.size() == 1 && chunks[0].start_pos == 0) {
          qwenk::attn_heads(q_, qkv_, T, H, HK, D, cfg_.n_rot, L.q_norm, L.k_norm, cfg_.eps, pos3_, rope_sections_, inv_freq_, Q_, K_, V_, G_);
          ref::attention(q_, Q_, K_, V_, T, H, HK, D, 0, 1.0f / std::sqrt(float(D)), att_);
          ik::gate(q_, att_, G_, HD, T, HD);
        } else {
          extras_->attention(q_, il, rows, cur_, qkv_, att_);
        }
        mark("attn_qsa");
        mm(L.o, att_, HD, o_);
      }
      emit(nm("attn_output", il), o_, {E, T});
    }
    mark("attn");
    if (fuse) pend = o_;
    else if (!forced(nm("hc_combine", il), xc, T * HC * E)) extras_->hc_combine(q_, o_, inj_, T, xc);
    emit(nm("hc_combine", il), xc, {E, HC, T});
    mark("hc_combine");

    // ---- the FFN
    if (!forced(nm("hc_mixed", il, true), cur_, T * E)) mixin(il, true);
    forced(nm("hc_inject", il, true), inj_, T * HC);
    emit(nm("hc_mixed", il, true), cur_, {E, T});
    emit(nm("hc_inject", il, true), inj_, {HC, T});
    mark("hc_mix");
    // router
    const bool cold_card = card_cold && L.cold_set.bytes > 0;
    const bool cold_cpu = !L.cold_ref.empty() && !cold_card;
    sycl::event packed;
    // the router's matmul, the routing and the host copies as one launch (Opt::router_fused), else the matmul and then route_pack or route
    const bool fused_router = cold_cpu && opt_.router_fused && T <= 16 && E % 256 == 0 && E % 128 == 0;
    if (fused_router) packed = eklow::qwen4::router_pack(q_, L.router, cur_, T, cfg_.n_expert, E, NU, lg_, ids_, wts_, hids_, hw_, hx_, rcount_);
    else if (rsplit_.n > 0 && T > kFewTokens) {
      xmx::matmul_f32_split(q_, rsplit_, L.router, cur_, T, lg_);
      if (static const bool chk = std::getenv("EKLOW_ROUTER_XMX_CHECK") != nullptr; chk) {  // the fp32 path beside it: rows whose top-8 set differs
        const int64_t NEx = cfg_.n_expert;
        std::vector<float> a(size_t(T * NEx)), b(size_t(T * NEx));
        float* lg2 = sycl::malloc_device<float>(size_t(T * NEx), q_);
        mm32(L.router, NEx, E, cur_, lg2);
        q_.memcpy(a.data(), lg_, a.size() * 4).wait();
        q_.memcpy(b.data(), lg2, b.size() * 4).wait();
        sycl::free(lg2, q_);
        static int64_t rows = 0, flips = 0, ties = 0;
        static double worst = 0;
        for (int64_t t = 0; t < T; ++t) {
          auto top = [&](const std::vector<float>& v) {
            std::vector<int> ix(static_cast<size_t>(NEx));
            std::iota(ix.begin(), ix.end(), 0);
            std::partial_sort(ix.begin(), ix.begin() + NU, ix.end(), [&](int x, int y) { return v[size_t(t * NEx + x)] > v[size_t(t * NEx + y)]; });
            ix.resize(size_t(NU));
            std::sort(ix.begin(), ix.end());
            return ix;
          };
          for (int64_t e = 0; e < NEx; ++e) worst = std::max(worst, double(std::fabs(a[size_t(t * NEx + e)] - b[size_t(t * NEx + e)])));
          ++rows;
          if (top(a) != top(b)) ++flips;
        }
        (void)ties;
        std::fprintf(stderr, "router xmx check: layer %d rows %lld, top-8 sets differ in %lld rows so far (%lld rows counted), worst logit difference %.3e\n", il, (long long)T, (long long)flips, (long long)rows, worst);
      }
    }
    else mm32(L.router, cfg_.n_expert, E, cur_, lg_);
    // with cold experts the routing and the cold path's host copies are one launch (Opt::route_pack), else two
    if (fused_router) {
    } else if (cold_cpu && opt_.route_pack && E % 256 == 0) packed = eklow::qwen4::route_pack(q_, lg_, T, cfg_.n_expert, NU, ids_, wts_, cur_, E, hids_, hw_, hx_);
    else eklow::qwen4::route(q_, lg_, T, cfg_.n_expert, NU, ids_, wts_);
    emit(nm("ffn_moe_logits", il), lg_, {cfg_.n_expert, T});
    emit(nm("ffn_moe_weights_norm", il), wts_, {NU, T});
    mark("router");
    if (dump && dump->wants(nm("ffn_moe_topk", il))) {
      std::vector<int32_t> h(size_t(T * NU));
      q_.memcpy(h.data(), ids_, h.size() * 4).wait();
      dump->put(nm("ffn_moe_topk", il), std::vector<float>(h.begin(), h.end()), {NU, T});
    }
    // experts: the cold ones on the host while the card runs the hot ones, or (a long step) the cold set copied onto the card a layer ahead and run there
    if (cold_cpu && !fused_router && !(opt_.route_pack && E % 256 == 0)) packed = ik::pack_host(q_, ids_, wts_, cur_, T, NU, E, hids_, hw_, hx_);
    const float* cold_rows = nullptr;
    if (cold_card) {
      if (ks == 0) {  // the layer's cold set is staged once for every sub-batch
        const auto tw0 = std::chrono::steady_clock::now();
        const sycl::event staged = staged_.get();
        stage_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        q_.ext_oneapi_submit_barrier({staged});
      }
      moe::Layer cs = L.cold_set;
      moe::rebase(q_, cs, staging_[cur_b]);
      moe::ffn(q_, cs, cur_, T, ids_, wts_, NU, 0.0f, 0.0f, *moe_scratch_, L.experts.base ? e0_ : fm_);
      used_[cur_b] = q_.ext_oneapi_submit_barrier();
      cold_rows = L.experts.base ? e0_ : nullptr;
      // the next layer's cold set into the other region, while this layer's sub-batches run
      if (ks == 0) start_stage(il + 1, 1 - cur_b);
      if (ks + 1 == subs.size()) cur_b = 1 - cur_b;
      mark("moe_cold");
    }
    if (L.experts.base) moe::ffn(q_, L.experts, cur_, T, ids_, wts_, NU, 0.0f, 0.0f, *moe_scratch_, fm_, cold_rows);
    else if (!cold_card) q_.memset(fm_, 0, size_t(T * E) * sizeof(float));
    mark("moe_hot");
    // the shared expert under its one-row gate: queued before the host waits for the cold rows (Opt::shared_early), so that the card works
    // through it while the CPU computes them
    auto shared = [&] {
      act_.k = E;
      xmx::quantize(q_, cur_, T, act_);
      xmx::matmul_geglu(q_, act_, L.shexp_gu, act_sh_, sh_gu_, xmx::Glu::Silu);
      xmx::matmul(q_, act_sh_, L.shexp_dn, sh_);
      ik::matmul_f32(q_, L.shexp_gate, 1, E, cur_, E, T, sg_, 1);
    };
    const bool early = opt_.shared_early && cold_cpu;
    if (early) shared();
    // EKLOW_STEP_TIMING: a barrier that completes when the card has done the hot experts and the shared expert, to see at the end of the CPU's work
    // whether the card or the CPU was the last (cold() counts it)
    if (step_timing && cold_cpu) card_done_ = q_.ext_oneapi_submit_barrier();
    if (cold_cpu) cold(L, T, packed);
    mark("moe_cold");
    emit(nm("ffn_moe_out", il), fm_, {E, T});
    if (!early) shared();
    eklow::qwen4::add_gated(q_, fm_, sh_, sg_, T, E, f_, dump ? zbuf_ : nullptr);
    if (dump) emit(nm("ffn_shexp_gated", il), zbuf_, {E, T});
    emit(nm("ffn_out", il), f_, {E, T});
    mark("shared");
    if (fuse) pend = f_;
    else if (!forced(nm("l_last", il), xc, T * HC * E)) extras_->hc_combine(q_, f_, inj_, T, xc);
    if (tap_) tap_(il, xc, rows);
    emit(nm("l_last", il), xc, {E, HC, T});
    // a sub-batch's last combine lands in its own rows of x_ now: f_, o_ and inj_ are the next sub-batch's scratch (the streams may sit in the second buffer)
    if (subs.size() > 1 && pend) extras_->hc_combine_to(q_, xc, pend, inj_, T, x_ + subs[ks].r0 * HC * E), pend = nullptr;
    mark("hc_combine");
    }  // the sub-batches
  }
  if (pend) extras_->hc_combine_to(q_, xc, pend, inj_, T, x_);  // the last layer's combine, into x_ whichever buffer the streams are in
  const auto t_submitted = std::chrono::steady_clock::now();
  spin_wait_event(q_.ext_oneapi_submit_barrier(), 2);
  for (Sub& sb : subs) gdn::free_plan(q_, sb.plan);
  (void)t_work0;
  // EKLOW_PLACEMENT_LOG: the card's lowest free memory after a step (what the driver and the kernels took after the experts' placement)
  if (static const bool mem_track = std::getenv("EKLOW_PLACEMENT_LOG") != nullptr; mem_track) {
    static uint64_t lowest = UINT64_MAX;
    if (const std::optional<uint64_t> fr = rt::free_memory(q_.get_device()); fr && *fr < lowest) {
      lowest = *fr;
      std::fprintf(stderr, "engine memory: %.0f MB free after a step of %lld rows (a new low)\n", double(*fr) / 1e6, (long long)T);
    }
  }
  for (const auto& c : chunks) length_[size_t(c.slot)] += int64_t(c.tokens.size());
  for (const auto& [sl, d] : rd_after) rope_delta_[size_t(sl)] = d;
  if (R == 0) {
    q_.wait();
    return {};
  }

  // The output: the logit rows' streams, the head mix, the head.
  ik::gather_rows(q_, x_, lrows_, R, HC * E, rows_);
  float* mixed = rows_ + R * HC * E;
  extras_->hc_head(q_, rows_, R, mixed);
  emit("result_norm", mixed, {E, R});
  mark("head_mix");
  for (int64_t r0 = 0; r0 < R; r0 += xmx::kFp16Rows) {
    const int64_t rc = std::min<int64_t>(xmx::kFp16Rows, R - r0);
    act_head_.k = E;
    xmx::quantize(q_, mixed + r0 * E, rc, act_head_);
    xmx::matmul(q_, act_head_, head_w_, logits_ + r0 * V);
  }
  mark("head_gemv");
  std::vector<float> out(size_t(R * V));
  spin_wait_event(q_.memcpy(out.data(), logits_, out.size() * sizeof(float)), 2);
  mark("logits_copy");
  if (dump && dump->wants("result_output")) dump->put("result_output", out, {V, R});
  if (step_timing) {
    std::fprintf(stderr, "step: %.2f ms from the step's start to the first layer (rows, uploads, plan, embeddings)\n", std::chrono::duration<double, std::milli>(t_work0 - t_step0).count());
    std::fprintf(stderr, "step: the layers were submitted after %.2f ms\n", std::chrono::duration<double, std::milli>(t_submitted - t_step0).count());
    std::fprintf(stderr, "step: cold rows: the host waited %.2f ms for the card's routing and spent %.2f ms on the CPU experts\n", cold_wait_ms_, cold_cpu_ms_);
    std::fprintf(stderr, "step: of %d layers with cold experts the CPU finished last in %d; the CPU's rows waited %.2f ms for the card\n", cold_layers_, cold_cpu_last_, cold_card_late_ms_);
    cold_layers_ = cold_cpu_last_ = 0, cold_card_late_ms_ = 0;
    cold_wait_ms_ = cold_cpu_ms_ = 0;
  }
  if (step_timing)
    std::fprintf(stderr, "step: %lld tokens in %.2f ms (waiting for staged cold sets %.1f ms)\n", (long long)T_all, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count(), stage_wait_ms);
  return out;
}


// ---- The dynamic expert cache (DECISIONS 2026-12-04, qwen4/opt-prefill) ---------------------------------------------------------------------------------

void Engine::cache_unmap(int l, int e) {
  Layer& L = layers_[size_t(l)];
  const int32_t s = L.slot_host[size_t(e)];
  if (s < 0) return;
  L.slot_host[size_t(e)] = -1;
  L.owner[size_t(s)] = -1;
  L.cold_slot[size_t(e)] = int32_t(e);
  L.cold_dirty = true;
  upd_.push_back({slot_of_dev(L) + e, -1});
}

void Engine::cache_map(int l, int e, int slot) {
  Layer& L = layers_[size_t(l)];
  L.slot_host[size_t(e)] = slot;
  L.owner[size_t(slot)] = e;
  L.cold_slot[size_t(e)] = -1;
  L.cold_dirty = true;
  upd_.push_back({slot_of_dev(L) + e, slot});
}

// The slot_of changes of this step's start go to the card in one kernel (the later of two changes to one entry wins).
void Engine::cache_apply() {
  if (upd_.empty()) return;
  std::map<int32_t*, int32_t> last;
  for (const SlotUpd& u : upd_) last[u.dst] = u.val;
  upd_.clear();
  if (last.size() > 16384) throw std::runtime_error("qwen4 engine: too many expert cache updates in a step");
  size_t n = 0;
  for (const auto& [d, v] : last) upd_host_[n++] = {d, v};
  SlotUpd* u = upd_host_;
  q_.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { u[i[0]].dst[0] = u[i[0]].val; });
}

// The swaps in flight: once their repacks are done (or, forced, waiting for them), the experts are mapped.
bool Engine::cache_harvest(bool force) {
  if (swap_fut_.valid()) {
    if (!force && swap_fut_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
    swap_last_ = swap_fut_.get();
    swap_issued_ = true;
  }
  if (!swap_issued_) return true;
  if (force) swap_last_.wait();
  else if (swap_last_.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) return false;
  if (c_.expert_cache_static && !swaps_.empty())
    std::fprintf(stderr, "qwen4 engine: expert cache restored: %lld experts in %.0f ms\n", (long long)swaps_.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - restore_t0_).count());
  for (const Swap& w : swaps_) cache_map(w.layer, w.expert, w.slot);
  swaps_.clear();
  swap_issued_ = false;
  return true;
}

// Before a prefill step that runs the cold sets on the card: the staging regions are about to be overwritten, so every cache slot is emptied (its expert goes
// back to the cold set), and each changed layer's cold set is laid out again from what the layer's own slots hold now.
void Engine::cache_flush() {
  cache_full_ = false;
  cache_harvest(true);
  const int64_t NE = cfg_.n_expert;
  for (size_t l = 0; l < cache_score_.size(); ++l) {
    Layer& L = layers_[l];
    if (L.n_cache == 0) continue;
    for (int64_t j = 0; j < L.n_cache; ++j) {
      const int32_t e = L.owner[size_t(L.experts.n_hot + j)];
      if (e >= 0) cache_unmap(int(l), e);
    }
    if (!L.cold_dirty) continue;
    cache_rebuild_cold_set(int(l));
    L.cold_dirty = false;
  }
  (void)NE;
  cache_apply();
}

void Engine::cache_rebuild_cold_set(int l) {
  Layer& L = layers_[size_t(l)];
  const int64_t NE = cfg_.n_expert;
  std::vector<bool> cold(static_cast<size_t>(NE));
  for (int64_t e = 0; e < NE; ++e) cold[size_t(e)] = L.slot_host[size_t(e)] < 0;
  ref::Weight up = L.gate_w;
  up.data = L.up_data;
  moe::Layer cs = moe::plan_split(q_, L.gate_w, up, L.down_w, NE, cold);
  if (cs.bytes > region_bytes_) throw std::runtime_error("qwen4 engine: a cold set outgrew the staging region");
  L.cold_set = cs;
  L.cold_src.clear();
  int32_t rank = 0;
  for (int64_t e = 0; e < NE; ++e) {
    L.cold_slot_host[e] = cold[size_t(e)] ? rank++ : -1;
    if (cold[size_t(e)]) L.cold_src.push_back({L.gate_w.data + uint64_t(e) * L.gate_stride, L.up_data + uint64_t(e) * L.gate_stride, L.down_w.data + uint64_t(e) * L.down_stride});
  }
}

// At a step's start: a long prefill empties the cache; otherwise finished swaps are published, and every cache_every decode-sized steps (with none in flight) the next
// swaps are planned: per layer the likeliest non-resident experts in place of the least likely residents (empty cache slots first), by decayed pick counts plus the prior.
// The victims are unmapped now (their slots are then unread, and the CPU takes them over); the newcomers are copied by a worker thread and mapped when it is done.
void Engine::cache_begin(bool card_cold, int64_t T) {
  if (!cache_on_) return;
  if (card_cold) {
    cache_flush();
    return;
  }
  cache_harvest(false);
  if (c_.expert_cache_static) {
    // After a prefill emptied the cache slots: every empty slot gets the profile's likeliest non-resident expert of its layer, at once; the step waits for the copies.
    if (!cache_full_ && !swap_issued_ && !swap_fut_.valid()) {
      const int64_t NE = cfg_.n_expert;
      swaps_.clear();
      for (size_t l = 0; l < cache_score_.size(); ++l) {
        Layer& L = layers_[l];
        if (L.n_cache == 0) continue;
        std::vector<std::pair<double, int>> cand;
        for (int64_t e = 0; e < NE; ++e)
          if (L.slot_host[size_t(e)] < 0) cand.push_back({L.prior[size_t(e)], int(e)});
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        size_t k = 0;
        for (int64_t j = 0; j < L.n_cache && k < cand.size(); ++j)
          if (L.owner[size_t(L.experts.n_hot + j)] < 0) swaps_.push_back({int(l), cand[k++].second, int(L.experts.n_hot + j)});
      }
      if (swaps_.empty()) cache_full_ = true;
      if (!swaps_.empty()) {
        restore_t0_ = std::chrono::steady_clock::now();
        swap_fut_ = std::async(std::launch::async, [this, sw = swaps_] {
          sycl::event last;
          for (const Swap& w : sw) {
            const Layer& L = layers_[size_t(w.layer)];
            const moe::ExpertSrc x{L.gate_w.data + uint64_t(w.expert) * L.gate_stride, L.up_data + uint64_t(w.expert) * L.gate_stride, L.down_w.data + uint64_t(w.expert) * L.down_stride};
            last = stager_->stage_one(L.experts, moe::slot_gate_up(L.experts, w.slot), moe::slot_down(L.experts, w.slot), L.gate_w, L.down_w, L.gate_stride, L.down_stride, x);
          }
          return last;
        });
      }
    }
    cache_harvest(true);  // every step that is not a staged prefill waits for the restore: the same experts on the card, so the same numerics
    cache_apply();
    return;
  }
  if (T <= kFuseRows) {
    ++cache_steps_;
    cache_inc_ /= c_.cache_decay;
    if (cache_inc_ > 1e30) {
      for (auto& v : cache_score_)
        for (double& x : v) x /= cache_inc_;
      cache_inc_ = 1.0;
    }
    if (!swap_issued_ && !swap_fut_.valid() && cache_steps_ % c_.cache_every == 0) {
      const int64_t NE = cfg_.n_expert;
      const size_t S = size_t(std::max(1, c_.cache_swaps));
      const double inv = 1.0 / cache_inc_;
      swaps_.clear();
      for (size_t l = 0; l < cache_score_.size(); ++l) {
        Layer& L = layers_[l];
        if (L.n_cache == 0) continue;
        const auto& sc = cache_score_[l];
        auto score = [&](int64_t e) { return sc[size_t(e)] * inv + L.prior[size_t(e)]; };
        std::vector<std::pair<double, int>> cand, vic;
        for (int64_t e = 0; e < NE; ++e)
          if (L.slot_host[size_t(e)] < 0) cand.push_back({score(e), int(e)});
        for (size_t s = 0; s < L.owner.size(); ++s) vic.push_back({L.owner[s] < 0 ? -1.0 : score(L.owner[s]), int(s)});
        const size_t nc = std::min(S, cand.size()), nv = std::min(S, vic.size());
        std::partial_sort(cand.begin(), cand.begin() + long(nc), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        std::partial_sort(vic.begin(), vic.begin() + long(nv), vic.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < std::min(nc, nv); ++i)
          if (cand[i].first > vic[i].first) swaps_.push_back({int(l), cand[i].second, vic[i].second});
      }
      for (const Swap& w : swaps_) {
        const int32_t old = layers_[size_t(w.layer)].owner[size_t(w.slot)];
        if (old >= 0) cache_unmap(w.layer, old);
      }
      if (!swaps_.empty())
        swap_fut_ = std::async(std::launch::async, [this, sw = swaps_] {
          sycl::event last;
          for (const Swap& w : sw) {
            const Layer& L = layers_[size_t(w.layer)];
            const moe::ExpertSrc x{L.gate_w.data + uint64_t(w.expert) * L.gate_stride, L.up_data + uint64_t(w.expert) * L.gate_stride, L.down_w.data + uint64_t(w.expert) * L.down_stride};
            last = stager_->stage_one(L.experts, moe::slot_gate_up(L.experts, w.slot), moe::slot_down(L.experts, w.slot), L.gate_w, L.down_w, L.gate_stride, L.down_stride, x);
          }
          return last;
        });
    }
  }
  cache_apply();
}

// ---- Q3: verify blocks and snapshots ---------------------------------------------------------------------------------------------

struct Engine::Snap {
  int64_t pos = 0;
  int64_t rope_delta = 0;
  uint8_t* gdn = nullptr;  // pinned: the DeltaNet state and conv of every layer (gdn::Cache::snapshot_bytes)
  sycl::queue* q = nullptr;
  std::unique_ptr<Extras::State> extras;
  // the MTP block: cells fed, consistent, the carried row (the pair that waits for its token)
  int64_t mtp_len = 0;
  bool mtp_ok = true, mtp_carry = false;
  std::vector<float> carry;
  ~Snap() {
    if (gdn) sycl::free(gdn, *q);
  }
};

void Engine::accept(int slot, int64_t a) {
  if (slot < 0 || slot >= c_.n_slots) throw std::runtime_error("qwen4 engine: bad slot");
  const int64_t n = pending_[size_t(slot)];
  if (n == 0) throw std::runtime_error("qwen4 engine: accept without a verify block");
  if (a < 0 || a > n) throw std::runtime_error("qwen4 engine: accept " + std::to_string(a) + " of " + std::to_string(n) + " rows");
  const int64_t start = length_[size_t(slot)] - n;
  pending_[size_t(slot)] = 0;
  accepted_[size_t(slot)] = a;
  length_[size_t(slot)] = start + a;
  if (a < n) extras_->truncate(slot, start + a);
}

void Engine::flush_accepted(int slot) {
  const int64_t a = accepted_[size_t(slot)];
  if (a < 0) return;
  // gdn's replay of the accepted rows, as a step of no new tokens (the fused kernel reads no inputs for them)
  std::vector<gdn::SlotStep> st{gbook_[size_t(slot)].next(slot, 0, 0, int32_t(a), 0, c_.max_pending)};
  gdn::Plan plan = gdn::make_plan(q_, st);
  gdn::Inputs in{};
  in.x = in.z = in.a = in.b = qkvz_;
  for (const Layer& L : layers_)
    if (L.recurrent) gdn::step_fused(q_, L.gdn_w, gcache_, L.gdn_index, plan, in, act_ssm_);
  q_.wait();
  gdn::free_plan(q_, plan);
  accepted_[size_t(slot)] = -1;
}

Engine::SnapshotId Engine::snapshot(int slot) {
  if (slot < 0 || slot >= c_.n_slots) throw std::runtime_error("qwen4 engine: bad slot");
  if (pending_[size_t(slot)] > 0) throw std::runtime_error("qwen4 engine: snapshot of a slot with an unresolved verify block");
  flush_accepted(slot);
  auto s = std::make_unique<Snap>();
  s->q = &q_;
  s->pos = length_[size_t(slot)];
  s->rope_delta = rope_delta_[size_t(slot)];
  s->gdn = static_cast<uint8_t*>(sycl::malloc_host(size_t(gcache_.snapshot_bytes()), q_));
  if (!s->gdn) throw std::runtime_error("qwen4 engine: out of pinned host memory for a snapshot");
  gdn::snapshot_to_host(q_, gcache_, slot, s->gdn);
  q_.wait();
  if (c_.mtp) {
    // the draft chain's provisional cells go first, so that the layer's state is the committed one; an unfed step leaves the draft off
    const bool ok = mtp_ok_[size_t(slot)] && !mtp_fresh_[size_t(slot)];
    if (ok && mtp_chain_[size_t(slot)]) extras_->truncate_layer(cfg_.n_layer, slot, mtp_len_[size_t(slot)]), mtp_chain_[size_t(slot)] = 0;
    s->mtp_ok = ok, s->mtp_len = mtp_len_[size_t(slot)], s->mtp_carry = mtp_has_carry_[size_t(slot)] != 0;
    if (s->mtp_carry) {
      s->carry.resize(size_t(cfg_.hc_dim()));
      q_.memcpy(s->carry.data(), mtp_carry_[size_t(slot)], s->carry.size() * 4).wait();
    }
  }
  s->extras = extras_->snapshot(slot, s->pos);
  const SnapshotId id = next_snap_++;
  snaps_[id] = std::move(s);
  return id;
}

void Engine::restore(int slot, SnapshotId id) {
  if (slot < 0 || slot >= c_.n_slots) throw std::runtime_error("qwen4 engine: bad slot");
  auto it = snaps_.find(id);
  if (it == snaps_.end()) throw std::runtime_error("qwen4 engine: no such snapshot");
  Snap& s = *it->second;
  release(slot);
  gdn::restore_from_host(q_, gcache_, slot, s.gdn);
  q_.wait();
  extras_->restore(slot, s.extras.get(), s.pos);  // may throw PoolFull: the slot stays empty
  length_[size_t(slot)] = s.pos;
  rope_delta_[size_t(slot)] = s.rope_delta;
  if (c_.mtp) {
    mtp_ok_[size_t(slot)] = s.mtp_ok, mtp_len_[size_t(slot)] = s.mtp_len, mtp_has_carry_[size_t(slot)] = s.mtp_carry, mtp_chain_[size_t(slot)] = 0, mtp_fresh_[size_t(slot)] = 0;
    if (s.mtp_carry) q_.memcpy(mtp_carry_[size_t(slot)], s.carry.data(), s.carry.size() * 4).wait();
  }
}

void Engine::drop(SnapshotId id) {
  if (!snaps_.erase(id)) throw std::runtime_error("qwen4 engine: no such snapshot");
}

int64_t Engine::snapshot_length(SnapshotId id) const {
  auto it = snaps_.find(id);
  if (it == snaps_.end()) throw std::runtime_error("qwen4 engine: no such snapshot");
  return it->second->pos;
}

uint64_t Engine::snapshot_host_bytes(SnapshotId id) const {
  auto it = snaps_.find(id);
  if (it == snaps_.end()) throw std::runtime_error("qwen4 engine: no such snapshot");
  return uint64_t(gcache_.snapshot_bytes()) + (it->second->extras ? it->second->extras->host_bytes() : 0);
}

}  // namespace eklow::engine::qwen4
