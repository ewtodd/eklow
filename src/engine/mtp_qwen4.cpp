// Qwen 4's MTP block as the speculative draft of engine_qwen4 (DECISIONS 2026-12-04, branch qwen4/mtp): llama.cpp's graph_mtp
// (src/models/qwen4exp.cpp at 59b71652). The block is blk.<n_layer> of the main GGUF, one QSA layer with its own experts, run over pairs
//   (h_j, x_{j+1}): h_j the target's residual after the last layer at position j (4 streams), x_{j+1} the token that follows it,
//   stream s of the layer's input = eh_proj([enorm(e); hnorm_s(h_j,s)])        (e = the token's embedding row; enorm shared, hnorm per stream)
//   layer: hc_mix, QSA attention on its own K/V cell j, hc_combine, hc_mix, MoE + shared expert, hc_combine   (= the trunk's layer body)
//   h' = the layer's streams (the next pair's h in a chain); logits = target head( hc_head(h') ) with the block's own head mixer.
// The cell of the pair of position j is j (llama.cpp's MTP cache holds the pairs in order; the rotary position is j + 1, which only
// matters relatively). So after the engine has run positions 0 .. p + n - 1 the draft holds cells 0 .. p + n - 1 once all n pairs are fed
// (the last of them with the sampled token), and a drafted token d_i is the pair (h'_{i-1}, d_i) at the next cell, provisional: the next feed
// rolls the layer's indexer ring and decode cache back (Extras::truncate_layer) and overwrites those cells.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "engine/engine_qwen4.hpp"
#include "kernels/dflash.hpp"
#include "kernels/fast.hpp"
#include "kernels/inkling_fast.hpp"
#include "kernels/kcopy.hpp"
#include "kernels/qwen4_fast.hpp"
#include "kernels/ref.hpp"

namespace eklow::engine::qwen4 {

namespace ik = eklow::inkling;

void Engine::mtp_pass(const std::vector<int32_t>& tok, const std::vector<int64_t>& cell, const std::vector<int32_t>& slot, const std::vector<Rows::Span>& runs) {
  const int64_t E = cfg_.n_embd, H = cfg_.n_head, D = cfg_.head_dim, NU = cfg_.n_expert_used, HC = cfg_.hc, V = cfg_.n_vocab;
  const int64_t T = int64_t(tok.size()), HD = H * D, HCD = cfg_.hc_dim();
  const int il = cfg_.n_layer;
  if (T < 1 || T * HC > c_.max_batch) throw std::runtime_error("qwen4 mtp: a pass of " + std::to_string(T) + " pairs");
  (void)V;
  const Layer& L = layers_[size_t(il)];
  Rows rows;
  rows.n = T;
  rows.token = tok;
  rows.slot = slot;
  rows.pos = cell;
  rows.chunks = runs;
  std::vector<int32_t> pos32(static_cast<size_t>(T));
  rows.rpos.assign(size_t(3 * T), 0);
  for (int64_t t = 0; t < T; ++t) {
    pos32[size_t(t)] = int32_t(cell[size_t(t)]);
    const int32_t rp = int32_t(cell[size_t(t)] + 1 - rope_delta_[size_t(slot[size_t(t)])]);  // the pair of position j sits at j + 1
    for (int k = 0; k < 3; ++k) rows.rpos[size_t(k * T + t)] = rp;
  }
  extras_->reserve(runs);  // the pool's pages for the cells, or PoolFull with nothing changed
  {
    std::vector<kcopy::Seg> segs;
    size_t used = 0;
    auto put = [&](void* dst, const int32_t* src, size_t words) {
      std::memcpy(up_host_ + used, src, words * 4);
      segs.push_back({dst, up_host_ + used, uint32_t(words)});
      used += words;
    };
    put(tok_, tok.data(), size_t(T));
    put(slot_, slot.data(), size_t(T));
    put(pos_, pos32.data(), size_t(T));
    put(pos3_, rows.rpos.data(), size_t(3 * T));
    for (size_t i = 0; i < segs.size(); i += kcopy::kMaxSegs) kcopy::copy_segs(q_, segs.data() + i, int(std::min<size_t>(segs.size() - i, kcopy::kMaxSegs)));
  }
  rows.slot_dev = slot_;
  rows.pos_dev = pos_;
  rows.rpos_dev = pos3_;

  // the tokens' embeddings, then each stream's input row [enorm(e) | hnorm_s(h_s)]
  {
    const uint64_t rb = embd_->nbytes / embd_->ne[1];
    for (int64_t t = 0; t < T; ++t) {
      if (tok[size_t(t)] < 0 || tok[size_t(t)] >= cfg_.n_vocab) throw std::runtime_error("qwen4 mtp: token id out of range");
      model::dequantize_row(embd_->type, embd_->data + uint64_t(tok[size_t(t)]) * rb, E, emb_host_ + t * E);
    }
    kcopy::copy(q_, e0_, emb_host_, size_t(T * E) * sizeof(float));
  }
  {
    const float *e0 = e0_, *h = mh_, *wen = mtp_enorm_, *whn = mtp_hnorm_;
    float* in = min_;
    const float eps = cfg_.eps;
    const int64_t hc = HC;
    // a work-group of 256 a (pair, stream): each thread 8 of the 2,048 elements, the two sums over the group (one work-item a pair walked them serially)
    constexpr int kWg = 256;
    q_.parallel_for(sycl::nd_range<1>(size_t(T * hc) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int64_t r = int64_t(it.get_group(0)), t = r / hc, s = r % hc;
      const int lid = int(it.get_local_id(0));
      const float* e = e0 + t * E;
      const float* hh = h + (t * hc + s) * E;
      float se = 0, sh = 0;
      for (int64_t i = lid; i < E; i += kWg) se += e[i] * e[i], sh += hh[i] * hh[i];
      se = sycl::reduce_over_group(it.get_group(), se, sycl::plus<float>());
      sh = sycl::reduce_over_group(it.get_group(), sh, sycl::plus<float>());
      const float ie = 1.0f / sycl::sqrt(se / float(E) + eps), ih = 1.0f / sycl::sqrt(sh / float(E) + eps);
      float* o = in + r * 2 * E;
      for (int64_t i = lid; i < E; i += kWg) o[i] = e[i] * ie * wen[i], o[E + i] = hh[i] * ih * whn[s * E + i];
    });
  }
  act_.k = 2 * E;
  xmx::quantize(q_, min_, T * HC, act_);
  xmx::matmul(q_, act_, mtp_eh_, mx_);  // [T][hc][E]

  // ---- the layer, as the trunk's body (Engine::step)
  auto mm = [&](const xmx::Weight& w, const float* x, int64_t k, float* out) {
    act_.k = k;
    xmx::quantize(q_, x, T, act_);
    xmx::matmul(q_, act_, w, out);
  };
  constexpr int64_t kFewTokens = 16;
  auto mm32 = [&](const float* w, int64_t n, int64_t k, const float* x, float* out) {
    if (T <= kFewTokens) ik::matmul_f32(q_, w, n, k, x, k, T, out, n);
    else fast::matmul_f32(q_, w, n, k, x, T, out);
  };
  extras_->hc_mix(q_, il, false, mx_, T, cur_, inj_);
  mm(L.qkv, cur_, E, qkv_);
  extras_->attention(q_, il, rows, cur_, qkv_, att_);
  mm(L.o, att_, HD, o_);
  const bool fuse = opt_.hc_fuse && T <= kFuseRows && extras_->hc_fused();  // the combines folded into the mixes as the trunk's steps do
  if (fuse) {
    extras_->hc_mix_fused(q_, il, true, mx_, xalt_, o_, inj_, T, cur_, inj_);
  } else {
    extras_->hc_combine(q_, o_, inj_, T, mx_);
    extras_->hc_mix(q_, il, true, mx_, T, cur_, inj_);
  }
  mm32(L.router, cfg_.n_expert, E, cur_, lg_);
  eklow::qwen4::route(q_, lg_, T, cfg_.n_expert, NU, ids_, wts_);
  if (mtp_count_) {  // the block's routing, for a placement profile (EKLOW_MTP_ROUTING / set_mtp_routing_count)
    std::vector<int32_t> h(size_t(T * NU));
    q_.memcpy(h.data(), ids_, h.size() * 4).wait();
    if (mtp_counts_.empty()) mtp_counts_.assign(size_t(cfg_.n_expert), 0);
    for (int32_t e : h) ++mtp_counts_[size_t(e)];
  }
  const bool cold_cpu = !L.cold_ref.empty();
  sycl::event packed;
  if (cold_cpu) packed = ik::pack_host(q_, ids_, wts_, cur_, T, NU, E, hids_, hw_, hx_);
  if (L.experts.base) moe::ffn(q_, L.experts, cur_, T, ids_, wts_, NU, 0.0f, 0.0f, *moe_scratch_, fm_);
  else q_.memset(fm_, 0, size_t(T * E) * sizeof(float));
  // the shared expert goes to the card before the host waits for the cold rows (Opt::shared_early)
  auto shared = [&] {
    act_.k = E;
    xmx::quantize(q_, cur_, T, act_);
    xmx::matmul_geglu(q_, act_, L.shexp_gu, act_sh_, sh_gu_, xmx::Glu::Silu);
    xmx::matmul(q_, act_sh_, L.shexp_dn, sh_);
    ik::matmul_f32(q_, L.shexp_gate, 1, E, cur_, E, T, sg_, 1);
  };
  const bool early = opt_.shared_early && cold_cpu;
  if (early) shared();
  if (cold_cpu) cold(L, T, packed);
  if (!early) shared();
  eklow::qwen4::add_gated(q_, fm_, sh_, sg_, T, E, f_, nullptr);
  if (fuse) extras_->hc_combine_to(q_, xalt_, f_, inj_, T, mx_);
  else extras_->hc_combine(q_, f_, inj_, T, mx_);
  (void)HCD;
}

// The top 16 (ids, logits) of the MTP head for the given rows of the block's output streams `x` [rows][hc][E] (at most max_logits).
std::vector<std::pair<std::vector<int32_t>, std::vector<float>>> Engine::mtp_top16(const float* x, const std::vector<int64_t>& row_idx) {
  // The draft's head over the first mtp_vocab token ids only (Config::mtp_vocab; the ids of a BPE vocabulary run from the most frequent merges): the
  // GEMV reads 540 MB of Q8_0 for the full 248k, 1.5 ms of a 3.8 ms pass. A token outside is never drafted; verification is unchanged.
  const int64_t V = c_.mtp_vocab > 0 ? std::min<int64_t>(cfg_.n_vocab, c_.mtp_vocab / 8 * 8) : cfg_.n_vocab;
  const int64_t E = cfg_.n_embd, HC = cfg_.hc, R = int64_t(row_idx.size());
  if (R > c_.max_logits) throw std::runtime_error("qwen4 mtp: too many drafting slots at once");
  std::vector<int32_t> idx32(row_idx.begin(), row_idx.end());
  q_.memcpy(lrows_, idx32.data(), size_t(R) * 4);
  ik::gather_rows(q_, x, lrows_, R, HC * E, rows_);
  float* mixed = rows_ + R * HC * E;
  extras_->hc_head_mtp(q_, rows_, R, mixed);
  act_head_.k = E;
  for (int64_t r0 = 0; r0 < R; r0 += xmx::kFp16Rows) {
    const int64_t rc = std::min<int64_t>(xmx::kFp16Rows, R - r0);
    xmx::quantize(q_, mixed + r0 * E, rc, act_head_);
    xmx::matmul(q_, act_head_, V < cfg_.n_vocab ? xmx::rows_of(head_w_, 0, V) : head_w_, logits_ + r0 * V);
  }
  dflash::topk16(q_, logits_, R, V, tk_sids_, tk_svals_, tk_ids_, tk_vals_);
  std::vector<int32_t> ids(static_cast<size_t>(R * 16));
  std::vector<float> val(static_cast<size_t>(R * 16));
  q_.memcpy(ids.data(), tk_ids_, ids.size() * 4);
  q_.memcpy(val.data(), tk_vals_, val.size() * 4).wait();
  std::vector<std::pair<std::vector<int32_t>, std::vector<float>>> out(static_cast<size_t>(R));
  for (int64_t r = 0; r < R; ++r) out[size_t(r)] = {std::vector<int32_t>(ids.begin() + r * 16, ids.begin() + (r + 1) * 16), std::vector<float>(val.begin() + r * 16, val.begin() + (r + 1) * 16)};
  return out;
}

std::vector<Engine::MtpDraft> Engine::mtp_draft(const std::vector<MtpFeed>& feeds, const MtpPick& pick) {
  if (!c_.mtp) throw std::runtime_error("qwen4 mtp: the engine was built without Config::mtp");
  const int64_t HC = cfg_.hc, HCD = cfg_.hc_dim();
  const int NLm = cfg_.n_layer;
  std::vector<MtpDraft> out(feeds.size());

  // ---- the pairs each feed adds, in order: (the h it reads on the card, its token, its cell)
  struct Item {
    const float* h;
    int32_t tok;
    int64_t cell;
    int slot;
  };
  std::vector<std::vector<Item>> items(feeds.size());
  std::vector<uint8_t> on(feeds.size(), 0);
  std::vector<uint8_t> seen(size_t(c_.n_slots), 0);
  std::vector<std::pair<int, const float*>> new_carry;  // slots whose carry becomes their last row's trunk h
  for (size_t fi = 0; fi < feeds.size(); ++fi) {
    const MtpFeed& f = feeds[fi];
    if (f.slot < 0 || f.slot >= c_.n_slots || seen[size_t(f.slot)]++) throw std::runtime_error("qwen4 mtp: bad or repeated slot");
    if (f.k > 0 && f.next < 0) throw std::runtime_error("qwen4 mtp: drafts wanted without the token after the last row");
    const size_t s = size_t(f.slot);
    if (!mtp_fresh_[s]) {
      mtp_ok_[s] = 0;  // fed twice for one step
      continue;
    }
    if (!mtp_ok_[s]) continue;
    const Rows::Span* sp = nullptr;
    for (const auto& c : last_spans_)
      if (c.slot == f.slot) sp = &c;
    if (!sp || f.n < 1 || f.n > sp->n) throw std::runtime_error("qwen4 mtp: the feed's rows are not rows of the last step");
    const int64_t carry = mtp_has_carry_[s] ? 1 : 0;
    if (mtp_len_[s] + carry != sp->start_pos) {
      mtp_ok_[s] = 0;
      continue;
    }
    on[fi] = 1;
    if (mtp_chain_[s]) extras_->truncate_layer(NLm, f.slot, mtp_len_[s]), mtp_chain_[s] = 0;
    if (carry) items[fi].push_back({mtp_carry_[s], last_tokens_[size_t(sp->row0)], mtp_len_[s], f.slot});
    const int64_t pairs = f.next >= 0 ? f.n : f.n - 1;
    for (int64_t j = 0; j < pairs; ++j) {
      const int32_t t = j + 1 < f.n ? last_tokens_[size_t(sp->row0 + j + 1)] : f.next;
      items[fi].push_back({x_ + (sp->row0 + j) * HCD, t, sp->start_pos + j, f.slot});
    }
    if (f.next < 0) {
      q_.memcpy(mtp_carry_next_[s], x_ + (sp->row0 + f.n - 1) * HCD, size_t(HCD) * 4);
      new_carry.push_back({f.slot, nullptr});
    }
    mtp_has_carry_[s] = f.next < 0;
    mtp_len_[s] = sp->start_pos + (f.next >= 0 ? f.n : f.n - 1);
    mtp_fresh_[s] = 0;
  }

  // ---- the batch: passes of at most max_batch / hc pairs, each feed's pairs in order
  const int64_t P = std::min<int64_t>(c_.max_batch / HC, c_.max_chunk);
  std::vector<std::pair<std::vector<int32_t>, std::vector<float>>> first(feeds.size());
  std::vector<uint8_t> have_first(feeds.size(), 0);
  struct Cur {
    size_t feed, at;
  };
  std::vector<Cur> cur;
  for (size_t fi = 0; fi < feeds.size(); ++fi)
    if (on[fi] && !items[fi].empty()) cur.push_back({fi, 0});
  size_t ci = 0;
  while (ci < cur.size()) {
    std::vector<int32_t> tok, slot;
    std::vector<int64_t> cell;
    std::vector<Rows::Span> runs;
    std::vector<std::pair<size_t, int64_t>> ends;  // (feed, row in the pass) of a feed's last pair
    int64_t n = 0;
    while (ci < cur.size() && n < P) {
      Cur& c = cur[ci];
      const auto& it = items[c.feed];
      const int64_t take = std::min<int64_t>(P - n, int64_t(it.size() - c.at));
      for (int64_t i = 0; i < take;) {
        int64_t j = i;
        while (j + 1 < take && it[c.at + size_t(j + 1)].cell == it[c.at + size_t(j)].cell + 1) ++j;
        runs.push_back({it[c.at + size_t(i)].slot, n + i, j - i + 1, it[c.at + size_t(i)].cell, j - i + 1 <= c_.max_pending});
        i = j + 1;
      }
      for (int64_t k = 0; k < take; ++k) {
        const Item& x = it[c.at + size_t(k)];
        q_.memcpy(mh_ + (n + k) * HCD, x.h, size_t(HCD) * 4);
        tok.push_back(x.tok), slot.push_back(x.slot), cell.push_back(x.cell);
      }
      c.at += size_t(take);
      n += take;
      if (c.at == it.size()) ends.push_back({c.feed, n - 1}), ++ci;
    }
    mtp_pass(tok, cell, slot, runs);
    if (mtp_dump_logits_) {  // tests: the logits and output streams of every pair of the pass
      const int64_t Tn = int64_t(tok.size());
      std::vector<float> hh(size_t(Tn * HCD));
      q_.memcpy(hh.data(), mx_, hh.size() * 4).wait();
      mtp_dump_h_->insert(mtp_dump_h_->end(), hh.begin(), hh.end());
      for (int64_t r0 = 0; r0 < Tn; r0 += c_.max_logits) {
        std::vector<int64_t> rs;
        for (int64_t r = r0; r < std::min<int64_t>(Tn, r0 + c_.max_logits); ++r) rs.push_back(r);
        mtp_top16(mx_, rs);  // leaves the rows' logits in logits_
        std::vector<float> lg(rs.size() * size_t(cfg_.n_vocab));
        q_.memcpy(lg.data(), logits_, lg.size() * 4).wait();
        mtp_dump_logits_->insert(mtp_dump_logits_->end(), lg.begin(), lg.end());
      }
    }
    std::vector<int64_t> rowsel;
    std::vector<size_t> who;
    for (const auto& [fi, r] : ends)
      if (feeds[fi].k > 0) rowsel.push_back(r), who.push_back(fi);
    if (!rowsel.empty()) {
      auto t = mtp_top16(mx_, rowsel);
      for (size_t i = 0; i < who.size(); ++i) {
        first[who[i]] = std::move(t[i]);
        have_first[who[i]] = 1;
        q_.memcpy(mtp_chain_h_[size_t(feeds[who[i]].slot)], mx_ + rowsel[i] * HCD, size_t(HCD) * 4);
      }
    }
  }
  for (const auto& [slot, p] : new_carry) std::swap(mtp_carry_[size_t(slot)], mtp_carry_next_[size_t(slot)]);
  (void)new_carry;

  // ---- the chain: each drafting feed's pick is the next pair's token, with the block's own h', at the next cell
  struct Chain {
    size_t feed;
    int32_t tok;
    int64_t cell;
  };
  std::vector<Chain> live;
  for (size_t fi = 0; fi < feeds.size(); ++fi) {
    if (!have_first[fi]) continue;
    const MtpFeed& f = feeds[fi];
    MtpDraft& d = out[fi];
    const int ix = pick(f.slot, 1, first[fi].first.data(), first[fi].second.data());
    d.tokens.push_back(first[fi].first[size_t(ix)]);
    d.cand.insert(d.cand.end(), first[fi].first.begin(), first[fi].first.end());
    d.logit.insert(d.logit.end(), first[fi].second.begin(), first[fi].second.end());
    if (f.k > 1) live.push_back({fi, d.tokens.back(), mtp_len_[size_t(f.slot)]});
  }
  for (int step = 2; !live.empty(); ++step) {
    std::vector<int32_t> tok, slot;
    std::vector<int64_t> cell, rowsel;
    std::vector<Rows::Span> runs;
    for (size_t i = 0; i < live.size(); ++i) {
      const int s = feeds[live[i].feed].slot;
      q_.memcpy(mh_ + int64_t(i) * HCD, mtp_chain_h_[size_t(s)], size_t(HCD) * 4);
      tok.push_back(live[i].tok), slot.push_back(s), cell.push_back(live[i].cell), rowsel.push_back(int64_t(i));
      runs.push_back({s, int64_t(i), 1, live[i].cell, true});
      mtp_chain_[size_t(s)] = 1;
    }
    mtp_pass(tok, cell, slot, runs);
    auto t = mtp_top16(mx_, rowsel);
    std::vector<Chain> next;
    for (size_t i = 0; i < live.size(); ++i) {
      const MtpFeed& f = feeds[live[i].feed];
      MtpDraft& d = out[live[i].feed];
      const int ix = pick(f.slot, step, t[i].first.data(), t[i].second.data());
      d.tokens.push_back(t[i].first[size_t(ix)]);
      d.cand.insert(d.cand.end(), t[i].first.begin(), t[i].first.end());
      d.logit.insert(d.logit.end(), t[i].second.begin(), t[i].second.end());
      q_.memcpy(mtp_chain_h_[size_t(f.slot)], mx_ + int64_t(i) * HCD, size_t(HCD) * 4);
      if (step < f.k) next.push_back({live[i].feed, d.tokens.back(), live[i].cell + 1});
    }
    live = std::move(next);
  }
  q_.wait();
  return out;
}

}  // namespace eklow::engine::qwen4
