#include "serve/scheduler_qwen4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <span>
#include <stdexcept>

namespace eklow::serve::qwen4 {

namespace {

bool inside_image_at(const std::vector<ImageInput>& images, int64_t pos) {
  for (const auto& im : images)
    if (pos > im.start && pos < im.start + im.n()) return true;
  return false;
}

constexpr int64_t kBlock = 4;  // positions a pool page holds

double seconds(std::chrono::steady_clock::duration d) { return std::chrono::duration<double>(d).count(); }

int64_t blocks_of(int64_t positions) { return (positions + kBlock - 1) / kBlock; }

// Adds the wall time of a scope to a counter (under the scheduler's lock).
struct Timer {
  Timer(std::mutex& mu, double& total) : mu_(mu), total_(total), t0_(std::chrono::steady_clock::now()) {}
  ~Timer() {
    const double s = seconds(std::chrono::steady_clock::now() - t0_);
    std::lock_guard lk(mu_);
    total_ += s;
  }
  std::mutex& mu_;
  double& total_;
  std::chrono::steady_clock::time_point t0_;
};

}  // namespace

bool Request::next(Event& e, std::chrono::milliseconds wait) {
  std::unique_lock lk(mu_);
  if (!cv_.wait_for(lk, wait, [&] { return !events_.empty(); })) return false;
  e = std::move(events_.front());
  events_.pop_front();
  return true;
}

void Request::cancel() {
  std::lock_guard lk(mu_);
  cancelled_ = true;
}

void Request::push(Event e) {
  {
    std::lock_guard lk(mu_);
    events_.push_back(std::move(e));
  }
  cv_.notify_all();
}

bool Request::cancelled() const {
  std::lock_guard lk(mu_);
  return cancelled_;
}

Scheduler::Scheduler(engine::qwen4::Engine& eng, const text::QwenTokenizer& tok, const SchedulerConfig& c)
    : eng_(eng), tok_(tok), vocab_(std::make_shared<Qwen4GrammarVocab>(tok)), image_pad_(tok.id("<|image_pad|>")), c_(c), seqs_(size_t(eng.config().n_slots)) {
  // Without a pool size every slot has its room in full.
  pool_blocks_ = c.pool_blocks > 0 ? c.pool_blocks : blocks_of(c.max_ctx) * int64_t(seqs_.size());
  stats_.kv_pool_positions = stats_.kv_free_positions = pool_blocks_ * kBlock;
}

int64_t Scheduler::blocks_held() const { return std::max<int64_t>(0, pool_blocks_ - free_blocks()); }

// The pool's free blocks as the engine counts them (the slots' and the snapshots' pages), less a block of slack a slot.
int64_t Scheduler::free_blocks() const {
  const int64_t f = eng_.free_positions();
  return f >= INT64_MAX / 2 ? pool_blocks_ : f / kBlock - int64_t(seqs_.size());
}

void Scheduler::submit(std::shared_ptr<Request> r) {
  if (r->prompt.empty()) throw std::invalid_argument("empty prompt");
  if (int64_t(r->prompt.size()) >= c_.max_ctx || blocks_of(int64_t(r->prompt.size()) + 1) > pool_blocks_)
    throw std::invalid_argument("the prompt is " + std::to_string(r->prompt.size()) + " tokens, the context " + std::to_string(c_.max_ctx));
  r->submitted = std::chrono::steady_clock::now();
  std::shared_ptr<Request> dropped;
  {
    std::lock_guard lk(mu_);
    if (r->prefill_only) {
      if (prefill_only_.size() >= std::max<size_t>(1, c_.max_prefill_only_waiting)) {
        dropped = std::move(prefill_only_.front());
        prefill_only_.pop_front();
      }
      prefill_only_.push_back(std::move(r));
      stats_.prefill_only_waiting = int64_t(prefill_only_.size());
    } else {
      waiting_.push_back(std::move(r));
      ++stats_.waiting;
    }
  }
  if (dropped) {
    Event e;
    e.done = true, e.finish_reason = "length", e.prefill_only = true;
    e.prompt_tokens = int64_t(dropped->prompt.size());
    if (c_.on_finish) {
      RequestLog l;
      l.tag = dropped->tag, l.reason = "dropped", l.prefill_only = true, l.prompt_tokens = e.prompt_tokens;
      l.queue_s = seconds(std::chrono::steady_clock::now() - dropped->submitted);
      c_.on_finish(l);
    }
    dropped->push(std::move(e));
  }
  cv_.notify_all();
}

Scheduler::Stats Scheduler::stats() const {
  std::lock_guard lk(mu_);
  return stats_;
}

Scheduler::Hold::Hold(Scheduler& s) : s_(s) {
  std::lock_guard lk(s_.hold_mu_);
  ++s_.holds_;
}

Scheduler::Hold::~Hold() {
  {
    std::lock_guard lk(s_.hold_mu_);
    --s_.holds_;
    ++s_.releases_;
  }
  s_.hold_cv_.notify_all();
}

// Gives waiting requests free slots; true if any sequence is active afterwards. Requests first, in order; a prefill-only
// request only when no other request runs or waits; a request that finds no free slot takes a prefill-only request's.
bool Scheduler::admit() {
  std::unique_lock lk(mu_);
  for (auto* d : {&waiting_, &prefill_only_})
    while (!d->empty() && d->front()->cancelled()) {
      if (c_.on_finish) {
        RequestLog l;
        l.tag = d->front()->tag, l.reason = "cancelled", l.prefill_only = d->front()->prefill_only;
        l.prompt_tokens = int64_t(d->front()->prompt.size());
        l.queue_s = seconds(std::chrono::steady_clock::now() - d->front()->submitted);
        c_.on_finish(l);
      }
      d->pop_front();
      if (d == &waiting_) --stats_.waiting;
    }
  stats_.prefill_only_waiting = int64_t(prefill_only_.size());
  for (;;) {
    bool others = false;
    for (const Seq& q : seqs_) others = others || (q.req && !q.req->prefill_only);
    std::deque<std::shared_ptr<Request>>* from = !waiting_.empty() ? &waiting_ : (!others && !prefill_only_.empty() ? &prefill_only_ : nullptr);
    if (!from) break;
    const std::shared_ptr<Request> r = from->front();
    const int64_t P = int64_t(r->prompt.size());
    // The longest reuse: a free slot whose whole sequence prefixes the prompt (it goes on from its end), or a snapshot that does.
    // At least the prompt's last token is fed again, for its logits.
    int free_slot = -1, live = -1;
    int64_t live_keep = 0;
    for (size_t s = 0; s < seqs_.size(); ++s) {
      if (seqs_[s].req) continue;
      const auto& t = seqs_[s].tokens;
      const int64_t len = eng_.length(int(s));
      // the least recently used free slot (an empty one first) takes a snapshot or a cold start
      if (free_slot < 0 || (len == 0) > (eng_.length(free_slot) == 0) ||
          ((len == 0) == (eng_.length(free_slot) == 0) && seqs_[s].used < seqs_[size_t(free_slot)].used))
        free_slot = int(s);
      if (len > 0 && int64_t(t.size()) == len && len <= P - 1 && std::equal(t.begin(), t.end(), r->prompt.begin()) &&
          (live < 0 || len > live_keep || (len == live_keep && seqs_[s].used < seqs_[size_t(live)].used)))
        live = int(s), live_keep = len;
    }
    int snap = -1;
    int64_t snap_keep = 0;
    for (size_t k = 0; k < snaps_.size(); ++k) {
      const auto& t = *snaps_[k].tokens;
      if (int64_t(t.size()) <= P - 1 && int64_t(t.size()) > snap_keep && std::equal(t.begin(), t.end(), r->prompt.begin()))
        snap = int(k), snap_keep = int64_t(t.size());
    }
    int best = free_slot;
    int64_t keep = 0;
    if (live >= 0 && live_keep >= snap_keep) {
      best = live, keep = live_keep, snap = -1;
    } else if (snap >= 0 && best >= 0) {
      keep = snap_keep;
    } else {
      snap = -1;
    }
    if (best < 0) {
      int w = -1;
      for (size_t s = 0; s < seqs_.size() && from == &waiting_; ++s)
        if (seqs_[s].req && seqs_[s].req->prefill_only) w = int(s);
      if (w < 0) break;
      ++stats_.preempted;
      lk.unlock();
      finish(w, "length");
      lk.lock();
      continue;
    }
    from->pop_front();
    if (from == &waiting_) --stats_.waiting;
    stats_.prefill_only_waiting = int64_t(prefill_only_.size());
    seqs_[size_t(best)].used = ++admissions_;
    lk.unlock();
    start(best, r, keep, snap);
    lk.lock();
  }
  return stats_.active > 0;
}

void Scheduler::start(int s, std::shared_ptr<Request> r, int64_t keep, int snap) {
  Seq& q = seqs_[size_t(s)];
  const int64_t P = int64_t(r->prompt.size());
  const int64_t len = eng_.length(s);
  if (snap >= 0) {
    // from a snapshot: its state replaces what the slot held
    try {
      eng_.restore(s, snaps_[size_t(snap)].id);
      snaps_[size_t(snap)].used = ++admissions_;
      ++snaps_[size_t(snap)].hits;
      q.tokens = *snaps_[size_t(snap)].tokens;
      ++snap_restored_;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "eklow-server: restoring a snapshot failed (%s); prefilling from 0\n", e.what());
      eng_.release(s);
      q.tokens.clear();
      keep = 0;
    }
  } else if (keep != len) {
    // nothing to go on from (a free slot whose sequence is not a prefix): it starts over
    if (len > 0) eng_.release(s);
    q.tokens.clear();
    keep = 0;
  }
  q.tokens.resize(size_t(keep));
  q.fed = size_t(keep);
  q.cached = keep;
  q.admitted = std::chrono::steady_clock::now();
  q.next_token = -1;
  q.generated = 0;
  q.held.clear();
  q.called = false;
  q.first_pushed = false;
  q.has_block = false;
  q.dq.clear();
  q.verifies = q.drafted = q.accepted = 0;
  q.draft_rng.seed(r->sampling.seed * 0x9e3779b97f4a7c15ull + 1);
  q.parser = std::make_unique<text::Qwen4OutputParser>(tok_, r->mode, std::span<const int32_t>(r->prefill), r->continuation);
  q.sampler = std::make_unique<Sampler>(r->sampling);
  q.sampler->accept(std::span<const int32_t>(r->prompt));  // llama-server's sampler has seen the prompt
  q.grammar.reset();
  q.req = std::move(r);
  {
    std::lock_guard lk(mu_);
    ++stats_.active;
    stats_.prompt_tokens += P;
    stats_.cached_tokens += keep;
    note_positions();
  }
  if (!q.req->grammar.empty()) {
    // The grammar holds from the first generated token, after the generation prompt's tokens (llama-server feeds them to the
    // sampler first).
    try {
      auto it = programs_.find(q.req->grammar);
      if (it == programs_.end()) {
        if (programs_.size() >= 16) programs_.erase(programs_.begin());
        it = programs_.emplace(q.req->grammar, Qwen4ToolGrammar::program(q.req->grammar, vocab_)).first;
      }
      q.grammar = std::make_unique<Qwen4ToolGrammar>(vocab_, it->second);
      for (int32_t t : q.req->prefill)
        if (!q.grammar->accept_forced(t)) throw std::runtime_error("the grammar does not take the generation prompt");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "eklow-server: the request's grammar failed, the request ends: %s\n", e.what());
      finish(s, "stop", std::string("grammar: ") + e.what());
    }
  }
}

// Snapshots of the slot's sequence as it is (its tokens are the whole sequence). One of the same sequence is not taken twice.
void Scheduler::take_snapshot(int slot) {
  Seq& q = seqs_[size_t(slot)];
  for (auto& sn : snaps_)
    if (*sn.tokens == q.tokens) {
      sn.used = ++admissions_;
      return;
    }
  while (int(snaps_.size()) >= std::max(1, c_.max_snapshots) && drop_oldest_snapshot()) {
  }
  try {
    const auto id = eng_.snapshot(slot);
    snaps_.push_back({id, std::make_shared<const std::vector<int32_t>>(q.tokens), ++admissions_});
    ++snap_taken_;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eklow-server: a snapshot failed: %s\n", e.what());
  }
}

bool Scheduler::drop_oldest_snapshot() {
  if (snaps_.empty()) return false;
  size_t k = 0;
  for (size_t i = 1; i < snaps_.size(); ++i)
    if (snaps_[i].hits < snaps_[k].hits || (snaps_[i].hits == snaps_[k].hits && snaps_[i].used < snaps_[k].used)) k = i;
  eng_.drop(snaps_[k].id);
  snaps_.erase(snaps_.begin() + std::ptrdiff_t(k));
  return true;
}

void Scheduler::drop_all_snapshots() {
  while (drop_oldest_snapshot()) {
  }
}

// Room for the pool: the oldest snapshot goes first, then the least recently used idle slot's sequence.
bool Scheduler::make_room() { return drop_oldest_snapshot() || release_idle(); }

bool Scheduler::release_idle() {
  int pick = -1;
  for (size_t s = 0; s < seqs_.size(); ++s)
    if (!seqs_[s].req && eng_.length(int(s)) > 0 && (pick < 0 || seqs_[s].used < seqs_[size_t(pick)].used)) pick = int(s);
  if (pick < 0) return false;
  eng_.release(pick);
  seqs_[size_t(pick)].tokens.clear();
  std::lock_guard lk(mu_);
  note_positions();
  return true;
}

void Scheduler::requeue(int s) {
  Seq& q = seqs_[size_t(s)];
  std::shared_ptr<Request> r = std::move(q.req);
  q.parser.reset();
  q.sampler.reset();
  q.grammar.reset();
  q.held.clear();
  q.next_token = -1;
  eng_.release(s);
  q.tokens.clear();
  std::lock_guard lk(mu_);
  --stats_.active;
  if (r->prefill_only) {
    prefill_only_.push_front(std::move(r));
  } else {
    waiting_.push_front(std::move(r));
    ++stats_.waiting;
  }
  note_positions();
}

void Scheduler::run(const std::atomic<bool>& stop) {
  uint64_t seen = 0;
  while (!stop.load()) {
    if (!admit()) {
      std::unique_lock lk(mu_);
      cv_.wait_for(lk, std::chrono::milliseconds(100), [&] { return !waiting_.empty() || !prefill_only_.empty() || stop.load(); });
      continue;
    }
    {
      std::unique_lock lk(hold_mu_);
      while (holds_ > 0 && releases_ == seen && !stop.load()) hold_cv_.wait_for(lk, std::chrono::milliseconds(100));
      seen = releases_;
    }
    if (stop.load()) break;
    const auto t0 = std::chrono::steady_clock::now();
    step_prefill_seqs_ = step_decode_seqs_ = 0;
    try {
      step();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "eklow-server: a step failed, the requests in the engine end: %s\n", e.what());
      fail_all(e.what());
    }
    const double dt = seconds(std::chrono::steady_clock::now() - t0);
    std::lock_guard lk(mu_);
    stats_.busy_s += dt;
    stats_.prefill_seq_s += dt * step_prefill_seqs_;
    stats_.decode_seq_s += dt * step_decode_seqs_;
  }
  // The server is stopping: what still runs or waits ends here with an error, so that no request thread waits on an engine
  // that has stopped (the HTTP server's stop joins them).
  for (size_t s = 0; s < seqs_.size(); ++s)
    if (seqs_[s].req) finish(int(s), "stop", "the server is stopping");
  drop_all_snapshots();  // the engine thread lets go of what it holds, before the engine goes
  std::deque<std::shared_ptr<Request>> left;
  {
    std::lock_guard lk(mu_);
    for (auto* d : {&waiting_, &prefill_only_}) {
      left.insert(left.end(), d->begin(), d->end());
      d->clear();
    }
    stats_.waiting = stats_.prefill_only_waiting = 0;
  }
  for (const auto& r : left) {
    Event e;
    e.done = true, e.finish_reason = "stop", e.error = "the server is stopping", e.prefill_only = r->prefill_only;
    e.prompt_tokens = int64_t(r->prompt.size());
    r->push(std::move(e));
  }
}

void Scheduler::step() {
  for (size_t s = 0; s < seqs_.size(); ++s)
    if (seqs_[s].req && seqs_[s].req->cancelled()) finish(int(s), "stop");
  struct Item {
    bool prefill;
    int slot;
    int64_t rows;
    bool verify = false;  // an MTP verify round: rows = anchor + drafted tokens
    DraftBlock block;
  };
  std::vector<engine::qwen4::Chunk> chunks;
  std::vector<Item> items;
  int64_t budget = c_.max_batch;
  // The K/V pool the slots share: this step's tokens take free blocks, then idle slots' cached sequences (the least recently
  // used first). A generating sequence that still finds no block makes room by restarting a request that is still reading its
  // prompt (it has sent nothing yet), or else by ending the most recently admitted other request; a prefill takes what fits
  // and waits for the rest. One request alone always fits (submit checks the prompt against the pool).
  std::vector<int64_t> counted(seqs_.size(), 0);  // blocks this step takes for each slot
  auto avail = [&] {
    int64_t a = free_blocks();
    for (int64_t c : counted) a -= c;
    return a;
  };
  auto needed = [&](int s, int64_t positions) { return std::max<int64_t>(0, blocks_of(positions) - blocks_of(eng_.length(s))); };
  auto take = [&](int s, int64_t positions) {
    const int64_t more = needed(s, positions) - counted[size_t(s)];
    if (more <= 0) return true;
    while (more > avail() && make_room()) {
    }
    if (more > avail()) return false;
    counted[size_t(s)] += more;
    return true;
  };
  for (size_t s = 0; s < seqs_.size(); ++s) {
    Seq& q = seqs_[s];
    if (!q.req || q.next_token < 0 || take(int(s), int64_t(q.tokens.size()) + 1)) continue;
    int victim = -1;
    for (size_t t = 0; t < seqs_.size(); ++t)
      if (t != s && seqs_[t].req && seqs_[t].next_token < 0 && seqs_[t].generated == 0) victim = int(t);
    if (victim >= 0) {
      requeue(victim);
    } else {
      for (size_t t = 0; t < seqs_.size(); ++t)
        if (t != s && seqs_[t].req && (victim < 0 || seqs_[t].used > seqs_[size_t(victim)].used)) victim = int(t);
      if (victim >= 0) {
        finish(victim, "length", "the K/V pool is full: another conversation needed its room");
        eng_.release(victim);
        seqs_[size_t(victim)].tokens.clear();
      }
    }
    if (victim >= 0) counted[size_t(victim)] = 0;
    if (!take(int(s), int64_t(q.tokens.size()) + 1)) finish(int(s), "length", "the K/V pool is full");
  }
  // Generating slots first: one decode token each.
  for (size_t s = 0; s < seqs_.size(); ++s) {
    Seq& q = seqs_[s];
    if (!q.req || q.next_token < 0) continue;
    const int64_t pos = int64_t(q.tokens.size());
    const int64_t R = q.has_block ? int64_t(q.block.size()) + 1 : 0;
    if (c_.mtp_k > 0 && q.has_block && eng_.mtp_active(int(s)) && pos + R < c_.max_ctx && budget >= R && take(int(s), pos + R)) {
      // a verify round: the anchor (the last token committed, not yet run) and the drafted tokens
      engine::qwen4::Chunk c{int(s), pos, {q.next_token}, R};
      c.tokens.insert(c.tokens.end(), q.block.tokens.begin(), q.block.tokens.end());
      c.verify = true;
      chunks.push_back(std::move(c));
      Item it{false, int(s), R};
      it.verify = true, it.block = std::move(q.block);
      items.push_back(std::move(it));
      q.has_block = false;
      budget -= R;
      continue;
    }
    q.has_block = false;
    chunks.push_back({int(s), pos, {q.next_token}, 1});
    items.push_back({false, int(s), 1});
    budget -= 1;
  }
  // Prefill chunks in what is left; a prefill-only request gets none while another request runs, and smaller chunks. One chunk a
  // sequence in a step.
  bool others = false;
  for (const Seq& q : seqs_) others = others || (q.req && !q.req->prefill_only);
  for (size_t s = 0; s < seqs_.size() && budget > 0; ++s) {
    Seq& q = seqs_[s];
    if (!q.req || q.next_token >= 0 || q.fed >= q.req->prompt.size()) continue;
    if (q.req->prefill_only && others) continue;
    const int64_t P = int64_t(q.req->prompt.size());
    // Only when the rest of the prompt fits beside the generating sequences, with 256 blocks (1,024 positions) each for them to
    // grow: a prefill that half fits would be restarted whenever they need a block.
    int64_t reserve = 0;
    for (size_t t = 0; t < seqs_.size(); ++t)
      if (t != s && seqs_[t].req && seqs_[t].next_token >= 0) reserve += 256;
    while (needed(int(s), P) - counted[s] > avail() - reserve && make_room()) {
    }
    if (needed(int(s), P) - counted[s] > avail() - reserve) continue;
    const int64_t fed = int64_t(q.fed), at = int64_t(q.tokens.size());
    // a prefill with the step to itself (no decode rows, no other chunk yet) and no images may run a group: the engine takes the layers over its sub-batches in turn
    const bool grouped = c_.max_group > c_.max_chunk && items.empty() && !q.req->prefill_only && q.req->images.empty();
    int64_t n = std::min<int64_t>({q.req->prefill_only ? c_.prefill_only_chunk : (grouped ? c_.max_group : c_.max_chunk), grouped ? c_.max_group : budget, P - fed});
    // A chunk ends at the next snapshot's position: every snapshot_every positions, and the prompt's end less its last token (a
    // retry, or a next turn, resumes there; the token goes in a step of its own for its logits), at the prompt's end for a
    // prefill-only request. Short prompts take none.
    const int64_t final_at = q.req->prefill_only ? P : P - 1;
    if (c_.snapshot_every > 0) {
      const int64_t m = (fed / c_.snapshot_every + 1) * c_.snapshot_every;
      if (m < final_at && !inside_image_at(q.req->images, m)) n = std::min(n, m - fed);
    }
    if (final_at > fed && final_at >= 512) n = std::min(n, final_at - fed);
    // and at the start of the prompt's final message (a shared system prompt and earlier turns are reused by a different last message)
    if (const int64_t sa = q.req->snap_at; sa >= 512 && sa > fed && sa < final_at && !inside_image_at(q.req->images, sa)) n = std::min(n, sa - fed);
    // An image goes in one chunk, whole: a chunk that would end inside one ends before it, and a chunk that starts at one holds it.
    bool fits = true;
    for (const auto& im : q.req->images) {
      const int64_t lo = im.start, hi = im.start + im.n();
      if (fed + n > lo && fed + n < hi) {
        if (lo > fed) n = lo - fed;
        else if (hi - fed <= budget) n = hi - fed;
        else fits = false;
      }
    }
    if (!fits || n <= 0) continue;
    take(int(s), at + n);
    const bool last = fed + n == P && !q.req->prefill_only;
    std::vector<int32_t> toks(q.req->prompt.begin() + std::ptrdiff_t(fed), q.req->prompt.begin() + std::ptrdiff_t(fed + n));
    for (int32_t& t : toks)
      if (t < 0) t = image_pad_;  // an image row's id names it for prefix reuse; the engine's token is the pad
    chunks.push_back({int(s), at, std::move(toks), last ? 1 : 0});
    for (const auto& im : q.req->images)
      if (im.start >= fed && im.start + im.n() <= fed + n) chunks.back().images.push_back({im.start - fed, im.n(), im.rows->data(), im.nx, im.ny});
    items.push_back({true, int(s), last ? 1 : 0});
    budget -= n;
  }
  if (chunks.empty()) return;
  for (const Item& it : items) ++(it.prefill ? step_prefill_seqs_ : step_decode_seqs_);

  const std::vector<float> logits = [&] {
    Timer timer(mu_, stats_.engine_s);
    try {
      return eng_.step(chunks);
    } catch (const engine::qwen4::PoolFull&) {
      // the step changed nothing: what only waits for reuse gives its pages up, and it goes again
      std::fprintf(stderr, "eklow-server: the K/V pool is full, snapshots and idle slots give their pages up\n");
      drop_all_snapshots();
      while (release_idle()) {
      }
      return eng_.step(chunks);
    }
  }();
  {
    std::lock_guard lk(mu_);
    ++stats_.steps;
    for (size_t i = 0; i < items.size(); ++i)
      if (items[i].prefill) stats_.prefill_tokens += int64_t(chunks[i].tokens.size());
    note_positions();
  }
  const size_t V = size_t(eng_.model().n_vocab);
  auto sample = [&](Seq& q, size_t row) {
    Timer timer(mu_, stats_.sample_s);
    const std::span<const float> l(logits.data() + row * V, V);
    if (!q.grammar) return q.sampler->sample(l, nullptr, nullptr);
    const std::vector<int32_t>& allowed = q.grammar->allowed();
    if (allowed.empty()) throw std::runtime_error("sampler: no token allowed");
    return q.sampler->sample(l, &allowed, nullptr);
  };
  size_t row = 0;
  // A request whose sampling fails (a constraint that leaves no token) ends with that error alone, its slot's sequence
  // forgotten: the step's other requests go on.
  auto drop = [&](int slot, const char* what) {
    std::fprintf(stderr, "eklow-server: sampling failed, the request ends: %s\n", what);
    finish(slot, "stop", std::string("sampling failed: ") + what);
    eng_.release(slot);
    seqs_[size_t(slot)].tokens.clear();
  };
  // The MTP head's feeds: after every step of a slot (before its next step, and before any snapshot) the rows it kept, with the token
  // after them (-1: none yet, the last pair waits) and the drafted tokens wanted.
  const bool mtp = c_.mtp_k > 0;
  std::vector<engine::qwen4::Engine::MtpFeed> feeds;
  std::vector<int> snap_slots;
  auto feed = [&](int slot, int64_t n, int32_t next, int k) {
    if (mtp) feeds.push_back({slot, n, next, seqs_[size_t(slot)].req && seqs_[size_t(slot)].req->no_draft ? 0 : k});
  };
  for (size_t i = 0; i < chunks.size(); ++i) {
    const engine::qwen4::Chunk& c = chunks[i];
    Item& it = items[i];
    Seq& q = seqs_[size_t(it.slot)];
    const size_t row0 = row;
    row += size_t(it.rows);
    if (it.verify) {
      // Row r of the logits follows the anchor and the first r drafted tokens: the tool grammar there is the request's advanced by them
      // (clones, made as rows are asked for), so a drafted token it forbids has probability zero.
      const DraftBlock& block = it.block;
      const int n = block.size();
      std::vector<std::unique_ptr<Qwen4ToolGrammar>> states(size_t(n) + 1);
      const ConstraintFn constraint = [&](int r, std::span<const int32_t> prefix) -> RowConstraint {
        if (!q.grammar) return {};
        Qwen4ToolGrammar* g = q.grammar.get();
        if (r > 0) {
          if (!states[size_t(r)]) {
            int from = r - 1;
            while (from > 0 && !states[size_t(from)]) --from;
            auto st = std::make_unique<Qwen4ToolGrammar>(from > 0 ? *states[size_t(from)] : *q.grammar);
            for (int k = from; k < r; ++k) st->accept(prefix[size_t(k)]);
            states[size_t(r)] = std::move(st);
          }
          g = states[size_t(r)].get();
        }
        // past an accepted end-of-generation token the grammar allows nothing; nothing there is kept either (on_token ends the request
        // at that token), so such a row is not constrained (an empty set failed the step, 2026-11-27)
        if (g->ended()) return {};
        const std::vector<int32_t>& a = g->allowed();
        if (a.empty()) return {};
        return {&a, nullptr};
      };
      VerifyResult res;
      try {
        Timer timer(mu_, stats_.sample_s);
        res = verify(*q.sampler, block, [&](int r) { return std::span<const float>(logits.data() + (row0 + size_t(r)) * V, V); }, constraint);
      } catch (const std::exception& e) {
        drop(it.slot, e.what());
        continue;
      }
      {
        std::lock_guard lk(mu_);
        ++stats_.verifies, stats_.drafted += n, stats_.accepted += res.accepted;
      }
      ++q.verifies, q.drafted += n, q.accepted += res.accepted;
      // The kept tokens are the anchor and d_0 .. d_{a-1}; what comes out is d_0 .. d_{a-1} and the next one (a stop ends the request at
      // its token, the rest of the block dropped). The engine keeps the rows of what was committed.
      std::string why;
      int rows_kept = 0;
      for (int j = 0; j <= res.accepted; ++j) {
        q.tokens.push_back(c.tokens[size_t(j)]);
        rows_kept = j + 1;
        why = on_token(it.slot, j < res.accepted ? block.tokens[size_t(j)] : res.next);
        if (!why.empty()) break;
      }
      eng_.accept(it.slot, rows_kept);
      if (why.empty()) feed(it.slot, rows_kept, res.next, c_.mtp_k);
      else feed(it.slot, rows_kept, -1, 0);
      if (!why.empty()) finish(it.slot, why);
      continue;
    }
    if (it.prefill) {
      q.tokens.insert(q.tokens.end(), q.req->prompt.begin() + std::ptrdiff_t(q.fed), q.req->prompt.begin() + std::ptrdiff_t(q.fed + c.tokens.size()));
      q.fed += c.tokens.size();
      {
        const int64_t Pn = int64_t(q.req->prompt.size()), fa = q.req->prefill_only ? Pn : Pn - 1, at = int64_t(q.fed);
        if ((at == fa && fa >= 512) || (c_.snapshot_every > 0 && at % c_.snapshot_every == 0 && at < fa) || (at == q.req->snap_at && at >= 512 && at < fa)) snap_slots.push_back(it.slot);
      }
      if (it.rows == 0) {
        feed(it.slot, int64_t(c.tokens.size()), -1, 0);
        if (q.req->prefill_only && q.fed == q.req->prompt.size()) finish(it.slot, "length");
        continue;
      }
    } else {
      q.tokens.push_back(c.tokens[0]);
    }
    int32_t t = 0;
    try {
      t = sample(q, row0);
    } catch (const std::exception& e) {
      drop(it.slot, e.what());
      continue;
    }
    const std::string why = on_token(it.slot, t);
    if (why.empty()) feed(it.slot, int64_t(c.tokens.size()), t, c_.mtp_k);
    else feed(it.slot, int64_t(c.tokens.size()), -1, 0);
    if (!why.empty()) finish(it.slot, why);
  }
  if (!feeds.empty()) {
    // The draft: one call for every slot of the step. A pick takes the argmax (greedy) or draws from softmax(logit / T) over the step's
    // 16 candidates, keeping that distribution as the draft's q.
    for (const auto& f : feeds)
      if (f.k > 0) seqs_[size_t(f.slot)].dq.clear();
    const auto pick = [&](int slot, int, const int32_t*, const float* logit) -> int {
      Seq& q = seqs_[size_t(slot)];
      if (q.sampler->greedy()) return 0;
      const double T = std::max(1e-4, double(q.req->sampling.temperature));
      double p[16], sum = 0;
      for (int j = 0; j < 16; ++j) sum += (p[j] = std::exp((double(logit[j]) - double(logit[0])) / T));
      const double u = std::uniform_real_distribution<double>(0, sum)(q.draft_rng);
      int idx = 15;
      double acc = 0;
      for (int j = 0; j < 16; ++j)
        if (u < (acc += p[j])) {
          idx = j;
          break;
        }
      for (int j = 0; j < 16; ++j) q.dq.push_back(float(p[j] / sum));
      return idx;
    };
    std::vector<engine::qwen4::Engine::MtpDraft> out;
    try {
      Timer timer(mu_, stats_.draft_s);
      out = eng_.mtp_draft(feeds, pick);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "eklow-server: the MTP draft failed (%s): requests go on without drafts\n", e.what());
      out.assign(feeds.size(), {});
    }
    for (size_t k = 0; k < feeds.size(); ++k) {
      Seq& q = seqs_[size_t(feeds[k].slot)];
      q.has_block = false;
      if (feeds[k].k <= 0 || !q.req || q.next_token < 0 || k >= out.size() || out[k].tokens.empty()) continue;
      q.block = DraftBlock{};
      q.block.top_k = 16;
      q.block.tokens = out[k].tokens;
      q.block.cand = out[k].cand;
      if (!q.sampler->greedy()) q.block.q = q.dq;
      q.has_block = true;
    }
  }
  // Snapshots go between a feed and the slot's next step.
  for (int s : snap_slots)
    if (int64_t(seqs_[size_t(s)].tokens.size()) == eng_.length(s) && eng_.length(s) > 0) take_snapshot(s);
}

std::string Scheduler::on_token(int slot, int32_t token) {
  Seq& q = seqs_[size_t(slot)];
  if (q.grammar) q.grammar->accept(token);
  q.sampler->accept(token);
  if (q.generated == 0) q.first = std::chrono::steady_clock::now();
  ++q.generated;
  {
    std::lock_guard lk(mu_);
    ++stats_.generated_tokens;
  }
  Event e;
  // llama-server's generated text holds no end-of-generation token: an output that ended on one is parsed as the text before it;
  // one that ends on the token limit is parsed once, complete, with its last token (finish_with).
  const bool is_end = q.parser->is_end(token);
  const int64_t cap = q.req->max_tokens > 0 ? q.req->max_tokens : c_.max_ctx;
  const bool limit = !is_end && (q.generated >= cap || int64_t(q.tokens.size()) + 1 >= c_.max_ctx);
  e.delta = is_end ? q.parser->finish() : limit ? q.parser->finish_with(token) : q.parser->push(token);
  if (!e.delta.tool_calls.empty()) q.called = true;
  // Stop strings end the content; a tail that could still become one is held back.
  bool stopped = false;
  if (!q.req->stop.empty() && !e.delta.content.empty()) {
    q.held += e.delta.content;
    size_t cut = std::string::npos, longest = 0;
    for (const auto& s : q.req->stop) {
      longest = std::max(longest, s.size());
      if (const size_t at = q.held.find(s); at != std::string::npos) cut = std::min(cut, at);
    }
    if (cut != std::string::npos) {
      e.delta.content = q.held.substr(0, cut);
      q.held.clear();
      stopped = true;
    } else {
      size_t keep = std::min(q.held.size(), longest - 1);
      size_t emit = q.held.size() - keep;
      while (emit > 0 && emit < q.held.size() && (uint8_t(q.held[emit]) & 0xC0) == 0x80) --emit;
      e.delta.content = q.held.substr(0, emit);
      q.held.erase(0, emit);
    }
  }
  const bool any = !e.delta.reasoning.empty() || !e.delta.content.empty() || !e.delta.tool_calls.empty() || !e.delta.errors.empty();
  const bool ended = is_end || stopped;
  if (any) {
    q.req->push(std::move(e));
    if (!q.first_pushed) {
      q.first_pushed = true;
      const double t = seconds(std::chrono::steady_clock::now() - q.req->submitted);
      std::lock_guard lk(mu_);
      stats_.first_token_s += t, ++stats_.first_tokens;
    }
  }
  if (ended) return q.called ? "tool_calls" : "stop";
  if (limit) return "length";
  q.next_token = token;
  return "";
}

void Scheduler::finish(int slot, const std::string& reason, const std::string& error) {
  Seq& q = seqs_[size_t(slot)];
  if (!q.req) return;
  Event e;
  e.delta = q.parser->finish();
  if (!q.held.empty()) e.delta.content = q.held + e.delta.content;
  if (!e.delta.tool_calls.empty()) q.called = true;
  e.done = true;
  e.finish_reason = reason == "stop" && q.called ? "tool_calls" : reason;
  e.error = error;
  e.prompt_tokens = int64_t(q.req->prompt.size());
  e.cached_tokens = q.cached;
  e.completion_tokens = q.generated;
  e.prefill_only = q.req->prefill_only;
  e.held = int64_t(q.fed);
  e.verifies = q.verifies, e.drafted = q.drafted, e.accepted = q.accepted;
  if (c_.on_finish) {
    const auto now = std::chrono::steady_clock::now();
    RequestLog l;
    l.tag = q.req->tag, l.reason = q.req->cancelled() ? "cancelled" : e.finish_reason, l.error = error;
    l.prompt_tokens = e.prompt_tokens, l.cached_tokens = e.cached_tokens, l.completion_tokens = e.completion_tokens;
    l.prefill_only = q.req->prefill_only, l.held = e.held;
    l.verifies = q.verifies, l.drafted = q.drafted, l.accepted = q.accepted;
    if (q.req->prefill_only) l.prefill_s = seconds(now - q.admitted);
    l.queue_s = seconds(q.admitted - q.req->submitted);
    if (q.generated > 0) {
      l.ttft_s = seconds(q.first - q.req->submitted);
      l.prefill_s = seconds(q.first - q.admitted);
      l.decode_s = seconds(now - q.first);
    }
    c_.on_finish(l);
  }
  q.req->push(std::move(e));
  q.req.reset();
  q.parser.reset();
  q.sampler.reset();
  q.grammar.reset();
  q.held.clear();
  q.next_token = -1;
  std::lock_guard lk(mu_);
  --stats_.active;
  note_positions();
}

void Scheduler::note_positions() {
  stats_.kv_pool_positions = pool_blocks_ * kBlock;
  stats_.kv_free_positions = free_blocks() * kBlock;
  stats_.kv_held_positions = stats_.kv_pool_positions - stats_.kv_free_positions;
  stats_.positions = stats_.idle_positions = 0;
  for (size_t s = 0; s < seqs_.size(); ++s) {
    stats_.positions += eng_.length(int(s));
    if (!seqs_[s].req) stats_.idle_positions += eng_.length(int(s));
  }
}

void Scheduler::fail_all(const std::string& error) {
  for (size_t s = 0; s < seqs_.size(); ++s) {
    if (seqs_[s].req) finish(int(s), "stop", error);
    eng_.release(int(s));  // what the engine holds for the slot is unknown after a failed step
    seqs_[s].tokens.clear();
  }
}

}  // namespace eklow::serve::qwen4
