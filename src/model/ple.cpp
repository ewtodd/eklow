#include "model/ple.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "model/gguf.hpp"

namespace eklow::model {

PleParams PleParams::from_config(const Qwen4Config& c) {
  PleParams p;
  p.ngram = c.ple_ngram;
  p.per_gram = c.ple_heads_per_ngram;
  p.n_heads = c.ple_n_heads;
  p.head_dim = c.ple_head_dim;
  p.eos = c.ple_eos;
  p.image_token = 248056;  // qwen4exp.ple.image_token_id of the release
  p.multipliers = c.ple_multipliers;
  p.head_vocab = c.ple_head_vocab;
  p.head_offsets = c.ple_head_offsets;
  return p;
}

void ple_row_ids(const PleParams& p, int32_t token, const int32_t* prev, int64_t* rows) {
  const int n_gram = p.ngram;
  int64_t ctx[8];
  ctx[0] = token;
  bool cut = false;
  for (int s = 1; s < n_gram; ++s) {
    const int64_t t = cut ? -1 : prev[s - 1];
    cut = cut || t < 0 || t == int64_t(p.eos);
    ctx[s] = cut ? int64_t(p.eos) : t;
  }
  for (int n = 2; n <= n_gram; ++n) {
    uint64_t mixed = uint64_t(ctx[0]) * p.multipliers[0];
    for (int j = 1; j < n; ++j) mixed ^= uint64_t(ctx[j]) * p.multipliers[size_t(j)];
    const int base = (n - 2) * p.per_gram;
    for (int g = 0; g < p.per_gram; ++g) {
      const size_t h = size_t(base + g);
      rows[h] = int64_t(mixed % p.head_vocab[h] + p.head_offsets[h]);
    }
  }
}

void ple_rows(const PleParams& p, const int32_t* tokens, int64_t n, const int32_t* hist, int64_t* rows) {
  const int np = p.ngram - 1;
  for (int64_t i = 0; i < n; ++i) {
    int32_t prev[8];
    for (int s = 0; s < np; ++s) {
      const int64_t j = i - 1 - s;
      prev[s] = j >= 0 ? tokens[j] : hist[s - i];  // before the chunk: hist[0] is the token just before tokens[0]
    }
    ple_row_ids(p, tokens[i], prev, rows + i * p.n_heads);
  }
}

namespace {
const int8_t kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
float half_to_float(uint16_t h) {
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  float v;
  if (e == 0) v = std::ldexp(float(m), -24);
  else if (e == 31) v = m ? NAN : INFINITY;
  else v = std::ldexp(float(m | 1024), int(e) - 25);
  return s ? -v : v;
}
}  // namespace

void decode_iq4_nl_row(const uint8_t* src, float* dst) {
  for (int b = 0; b < 4; ++b) {
    const uint8_t* blk = src + b * 18;
    uint16_t hb;
    std::memcpy(&hb, blk, 2);
    const float d = half_to_float(hb);
    for (int j = 0; j < 16; ++j) {
      dst[b * 32 + j] = d * float(kIq4[blk[2 + j] & 15]);
      dst[b * 32 + j + 16] = d * float(kIq4[blk[2 + j] >> 4]);
    }
  }
}

struct PleTable::Job {
  const int64_t* rows;
  int64_t n;
  float* out;
  std::atomic<int64_t> next{0}, done{0};
  std::mutex m;
  std::condition_variable cv;
};

struct PleTable::Impl {
  const uint8_t* data = nullptr;
  uint64_t nbytes = 0;
  int64_t n_rows = 0;
  int fd = -1;
  std::vector<std::thread> workers;
  std::mutex m;
  std::condition_variable cv;
  std::deque<std::shared_ptr<Job>> queue;
  bool stop = false;

  static constexpr int64_t kChunk = 4;  // rows a worker takes at a time

  void run(Job& j) {
    for (;;) {
      const int64_t a = j.next.fetch_add(kChunk);
      if (a >= j.n) return;
      const int64_t b = std::min(j.n, a + kChunk);
      for (int64_t i = a; i < b; ++i) decode_iq4_nl_row(data + uint64_t(j.rows[i]) * 72, j.out + i * 128);
      if (j.done.fetch_add(b - a) + (b - a) == j.n) {
        std::lock_guard<std::mutex> lk(j.m);
        j.cv.notify_all();
      }
    }
  }
  void worker() {
    for (;;) {
      std::shared_ptr<Job> j;
      {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return stop || !queue.empty(); });
        if (stop) return;
        j = queue.front();
        if (j->next.load() >= j->n) {
          queue.pop_front();
          continue;
        }
      }
      run(*j);
      std::lock_guard<std::mutex> lk(m);
      if (!queue.empty() && queue.front() == j && j->next.load() >= j->n) queue.pop_front();
    }
  }
};

PleTable::PleTable(const Qwen4Model& m, const std::string& shard, int threads) : impl_(new Impl) {
  const gguf::Tensor* t = m.tensor("per_layer_token_embd.weight");
  if (!t || t->type != gguf::Type::IQ4_NL || t->ne.size() != 2 || t->ne[0] != 128) throw std::runtime_error(shard + ": no IQ4_NL 128-wide n-gram table");
  impl_->data = t->data;
  impl_->n_rows = int64_t(t->ne[1]);
  impl_->nbytes = t->nbytes;
  impl_->fd = ::open(shard.c_str(), O_RDONLY);
  if (impl_->fd < 0) throw std::runtime_error("cannot open " + shard);
  // the table is read at random: no read-ahead past what a row needs
  ::posix_fadvise(impl_->fd, 0, 0, POSIX_FADV_RANDOM);
  ::madvise(const_cast<uint8_t*>(t->data), t->nbytes, MADV_RANDOM);
  for (int i = 0; i < threads; ++i) impl_->workers.emplace_back([this] { impl_->worker(); });
}

PleTable::~PleTable() {
  if (!impl_) return;
  {
    std::lock_guard<std::mutex> lk(impl_->m);
    impl_->stop = true;
  }
  impl_->cv.notify_all();
  for (auto& w : impl_->workers) w.join();
  if (impl_->fd >= 0) ::close(impl_->fd);
}

int64_t PleTable::n_rows() const { return impl_->n_rows; }

std::shared_ptr<PleTable::Job> PleTable::submit(const int64_t* rows, int64_t n, float* out) {
  auto j = std::make_shared<Job>();
  j->rows = rows;
  j->n = n;
  j->out = out;
  // ask the kernel for every row's pages now (asynchronous read-ahead of just those pages), then let the pool decode
  for (int64_t i = 0; i < n; ++i) {
    if (rows[i] < 0 || rows[i] >= impl_->n_rows) throw std::runtime_error("ple: row out of range");
    const uintptr_t a = reinterpret_cast<uintptr_t>(impl_->data) + uint64_t(rows[i]) * 72;
    const uintptr_t pg = a & ~uintptr_t(4095), end = (a + 72 + 4095) & ~uintptr_t(4095);
    ::madvise(reinterpret_cast<void*>(pg), end - pg, MADV_WILLNEED);
  }
  if (n == 0) return j;
  {
    std::lock_guard<std::mutex> lk(impl_->m);
    impl_->queue.push_back(j);
  }
  impl_->cv.notify_all();
  return j;
}

void PleTable::wait(const std::shared_ptr<Job>& j) {
  // the waiting thread helps
  impl_->run(*j);
  std::unique_lock<std::mutex> lk(j->m);
  j->cv.wait(lk, [&] { return j->done.load() >= j->n; });
}

void PleTable::drop_cache() {
  ::madvise(const_cast<uint8_t*>(impl_->data), impl_->nbytes, MADV_DONTNEED);
  ::posix_fadvise(impl_->fd, 0, 0, POSIX_FADV_DONTNEED);
}

}  // namespace eklow::model
