// Continuous batching of Qwen 4 35B-A3B over the engine's slots (DECISIONS 2026-12-03, Q4): each step decodes one token for every
// generating sequence and fills the rest of the batch with prefill chunks of the sequences still reading their prompts. Generated
// tokens go through Qwen 4's output parser (text/output_parser_qwen4); with tools (or a response format) the sampling is
// constrained by the grammar llama-server builds for the request (serve/tool_grammar_qwen4), from the first token.
//
// The slots share one K/V pool (engine/qsa_extras.hpp): the scheduler keeps its books in blocks of 4 positions, takes pages for a
// step's tokens before the step (idle slots' cached sequences given up least recently used first) and ends a request alone when the
// pool cannot hold it.
//
// Prefix reuse: the DeltaNet state cannot be cut back, so a slot goes on only from its end, or from a snapshot (engine Q3: 67.7 MB of host
// memory each, the K/V pages shared). Every prompt's end is snapshotted (one token before it, so that the same prompt again resumes there
// and feeds that token for its logits), and every 16k positions of a long prompt. A new request takes the longest of: a free slot whose whole
// sequence prefixes the prompt, or a snapshot that does (restored into a free slot, the least recently used). Snapshots are kept least
// recently used first up to --snapshots; the pool's pages they hold are given up (oldest first) when a step needs room.
//
// The request and event types, the request log and the Hold that side models take are the Gemma scheduler's
// (serve/scheduler_gemma4.hpp), so that the server and its response builder serve any of the models.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "engine/engine_qwen4.hpp"
#include "serve/image_qwen4.hpp"
#include "serve/sampler.hpp"
#include "serve/scheduler_gemma4.hpp"
#include "serve/spec.hpp"
#include "serve/tool_grammar_qwen4.hpp"
#include "text/output_parser_qwen4.hpp"
#include "text/qwen4_mode.hpp"
#include "text/tokenizer_qwen.hpp"

namespace eklow::serve::qwen4 {

using gemma4::Event;
using gemma4::RequestLog;

class Request {
 public:
  std::vector<int32_t> prompt;
  std::vector<int32_t> prefill;    // the prompt's last tokens that open the assistant turn (the parser's and the grammar's first tokens)
  bool continuation = false;       // the prompt continues its final message
  text::Qwen4Mode mode;            // for the output parser
  std::string grammar;             // GBNF (llama-server's for the request); empty: unconstrained
  std::vector<ImageInput> images;  // in order, each within the prompt (whose ids there are image_row_id's)
  SamplingParams sampling;
  int64_t max_tokens = 0;          // 0: as far as the context allows
  bool prefill_only = false;       // the prompt into a slot, nothing generated: the lowest priority
  std::vector<std::string> stop;   // strings that end the content (not included)
  bool no_draft = false;           // "speculative": false or 0 in the request: plain decode even with the MTP head on
  int64_t snap_at = 0;             // where the final message starts (snapshot there, from 512), 0: none
  std::string tag;                 // names the request in the log (the completion id)

  bool next(Event& e, std::chrono::milliseconds wait);
  void cancel();
  void push(Event e);
  bool cancelled() const;
  std::chrono::steady_clock::time_point submitted;

 private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Event> events_;
  bool cancelled_ = false;
};

struct SchedulerConfig {
  int64_t max_batch;  // tokens per step (the engine's max_batch)
  int64_t max_chunk;  // tokens per prefill chunk (one chunk a sequence in a step)
  int64_t max_ctx;    // positions per slot
  int64_t pool_blocks = 0;  // blocks of 4 positions the slots share (for the stats; the engine counts the free ones)
  std::function<void(const RequestLog&)> on_finish = {};
  int64_t prefill_only_chunk = 512;
  size_t max_prefill_only_waiting = 8;
  int mtp_k = 0;  // drafted tokens a verify round from the model's own MTP head (0: plain decode; the engine's Config::mtp must be on)
  int max_snapshots = 8;          // kept snapshots (each ~68 MB of pinned host memory)
  int64_t snapshot_every = 16384;  // positions between a long prompt's snapshots
  int64_t max_group = 0;  // a lone prefilling request with no images may take chunks of up to this many tokens in a step (the engine's Config::max_group; 0: off)
};

class Scheduler {
 public:
  Scheduler(engine::qwen4::Engine& eng, const text::QwenTokenizer& tok, const SchedulerConfig& c);
  // Queues a request. Throws std::invalid_argument for one whose prompt does not fit a slot.
  void submit(std::shared_ptr<Request> r);
  // The engine thread: runs until `stop` is set.
  void run(const std::atomic<bool>& stop);
  using Stats = gemma4::Scheduler::Stats;
  Stats stats() const;

  // While a Hold lives the engine thread starts no new step, so a side model has the card to itself; after each Hold the
  // thread takes at least one step.
  class Hold {
   public:
    explicit Hold(Scheduler& s);
    ~Hold();
    Hold(const Hold&) = delete;
    Hold& operator=(const Hold&) = delete;

   private:
    Scheduler& s_;
  };

 private:
  struct Seq {
    std::shared_ptr<Request> req;
    std::vector<int32_t> tokens;  // what the engine holds for the slot
    uint64_t used = 0;
    size_t fed = 0;               // prompt tokens in the engine
    int32_t next_token = -1;      // sampled, fed in the next step
    std::unique_ptr<text::Qwen4OutputParser> parser;
    std::unique_ptr<Sampler> sampler;
    std::unique_ptr<Qwen4ToolGrammar> grammar;
    int64_t generated = 0, cached = 0;
    std::chrono::steady_clock::time_point admitted, first;
    bool first_pushed = false;
    std::string held;             // content held back while it could start a stop string
    bool called = false;          // a tool call came out
    // MTP: the draft for the next round (after the anchor), the q rows its picks were drawn from, the draft's generator and the counts
    DraftBlock block;
    bool has_block = false;
    std::vector<float> dq;
    std::mt19937_64 draft_rng;
    int64_t verifies = 0, drafted = 0, accepted = 0;
  };

  struct Snap {
    engine::qwen4::Engine::SnapshotId id;
    std::shared_ptr<const std::vector<int32_t>> tokens;  // the sequence it holds
    uint64_t used = 0;
    int64_t hits = 0;  // restores from it: the most reused are kept longest
  };
  bool admit();
  void start(int s, std::shared_ptr<Request> r, int64_t keep, int snap);
  void take_snapshot(int slot);
  bool drop_oldest_snapshot();
  void drop_all_snapshots();
  bool make_room();
  bool release_idle();   // drops the least recently used idle slot's cached sequence; false if there is none
  void requeue(int s);   // puts a request still reading its prompt back at the head of the queue, its slot emptied
  void step();
  std::string on_token(int slot, int32_t token);
  void finish(int slot, const std::string& reason, const std::string& error = "");
  void fail_all(const std::string& error);
  void note_positions();
  int64_t blocks_held() const;
  int64_t free_blocks() const;

  engine::qwen4::Engine& eng_;
  const text::QwenTokenizer& tok_;
  std::shared_ptr<const Qwen4GrammarVocab> vocab_;
  int32_t image_pad_;
  std::map<std::string, std::shared_ptr<Qwen4GrammarProgram>> programs_;  // by grammar text
  SchedulerConfig c_;
  int64_t pool_blocks_;
  std::vector<Seq> seqs_;
  std::vector<Snap> snaps_;
  int64_t snap_taken_ = 0, snap_restored_ = 0;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Request>> waiting_, prefill_only_;
  Stats stats_;
  uint64_t admissions_ = 0;
  std::mutex hold_mu_;
  std::condition_variable hold_cv_;
  int holds_ = 0;
  uint64_t releases_ = 0;
  int step_prefill_seqs_ = 0, step_decode_seqs_ = 0;
};

}  // namespace eklow::serve::qwen4
