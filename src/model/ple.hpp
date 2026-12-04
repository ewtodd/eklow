// Qwen 4's n-gram embedding ("PLE"), host side: the hash that picks 16 rows of the shared table for a token (qwen4exp.cpp
// llm_graph_input_qwen4exp_ple::set_input), and the reader of those rows from the table in the GGUF's second shard.
//
// The table (`per_layer_token_embd.weight`, IQ4_NL, 128 x 160,003,584, 10.7 GiB) is never read whole: the shard is mapped
// read-only, a token's 16 rows (72 bytes each: four IQ4_NL blocks of 32) are paged in from NVMe or the page cache by a
// pool of threads (page faults and read-ahead requests in parallel, so a token's rows cost one flash latency, not 16), decoded
// to fp32 on the CPU and handed over as [rows][128]. `submit` returns as soon as the work is queued: call it when a token is
// known (a prompt's tokens all at once, a sampled token the moment it is sampled) and `wait` when the card needs the rows.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "model/qwen4.hpp"

namespace eklow::model {

struct PleParams {
  int ngram = 3, per_gram = 8, n_heads = 16, head_dim = 128;
  uint32_t eos = 0, image_token = 0;
  std::vector<uint64_t> multipliers, head_vocab, head_offsets;
  static PleParams from_config(const Qwen4Config& c);
  int in_dim() const { return n_heads * head_dim; }
};

// The 16 table rows of one token. `prev` holds the tokens before it, newest first (ngram - 1 of them, -1 for none: before the
// sequence start). An EOS among them cuts the window: everything at and before it reads as EOS. The token itself is not cut by
// being EOS. An image position passes `p.image_token` as its token (and is that token in later positions' windows, as
// llama.cpp keeps the cell's token there, which is the real token id for text and what the caller stores for an image).
void ple_row_ids(const PleParams& p, int32_t token, const int32_t* prev, int64_t* rows);
// n tokens in order, with the `ngram - 1` tokens before tokens[0] in hist (newest first, -1 for none); rows [n][n_heads].
void ple_rows(const PleParams& p, const int32_t* tokens, int64_t n, const int32_t* hist, int64_t* rows);

// One IQ4_NL row of 128 values (72 bytes) as fp32, ggml's dequantize_row_iq4_nl.
void decode_iq4_nl_row(const uint8_t* src, float* dst);

class PleTable {
 public:
  struct Job;
  // `m` holds the table (its second shard is mapped by the model, which must outlive this); `shard` is that shard's path (for the
  // page cache advice); threads: readers.
  PleTable(const Qwen4Model& m, const std::string& shard, int threads = 8);
  ~PleTable();
  PleTable(const PleTable&) = delete;
  int64_t n_rows() const;
  // Starts reading and decoding `n` rows (row ids as ple_rows gives them) into out[n][128]; `rows` and `out` must stay valid
  // until wait() returns.
  std::shared_ptr<Job> submit(const int64_t* rows, int64_t n, float* out);
  void wait(const std::shared_ptr<Job>& j);
  void gather(const int64_t* rows, int64_t n, float* out) { wait(submit(rows, n, out)); }
  // Drops the table's pages from the page cache (a cold start, for tests).
  void drop_cache();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace eklow::model
