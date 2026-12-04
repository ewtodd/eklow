// Qwen 4's sparse attention ("QSA") on the card: ten of its 40 layers attend to the top 512 blocks of 4 cells an indexer picks,
// plus the incomplete tail block, instead of every earlier cell (qwen4exp.cpp build_qsa_sel and the llama.cpp CUDA kernels for
// the lightning indexer). 16 query heads, 2 KV heads, head 256, IMRoPE on 64 dims; the indexer has 4 heads x 128 dims and one
// shared key head; its keys are pooled over a block of 4 cells.
//
// What lives where (DECISIONS 2026-12-03):
//   host (pinned)  the K/V of every cell, int8 with an fp16 scale per 64 values: one 4,224-byte PAGE a block of 4 cells,
//                  per layer, in one pool the sequences share (a sequence's logical block b is page ptab[b])
//   card           the pooled indexer keys (fp16 [pages][128], indexed by page, so sequences share them too), the 4 raw keys of
//                  the block in progress, and a CACHE of pages per (layer, sequence): the blocks a decode step picks are looked
//                  up there and only the missing ones cross PCIe (one work-group a block, reading host memory as kvgather does)
//
// A decode step of one QSA layer, after the engine's projections (matmuls and the indexer's BF16 matmuls):
//     prep            q and k normed and roped, K/V quantized and written to the host page (and to the cache if the block is in it)
//     idx_pool        the indexer's raw key into the block's ring; when the block completes its pooled key (mean, norm, rope)
//     idx_scores      the four heads' relu'd scores of every complete block (the query's norm and rope are done inside)
//     select          the top 512 of them
//     resolve         the cache lookup of the 512 picks and the tail block, victims for the misses (least recently used)
//     gather          the misses' pages from host memory into their cache slots
//     attend, merge   softmax over the picked cells (split over the picks' blocks, merged by log-sum-exp), times sigmoid of the gate; on the
//                     matrix units for the K int8 / V fp16 pages (see AttnX in qsa.cpp: a work-group of 8 threads a (query, KV head, split),
//                     the scores' partials through shared local memory, the same kernel for decode and prefill)
// A verify block's few rows go through the decode kernels together (resolve_rows: one step, a block several rows pick looked up once).
// A prefill chunk runs the same kernels for R queries at once; the cache is replaced by a STAGE of the layer's K/V (identity slots: block b
// at slot b) that the chunk fills with its own cells and `stage_from_host` fills with the earlier ones, and `select`'s picks are the slots
// directly. A chunk reaching past the stage's blocks goes through it a window at a time (AttnWindow). All of them only enqueue on an in-order queue.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace eklow::qsa {

constexpr int kHeads = 16, kKvHeads = 2, kGroup = 8, kDim = 256, kRot = 64, kIdxHeads = 4, kIdxDim = 128;
constexpr int kBlock = 4;       // cells a block (a page)
constexpr int kTop = 512;       // blocks picked
constexpr int kEntries = kTop + 1;  // the picks and the tail block
constexpr int kScaleGroup = 64;
// The K/V format of the pages (a build choice while it is being measured; DECISIONS 2026-12-04):
//   0  int8, an fp16 scale per 64 values: [kv head][K | V][cell][256] int8, then fp16 scales [kv head][K | V][cell][4] (4,224 B)
//   1  as 0, with llama.cpp's Hadamard rotation before the int8: q and k by a 256-point one, v by 64-point blocks (undone on the output)
//   2  fp16: [kv head][K | V][cell][256] half (8,192 B), no scales
//   3  K fp16, V int8 (6,272 B);  4  K int8, V fp16 (6,272 B). A page is [kv head][K | V] regions of kKb / kVb bytes, then the scales.
#ifndef EKLOW_QSA_KV
#define EKLOW_QSA_KV 4
#endif
constexpr int kKvMode = EKLOW_QSA_KV;
constexpr bool kHadamard = kKvMode == 1, kKf16 = kKvMode == 2 || kKvMode == 3, kVf16 = kKvMode == 2 || kKvMode == 4;
constexpr int kKb = kKf16 ? 2048 : 1024, kVb = kVf16 ? 2048 : 1024;  // bytes of a K or V region (4 cells x 256) of one kv head
constexpr int kScaleOffset = 2 * (kKb + kVb);
constexpr int kPageBytes = kScaleOffset + (kKf16 && kVf16 ? 0 : 128);
constexpr bool isv_f16(bool v) { return v ? kVf16 : kKf16; }
constexpr float kEps = 1e-6f;

// M-RoPE positions of a call's tokens (images, DECISIONS "Qwen 4 images"): component c of token r is p[c * stride + r], c = 0 the time,
// 1 the row, 2 the column (device memory, as qwenk::attn_heads' `pos`); null: text, all three the sequence position. IMRoPE's sections
// [11, 11, 10] interleave the 32 pairs of a rotary head: pair ic turns by component ic % 3 of the position. A sequence that uses RPos
// anywhere must use it for every call (the indexer remembers the first member of a block in progress from the positions it was given).
struct RPos {
  const int32_t* p = nullptr;
  int64_t stride = 0;
};

// IMRoPE for text (all of t, h, w the position): pair i of the first kRot dims turns by pos * theta_scale^i, the angle formed by
// repeated float multiplication as llama.cpp's rope does.
struct Rope {
  float theta_scale = 0;  // freq_base^(-2/n_rot)
};
Rope make_rope(float freq_base);

// One QSA layer's weights on the card (fp32 vectors as the file).
struct Weights {
  float *q_norm = nullptr, *k_norm = nullptr;      // [256]
  float *idx_q_norm = nullptr, *idx_k_norm = nullptr;  // [128]
};

// A layer's K/V in host memory: pages of kPageBytes, allocated with sycl::malloc_host.
struct HostPool {
  uint8_t* data = nullptr;
  int64_t pages = 0;
};
HostPool alloc_host_pool(sycl::queue& q, int64_t pages);
void free_host_pool(sycl::queue& q, HostPool& p);

// The cache of one (layer, sequence): `slots` pages on the card, the map from the sequence's logical blocks to slots (-1: not
// cached), each slot's owner and last use. Zero it with reset_cache; a sequence's cache is also reset when its pages change.
struct Cache {
  uint8_t* data = nullptr;   // [slots][kPageBytes]
  int32_t* map = nullptr;    // [max_blocks] logical block -> slot or -1
  int32_t* owner = nullptr;  // [slots] logical block or -1
  int32_t* stamp = nullptr;  // [slots] the step of the last use
  int32_t* ctl = nullptr;    // [4]: misses of the last resolve, (step counter), ...
  int slots = 0, max_blocks = 0;
};
Cache alloc_cache(sycl::queue& q, int slots, int max_blocks);
void reset_cache(sycl::queue& q, Cache& c);
void free_cache(sycl::queue& q, Cache& c);

// The card-side indexer state of one (layer, sequence): the 4 raw keys of the block in progress, by position % 4.
// The pooled keys are the layer's, indexed by page (`pooled` of `pages` rows of 128 fp16).
struct Indexer {
  float* ring = nullptr;      // [4][128]
  sycl::half* pooled = nullptr;  // [pages][128] fp16
  int32_t* ring_pos = nullptr;  // [3]: the M-RoPE position (t, row, column) of the first member of the block in progress (RPos calls only)
};
Indexer alloc_indexer(sycl::queue& q, sycl::half* pooled_shared);  // only the ring; the pooled array is the layer's, shared
void free_indexer(sycl::queue& q, Indexer& i);

// Where a call's K/V go besides the host: the cache (slot = map[block], skipped when -1) or a stage (identity slots).
struct Mirror {
  uint8_t* data = nullptr;
  const int32_t* map = nullptr;  // null: identity
};

// ---- the kernels ------------------------------------------------------------------------------------------------------------

// R tokens at positions pos0 .. pos0 + R - 1 of one sequence. qfull [R][16][512] ([q | gate] a head; rows q_stride floats apart), k and v [R][2][256] (rows kv_stride apart): the
// projections' outputs. Writes q [R][16][256] (normed, roped), gate [R][16][256] (as projected), and the quantized K/V of each token
// into page ptab[pos / 4] of `host` at cell pos % 4 and into `mirror`.
void prep(sycl::queue& q, const Weights& w, const Rope& rope, const float* qfull, const float* k, const float* v, int64_t pos0, int R,
          const int32_t* ptab, const HostPool& host, const Mirror& mirror, float* q_out, float* gate_out, RPos rpos = {}, sycl::half* qb_out = nullptr, int64_t q_stride = 8192, int64_t kv_stride = 512);

// The indexer's raw keys kraw [R][128] of the same tokens: into the ring, and for each block the call completes, its pooled key
// into pooled[ptab[block]]. R == 1 is one launch, more are two.
void idx_pool(sycl::queue& q, const Weights& w, const Rope& rope, const float* kraw, int64_t pos0, int R, const int32_t* ptab,
              Indexer& idx, RPos rpos = {});

// Scores of the blocks 0 .. n_vis(i) - 1 for each of R queries (query i is at position pos0 + i; n_vis = (pos + 1) / 4):
// scores [R][stride], stride >= the largest n_vis. qraw [R][512] is the indexer's q projection (4 heads x 128) before its norm
// and rope.
void idx_scores(sycl::queue& q, const Weights& w, const Rope& rope, const float* qraw, int64_t pos0, int R, const int32_t* ptab,
                const Indexer& idx, float* scores, int64_t stride, RPos rpos = {});

// The top min(n_vis, 512) blocks of each query by score (ties broken arbitrarily): sel [R][512] logical block ids (unordered),
// n_sel [R].
void select(sycl::queue& q, const float* scores, int64_t stride, int64_t pos0, int R, int32_t* sel, int32_t* n_sel);

// Decode (one query): looks the picks and the tail block up in `cache`, chooses victims for the misses (the least recently used
// slots not used by this step), records them. slots [kEntries]: the slot of each pick (in sel's order), and at [kTop] the tail block's (when (pos + 1) % 4 != 0, whose
// cells, (pos + 1) % 4, go to tail_cells [1]); the misses' (block, slot) pairs go to `miss` [2 * kEntries] and their count to cache.ctl[0]. `step`
// increases by one each call of a (layer, sequence).
void resolve(sycl::queue& q, Cache& cache, const int32_t* sel, const int32_t* n_sel, int64_t pos, int32_t step, int32_t* slots,
             int32_t* tail_cells, int32_t* miss);
// Decode for R (1 .. kResolveRows) consecutive rows of one slot at positions pos0 .. pos0 + R - 1 (a verify block), one step for all of them:
// sel [R][kTop], n_sel [R] from select. slots [R][kEntries] (the slot of each pick, -1 past n_sel[i], and at [kTop] the tail block's), tail_slot [R],
// tail_cells [R]; the misses (one entry a distinct block) go to `miss` [2 * R * kEntries], their count to cache.ctl[0].
constexpr int kResolveRows = 3;
void resolve_rows(sycl::queue& q, Cache& cache, const int32_t* sel, const int32_t* n_sel, int64_t pos0, int R, int32_t step, int32_t* slots, int32_t* tail_slot,
                  int32_t* tail_cells, int32_t* miss);
// Copies the missed pages from host memory into their slots, one work-group a page; launches kEntries groups, the ones past the
// count do nothing.
void gather(sycl::queue& q, const Cache& cache, const int32_t* miss, const int32_t* ptab, const HostPool& host, int max_miss = kEntries);

// A prefill chunk's stage: block b's page at stage + b * kPageBytes, for the blocks before the chunk, from the host pool.
void stage_from_host(sycl::queue& q, uint8_t* stage, const int32_t* ptab, int64_t n_blocks, const HostPool& host);

// What attend reads for each of R queries: the cache slots (decode) or logical blocks (prefill) of the picks, their count, the tail
// block's slot and its valid cells (0: none).
struct Picks {
  const int32_t* slots;     // [R][stride]
  int64_t stride;
  const int32_t* n_full;    // [R]
  const int32_t* tail_slot; // [R]
  const int32_t* tail_cells;// [R]
};
constexpr int kPickSplits = 32, kSplits = kPickSplits + 1;  // 16 blocks a split, and one for the tail block
struct AttnScratch {  // the matrix-unit kernel: partials of up to kMaxSplitRows (R x splits) rows: m and l [rows][16], o [rows][16][256]; the scalar kernel's [R][16][kSplits]
  float *m = nullptr, *l = nullptr, *o = nullptr;
};
constexpr int kMaxSplitRows = 512, kMaxSplits = 65;  // (R x splits) rows of partials, and the most splits a row gets (the merge reads them all; 33 to 129 measured within noise of each other, 65 a little ahead)
AttnScratch alloc_attn_scratch(sycl::queue& q, int R);
void free_attn_scratch(sycl::queue& q, AttnScratch& s);

// A prefill chunk whose layer's K/V do not all fit the stage goes through it a window of blocks at a time (the stage holds blocks w0 ..
// w0 + wn - 1 as slots 0 ..; entries of Picks are block ids, those outside the window are skipped). Windows run in order over the same rows, one
// thread a (row, KV head, quarter) with no splits: the first has carry_in false, all but the last carry_out (the output rows hold the unnormalized
// O, cm / cl [R][16] the running maximum and sum), the last finishes the heads.
struct AttnWindow {
  int32_t w0 = 0, wn = INT32_MAX;
  bool carry_in = false, carry_out = false;
  float *cm = nullptr, *cl = nullptr;
};
// att [R][16][256] = softmax(q . K / 16) V over each query's cells (picks, then the tail's valid cells), times sigmoid(gate).
// With the K int8 / V fp16 format (kKvMode 4) this is the matrix-unit kernel: it reads `qb`, prep's qb_out (q / 16 as fp16 B tiles of the
// scores' dpas), and `qv` is not read; `max_full` bounds the picks' count of every row (the kernel's loop length). Other formats: the scalar kernel.
void attend(sycl::queue& q, const uint8_t* kv, const float* qv, const float* gate, const Picks& p, int R, AttnScratch& s, float* att,
            const sycl::half* qb = nullptr, int max_full = kTop, int64_t gate_rs = kHeads * kDim, int64_t gate_hs = kDim, const AttnWindow* win = nullptr);

// A measuring hook as hc's.
extern std::vector<sycl::event>* g_event_log;
extern bool g_select_single, g_score_scalar;  // bench only: the single-work-group select, the vector-unit scores
extern long g_launches;  // kernels the qsa functions have submitted (host-time accounting)
extern int g_attx_dbg, g_attx_var, g_attx_splits;  // bench only: ablations, code variants and a fixed split count of the matrix-unit attend

}  // namespace eklow::qsa
