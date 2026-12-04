// The QSA attention of Qwen 4's ten full layers for engine_qwen4, from kernels/qsa.*: the K/V of every cell in host memory (one pool of pages,
// a page a block of 4 cells, int8 with a scale per 64, one page table a slot shared by all layers), a card cache of 2,048 pages per (layer,
// slot) for decode, a whole-layer stage for prefill chunks, the indexer's BF16 projections on the matrix units as F16.
// Decode (one row of a slot): prep, idx_pool, idx_scores, select, resolve, gather, attend. A chunk of several rows: stage_from_host for the
// blocks before it, prep into the stage and the host, idx_pool, then the queries in batches of 256: idx_scores, select, attend over the stage.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine/engine_qwen4.hpp"

namespace eklow::engine::qwen4 {

struct QsaConfig {
  int n_slots = 2;
  int64_t pool_positions = 300000;  // positions all slots share (rounded to blocks of 4)
  int64_t max_ctx = 262144;         // positions a slot may hold
  int cache_blocks = 2048;          // card cache a (layer, slot)
  bool mtp = false;                 // also the MTP block (layer n_layer): its K/V in the same pool's pages, its own indexer ring and cache
  int64_t max_rows = 2048;          // rows a step may carry
  bool overlap_stage = false;       // a second stage buffer (+100 MiB) and queue: the next layer's K/V are staged while this one's other work runs
  int64_t stage_blocks = 16384;     // blocks (of 4 positions) of a layer's K/V the prefill stage holds; a chunk reaching past them goes through it in windows
  // Test hook: every query's picked logical blocks (n of them, unordered) as select made them, for (layer, slot, position).
  std::function<void(int layer, int slot, int64_t pos, const int32_t* blocks, int n)> on_picks;
  // Test hook: misses a decode step's resolve counted, per layer.
  std::function<void(int layer, int slot, int64_t pos, int misses)> on_misses;
  // Test hook (accuracy work): per call of a layer, the stage outputs on the host: "Qcur" (normed, roped q [n][16][256], with the Hadamard format
  // rotated) and "attn_gated" (the attention times sigmoid(gate), [n][16][256]), for rows pos0 .. pos0 + n - 1 of the slot.
  std::function<void(const std::string& name, int layer, int slot, int64_t pos0, int n, const std::vector<float>& data)> on_stage;
};

std::unique_ptr<Extras> make_qsa(sycl::queue& q, const model::Qwen4Model& m, const QsaConfig& c);

}  // namespace eklow::engine::qwen4
