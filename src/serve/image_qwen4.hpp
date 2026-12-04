// An image in a Qwen 4 prompt: its rows stand for `nx * ny` consecutive prompt positions from `start`. The prompt holds, at those
// positions, ids below zero that name the image and the row (gemma4::image_row_id), so that prefix reuse tells images apart; the
// engine's tokens there are the image pad.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace eklow::serve::qwen4 {

struct ImageInput {
  int64_t start = 0, nx = 0, ny = 0;
  std::shared_ptr<const std::vector<float>> rows;  // fp32 [nx * ny][n_embd], raster order
  int64_t n() const { return nx * ny; }
};

}  // namespace eklow::serve::qwen4
