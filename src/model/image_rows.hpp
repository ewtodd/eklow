// Input rows given as embeddings instead of token ids: an image's rows from the vision encoder, which stand in for the text
// model's embedding of a token (llama.cpp feeds them unscaled, where a Gemma-family token embedding is multiplied by
// sqrt(n_embd); Qwen's is not scaled), and the M-RoPE positions of a chunk that holds such rows (Qwen3-VL's family: Qwen3.6,
// Qwen 4 35B-A3B). A span of a chunk or an embedding input.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace eklow::model {

struct ImageRows {
  int64_t offset = 0;  // the first token of the span within its chunk or input
  int64_t n = 0;       // tokens (rows)
  const float* rows = nullptr;  // host memory, fp32 [n][n_embd]; must outlive the step
  // The grid of rows for an M-RoPE text model (Qwen3.6, Qwen 4): nx columns by ny rows, n = nx * ny, in raster order. The span
  // takes max(nx, ny) positions of the text, not n (mtmd_image_tokens_get_n_pos), and its rows' positions are (t, row, column)
  // from the span's first position. 0: no grid (the span is n consecutive positions).
  int64_t nx = 0, ny = 0;
  int64_t n_pos() const { return nx > 0 ? (nx > ny ? nx : ny) : n; }
};

// Throws unless the spans of a chunk of `n` tokens lie inside it, in order, without overlap, with rows and a grid of n = nx * ny.
inline void check_image_spans(const std::vector<ImageRows>& images, int64_t n) {
  int64_t at = 0;
  for (const ImageRows& im : images) {
    if (im.n <= 0 || im.offset < at || im.offset + im.n > n || !im.rows || im.nx <= 0 || im.ny <= 0 || im.nx * im.ny != im.n)
      throw std::runtime_error("bad image span (rows, grid, order or place)");
    at = im.offset + im.n;
  }
}

// The rotary positions of a chunk's tokens as llama.cpp's mtmd and graph give them (mtmd_image_tokens_get_decoder_pos,
// mtmd_image_tokens_get_n_pos): the chunk's first token has the sequence index `start_pos` and `rope_delta` is the sequence
// index minus the rotary position there (0 until an image has passed). A text token at sequence index s has (p, p, p) with
// p = s - delta; an image's rows, from p = s - delta of its first row, (p, p + i / nx, p + i % nx) for row i, after which delta
// grows by n - max(nx, ny) (the image's cells hold n sequence indices but max(nx, ny) positions). Writes out[3 * n]: the time
// components, then the rows', then the columns' (the layout of qwenk::attn_heads' `pos`); returns the rope_delta that the next
// chunk of the slot starts with.
inline int64_t mrope_positions(int64_t start_pos, int64_t n, int64_t rope_delta, const std::vector<ImageRows>& images,
                               int32_t* out) {
  int32_t *t = out, *y = out + n, *x = out + 2 * n;
  int64_t delta = rope_delta;
  size_t k = 0;
  for (int64_t j = 0; j < n;) {
    if (k < images.size() && j == images[k].offset) {
      const ImageRows& im = images[k];
      const int64_t p = start_pos + j - delta;
      for (int64_t r = 0; r < im.n; ++r) {
        t[j + r] = int32_t(p);
        y[j + r] = int32_t(p + r / im.nx);
        x[j + r] = int32_t(p + r % im.nx);
      }
      delta += im.n - im.n_pos();
      j += im.n;
      ++k;
    } else {
      t[j] = y[j] = x[j] = int32_t(start_pos + j - delta);
      ++j;
    }
  }
  return delta;
}

// The rope_delta after a chunk of `images` spans (what mrope_positions returns), without the positions.
inline int64_t rope_delta_after(int64_t rope_delta, const std::vector<ImageRows>& images) {
  for (const ImageRows& im : images) rope_delta += im.n - im.n_pos();
  return rope_delta;
}

// Prompt ids with one image pad (<|image_pad|>, 248056) between <|vision_start|> and <|vision_end|> for each image (what the
// chat template renders; llama-server's rendering has its media marker there and mtmd puts <|vision_start|>, the rows and
// <|vision_end|> in its place: the same ids) to the ids the engine takes: each pad repeated for the image's rows. `grids` is
// (nx, ny) per image in order; the spans (offset, n, nx, ny; no rows yet) go to `spans`. The pad id stands in for the rows in the
// token history: Qwen 4's n-gram embedding hashes an image row as that token (its GGUF's ple.image_token_id), which is what
// llama.cpp stores for a cell that came from an embedding.
inline std::vector<int32_t> expand_image_pads(const std::vector<int32_t>& ids, int32_t pad_id,
                                              const std::vector<std::pair<int64_t, int64_t>>& grids, std::vector<ImageRows>* spans) {
  std::vector<int32_t> out;
  size_t k = 0;
  for (int32_t id : ids) {
    if (id != pad_id) {
      out.push_back(id);
      continue;
    }
    if (k >= grids.size()) throw std::runtime_error("more image pads than images");
    ImageRows im;
    im.offset = int64_t(out.size());
    im.nx = grids[k].first;
    im.ny = grids[k].second;
    im.n = im.nx * im.ny;
    out.insert(out.end(), size_t(im.n), pad_id);
    if (spans) spans->push_back(im);
    ++k;
  }
  if (k != grids.size()) throw std::runtime_error("fewer image pads than images");
  return out;
}

}  // namespace eklow::model
