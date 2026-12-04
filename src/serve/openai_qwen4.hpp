// Qwen 4 35B-A3B's /v1/chat/completions request: the body rendered by the ported template with llama-server's request handling
// (text/chat_qwen4: render_qwen4_request), tokenized with request text never read as special tokens, and the generation settings
// as llama-server takes them. The response is built by the Gemma server's ChatResponse (serve/openai_gemma4.hpp).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "core/json_value.hpp"
#include "serve/openai_gemma4.hpp"
#include "serve/image_qwen4.hpp"
#include "serve/sampler.hpp"
#include "text/qwen4_mode.hpp"
#include "text/tokenizer_qwen.hpp"

namespace eklow::serve::qwen4 {

using gemma4::ApiError;

// An image through Qwen 4's vision tower: its rows (fp32 [nx * ny][n_embd], raster order) and a hash of its content (and the token budget)
// that names the image in prefix reuse (gemma4::image_row_id).
struct EncodedImage {
  uint64_t hash = 0;
  int64_t nx = 0, ny = 0;
  std::shared_ptr<const std::vector<float>> rows;
};
// The bytes of an image to its rows. Throws ApiError for a picture it cannot read.
using ImageEncoder = std::function<EncodedImage(std::span<const uint8_t> bytes)>;

struct ChatDefaults {
  SamplingParams sampling;  // what a request leaves out (llama.cpp's, then the GGUF's, else Qwen's thinking mode)
};

struct ChatRequest {
  std::string model;
  std::vector<int32_t> prompt;
  std::vector<int32_t> prefill;  // the ids of the assistant turn's opening as the prompt ends with them (the parser reads them first)
  bool continuation = false;     // the request continues its final message
  text::Qwen4Mode mode;
  std::string grammar;           // llama-server's GBNF for the request (tools, response format); empty: none
  SamplingParams sampling;
  int64_t max_tokens = 0;
  bool prefill_only = false;     // max_tokens (or max_completion_tokens) 0: the prompt into a slot, nothing generated
  std::vector<std::string> stop;
  std::vector<ImageInput> images;
  bool stream = false, include_usage = false;
  int64_t snap_at = 0;           // where the final message starts in the prompt (a snapshot position), 0: none
  bool no_draft = false;  // "speculative": false or 0
};

// `body` as text::parse_llama_json reads it. Throws ApiError (400) for what llama-server refuses or the template raises
// (reasoning efforts other than xhigh, high, low and off included).
// With `images` (a server with Qwen 4's vision tower) each image part is encoded; without, an image part is a 400.
ChatRequest parse_chat(const json::Value& body, const text::QwenTokenizer& tok, const ChatDefaults& d, const ImageEncoder* images = nullptr);

}  // namespace eklow::serve::qwen4
