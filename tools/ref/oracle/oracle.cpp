// eklow-oracle: llama.cpp's CPU backend on the same GGUF, as the reference eklow is checked against.
//
//   eklow-oracle --model GGUF --out DIR (--prompt TEXT | --prompt-file FILE | --tokens 2,818,...)
//                [--tensors PREFIX,...] [--list] [--threads N] [--ngl N] [--logits-last N]
//                [--ubatch N] [--dump-last N] [--generate N] [--gen-tensors PREFIX,...] [--gen-sample] [--fast]
//                [--mmproj GGUF --image FILE ... [--clip-tensors PREFIX,...] [--clip-list]]
//
// Runs one forward pass over the whole prompt (one ubatch, fp32 KV cache, no flash attention) and
// writes to DIR:
//   tokens.json     the token ids and their pieces (llama.cpp's tokenization, with special tokens
//                   parsed and BOS added as the model asks)
//   index.json      one entry per dumped tensor: name, ggml shape (ne[0] fastest), file
//   NAME.f32        the tensor as float32, in ggml order
//   logits.f32      n_vocab logits for every position (or the last --logits-last), row by row
// --ubatch N prefills in chunks of N positions (one ubatch each) instead of one; --dump-last N makes the last chunk the
// final N positions and dumps tensors and logits of that chunk only, so a long prompt's activations stay small (the
// earlier chunks run through llama.cpp's caches, K/V and recurrent state, as a server's chunked prefill does).
// --generate N then decodes N tokens greedily, one at a time: gen.json holds their ids and pieces, logits_gen.f32 the
// logits each step saw (row i is the distribution token i was taken from); --gen-sample draws them as Qwen's thinking
// mode does (temperature 1, top-k 20, top-p 0.95, seed 1) instead of greedily, and --gen-tensors PREFIX,... appends
// each step's matching I32 tensors to gen.NAME.i32 (one step after another; gen_index.json gives each step's shape and
// the step count). I32 tensors (the routers' choices) are
// dumped as NAME.i32. Host tensor ops are never offloaded (op_offload off). --fast runs as a server would instead (flash
// attention, f16 K/V, host ops offloaded): for dumps that need speed more than fp32 activations, such as a sparse-attention
// indexer's picks over long prompts.
// --tensors takes name prefixes (a trailing $ makes it an exact name) matched against llama.cpp's graph tensor names (default: l_out-,
// result_norm, result_output); --list prints every graph tensor name and shape once. --ngl offloads
// layers to a GPU backend when the linked llama.cpp has one (default 0: CPU only).
//
// With --mmproj, the prompt is a rendered chat whose images are llama.cpp's media marker
// (<__media__>), one per --image in order, and it runs as llama-server does: mtmd tokenizes it
// (the text as written, no BOS added: the prompt carries its own <bos>), each image is encoded on
// the CPU and decoded as embeddings with non-causal attention where mtmd asks for it, every chunk
// in a single ubatch. Image positions are id -1 in tokens.json, which also lists each image's
// first position, token count and patch grid; image_K.f32 holds image K's embeddings
// [tokens][n_embd]. Graph tensors of the text model are not dumped in this mode; the vision
// encoder's are, by --clip-tensors prefixes (default none), into clip.NAME.f32 and clip_index.json.
//
// --image-tokens N sets the token budget per image (mtmd's image_max_tokens; unset, the projector's own
// maximum, 1120 for gemma4v). --encode-only (with --mmproj and --image, no prompt) skips the text model's forward pass
// and only encodes the images: image_K.f32, images.json (tokens and grid per image), the clip tensors.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

namespace {

struct Dump {
  std::string dir;
  std::string tag;  // prefix of the dump files' names
  std::vector<std::string> prefixes;
  bool list = false;
  std::set<std::string> listed;
  std::ostringstream index;
  bool first = true;
  bool active = true;  // dump only while set (the last chunk of a chunked prefill)
  std::vector<uint8_t> buf;
  std::map<std::string, int> occurrences;  // a name a graph gives twice (qwen4exp's hc_* of attention, then FFN): NAME, NAME#1
  // --gen-tensors: while gen is set, matching I32 tensors are appended to gen.NAME.i32, one decode step after another
  std::vector<std::string> gen_prefixes;
  bool gen = false;
  std::map<std::string, std::vector<int64_t>> gen_ne;
  std::map<std::string, int> gen_steps;
};

// A prefix ending in '$' must match the whole name (attn_norm-3$ is layer 3 and not 30..39). Views and reshapes of a
// named tensor ("l_out-3 (reshaped)") hold the same data and are skipped unless a prefix names them.
bool wanted(const std::vector<std::string>& prefixes, const char* name) {
  const bool view = std::strchr(name, ' ') != nullptr;
  for (const auto& p : prefixes) {
    if (view && p.find(' ') == std::string::npos) continue;
    if (!p.empty() && p.back() == '$') {
      if (p.compare(0, p.size() - 1, name) == 0) return true;
    } else if (std::strncmp(name, p.c_str(), p.size()) == 0) {
      return true;
    }
  }
  return false;
}

std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += char(c);
    else if (c < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else o += char(c);
  }
  return o + "\"";
}

// The scheduler asks about every graph node (ask = true) and, for the ones we accept, calls again
// once the node is computed.
bool eval_cb(ggml_tensor* t, bool ask, void* user) {
  auto& d = *static_cast<Dump*>(user);
  const char* name = ggml_get_name(t);
  if (d.gen) {
    if (ask) return wanted(d.gen_prefixes, name) && ggml_is_contiguous(t) && t->type == GGML_TYPE_I32;
    d.buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, d.buf.data(), 0, d.buf.size());
    std::ofstream(d.dir + "/gen." + name + ".i32", std::ios::binary | std::ios::app)
        .write(reinterpret_cast<const char*>(d.buf.data()), d.buf.size());
    d.gen_ne[name] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    ++d.gen_steps[name];
    return true;
  }
  if (!d.active) return ask ? false : true;
  if (ask) {
    if (d.list && d.listed.insert(name).second)
      std::printf("  %-40s %-6s [%lld, %lld, %lld, %lld]\n", name, ggml_type_name(t->type), (long long)t->ne[0],
                  (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    return wanted(d.prefixes, name);
  }
  const int occ = d.occurrences[name]++;
  const std::string uname = occ ? std::string(name) + "#" + std::to_string(occ) : std::string(name);
  if (ggml_is_contiguous(t) && t->type == GGML_TYPE_I32) {
    d.buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, d.buf.data(), 0, d.buf.size());
    const std::string file = d.tag + uname + ".i32";
    std::ofstream(d.dir + "/" + file, std::ios::binary).write(reinterpret_cast<const char*>(d.buf.data()), d.buf.size());
    d.index << (d.first ? "\n" : ",\n") << "  {\"name\": " << json_str(uname) << ", \"type\": \"i32\", \"ne\": [" << t->ne[0]
            << ", " << t->ne[1] << ", " << t->ne[2] << ", " << t->ne[3] << "], \"file\": " << json_str(file) << "}";
    d.first = false;
    return true;
  }
  // a strided view (qwen4exp's hc_inject, z, beta, alpha: slices of one matmul's output) is read row by row
  const bool strided = !ggml_is_contiguous(t) && t->nb[0] == ggml_type_size(t->type);
  if ((!ggml_is_contiguous(t) && !strided) || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) {
    std::fprintf(stderr, "oracle: skipping %s (%s, %s)\n", name, ggml_type_name(t->type),
                 ggml_is_contiguous(t) ? "contiguous" : "not contiguous");
    return true;
  }
  const size_t n = ggml_nelements(t);
  d.buf.resize(n * ggml_type_size(t->type));
  if (!strided) {
    ggml_backend_tensor_get(t, d.buf.data(), 0, d.buf.size());
  } else {
    const size_t row = size_t(t->ne[0]) * ggml_type_size(t->type);
    size_t o = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
      for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1, o += row)
          ggml_backend_tensor_get(t, d.buf.data() + o, size_t(i3) * t->nb[3] + size_t(i2) * t->nb[2] + size_t(i1) * t->nb[1], row);
  }
  std::vector<float> f(n);
  if (t->type == GGML_TYPE_F32) std::memcpy(f.data(), d.buf.data(), n * sizeof(float));
  else ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(d.buf.data()), f.data(), int64_t(n));
  const std::string file = d.tag + uname + ".f32";
  std::ofstream(d.dir + "/" + file, std::ios::binary).write(reinterpret_cast<const char*>(f.data()), n * sizeof(float));
  d.index << (d.first ? "\n" : ",\n") << "  {\"name\": " << json_str(uname) << ", \"type\": \"" << ggml_type_name(t->type)
          << "\", \"ne\": [" << t->ne[0] << ", " << t->ne[1] << ", " << t->ne[2] << ", " << t->ne[3]
          << "], \"file\": " << json_str(file) << "}";
  d.first = false;
  return true;
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string p; std::getline(ss, p, sep);)
    if (!p.empty()) out.push_back(p);
  return out;
}

std::string piece(const llama_vocab* vocab, llama_token t) {
  char buf[256];
  int len = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true);
  return std::string(buf, len > 0 ? len : 0);
}

int usage() {
  std::fprintf(stderr,
               "usage: eklow-oracle --model GGUF --out DIR (--prompt TEXT | --prompt-file FILE | --tokens IDS)\n"
               "                    [--tensors PREFIX,...] [--list] [--threads N] [--ngl N] [--logits-last N]\n"
               "                    [--ubatch N] [--dump-last N] [--generate N] [--gen-tensors PREFIX,...] [--gen-sample] [--fast]\n"
               "                    [--mmproj GGUF --image FILE ... [--clip-tensors PREFIX,...] [--clip-list] [--image-tokens N] [--encode-only]]\n");
  return 2;
}

// --fast: flash attention, f16 K/V and host ops offloaded, as llama-server runs.
bool g_fast = false;

llama_context* make_context(llama_model* model, int n_tok, int threads, Dump* d, int n_ubatch = 0) {
  auto cp = llama_context_default_params();
  cp.n_ctx = uint32_t((n_tok + 255) / 256 * 256);
  cp.n_batch = cp.n_ubatch = uint32_t(n_ubatch > 0 ? n_ubatch : n_tok);
  cp.op_offload = false;
  cp.swa_full = false;  // sliding layers keep their window (and a ubatch), not the whole context
  cp.type_k = cp.type_v = GGML_TYPE_F32;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  if (g_fast) {
    cp.op_offload = true;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  }
  if (threads > 0) cp.n_threads = cp.n_threads_batch = threads;
  if (d) {
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = d;
  }
  return llama_init_from_model(model, cp);
}

// Token budget per image (mtmd's image_max_tokens; 0 leaves the model's own, 1120 for gemma4v).
int g_image_tokens = 0;

// The images alone, no text model run (the model may be loaded vocab_only): mtmd tokenizes one media
// marker per image and encodes each on the CPU. Writes image_K.f32 ([tokens][n_embd], what mtmd_get_
// output_embd returns), images.json (tokens and the patch grid per image) and the clip tensors asked for.
int encode_images(llama_model* model, const std::string& mmproj, const std::vector<std::string>& images, int threads,
                  Dump& clip, const std::string& dir) {
  auto mp = mtmd_context_params_default();
  mp.use_gpu = false;
  mp.print_timings = false;
  mp.warmup = false;
  if (g_image_tokens > 0) mp.image_max_tokens = g_image_tokens;
  if (threads > 0) mp.n_threads = threads;
  mp.cb_eval = eval_cb;
  mp.cb_eval_user_data = &clip;
  mtmd_context* mctx = mtmd_init_from_file(mmproj.c_str(), model, mp);
  if (!mctx) {
    std::fprintf(stderr, "oracle: cannot load %s\n", mmproj.c_str());
    return 1;
  }
  std::vector<mtmd_bitmap*> bitmaps;
  std::string prompt;
  for (const auto& path : images) {
    auto w = mtmd_helper_bitmap_init_from_file(mctx, path.c_str(), false, mtmd_helper_init_opt_default());
    if (!w.bitmap) {
      std::fprintf(stderr, "oracle: cannot read the image %s\n", path.c_str());
      return 1;
    }
    bitmaps.push_back(w.bitmap);
    prompt += mtmd_default_marker();
  }
  mtmd_input_text text{prompt.c_str(), prompt.size(), false, true};
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  if (int32_t r = mtmd_tokenize(mctx, chunks, &text, const_cast<const mtmd_bitmap**>(bitmaps.data()), bitmaps.size()); r != 0) {
    std::fprintf(stderr, "oracle: mtmd_tokenize failed (%d)\n", r);
    return 1;
  }
  // A vocabulary-only model has no width; the projector's output is the rows' (the encoders here all end in it).
  int n_embd = llama_model_n_embd_inp(model);
  if (n_embd <= 0) {
    gguf_init_params gp{true, nullptr};
    if (gguf_context* g = gguf_init_from_file(mmproj.c_str(), gp)) {
      const int64_t k = gguf_find_key(g, "clip.vision.projection_dim");
      if (k >= 0) n_embd = int(gguf_get_val_u32(g, k));
      gguf_free(g);
    }
  }
  std::ostringstream imgs;
  int n_images = 0;
  for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
    const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
    if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
    if (mtmd_encode_chunk(mctx, c) != 0) {
      std::fprintf(stderr, "oracle: mtmd_encode_chunk failed\n");
      return 1;
    }
    const int n = int(mtmd_input_chunk_get_n_tokens(c));
    const float* embd = mtmd_get_output_embd(mctx);
    std::ofstream(dir + "/image_" + std::to_string(n_images) + ".f32", std::ios::binary)
        .write(reinterpret_cast<const char*>(embd), size_t(n) * n_embd * sizeof(float));
    const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(c);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    imgs << (n_images ? ", " : "") << "{\"n\": " << n << ", \"nx\": " << mtmd_image_tokens_get_nx(it) << ", \"ny\": "
         << mtmd_image_tokens_get_ny(it) << ", \"n_embd\": " << n_embd << "}";
#pragma GCC diagnostic pop
    ++n_images;
  }
  std::ofstream(dir + "/images.json") << "{\"images\": [" << imgs.str() << "]}\n";
  std::ofstream(dir + "/clip_index.json") << "{\"tensors\": [" << clip.index.str() << "\n]}\n";
  std::printf("oracle: %d images encoded, wrote %s\n", n_images, dir.c_str());
  mtmd_input_chunks_free(chunks);
  for (auto* b : bitmaps) mtmd_bitmap_free(b);
  mtmd_free(mctx);
  return 0;
}

// The prompt through mtmd, chunk by chunk, as llama-server runs it. Returns the exit status.
int run_images(llama_model* model, const std::string& mmproj, const std::vector<std::string>& images,
               const std::string& prompt, int threads, int logits_last, Dump& clip, const std::string& dir) {
  const llama_vocab* vocab = llama_model_get_vocab(model);
  auto mp = mtmd_context_params_default();
  mp.use_gpu = false;
  mp.print_timings = false;
  mp.warmup = false;
  if (g_image_tokens > 0) mp.image_max_tokens = g_image_tokens;
  if (threads > 0) mp.n_threads = threads;
  mp.cb_eval = eval_cb;
  mp.cb_eval_user_data = &clip;
  mtmd_context* mctx = mtmd_init_from_file(mmproj.c_str(), model, mp);
  if (!mctx) {
    std::fprintf(stderr, "oracle: cannot load %s\n", mmproj.c_str());
    return 1;
  }
  std::vector<mtmd_bitmap*> bitmaps;
  for (const auto& path : images) {
    auto w = mtmd_helper_bitmap_init_from_file(mctx, path.c_str(), false, mtmd_helper_init_opt_default());
    if (!w.bitmap) {
      std::fprintf(stderr, "oracle: cannot read the image %s\n", path.c_str());
      return 1;
    }
    bitmaps.push_back(w.bitmap);
  }
  mtmd_input_text text{prompt.c_str(), prompt.size(), false, true};
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  if (int32_t r = mtmd_tokenize(mctx, chunks, &text, const_cast<const mtmd_bitmap**>(bitmaps.data()), bitmaps.size()); r != 0) {
    std::fprintf(stderr, "oracle: mtmd_tokenize failed (%d)\n", r);
    return 1;
  }
  const int n_tok = int(mtmd_helper_get_n_tokens(chunks));
  const int first_logit = logits_last > 0 && logits_last < n_tok ? n_tok - logits_last : 0;
  llama_context* ctx = make_context(model, n_tok, threads, nullptr);
  if (!ctx) {
    std::fprintf(stderr, "oracle: cannot create a context\n");
    return 1;
  }
  const int n_embd = llama_model_n_embd_inp(model), n_vocab = llama_vocab_n_tokens(vocab);
  std::ofstream lf(dir + "/logits.f32", std::ios::binary);
  std::ostringstream ids, pieces, imgs;
  // pos: the sequence index (what the dumps are indexed by); npos: the next position the model sees (an M-RoPE image takes
  // max(nx, ny) of them, not one a row).
  int pos = 0, npos = 0, n_images = 0;
  const bool mrope = mtmd_decode_use_mrope(mctx);
  auto add_logits = [&](int n) {
    for (int j = 0; j < n; ++j)
      if (pos + j >= first_logit)
        lf.write(reinterpret_cast<const char*>(llama_get_logits_ith(ctx, j)), size_t(n_vocab) * sizeof(float));
  };
  for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
    const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
    const auto type = mtmd_input_chunk_get_type(c);
    if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
      size_t n = 0;
      const llama_token* t = mtmd_input_chunk_get_tokens_text(c, &n);
      llama_batch b = llama_batch_init(int32_t(n), 0, 1);
      for (size_t j = 0; j < n; ++j) {
        b.token[j] = t[j];
        b.pos[j] = npos + int(j);
        b.n_seq_id[j] = 1;
        b.seq_id[j][0] = 0;
        b.logits[j] = true;
        ids << (pos + j ? ", " : "") << t[j];
        pieces << (pos + j ? ", " : "") << json_str(piece(vocab, t[j]));
      }
      b.n_tokens = int32_t(n);
      if (llama_decode(ctx, b) != 0) {
        std::fprintf(stderr, "oracle: llama_decode failed on a text chunk\n");
        return 1;
      }
      add_logits(int(n));
      llama_batch_free(b);
      pos += int(n);
      npos += int(n);
    } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
      if (mtmd_encode_chunk(mctx, c) != 0) {
        std::fprintf(stderr, "oracle: mtmd_encode_chunk failed\n");
        return 1;
      }
      const int n = int(mtmd_input_chunk_get_n_tokens(c));
      const float* embd = mtmd_get_output_embd(mctx);
      std::ofstream(dir + "/image_" + std::to_string(n_images) + ".f32", std::ios::binary)
          .write(reinterpret_cast<const char*>(embd), size_t(n) * n_embd * sizeof(float));
      const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(c);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
      imgs << (n_images ? ", " : "") << "{\"pos\": " << pos << ", \"npos\": " << npos << ", \"n\": " << n << ", \"nx\": " << mtmd_image_tokens_get_nx(it)
           << ", \"ny\": " << mtmd_image_tokens_get_ny(it) << "}";
#pragma GCC diagnostic pop
      for (int j = 0; j < n; ++j) {
        ids << (pos + j ? ", " : "") << -1;
        pieces << (pos + j ? ", " : "") << "\"<image>\"";
      }
      // The rows as embeddings with the positions mtmd gives them (M-RoPE: t, row, column, 0 a row), one ubatch,
      // non-causal where mtmd asks for it (llama.cpp's mask is the raster order within an image when t is shared).
      std::vector<mtmd_decoder_pos> rel(static_cast<size_t>(n));
      if (mrope) mtmd_helper_image_get_decoder_pos(it, npos, rel.data());
      llama_batch_ext* bx = llama_batch_ext_init(ctx);
      for (int j = 0; j < n; ++j) {
        const llama_embd e = {embd + size_t(j) * n_embd, 1, size_t(n_embd)};
        const int32_t idx = llama_batch_ext_add_embd(bx, 0, e);
        llama_pos p[4] = {npos + j, npos + j, npos + j, 0};
        if (mrope) p[0] = llama_pos(rel[size_t(j)].t), p[1] = llama_pos(rel[size_t(j)].y), p[2] = llama_pos(rel[size_t(j)].x), p[3] = 0;
        llama_batch_ext_set_pos(bx, idx, p);
        llama_batch_ext_set_output_logits(bx, idx, true);
      }
      llama_set_causal_attn(ctx, !mtmd_decode_use_non_causal(mctx, c));
      const int r = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bx);
      llama_set_causal_attn(ctx, true);
      llama_batch_ext_free(bx);
      if (r != 0) {
        std::fprintf(stderr, "oracle: llama_process failed on an image (%d)\n", r);
        return 1;
      }
      add_logits(n);
      pos += n;
      npos += int(mtmd_input_chunk_get_n_pos(c));
      ++n_images;
    } else {
      std::fprintf(stderr, "oracle: only text and images are supported\n");
      return 1;
    }
  }
  std::ofstream(dir + "/tokens.json") << "{\"ids\": [" << ids.str() << "], \"pieces\": [" << pieces.str() << "], \"images\": ["
                                      << imgs.str() << "]}\n";
  std::ofstream(dir + "/index.json") << "{\"n_tokens\": " << n_tok << ", \"n_vocab\": " << n_vocab
                                     << ", \"logits_rows\": " << n_tok - first_logit << ", \"tensors\": []}\n";
  std::ofstream(dir + "/clip_index.json") << "{\"tensors\": [" << clip.index.str() << "\n]}\n";
  std::printf("oracle: %d positions (%d images), %d vocab, wrote %s\n", n_tok, n_images, n_vocab, dir.c_str());
  mtmd_input_chunks_free(chunks);
  for (auto* b : bitmaps) mtmd_bitmap_free(b);
  llama_free(ctx);
  mtmd_free(mctx);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, prompt, tokens_arg, mmproj;
  std::vector<std::string> images;
  bool have_prompt = false;
  bool encode_only = false;
  int threads = 0, ngl = 0, logits_last = 0, ubatch = 0, dump_last = 0, generate = 0;
  bool gen_sample = false;
  Dump d, clip;
  d.prefixes = {"l_out-", "result_norm", "result_output"};
  clip.tag = "clip.";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model") model_path = next();
    else if (a == "--out") d.dir = next();
    else if (a == "--prompt") prompt = next(), have_prompt = true;
    else if (a == "--prompt-file") {
      std::ifstream f(next(), std::ios::binary);
      prompt.assign(std::istreambuf_iterator<char>(f), {});
      have_prompt = true;
    } else if (a == "--tokens") tokens_arg = next();
    else if (a == "--tensors") d.prefixes = split(next(), ',');
    else if (a == "--list") d.list = true;
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--ngl") ngl = std::atoi(next().c_str());
    else if (a == "--logits-last") logits_last = std::atoi(next().c_str());
    else if (a == "--ubatch") ubatch = std::atoi(next().c_str());
    else if (a == "--dump-last") dump_last = std::atoi(next().c_str());
    else if (a == "--generate") generate = std::atoi(next().c_str());
    else if (a == "--mmproj") mmproj = next();
    else if (a == "--image") images.push_back(next());
    else if (a == "--clip-tensors") clip.prefixes = split(next(), ',');
    else if (a == "--clip-list") clip.list = true;
    else if (a == "--image-tokens") g_image_tokens = std::atoi(next().c_str());
    else if (a == "--encode-only") encode_only = true;
    else if (a == "--fast") g_fast = true;
    else if (a == "--gen-tensors") d.gen_prefixes = split(next(), ',');
    else if (a == "--gen-sample") gen_sample = true;
    else return usage();
  }
  if (encode_only && (mmproj.empty() || images.empty())) return usage();
  if (model_path.empty() || d.dir.empty() || (!have_prompt && tokens_arg.empty() && !encode_only)) return usage();
  if (!encode_only && !mmproj.empty() && (!have_prompt || images.empty())) return usage();
  clip.dir = d.dir;

  llama_backend_init();
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = ngl;
  // --encode-only needs the text model only for its vocabulary and widths (mtmd tokenizes and sizes the rows by them): skip
  // its weights, which the CPU would repack into gigabytes.
  mp.vocab_only = encode_only;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (!model) {
    std::fprintf(stderr, "oracle: cannot load %s\n", model_path.c_str());
    return 1;
  }
  if (!mmproj.empty()) {
    const int r = encode_only ? encode_images(model, mmproj, images, threads, clip, d.dir)
                              : run_images(model, mmproj, images, prompt, threads, logits_last, clip, d.dir);
    llama_model_free(model);
    llama_backend_free();
    return r;
  }
  const llama_vocab* vocab = llama_model_get_vocab(model);

  std::vector<llama_token> toks;
  if (!tokens_arg.empty()) {
    for (auto& s : split(tokens_arg, ',')) toks.push_back(llama_token(std::atoi(s.c_str())));
  } else {
    int n = -llama_tokenize(vocab, prompt.data(), int32_t(prompt.size()), nullptr, 0, true, true);
    toks.resize(n);
    if (llama_tokenize(vocab, prompt.data(), int32_t(prompt.size()), toks.data(), n, true, true) != n) {
      std::fprintf(stderr, "oracle: tokenization failed\n");
      return 1;
    }
  }
  const int n_tok = int(toks.size());

  {
    std::ofstream tj(d.dir + "/tokens.json");
    tj << "{\"ids\": [";
    for (int i = 0; i < n_tok; ++i) tj << (i ? ", " : "") << toks[i];
    tj << "], \"pieces\": [";
    for (int i = 0; i < n_tok; ++i) tj << (i ? ", " : "") << json_str(piece(vocab, toks[i]));
    tj << "]}\n";
    if (!tj) {
      std::fprintf(stderr, "oracle: cannot write to %s\n", d.dir.c_str());
      return 1;
    }
  }

  // The last chunk is the final `last` positions; the ones before go in chunks of `ub`.
  const int last = dump_last > 0 && dump_last < n_tok ? dump_last : n_tok;
  const int ub = ubatch > 0 ? ubatch : n_tok - last;
  llama_context* ctx = make_context(model, n_tok + generate, threads, &d, std::max(ub, last));
  if (!ctx) {
    std::fprintf(stderr, "oracle: cannot create a context\n");
    return 1;
  }

  llama_batch batch = llama_batch_init(std::max(ub, last), 0, 1);
  auto decode = [&](int from, int to, bool out) {
    for (int i = from; i < to; ++i) {
      const int j = i - from;
      batch.token[j] = toks[i];
      batch.pos[j] = i;
      batch.n_seq_id[j] = 1;
      batch.seq_id[j][0] = 0;
      batch.logits[j] = out && (logits_last <= 0 || i >= n_tok - logits_last);
    }
    batch.n_tokens = to - from;
    return llama_decode(ctx, batch) == 0;
  };
  d.active = false;
  for (int p = 0; p < n_tok - last; p += ub) {
    if (!decode(p, std::min(p + ub, n_tok - last), false)) {
      std::fprintf(stderr, "oracle: llama_decode failed at %d\n", p);
      return 1;
    }
  }
  d.active = true;
  if (d.list) std::printf("graph tensors:\n");
  if (!decode(n_tok - last, n_tok, true)) {
    std::fprintf(stderr, "oracle: llama_decode failed\n");
    return 1;
  }
  d.active = false;

  const int n_vocab = llama_vocab_n_tokens(vocab);
  const int first = std::max(n_tok - last, logits_last > 0 && logits_last < n_tok ? n_tok - logits_last : 0);
  {
    std::ofstream lf(d.dir + "/logits.f32", std::ios::binary);
    for (int i = first; i < n_tok; ++i)
      lf.write(reinterpret_cast<const char*>(llama_get_logits_ith(ctx, i - (n_tok - last))), size_t(n_vocab) * sizeof(float));
  }
  std::ofstream(d.dir + "/index.json") << "{\"n_tokens\": " << n_tok << ", \"n_vocab\": " << n_vocab
                                       << ", \"first_position\": " << n_tok - last << ", \"logits_rows\": " << n_tok - first
                                       << ", \"logits_first\": " << first << ", \"tensors\": [" << d.index.str() << "\n]}\n";
  std::printf("oracle: %d tokens (last chunk %d), %d vocab, wrote %s\n", n_tok, last, n_vocab, d.dir.c_str());

  if (generate > 0) {
    std::ofstream gl(d.dir + "/logits_gen.f32", std::ios::binary);
    std::ostringstream gids, gpieces;
    const float* lg = llama_get_logits_ith(ctx, -1);
    std::mt19937 rng(1);
    d.gen = !d.gen_prefixes.empty();
    for (int g = 0; g < generate; ++g) {
      gl.write(reinterpret_cast<const char*>(lg), size_t(n_vocab) * sizeof(float));
      int best = 0;
      for (int v = 1; v < n_vocab; ++v)
        if (lg[v] > lg[best]) best = v;
      if (gen_sample) {  // temperature 1, top-k 20, top-p 0.95
        std::vector<int> ids(n_vocab);
        for (int v = 0; v < n_vocab; ++v) ids[v] = v;
        std::partial_sort(ids.begin(), ids.begin() + 20, ids.end(), [&](int x, int y) { return lg[x] > lg[y]; });
        std::vector<double> p(20);
        double z = 0;
        for (int k = 0; k < 20; ++k) z += p[k] = std::exp(double(lg[ids[k]]) - lg[ids[0]]);
        int keep = 0;
        for (double c = 0; keep < 20 && c < 0.95; ++keep) c += p[keep] / z;
        std::discrete_distribution<int> pick(p.begin(), p.begin() + keep);
        best = ids[pick(rng)];
      }
      gids << (g ? ", " : "") << best;
      gpieces << (g ? ", " : "") << json_str(piece(vocab, best));
      if (g + 1 == generate) break;
      batch.token[0] = best;
      batch.pos[0] = n_tok + g;
      batch.n_seq_id[0] = 1;
      batch.seq_id[0][0] = 0;
      batch.logits[0] = true;
      batch.n_tokens = 1;
      if (llama_decode(ctx, batch) != 0) {
        std::fprintf(stderr, "oracle: llama_decode failed generating\n");
        return 1;
      }
      lg = llama_get_logits_ith(ctx, -1);
    }
    std::ofstream(d.dir + "/gen.json") << "{\"ids\": [" << gids.str() << "], \"pieces\": [" << gpieces.str() << "]}\n";
    d.gen = false;
    if (!d.gen_ne.empty()) {
      std::ofstream gi(d.dir + "/gen_index.json");
      gi << "{\"first_position\": " << n_tok << ", \"tensors\": [";
      bool firstg = true;
      for (const auto& [n, ne] : d.gen_ne) {
        gi << (firstg ? "\n" : ",\n") << "  {\"name\": " << json_str(n) << ", \"ne\": [" << ne[0] << ", " << ne[1] << ", " << ne[2]
           << ", " << ne[3] << "], \"steps\": " << d.gen_steps[n] << ", \"file\": " << json_str("gen." + n + ".i32") << "}";
        firstg = false;
      }
      gi << "\n]}\n";
    }
    std::printf("oracle: generated %d tokens\n", generate);
  }

  llama_batch_free(batch);
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
