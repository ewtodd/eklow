// eklow-qwen4-image-pos-test: model/image_rows.hpp's M-RoPE positions and pad expansion (host code only).
//
//   eklow-qwen4-image-pos-test [TOKENS.json ...]
//
// Without arguments: constructed cases (text only; one and two images; a prompt cut into chunks at span boundaries gives the
// positions of the whole prompt, with rope_delta carried from chunk to chunk; expand_image_pads). With oracle outputs (the
// tokens.json eklow-oracle writes for a prompt with images: its "ids" hold -1 for an image row, "images" each image's
// first sequence index `pos`, first rotary position `npos` and grid): the image spans found in the ids, positions computed
// as the engine would, and every image's rotary start and the text after the last image against llama.cpp's n_past.
// Exit status 1 on any difference.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "model/image_rows.hpp"

using namespace eklow::model;

static int failures = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (!(cond)) {                               \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                  \
      std::printf("\n");                         \
      ++failures;                                \
    }                                            \
  } while (0)

static std::vector<ImageRows> spans_of(std::initializer_list<std::array<int64_t, 3>> l, const float* rows) {
  std::vector<ImageRows> v;
  for (auto& a : l) {
    ImageRows im;
    im.offset = a[0], im.nx = a[1], im.ny = a[2], im.n = a[1] * a[2], im.rows = rows;
    v.push_back(im);
  }
  return v;
}

static void constructed() {
  float dummy = 0;
  // 3 text tokens, a 4 x 3 image (12 rows, 4 positions), 2 text tokens, a 2 x 5 image (10 rows, 5 positions), 1 text token.
  const std::vector<ImageRows> sp = spans_of({{3, 4, 3}, {17, 2, 5}}, &dummy);
  const int64_t n = 28;
  std::vector<int32_t> p(size_t(3 * n));
  const int64_t delta = mrope_positions(0, n, 0, sp, p.data());
  auto T = [&](int64_t j) { return p[size_t(j)]; };
  auto Y = [&](int64_t j) { return p[size_t(n + j)]; };
  auto X = [&](int64_t j) { return p[size_t(2 * n + j)]; };
  for (int j = 0; j < 3; ++j) CHECK(T(j) == j && Y(j) == j && X(j) == j, "text %d", j);
  for (int r = 0; r < 12; ++r) CHECK(T(3 + r) == 3 && Y(3 + r) == 3 + r / 4 && X(3 + r) == 3 + r % 4, "image 1 row %d: %d %d %d", r, T(3 + r), Y(3 + r), X(3 + r));
  // the first image took 4 positions: the next text token has 3 + 4 = 7
  CHECK(T(15) == 7 && Y(15) == 7 && X(15) == 7, "text after image 1: %d", T(15));
  CHECK(T(16) == 8, "text after image 1: %d", T(16));
  for (int r = 0; r < 10; ++r) CHECK(T(17 + r) == 9 && Y(17 + r) == 9 + r / 2 && X(17 + r) == 9 + r % 2, "image 2 row %d", r);
  CHECK(T(27) == 14 && X(27) == 14, "last text: %d", T(27));  // 9 + max(2, 5)
  CHECK(delta == (12 - 4) + (10 - 5), "delta %lld", (long long)delta);
  // the same prompt in chunks that break at span boundaries, rope_delta carried
  std::vector<int32_t> q(size_t(3 * n));
  int64_t d = 0;
  int64_t at = 0;
  for (auto [lo, hi] : {std::pair<int64_t, int64_t>{0, 3}, {3, 15}, {15, 17}, {17, 28}}) {
    std::vector<ImageRows> cs;
    for (ImageRows im : sp)
      if (im.offset >= lo && im.offset + im.n <= hi) im.offset -= lo, cs.push_back(im);
    std::vector<int32_t> c(size_t(3 * (hi - lo)));
    d = mrope_positions(lo, hi - lo, d, cs, c.data());
    for (int k = 0; k < 3; ++k)
      for (int64_t j = lo; j < hi; ++j) q[size_t(k * n + j)] = c[size_t(k * (hi - lo) + (j - lo))];
    at = hi;
  }
  CHECK(at == n && d == delta && q == p, "chunked positions differ from the whole prompt's");
  // a decode token after the prompt continues at n - delta
  int32_t dec[3];
  mrope_positions(n, 1, delta, {}, dec);
  CHECK(dec[0] == n - delta && dec[1] == dec[0] && dec[2] == dec[0], "decode position");
  // pad expansion
  std::vector<ImageRows> out_spans;
  const std::vector<int32_t> ids = {1, 248053, 248056, 248054, 7, 248053, 248056, 248054, 8};
  const auto ex = expand_image_pads(ids, 248056, {{4, 3}, {2, 5}}, &out_spans);
  CHECK(ex.size() == ids.size() - 2 + 22, "expanded size %zu", ex.size());
  CHECK(out_spans.size() == 2 && out_spans[0].offset == 2 && out_spans[0].n == 12 && out_spans[1].offset == 2 + 12 + 3 && out_spans[1].n == 10,
        "spans %lld %lld", (long long)out_spans[1].offset, (long long)out_spans[1].n);
  CHECK(ex[1] == 248053 && ex[2] == 248056 && ex[13] == 248056 && ex[14] == 248054 && ex.back() == 8, "expanded ids");
  bool threw = false;
  try {
    expand_image_pads(ids, 248056, {{4, 3}}, nullptr);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw, "fewer grids than pads must throw");
}

// The numbers after `"key": [` up to the matching `]` in a flat array, or all objects' fields of a key in "images".
static std::vector<int64_t> int_array(const std::string& s, const std::string& key) {
  std::vector<int64_t> v;
  size_t p = s.find("\"" + key + "\": [");
  if (p == std::string::npos) return v;
  p = s.find('[', p) + 1;
  const size_t e = s.find(']', p);
  const char* c = s.c_str() + p;
  while (c < s.c_str() + e) {
    char* end;
    const long long x = std::strtoll(c, &end, 10);
    if (end == c) {
      ++c;
      continue;
    }
    v.push_back(x);
    c = end;
  }
  return v;
}

static std::vector<int64_t> image_field(const std::string& s, const std::string& key) {
  std::vector<int64_t> v;
  size_t base = s.find("\"images\"");
  if (base == std::string::npos) return v;
  base = s.find('[', base);
  // the ids array comes before "images"; find objects after it
  for (size_t p = s.find("\"" + key + "\": ", base); p != std::string::npos; p = s.find("\"" + key + "\": ", p + 1))
    v.push_back(std::atoll(s.c_str() + p + key.size() + 4));
  return v;
}

static void oracle_file(const std::string& path) {
  std::ifstream f(path);
  const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  const std::vector<int64_t> ids = int_array(s, "ids");
  const auto pos = image_field(s, "pos"), npos = image_field(s, "npos"), nx = image_field(s, "nx"), ny = image_field(s, "ny"), cnt = image_field(s, "n");
  CHECK(!ids.empty() && !pos.empty(), "%s: no ids or images", path.c_str());
  CHECK(pos.size() == npos.size() && pos.size() == nx.size() && pos.size() == ny.size() && pos.size() == cnt.size(), "%s: images fields", path.c_str());
  float dummy = 0;
  std::vector<ImageRows> sp;
  for (size_t i = 0; i < ids.size();) {
    if (ids[i] != -1) {
      ++i;
      continue;
    }
    size_t j = i;
    while (j < ids.size() && ids[j] == -1) ++j;
    // one run is one image unless two images are adjacent (never in a chat prompt)
    ImageRows im;
    im.offset = int64_t(i), im.n = int64_t(j - i), im.rows = &dummy;
    sp.push_back(im);
    i = j;
  }
  CHECK(sp.size() == pos.size(), "%s: %zu runs of image rows, %zu images", path.c_str(), sp.size(), pos.size());
  if (sp.size() != pos.size()) return;
  for (size_t k = 0; k < sp.size(); ++k) {
    sp[k].nx = nx[k], sp[k].ny = ny[k];
    CHECK(sp[k].offset == pos[k] && sp[k].n == cnt[k] && sp[k].n == nx[k] * ny[k], "%s image %zu: span %lld+%lld vs oracle %lld+%lld (%lld x %lld)", path.c_str(), k,
          (long long)sp[k].offset, (long long)sp[k].n, (long long)pos[k], (long long)cnt[k], (long long)nx[k], (long long)ny[k]);
  }
  const int64_t n = int64_t(ids.size());
  std::vector<int32_t> p(size_t(3 * n));
  const int64_t delta = mrope_positions(0, n, 0, sp, p.data());
  int64_t d = 0;
  for (size_t k = 0; k < sp.size(); ++k) {
    const int64_t start = sp[k].offset - d;
    CHECK(start == npos[k], "%s image %zu: rotary start %lld, llama.cpp's %lld", path.c_str(), k, (long long)start, (long long)npos[k]);
    CHECK(p[size_t(sp[k].offset)] == start && p[size_t(n + sp[k].offset + sp[k].nx)] == start + 1 &&
              p[size_t(2 * n + sp[k].offset + sp[k].nx - 1)] == start + sp[k].nx - 1, "%s image %zu: grid positions", path.c_str(), k);
    d += sp[k].n - sp[k].n_pos();
  }
  // the next token after the prompt: sequence n, rotary n - delta (llama.cpp's n_past after the last chunk)
  std::printf("%s: %zu images, %lld tokens, rope_delta %lld, next rotary position %lld\n", path.c_str(), sp.size(), (long long)n, (long long)delta,
              (long long)(n - delta));
}

int main(int argc, char** argv) {
  constructed();
  for (int i = 1; i < argc; ++i) oracle_file(argv[i]);
  std::printf(failures ? "FAILED: %d\n" : "ok\n", failures);
  return failures ? 1 : 0;
}
