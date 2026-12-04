// eklow-grammar-test-qwen4: the gate for Qwen 4's tool-call grammar (serve/tool_grammar_qwen4.hpp) against llama.cpp's grammar
// sampler (59b71652), through eklow-grammar-oracle (tools/ref/oracle/grammar_oracle.cpp). Host only. tools/ref/qwen4/grammar_gate.sh
// runs the steps.
//
//   gen --model GGUF --items ITEMS.json --out DIR [--per N] [--shards K] [--seed S]
//       ITEMS.json: [{"id", "grammar": PATH of the GBNF text, "prefill": [ids of the generation prompt], "outputs": [texts]}]. Writes
//       DIR/cases-K.txt for the oracle: for each grammar token sequences of every kind (below), each preceded by the prefill, which
//       the server feeds the sampler first.
//   check --model GGUF --dir DIR [--shard K]
//       reads DIR/cases-K.txt and the oracle's DIR/results-K.txt; at every step of every sequence eklow's allowed set must equal
//       llama.cpp's, accept() must agree on the next token, and the turn may end exactly where llama.cpp lets it. Prints counts.
//   check-vocab --model GGUF --vocab VOCAB.txt
//       the oracle's --dump-vocab against the grammar's view of every token's text and the end-of-generation tokens.
//
// Sequences, per grammar: (valid) the model-like outputs of ITEMS tokenized by eklow's tokenizer; (mutated) the same with tokens replaced, inserted, deleted, swapped, cut; (walk) random
// walks through eklow's allowed sets, steered by such an output and by pools of JSON-ish, byte and special tokens. Every request,
// name and value is synthetic.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "core/json.hpp"
#include "core/json_value.hpp"
#include "model/gguf.hpp"
#include "serve/tool_grammar_qwen4.hpp"
#include "text/tokenizer_qwen.hpp"

using namespace eklow;
using Clock = std::chrono::steady_clock;

namespace {

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct Item {
  std::string id, grammar_path, grammar;
  std::vector<int32_t> prefill;
  std::vector<std::string> outputs;
};

std::vector<Item> read_items(const std::string& path) {
  std::vector<Item> items;
  const json::Value v = json::parse(slurp(path));
  for (const auto& it : v.items()) {
    Item x;
    x.id = it.find("id")->as_string();
    x.grammar_path = it.find("grammar")->as_string();
    x.grammar = slurp(x.grammar_path);
    for (const auto& t : it.find("prefill")->items()) x.prefill.push_back(int32_t(std::stoll(t.int_digits())));
    for (const auto& o : it.find("outputs")->items()) x.outputs.push_back(o.as_string());
    items.push_back(std::move(x));
  }
  return items;
}

struct Seq {
  std::string grammar_id, category;
  std::vector<int32_t> tokens;
};

}  // namespace

int cmd_gen(const std::string& model, const std::string& items_path, const std::string& out_dir, int per, int shards, uint32_t seed) {
  auto f = gguf::File::open(model);
  const auto tok = text::QwenTokenizer::from_gguf(f);
  auto vocab = std::make_shared<const serve::Qwen4GrammarVocab>(tok);
  const std::vector<Item> items = read_items(items_path);
  std::mt19937 rng(seed);
  // pools for the walks: JSON-ish and structural tokens, the bytes, the specials
  std::vector<int32_t> pool_text, pool_special, pool_bytes;
  for (size_t id = 0; id < tok.size(); ++id) {
    if (vocab->dead[id]) continue;
    const std::string b = tok.bytes(int32_t(id));
    if (tok.is_special(int32_t(id))) pool_special.push_back(int32_t(id));
    else if (b.size() == 1) pool_bytes.push_back(int32_t(id));
    else if (b.find_first_of("{}[]\":,<>/=\n0123456789") != std::string::npos && b.size() <= 6) pool_text.push_back(int32_t(id));
  }
  std::vector<std::ofstream> outs;
  for (int k = 0; k < shards; ++k) outs.emplace_back(out_dir + "/cases-" + std::to_string(k) + ".txt");
  size_t total = 0, shard = 0;
  std::map<std::string, std::shared_ptr<serve::Qwen4GrammarProgram>> programs;
  for (const Item& item : items) {
    if (item.grammar.empty()) continue;
    auto it = programs.find(item.grammar);
    if (it == programs.end()) {
      try {
        it = programs.emplace(item.grammar, serve::Qwen4ToolGrammar::program(item.grammar, vocab)).first;
      } catch (const std::exception& e) {
        // a grammar eklow's parser refuses (llama.cpp's must refuse it too: the gate script checks it with the oracle)
        std::ofstream("" + out_dir + "/unparsable.txt", std::ios::app) << item.grammar_path << "\n";
        std::fprintf(stderr, "gen: %s: %s\n", item.id.c_str(), e.what());
        continue;
      }
    }
    std::vector<Seq> seqs;
    auto add = [&](const std::string& cat, std::vector<int32_t> toks) {
      Seq s{item.id, cat, item.prefill};
      s.tokens.insert(s.tokens.end(), toks.begin(), toks.end());
      seqs.push_back(std::move(s));
    };
    std::vector<std::vector<int32_t>> encoded;
    for (const auto& text : item.outputs) {
      auto ids = tok.encode(text, true);
      if (ids.size() > 400) ids.resize(400);
      encoded.push_back(ids);
      add("valid", ids);
    }
    auto mutate = [&](std::vector<int32_t> ids) {
      for (int m = int(rng() % 3) + 1; m > 0 && !ids.empty(); --m) {
        const size_t i = rng() % ids.size();
        switch (rng() % 5) {
          case 0: ids[i] = pool_text[rng() % pool_text.size()]; break;
          case 1: ids.insert(ids.begin() + long(i), pool_special[rng() % pool_special.size()]); break;
          case 2: ids.erase(ids.begin() + long(i)); break;
          case 3: std::swap(ids[i], ids[rng() % ids.size()]); break;
          default: ids.resize(i + 1); break;
        }
      }
      return ids;
    };
    for (int i = 0; i < per && !encoded.empty(); ++i) add("mutated", mutate(encoded[rng() % encoded.size()]));
    // walks
    for (int w = 0; w < per; ++w) {
      serve::Qwen4ToolGrammar g(vocab, it->second);
      std::vector<int32_t> walked;
      bool ok = true;
      for (int32_t t : item.prefill) ok = ok && g.accept_forced(t);
      if (!ok) continue;
      const std::vector<int32_t>* target = encoded.empty() ? nullptr : &encoded[rng() % encoded.size()];
      const size_t max_len = 60 + rng() % 140;
      for (size_t step = 0; step < max_len; ++step) {
        const auto& allowed = g.allowed();
        if (allowed.empty()) break;
        int32_t t;
        const unsigned r = rng() % 100;
        if (target && step < target->size() && r < 70 && std::binary_search(allowed.begin(), allowed.end(), (*target)[step])) {
          t = (*target)[step];
        } else if (r < 85 && !pool_text.empty()) {
          t = pool_text[rng() % pool_text.size()];
          if (!std::binary_search(allowed.begin(), allowed.end(), t)) t = allowed[rng() % allowed.size()];
        } else if (r < 92) {
          t = pool_bytes[rng() % pool_bytes.size()];
          if (!std::binary_search(allowed.begin(), allowed.end(), t)) t = allowed[rng() % allowed.size()];
        } else if (r < 96) {
          t = pool_special[rng() % pool_special.size()];
          if (!std::binary_search(allowed.begin(), allowed.end(), t)) t = allowed[rng() % allowed.size()];
        } else {
          t = allowed[rng() % allowed.size()];
        }
        if (!g.accept(t)) break;
        walked.push_back(t);
        if (g.ended()) break;
      }
      add("walk", walked);
    }
    for (const Seq& s : seqs) {
      auto& o = outs[shard++ % outs.size()];
      o << "G " << item.grammar_path << "\n";  // the oracle keeps the grammar until the next G
      o << "C " << s.grammar_id << " " << s.category << "\n";
      o << "S " << s.tokens.size();
      for (int32_t t : s.tokens) o << " " << t;
      o << "\n";
      ++total;
    }
  }
  std::printf("gen: %zu grammars, %zu sequences in %d shards\n", programs.size(), total, shards);
  return 0;
}

namespace {

struct Step {
  bool complement = false;
  std::vector<int32_t> ids;
};
struct OracleSeq {
  std::vector<Step> steps;
  std::string end;
};
struct CaseSeq {
  std::string grammar_id, category, grammar_path;
  std::vector<int32_t> tokens;
};

std::vector<CaseSeq> read_cases(const std::string& path) {
  std::vector<CaseSeq> out;
  std::ifstream in(path);
  std::string line, gpath, id, cat;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    if (line[0] == 'G') {
      gpath = line.substr(2);
    } else if (line[0] == 'C') {
      std::istringstream is(line.substr(2));
      is >> id >> cat;
    } else if (line[0] == 'S') {
      std::istringstream is(line.substr(2));
      size_t n;
      is >> n;
      CaseSeq c{id, cat, gpath, {}};
      c.tokens.resize(n);
      for (auto& t : c.tokens) is >> t;
      out.push_back(std::move(c));
    }
  }
  return out;
}

std::vector<OracleSeq> read_results(const std::string& path) {
  std::vector<OracleSeq> out;
  std::ifstream in(path);
  std::string line;
  OracleSeq cur;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    if (line[0] == 'A' || line[0] == 'N') {
      std::istringstream is(line.substr(2));
      size_t k;
      is >> k;
      Step s;
      s.complement = line[0] == 'N';
      s.ids.resize(k);
      for (auto& x : s.ids) is >> x;
      cur.steps.push_back(std::move(s));
    } else if (line[0] == 'Z') {
      cur.end = line.substr(2);
      out.push_back(std::move(cur));
      cur = OracleSeq();
    }
  }
  return out;
}

}  // namespace

int cmd_check(const std::string& model, const std::string& dir, int shard) {
  auto f = gguf::File::open(model);
  const auto tok = text::QwenTokenizer::from_gguf(f);
  auto vocab = std::make_shared<const serve::Qwen4GrammarVocab>(tok);
  auto cases = read_cases(dir + "/cases-" + std::to_string(shard) + ".txt");
  const auto results = read_results(dir + "/results-" + std::to_string(shard) + ".txt");
  if (results.size() < cases.size()) cases.resize(results.size());
  if (cases.size() != results.size()) {
    std::fprintf(stderr, "shard %d: %zu sequences, %zu results\n", shard, cases.size(), results.size());
    return 1;
  }
  size_t steps = 0, mismatched_sets = 0, mismatched_accept = 0, bad_end = 0, rejected_seq = 0, eog_seq = 0, err_seq = 0, tokens_fed = 0, ids_compared = 0;
  std::map<std::string, size_t> by_cat;
  std::map<std::string, std::shared_ptr<serve::Qwen4GrammarProgram>> programs;
  std::ofstream log(dir + "/mismatch-" + std::to_string(shard) + ".log");
  int logged = 0;
  const size_t n = vocab->n;
  std::set<std::string> grammars_seen;
  double allowed_ns = 0;
  size_t allowed_calls = 0;
  for (size_t q = 0; q < cases.size(); ++q) {
    const CaseSeq& c = cases[q];
    const OracleSeq& o = results[q];
    grammars_seen.insert(c.grammar_id);
    auto it = programs.find(c.grammar_path);
    if (it == programs.end()) it = programs.emplace(c.grammar_path, serve::Qwen4ToolGrammar::program(slurp(c.grammar_path), vocab)).first;
    serve::Qwen4ToolGrammar g(vocab, it->second);
    ++by_cat[c.category];
    bool failed = false;
    auto report = [&](size_t j, const std::string& what) {
      failed = true;
      if (logged++ < 40) {
        log << "grammar " << c.grammar_id << " category " << c.category << " seq " << q << " step " << j << ": " << what << "\n  tokens:";
        for (size_t i = 0; i < std::min<size_t>(j, c.tokens.size()); ++i) log << ' ' << c.tokens[i];
        log << "\n";
      }
    };
    for (size_t j = 0; j < o.steps.size() && !failed; ++j) {
      const auto t0 = Clock::now();
      const std::vector<int32_t> mine = g.allowed();
      allowed_ns += std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
      ++allowed_calls;
      ++steps;
      const Step& s = o.steps[j];
      bool same;
      std::vector<int32_t> only_mine, only_theirs;
      if (!s.complement) {
        same = mine == s.ids;
        if (!same) {
          std::set_difference(mine.begin(), mine.end(), s.ids.begin(), s.ids.end(), std::back_inserter(only_mine));
          std::set_difference(s.ids.begin(), s.ids.end(), mine.begin(), mine.end(), std::back_inserter(only_theirs));
        }
      } else {
        same = mine.size() == n - s.ids.size();
        for (int32_t x : s.ids)
          if (std::binary_search(mine.begin(), mine.end(), x)) {
            same = false;
            only_mine.push_back(x);
          }
        if (!same)
          for (int32_t x = 0; size_t(x) < n && only_theirs.size() < 20; ++x) {
            if (std::binary_search(s.ids.begin(), s.ids.end(), x)) continue;
            if (!std::binary_search(mine.begin(), mine.end(), x)) only_theirs.push_back(x);
          }
      }
      ids_compared += mine.size();
      if (!same) {
        ++mismatched_sets;
        std::string w = "allowed sets differ: eklow " + std::to_string(mine.size()) + " ids, llama.cpp " +
                        (s.complement ? std::to_string(n - s.ids.size()) : std::to_string(s.ids.size())) + "; only eklow:";
        for (size_t i = 0; i < std::min<size_t>(only_mine.size(), 8); ++i) w += " " + std::to_string(only_mine[i]);
        w += "; only llama.cpp:";
        for (size_t i = 0; i < std::min<size_t>(only_theirs.size(), 8); ++i) w += " " + std::to_string(only_theirs[i]);
        report(j, w);
        break;
      }
      if (j < c.tokens.size()) {
        const int32_t t = c.tokens[j];
        const bool theirs = s.complement ? !std::binary_search(s.ids.begin(), s.ids.end(), t) : std::binary_search(s.ids.begin(), s.ids.end(), t);
        const bool eog = vocab->is_eog[size_t(t)];
        const bool before_can_end = g.can_end();
        const bool mine_ok = g.accept(t);
        if (mine_ok != theirs) {
          ++mismatched_accept;
          report(j, "accept(" + std::to_string(t) + ") = " + std::to_string(mine_ok) + ", llama.cpp allows " + std::to_string(theirs));
          break;
        }
        if (mine_ok) {
          ++tokens_fed;
          if (eog && (!g.ended() || !before_can_end)) {
            ++bad_end;
            report(j, "end token accepted but ended()/can_end() disagree");
            break;
          }
        } else if (g.allowed() != mine) {
          ++mismatched_accept;
          report(j, "a refused token changed the state");
          break;
        }
      }
    }
    if (!failed) {
      const std::string& e = o.end;
      if (e.rfind("rej", 0) == 0) ++rejected_seq;
      else if (e.rfind("eog", 0) == 0) ++eog_seq;
      else if (e.rfind("err", 0) == 0) {
        ++err_seq;
        report(0, "llama.cpp threw: " + e);
      }
    }
  }
  const size_t bad = mismatched_sets + mismatched_accept + bad_end + err_seq;
  std::printf("SUMMARY shard=%d grammars=%zu sequences=%zu steps=%zu tokens_accepted=%zu ids_compared=%zu rejected_sequences=%zu ended_sequences=%zu "
              "set_mismatches=%zu accept_mismatches=%zu end_errors=%zu oracle_errors=%zu allowed_us_mean=%.2f\n",
              shard, grammars_seen.size(), cases.size(), steps, tokens_fed, ids_compared, rejected_seq, eog_seq, mismatched_sets, mismatched_accept, bad_end,
              err_seq, allowed_calls ? allowed_ns / 1e3 / double(allowed_calls) : 0.0);
  for (const auto& [cat, count] : by_cat) std::printf("  CAT %s %zu\n", cat.c_str(), count);
  return bad ? 1 : 0;
}

int cmd_check_vocab(const std::string& model, const std::string& vocab_path) {
  auto f = gguf::File::open(model);
  const auto tok = text::QwenTokenizer::from_gguf(f);
  serve::Qwen4GrammarVocab v(tok);
  std::ifstream in(vocab_path);
  std::string line;
  size_t n = 0, bad = 0;
  while (std::getline(in, line)) {
    std::istringstream is(line);
    int64_t id;
    int eog;
    std::string hex;
    is >> id >> eog;
    is >> hex;
    ++n;
    std::string mine;
    for (unsigned char c : v.piece[size_t(id)]) {
      static const char* hx = "0123456789abcdef";
      mine += hx[c >> 4];
      mine += hx[c & 15];
    }
    std::string theirs = hex;
    for (size_t i = 0; i + 1 < theirs.size(); i += 2)
      if (theirs.compare(i, 2, "00") == 0) {
        theirs.resize(i);
        break;
      }
    const bool theirs_dead = hex.empty() || hex.compare(0, 2, "00") == 0;
    if (bool(v.is_eog[size_t(id)]) != bool(eog) || mine != theirs || bool(v.dead[size_t(id)]) != theirs_dead) {
      if (bad++ < 10) std::printf("token %ld: eklow eog=%d piece=%s dead=%d, llama.cpp eog=%d piece=%s\n", long(id), int(v.is_eog[size_t(id)]), mine.c_str(), int(v.dead[size_t(id)]), eog, hex.c_str());
    }
  }
  std::printf("check-vocab: %zu tokens, %zu differ (piece bytes as the grammar reads them, dead, end-of-generation)\n", n, bad);
  return bad || n != tok.size() ? 1 : 0;
}

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::fprintf(stderr, "usage: eklow-grammar-test-qwen4 gen|check|check-vocab ...\n");
      return 2;
    }
    const std::string cmd = argv[1];
    std::string model, items, out, dir, vocab_path;
    int per = 40, shards = 1, shard = 0;
    uint32_t seed = 1;
    for (int i = 2; i + 1 < argc; i += 2) {
      const std::string a = argv[i], v = argv[i + 1];
      if (a == "--model") model = v;
      else if (a == "--items") items = v;
      else if (a == "--out") out = v;
      else if (a == "--dir") dir = v;
      else if (a == "--vocab") vocab_path = v;
      else if (a == "--per") per = std::stoi(v);
      else if (a == "--shards") shards = std::stoi(v);
      else if (a == "--shard") shard = std::stoi(v);
      else if (a == "--seed") seed = uint32_t(std::stoul(v));
      else {
        std::fprintf(stderr, "unknown option %s\n", a.c_str());
        return 2;
      }
    }
    if (cmd == "gen") return cmd_gen(model, items, out, per, shards, seed);
    if (cmd == "check") return cmd_check(model, dir, shard);
    if (cmd == "check-vocab") return cmd_check_vocab(model, vocab_path);
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eklow-grammar-test-qwen4: %s\n", e.what());
    return 1;
  }
}
