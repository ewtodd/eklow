# STATUS

Live state, written as a handoff. Design and history: `DESIGN.md` (the original target) and `DECISIONS.md` (every decision
with its measurements); what eklow is and its numbers: `README.md`.

## Now (2026-12-04)

- **Qwen 4 35B-A3B is what eklow serves for fiona's chat** (the owner's decision, DECISIONS 2026-12-03, "Qwen 4 35B-A3B
  replaces Inkling 2 Mini"): llama.cpp's `qwen4exp`, unsloth's UD-Q4_K_M as it is, two slots on one K/V pool of 300,000
  positions in host memory, vision, and speculative decoding with its own MTP head. The port went Q0 (llama.cpp's ground
  truth on the 4090) to Q6 (MTP in the server); the functional sign-off through the server is DECISIONS 2026-12-04, "Qwen 4
  Q4: the functional sign-off": the private replay's set 1 x 6 passes 44 of 48 with no failed request, 93% of prompt tokens
  come from a slot or a snapshot, MTP at k = 1 accepts 89% of its drafts (1.89 tokens a verify), decode medians 27 tok/s
  through the replay's tool turns and 35 tok/s on a long reply, a cold 10-16k prefill runs 350-380 tok/s.
  - Its parts: the engine (`src/engine/engine_qwen4.*`, QSA's extras and the MTP head), the kernels for what Qwen 4 adds
    (hyper-connections, QSA, the n-gram embedding: `src/kernels/{hc,qsa,ple}.*`, each with a test), the experts' formats on
    the card and the CPU (`src/kernels/moe.*`, `src/cpu`), the text layer (llama.cpp's template, PEG parser and tool grammar
    ported and gated against it), the server path (`src/serve/*_qwen4.*`) and the Qwen3-VL tower.
  - **Three optimization branches are open** on it (qwen4/opt-prefill, opt-qsa, opt-decode); the numbers above are the
    sign-off's, before them.
  - fiona's `/etc/nixos` pins the eklow that still had Inkling (75b697e) so that a rollback stays possible; the owner moves
    it. **Inkling 2 Mini's code left eklow on branch `rm-inkling`** (DECISIONS 2026-12-04, "Inkling 2 Mini leaves eklow"): 75b697e
    is the last commit with it.
- **fiona ran Bolt in production from 2026-11-10 to 2026-11-24** (`eklow-bolt.service`): Nemotron-3.5-Bolt-E4B with
  NVIDIA's DFlash draft and Gemma 4's projector, EmbeddingGemma 2 with its projector, vega's end-of-turn checker (the
  vega-cv32 policy) and Qwen3-Reranker, in one `eklow-server` on the A770M, every cache fp16 (DECISIONS 2026-11-11, "fiona's
  milestone"). Bolt's path is still in eklow.
  - Card memory: 12.7 GiB, with 3.2 GiB free.
  - Bolt decodes at 90.8 / 87.9 / 64.6 tok/s at 8k / 32k / 60k with the draft (44.8 / 39.3 / 35.6 plain), and prefills
    at 3,549 / 2,920 / 2,273 tok/s.
  - Side requests take 70-430 ms while Bolt streams.
- **The Qwen3.6 chat path was removed** (branch `cleanup/qwen-chat`, DECISIONS 2026-11-11, "the Qwen3.6 chat path leaves
  eklow"; the owner's decision). `main` at 32152a6 is the last commit with it. The Qwen3.6-35B-A3B GGUFs stay on Hugging
  Face (`ethanwtodd/Qwen3.6-35B-A3B-Q4_K-Q8_0-GGUF` and the finetunes').
- **Sampling is llama.cpp's** (DECISIONS 2026-11-11): its chain, defaults, GGUF keys and request fields, bit for bit
  against the pinned libllama on fixed logits. The owner accepts that a token at min-p's edge can be kept in one batch shape
  and dropped in another (int8 activations).
- **`preserve_thinking` is on for Bolt** (the owner's decision). The turn after a tool loop prefills 0.1-2.5k tokens instead
  of the whole loop, and the 64K window fills 1.2-1.7x faster.
- **`GET /metrics`** (DECISIONS 2026-11-11), for llmtop, on every chat model's server.
- **Branch `serve/disk-prefix-cache`** (DECISIONS 2026-11-22): the disk prefix cache for Bolt, prefill-only requests
  (`max_tokens` 0), and the fix of the rings' rewind. Checked on the card on 2026-11-22.
  - **The rewind bug is in production (main) for Bolt and the fix removes it.** A slot that changed conversation past a
    shared stretch kept stale sliding K/V: 54 of 64 top-1 and mean KL 0.59 against a fresh prefill. Through the server, main
    answered 2 of 3 such turns wrongly; the fix matches a fresh slot exactly.
  - **A restore is bit for bit** a rewind in place. It brings back 149k positions a second from the disk cold (250k warm).
    A 20k conversation's turn after its slot went elsewhere gives its first token in 0.55 s instead of 4.5-6 s, with the
    same greedy text. That holds after a restart too.
  - The draft's rings are not stored (a restore prefills ~1k positions again, ~0.45 s of the 0.55); not worth it yet.

## Open, in order

1. **Qwen 4's optimization** (the three branches above), then the full replay (all moments x 6) on the optimized build, and
   the owner's deploy of the nix packaging (`nix/models.nix`, the module's `kvPool` and `mtp` options).
2. **The GPU regression of `cleanup/qwen-chat` for Bolt** in a pause of the service (fiona `~/bolt-ref/regress.sh`, ~15
   minutes): the kernel tests, the draft's lattices and the embeddings against main's build, the checker's golden states and
   its 29 turns, the reranker against llama.cpp f16, `serve_test.py basic` and decode at 8k.
3. **`serve/disk-prefix-cache` to main and fiona.**
   - The rewind fix (`cc69ee4`) can go first, alone.
   - For the cache, fiona needs a key (an agenix secret for `services.eklow.prefixCache.keyFile`).
   - Open: the draft's acceptance after a restore on a longer answer (the card run's was 10 tokens), and the queue in the
     periodic line under real traffic (the writer fell behind once during a cold 30k prefill; nothing was lost).
4. **`serve_test.py basic`'s stream and seed checks** fail on main's build with the draft (pre-existing): the checks expect
   token-identical output across step shapes, which int8 rounding does not give.
5. **Text-to-speech and speech-to-text** on the same card (planned).
6. **The checker's cut-offs** sit where its fitted features put them. Offtopic's cut-off lies inside the mass of its
   answers, so any implementation flips some of its flags (DECISIONS "vega's checker").
7. **fp16 activations** for the small-batch matmuls, only if the min-p edge turns out to matter.
8. **Leftovers of Inkling inside Qwen 4's files** (left because three branches edit them): NVFP4 and SITU in
   `src/kernels/moe.*` and `src/cpu/{nvfp4,qgemv,expert}.*`, `moe::rebase`, and the non-plain DFlash 2 draft's Inkling forms
   (`tok_norm`, `softcap_post`, `target_ids` in `src/model/dflash2*`). They go once those branches merge.

## Where things are

- Source of truth: `github.com/ewtodd/eklow`. Work happens on topic branches, merged into `main`.
- Toolchain: the fleet's nixpkgs (c3f15ff4): intel-llvm 7.1.1, level-zero 1.32.0, intel-compute-runtime 26.31. The oracle is
  llama.cpp at `ea0c4c2c` (`flake.nix`; Qwen 4's is 59b71652, `nix/oracle-qwen4.nix`); the model files are flake packages
  (`nix/models.nix`).
- fiona: the A770M on PCIe 4.0 x8, Iris Xe (titles, llama.cpp), i7-12700H, 30 GB of RAM. Its eklow service is production
  whenever it runs: no server or GPU test may run on the card while any `eklow*` unit is active. `gpu.lock` does not cover
  the service.
- The private replay set (real chats, graded points, the checker's 29 turns) stays on e-workstation and fiona, never in
  the repository.

## How to work on it

- Build anywhere with Nix (`nix develop path:. -c bash -c 'cmake -S . -B build -G Ninja && ninja -C build'`). The host-only
  tests run there: `eklow-spec-test`, `eklow-sampler-test`, `eklow-metrics-test`, `eklow-keepalive-test`,
  `eklow-grammar-test-gemma4 --model BOLT.gguf`, `eklow-grammar-test-qwen4`, and `tools/dflash_test/host-build.sh` (the draft's
  reference forward on the CPU).
- Run on fiona: rsync the tree without `.git` and `build`, build there, and use the card only in a pause of the service,
  under `flock ~/eklow-perf/gpu.lock`.
- Gates:
  - Qwen 4's: `eklow-moe-qwen4-test --gguf FIRST_SHARD` (the experts' formats on the card and, with `--hot`, the CPU's),
    `eklow-qsa-test`, `eklow-qsa-mrope-test`, `eklow-hc-test`, `eklow-ple-test`, `eklow-engine-run-qwen4` and
    `eklow-engine-q3-qwen4` against Q0's dumps (`tools/ref/qwen4/q0.sh`), `tools/ref/qwen4/text_gates.sh` (tokenizer, template,
    parser and grammar against llama.cpp), and `tools/server/serve_test_qwen4.py` against a running server;
  - Bolt's: the engine against transformers (`eklow-engine-run-gemma4`, `tools/ref/bolt_hf_ref.py`, `kl_positions.py`:
    top-1 >= 250/256 and mean KL <= 2e-3 over a long prompt's last 256 positions, <= 5e-3 over decoded ones);
  - `eklow-attn-test`, `eklow-qfmt-test --check`, `eklow-dflash-test dump` against the previous build;
  - `tools/server/serve_test.py basic` (Bolt);
  - the template and parser against Hugging Face (`tools/ref/gemma4_chat_compare.py`, `gemma4_parse_compare.py`);
  - the side models' own gates: `eklow-vega check`, `tools/rerank/rerank_compare.py gate`, `tools/bench/embed_bench.py`.
