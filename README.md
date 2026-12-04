# eklow

eklow is there to be useful: a small assistant you can rely on, with the tools it needs beside it on the same card. One
`eklow-server` process runs its models on a single Intel Arc A770M (a 16 GB laptop GPU):

| | what it is for | endpoint |
|---|---|---|
| **Qwen 4 35B-A3B** | the assistant: Qwen's sparse-attention mixture of experts, with thinking, tool calls and image input, and its own MTP head for speculative decoding | `POST /v1/chat/completions` |
| **EmbeddingGemma 2** | embeddings of text and images, for retrieval | `POST /v1/embeddings` |
| **Qwen3-Reranker-0.6B** | reranking retrieved documents, as llama.cpp's server does it | `POST /v1/rerank` |
| **vega's checker** | laya's System One: yes/no checks of a draft reply before it is sent | `POST /v1/systemone` |

Text-to-speech and speech-to-text are planned for the same card.

C++20 and SYCL/ESIMD on Level Zero. There is no Python at runtime, and every kernel is eklow's own (no oneDNN, no oneMKL,
no llama.cpp). It builds with Nix. It was built by Claude (Opus 5.5 and Sonnet 5.5) with an engineering log, `DECISIONS.md`,
that records every measurement and dead end.

Qwen 4 35B-A3B replaced Inkling 2 Mini as fiona's chat model (DECISIONS 2026-12-03, "Qwen 4 35B-A3B replaces
Inkling 2 Mini"); on a sandboxed replay of real assistant turns it scored 109 of 126 on llama.cpp where Inkling scored 110. eklow
still serves Nemotron-3.5-Bolt-E4B (Gemma 4 E4B, with NVIDIA's DFlash draft and the disk prefix cache). The Inkling 2 Mini path
(model, engine, text layer, tools and kernels) was removed on 2026-12-04 (DECISIONS "Inkling 2 Mini leaves eklow" names the commit
that still has it, 75b697e), and before it the Qwen3.6-35B-A3B path (DECISIONS 2026-11-11).

## The machine

```
                 i7-12700H, 32 GB DDR4
          ┌─────────────────────────────────────────────┐
          │  CPU: Qwen 4's cold experts (8 threads),       │
          │    the K/V pool (host memory), the n-gram      │
          │    table (11.5 GB, from NVMe through the page  │
          │    cache), snapshots, tokenizer, scheduler,    │
          │    HTTP server                                 │
          │  Iris Xe iGPU: not eklow's                     │
          └──────────────┬──────────────────────────────┘
                         │ PCIe 4.0 x8
          ┌──────────────┴──────────────────────────────┐
          │ Arc A770M (DG2), 16 GB: 32 Xe-cores of XMX    │
          │   Qwen 4's dense weights and hot experts       │
          │     (9.1 GiB with the side models loaded)      │
          │   a cache of the K/V blocks QSA picks          │
          │   the vision tower, the engine's step buffers  │
          │   EmbeddingGemma 2 (0.27 GiB, projector 269)   │
          │   the reranker (794 MiB)                       │
          └──────────────────────────────────────────────┘
```

Qwen 4 35B-A3B (llama.cpp's `qwen4exp`) is 40 layers of hidden 2,048: 30 DeltaNet layers (a recurrent state, no K/V) and 10
attention layers with "Qwen Sparse Attention", which attend only to the top 512 blocks of 4 cells an indexer picks, so a
decode step reads ~20 MiB of K/V whatever the depth and the K/V can live in host memory (DECISIONS 2026-12-03). It has 256
routed experts (8 a token) and a shared one in every layer, hyper-connections around each layer's blocks and an n-gram
embedding (a table of 20B weights). Unsloth's UD-Q4_K_M (two shards) is 33 GB, so most of the experts stay on the CPU: the
busiest go on the card by a routing profile (`data/qwen4-35b-a3b-experts.json`), the CPU computes the rest in decode, and
long prefill steps copy the busiest cold ones onto the card. Two slots share one K/V pool of 300,000 positions (each up to
262,144), in int8 for K and fp16 for V.

## How well

Measured on the A770M through the server with production's arguments and side models (DECISIONS 2026-12-04: the functional
sign-off, the optimization rounds, the group fix), on a quiet fiona; cold prompts are different slices of a document, so nothing is
cached.

| Qwen 4 35B-A3B | |
|---|---|
| prefill of a cold 12-17k prompt (layer-major groups, the cold experts staged onto the card) | 1,070-1,530 tok/s (five prompts in one session: 1,072, 1,406, 1,530, 1,247, 1,438) |
| prefill, the same prompts as 4,096-row steps (`--group 4096`) | 840-960 tok/s |
| decode with the MTP draft, k = 1, house-shaped tool replies at 12-17k | 33-40 tok/s, typically 35-38 (1.8-2.0 tokens a verify) |
| a follow-up turn or a new conversation with the same system prompt | the prefix from a slot or a snapshot, 0.3-0.6 s to the first token at 12k |
| replay through the server, set 1 x 3 (8 moments) | 19 of 24 pass, every failure the model's (the functional build: 44 of 48 over set 1 x 6; llama.cpp on the 4090: 109 of 126 over all moments) |

93% of the replay's prompt tokens came from a slot or a snapshot. The numbers of the side models, measured beside Bolt
(2026-11-11, the same kernels):

| the side models | idle |
|---|---|
| rerank, 8 documents (2,214 tokens) | 97 ms |
| rerank, 24 documents (6,640 tokens) | 263 ms |
| embedding, one sentence / 1,648 tokens | 62 / 122 ms |

A side request holds the chat scheduler while it runs, so a stream pauses for about as long and then continues.

**Accuracy.**
- **Qwen 4 35B-A3B.** The host reference forward and the serving engine are checked against llama.cpp 59b71652 (CUDA, the
  4090) on fixed prompts; free-running, the engine's KL against it is the band llama.cpp's own CPU and CUDA runs span
  (DECISIONS 2026-12-03/04, "Qwen 4 Q2" and "QSA accuracy"). Its tokenizer, chat template, output parser and tool grammar
  equal llama.cpp's on every gate. The vision tower matches llama.cpp's mtmd, and the engine with an image matches it in
  KL (DECISIONS "Qwen 4 35B-A3B's vision").
- **EmbeddingGemma 2.** Cosine 0.99987-0.99995 against `google/embeddinggemma-2` (fp32) for text up to 6,989 tokens, and
  0.99958-0.99994 for images.
- **The reranker.** Within 0.0021 of llama.cpp with an f16 cache, and within 0.00036 of an fp32 run of the same weights.
- **The checker.** Within 0.0014 of laya with an fp32 reader on the replay set's 29 turns, and no flag differs at
  son-of-anton's cut-offs.

Speculative decoding is lossless in distribution. The acceptance is checked by chi-square against plain sampling on fixed
logits for 17 sampler configurations (`eklow-spec-test`) and, for Qwen 4's MTP head, through the server on 150 requests at
temperature 1 (chi-square 6.5 on 5 degrees of freedom). The engine's rollback is checked with oracle drafts (the plain run's
own tokens, cut at random places, garbage after the cut): every token comes out as plain decoding's.

## Features

- **OpenAI-compatible chat** (`eklow-server`): `/v1/chat/completions` (SSE streaming or whole), `/v1/models`, `/health`,
  and `/metrics` (Prometheus text, for llmtop).
  - Requests take `reasoning_content`, the reasoning efforts (xhigh, high, low, off), tool calls and `tool_choice`, stop
    strings, `seed`, usage with `cached_tokens`, and image_url parts.
  - With `--mtp`, the usage reports `speculation`, and `"speculative": false` decodes a request plain.
- **The text layer, ported rather than interpreted.** Qwen 4's chat template, tokenizer, streaming output parser (llama.cpp's
  PEG parser for its tool-call dialect) and tool grammar are ports of llama.cpp's own and equal to it on the gates in
  `tools/ref/qwen4/text_gates.sh`. Bolt's and Gemma 4's templates are ported the same way.
- **Tool calls that cannot be malformed.** llama.cpp's grammar sampler runs on the grammar its parser builds, from the first
  token, and inside a drafted block each row is checked against the grammar state after the tokens before it.
- **Sampling as llama-server does it**:
  - its chain: penalties, top-n-sigma, top-k, typical, top-p, min-p, XTC, temperature, mirostat 1 and 2;
  - its defaults, under the GGUF's `general.sampling.*`, under the request's fields;
  - checked candidate for candidate against llama.cpp's own samplers (`tools/sampler_test`).
- **Speculative decoding** (`--mtp`, `--mtp-k`): Qwen 4's own MTP head (in the main GGUF) drafts k tokens a step and the
  target verifies them as one chunk, accepted losslessly for every sampler feature and the tool grammar. Bolt takes a
  DFlash draft (`--draft`, `--draft-block`).
- **Experts between the card and the CPU.** The busiest experts by a routing profile live on the card; the CPU computes
  a step's cold pairs (AVX2 and AVX-VNNI, from the file's mapping, at fiona's memory bandwidth) while the card runs the
  hot ones, and long prefill steps copy the busiest cold sets onto the card.
- **Scheduling.** Continuous batching of two slots with chunked prefill (2,048 tokens), generating slots first. The slots
  share one K/V pool in host memory; the DeltaNet states cannot be cut back, so snapshots of them (8, in pinned host memory)
  let a slot go back to an earlier point of its conversation.
- **Image input** (`--mmproj`). Pictures are prepared as llama.cpp's mtmd does and encoded by the Qwen3-VL tower on the
  matrix units, up to `--image-max-tokens` (1,024) rows.
- **Embeddings** (`--embed-model`, `--embed-mmproj`). EmbeddingGemma 2 runs on its own queue and port. It takes text and
  image inputs.
- **The reranker** (`--rerank-*`). llama.cpp's `POST /v1/rerank` (also `/rerank`, `/v1/reranking`) over ggml-org's
  Qwen3-Reranker GGUF, scoring llama.cpp's P(yes). The pairs of a request are packed into passes.
- **The end-of-turn checker** (`--checker-*`). laya's System One over vega: Qwen3.5-0.8B (vega's reader) on the card with
  prompts built token for token as vegaml builds them, vega-U's engine and laya's trained policy on the CPU.
- **For Bolt:** a prefix cache on disk (`--prefix-cache`), the K/V of prompts and replies stored page by page under
  AES-256-GCM, so that a conversation whose slot went to another one is read back instead of prefilled.
- **A keep-alive on streams** (`--keepalive`, 15 s): a long tool call does not look like a dead connection.

## Building

You need an x86-64 Linux machine with Nix (flakes enabled) and an Intel Arc DG2 card.

```sh
nix build github:ewtodd/eklow          # result/bin/eklow-server and the tools, compiled ahead of time for DG2
```

For development:

```sh
nix develop -c bash -c 'cmake -S . -B build -G Ninja && ninja -C build'
```

Installed binaries use the system's Level Zero driver from `/run/opengl-driver` (on NixOS,
`hardware.graphics.extraPackages = [ pkgs.intel-compute-runtime ]`). The dev shell carries its own copy of the drivers.

The model files are flake packages too (`nix/models.nix`), fetched at pinned revisions: `qwen4-35b-a3b` (both of Unsloth's
UD-Q4_K_M shards in one directory) and `qwen4-35b-a3b-mmproj`, `qwen3-reranker`, and Bolt's files.

## Running

```sh
eklow-server --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --alias qwen4-35b-a3b --host 0.0.0.0 --port 8081 \
  --expert-profile data/qwen4-35b-a3b-experts.json --kv-pool 300000 --mmproj mmproj-F16.gguf --mtp --mtp-k 1 \
  --embed-model embeddinggemma-2-Q8_0.gguf --embed-mmproj mmproj-embeddinggemma-2-Q8_0.gguf --embed-port 8082 \
  --rerank-model qwen3-reranker-0.6b-q8_0.gguf --rerank-port 8085
```

```sh
curl http://localhost:8081/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Why is the sky blue?"}],
  "stream": true
}'
curl http://localhost:8085/v1/rerank -H 'Content-Type: application/json' -d '{
  "query": "When was the boiler serviced?", "documents": ["The boiler was serviced on 14 March.", "A cake recipe."]
}'
```

The defaults are the model's own: two slots of 65,536 positions sharing one pool, fp16 K/V, the GGUF's sampling, blocks
of 6 for the draft. The server prints what it put on the card, part by part, and the free memory left. It refuses a GGUF
of any other architecture before it touches the device. The comment at the top of `tools/server/main.cpp` explains every
flag.

## The NixOS module

The flake's module, `services.eklow`, serves named chat instances, each as the unit `eklow-<name>.service`.
- An instance's options are `model`, `alias`, `port`, `slots`, `contextSize`, `mmproj`, `imageMaxTokens`, `expertProfile`,
  `draft`, `draftBlock`, `preserveThinking` and `extraArgs`.
- The side models are shared by whichever instance runs:
  - `embedModel`, `embedMmproj`, `embedPort` and `imageTokens`;
  - `reranker.{model, port, alias, maxTokens}`;
  - `checker.{reader, vega, policy, policyFiles, port, alias, maxTokens}`.
- Instances exclude each other (one card), and `autoStart` names the one started at boot.
- `checker.policyFiles` takes a private laya policy as three root-only files (agenix's, say), which the unit copies into its
  runtime directory for its dynamic user.
- `prefixCache.{enable, keyFile, maxGiB}` keeps a Bolt instance's disk prefix cache in `/var/lib/eklow-<name>/prefix-cache`.

```nix
services.eklow = {
  enable = true;
  package = inputs.eklow.packages.${system}.default;
  instances.qwen4 = {
    model = "${inputs.eklow.packages.${system}.qwen4-35b-a3b}/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
    mmproj = inputs.eklow.packages.${system}.qwen4-35b-a3b-mmproj;
    expertProfile = "${inputs.eklow.packages.${system}.default}/share/eklow/qwen4-35b-a3b-experts.json";
    kvPool = 300000;
    mtp = 1;
    alias = "qwen4-35b-a3b";
    port = 8081;
  };
  reranker.model = inputs.eklow.packages.${system}.qwen3-reranker;
};
```

The log, on stdout (`journalctl -u eklow-<name>`), has:
- a line per chat request as it ends (prompt, cached and completion tokens, time to first token, prefill and decode rates,
  the draft's acceptance);
- a line per embedding, check and rerank request;
- every 10 s while there is traffic, the engine's rates, the slots and where a step's time goes.

`eklow-probe` measures what the card actually does: allocatable memory, copy rates, launch and host-signal latency.

## Hardware assumptions

This is not a general-purpose engine:
- One Intel Arc DG2 card, through Level Zero. The kernels are tuned for the A770M's 32 Xe-cores, 128 registers
  a thread and 64 KB of shared memory a work-group.
- For Qwen 4, host memory for its cold experts (from the file's mapping), the K/V pool, the snapshots (pinned, ~68 MB
  each) and the n-gram table (11.5 GB, read through the page cache), and CPU cores to compute the cold experts.
- Card memory is sized from the free memory the driver reports (Level Zero Sysman), because allocations succeed past what
  the card holds and the first kernels then fail.
- Nothing else may use the card beside the server. A second program on it starves the running server into
  `UR_RESULT_ERROR_OUT_OF_RESOURCES`, or slows it to a crawl, until it goes away.

## Repository

| | |
|---|---|
| `src/engine` | the serving forward passes: Qwen 4 35B-A3B's (`engine_qwen4`: hot and cold experts, QSA over the host K/V pool, snapshots, the MTP head and verify rollback) and Bolt's (`engine_gemma4`) |
| `src/kernels` | XMX matmuls for the files' formats (Q4_K, IQ4_XS, Q5_K and Q6_K experts, int8 GEMVs for decode, fp16 GEMMs for prefill), flash attention over the paged cache, long prefill attention in key segments, Qwen 4's sparse attention, DeltaNet, hyper-connections and n-gram embedding kernels, the drafts' kernels; `ref` holds the reference kernels |
| `src/cpu` | the cold experts' FFN on the host CPU |
| `src/model` | GGUF loading, Qwen 4 35B-A3B's host reference and Gemma 4 E4B's configuration and reference forward pass, the DFlash drafts, the vision towers, EmbeddingGemma 2, Qwen3-Reranker |
| `src/vega` | vega's checker: the Qwen3.5-0.8B reader, vegaml's prompt and engine, laya's policies and System One |
| `src/serve`, `src/text` | the schedulers, OpenAI layers and tool-call grammars, the sampler and lossless acceptance, the disk prefix cache; the tokenizers, the chat templates and output parsers |
| `src/rt`, `src/image` | device selection and free memory, the copy engine; image decoding and preparation |
| `tools/` | `eklow-server` (`tools/server`), the engine, kernel and draft tests and benchmarks, the reference runs and comparisons (`tools/ref`), the checker's and the reranker's tools, the server tests and benchmarks (`tools/server`, `tools/bench`) |
| `nix/` | the package, the NixOS module, the model files (`models.nix`), and llama.cpp builds as the oracle |
| `data/` | Qwen 4's routing profile |
| `DESIGN.md` | the original target and the shape of the system |
| `DECISIONS.md` | dated decisions with their measurements: why each piece is the way it is |
| `STATUS.md` | what's done and what's open |

## Third-party code and credits

eklow links [cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT) for its HTTP server and OpenSSL's libcrypto
(Apache-2.0) for the disk prefix cache's SHA-256 and AES-256-GCM, and vendors stb_image (public domain / MIT) to decode
pictures; it carries no other code from other projects.

The models' math follows llama.cpp's graphs (MIT), and llama.cpp is also the oracle (`nix/oracle*.nix` build it); the
quantized layouts are ggml's. The chat templates are ports of Qwen 4 35B-A3B's (llama.cpp's `Qwen4-35B-A3B.jinja`), Gemma 4's and Nemotron-3.5-Bolt-E4B's
`chat_template.jinja`. The tokenizers follow Hugging Face's `tokenizer.json`. The checker follows vegaml and laya; the
reranker follows llama.cpp's rank pooling.

The models' licenses are their own:
- Qwen 4 35B-A3B is Qwen's (Apache-2.0); its GGUFs are Unsloth's.
- EmbeddingGemma 2 and Gemma 4 E4B's projector are Google's (Apache-2.0).
- Qwen3.5-0.8B and Qwen3-Reranker-0.6B are Alibaba's (Apache-2.0).
- Nemotron-3.5-Bolt-E4B and its DFlash draft are NVIDIA's (OpenMDW-1.1).
- vega-U is Apache-2.0.

## License

Copyright 2026 Ethan Todd.
Licensed under the Apache License, Version 2.0 (`LICENSE`).
