# DECISIONS

Dated decisions with the evidence behind them. Newest last.

## 2026-10-24 — a custom engine for the A770M

On fiona, llama.cpp's Vulkan backend gives Gemma 4 12B about 100-250 tok/s of prefill and ~22
tok/s of decode, and cannot finish a prompt past ~12k tokens (next entry). son-of-anton's first
reply took about two minutes on a cold cache. The owner chose a from-scratch engine in unholy's
style (DESIGN.md) over tuning llama.cpp: C++20 + SYCL on Level Zero, own XMX kernels, weights from
Google's QAT Q4_0 GGUFs, the 12B first, then the 26B A4B, keeping whichever wins the son-of-anton
tool-call eval. Prefill matters more than decode (>= 20 tok/s is enough). Name: eklow, for Eklow
Labs (Silicon Valley, season 5), where fiona came from.

## 2026-10-24 — the driver: xe, and why llama.cpp fails on long prompts

The A770M runs on xe (`i915.force_probe=!5690 xe.force_probe=5690`; the Iris Xe stays on i915).
xe kills any GPU job over 5 s (sysfs `job_timeout_ms`, capped at 10 s by
`CONFIG_DRM_XE_JOB_TIMEOUT_MAX`; no module parameter). llama.cpp Vulkan submits a whole prompt
chunk's graph as one job, so prompts past ~12k tokens are killed. Under i915 the same jobs ran
past its 10 s fence timeout and llama.cpp silently served `<unused49>` garbage. The owner chose
not to patch kernel timeouts before eklow; eklow keeps every submission short instead.

Level Zero under xe, checked with the fleet's nixpkgs (c3f15ff4: intel-llvm 7.1.1, level-zero
1.32.0, compute-runtime 26.31.39395.13, IGC 2.40.13): Level Zero and OpenCL see both GPUs; JIT and
AOT (`-fsycl-targets=intel_gpu_dg2_g10`) kernels run; single Level Zero kernels of 12-30 s complete
without an xe job timeout (not tried while another process used the GPU). Free-memory queries
need `UR_L0_ENABLE_ZESINIT_DEFAULT=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=0`; Sysman's environment
path fails under xe.

## 2026-10-24 — M0 in son-of-anton: the prompt diet stays, the off-the-shelf checker does not

The prompt diet (son-of-anton 85300ef3) cut the prefix before the user's message from 15,342 to
10,425 tokens with no loss on the Gemma probe (149 vs 155 calls, 11 vs 14 errors).

A tool-call checker was evaluated on 1,082 hand-labelled steps from Gemma Signal probes plus 201
synthetic mistakes. Generic and `<|"|>`. The sampler drops them before anything else (from the tool grammar's allowed set too), so the model
takes its next choice instead. llama.cpp samples them and its parser copes as it can. `eklow-grammar-test` checks that
in each state the banned set is exactly what the parser refuses (96 of 96 state and token pairs).

The sampler took 1.2-1.8 ms a token (on the host, between two decode steps of ~27 ms): every one of the 262,144
candidates went into an array for `nth_element`. Dropping the bans from that array cost another 0.33 ms, as did
setting them to -inf (`nth_element`'s pivots on that data). Top-k now keeps the k best in a heap during one pass over
the logits, skipping the bans by comparing each id with the next one: 0.21 ms with or without bans, and the same
picks as before (900 of 900 against main's sampler over greedy, top-k 64 and none, top-p, min-p and penalties, ties
included).is this step ok" questions ranked a real bad call above a good one
69-76% of the time (AUROC) for Gemma 12B as a judge, decider-2b/4b and StartLux 4B. Targeted
questions (repeat, progress, valid arguments; claims an action it did not take, gives up while a
tool could help, unsupported facts) on Bespoke-Nimble-9B-v3, combined by a fitted logistic model,
reached 0.81 for calls and 0.86 for final replies, held out by scenario. Wired into son-of-anton
as advisory notes plus one re-prompt per turn (branch `step-checker`, 664274f2), a 54-run A/B gave
35/36 scored scenarios against 34/36 without it, within noise, for 18% more model calls and 11%
more wall time; it also pushed an honest "I can't book a table" into a pointless search. Parked.

So M5's checker is a model fine-tuned on son-of-anton's own labelled steps, not an off-the-shelf
decision model. The labelled set and the bake-off code are in `~/Software/eklow-data/checker-2026-10-24`
on e-desktop (not in this repo: the items carry snippets of scraped web pages).

## 2026-10-24 — toolchain and layout

- nixpkgs `intel-llvm.stdenv` (its wrapped clang) builds everything; the flake pins the fleet's
  nixpkgs so host and engine agree on the driver stack.
- AOT device code goes through `ocloc`, which dlopens `libigc.so.2` by soname; the build puts
  intel-graphics-compiler on `LD_LIBRARY_PATH` (nix/package.nix).
- fiona's system config carries intel-compute-runtime (`/etc/nixos` ee3be49b). nixpkgs'
  `libze_loader.so.1` has no runpath and dlopens the driver itself, so a runpath on eklow's
  binaries would not reach it; the package wraps them with `/run/opengl-driver/lib` on
  `LD_LIBRARY_PATH`. Checked on fiona: the store-built probe runs with no dev shell. The dev shell
  carries its own copy of the drivers, so it works on any host.
- Same working method as unholy: this repo is the source of truth; fiona builds an rsync of it
  without `.git` in `~/eklow`.

## 2026-10-24 — the GGUF loader

`src/model/gguf.cpp` maps the file read-only and checks everything it reads against the bytes
left: counts before allocating, alignment, tensor bounds and overlaps, known types, row lengths
against block sizes, size overflow. On `gemma-4-12b-it-qat-q4_0.gguf` (sha256 93567e57...)
`tools/ref/gguf_compare.py` finds all 50 metadata keys and 667 tensors identical to the gguf Python
package: Q4_0 everywhere except the Q6_K token embedding (0.77 GiB), F32 norms and scales.

## 2026-10-24 — the probe: what the A770M offers

`eklow-probe`, record in `docs/probe/fiona-2026-10-24.json` (Gemma's server stopped, the
embeddings server running on the card):

| | measured |
|---|---|
| device memory | 15.11 GiB reported; 15.00 GiB allocated in 256 MiB chunks, written and read back |
| host <-> card, pinned | 11.76 GB/s up, 11.33 GB/s down (PCIe Gen4 x8; ~74% of the link) |
| host <-> card, pageable | 10.5 GB/s up, 6.4 GB/s down |
| kernel launch | 5.4 µs submit+wait, 3.3 µs per kernel back to back, 1.15 µs on the device |
| host flag -> running kernel -> host | 3.9 µs median (atomic load), 2.9 µs (uncached load) |

The host-signal row has a rule attached: memory from `sycl::malloc_host` is never seen by a running
kernel under xe, whatever the load (300 of 300 samples lost with atomic loads; 100 of 100 with an
added system fence, and with an uncached load hint). Memory from `zeMemAllocHost` with
`ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED` works. Any host-to-GPU signal (the 26B's cold-expert
handshakes) must use the Level Zero allocation.

Two probe bugs on the way: an integrated GPU reports the host's RAM as device memory, so the first
version picked the Iris Xe and its allocation test ran fiona out of memory (the OOM killer took the
little-titles server, which restarted, and the fiona user manager). The probe now considers only
Level Zero GPUs, never runs the allocation test on an integrated one, caps it at the reported
size, and stops if the host's available memory falls by more than 512 MiB.

## 2026-10-24 — XMX: int8 activations times the GGUF's own 4-bit weights

`eklow-xmx-bench`, record in `docs/bench/xmx-fiona-2026-10-24.json` (register-resident loops, no
memory traffic, except the last row):

| inner loop | measured |
|---|---|
| fp16 / bf16 `dpas` | 98.8 TFLOPS |
| s8 `dpas` | 197.6 TOPS |
| s8 activations x s4 weights | 197.6 TOPS |
| s4 `dpas` | 395.3 TOPS |
| s8 x s4 plus the Q4_0 block scales after each K=32 `dpas` | 222.8 TOPS |
| Q4_0 unpacked to fp16 in registers, then fp16 `dpas` | 26.6 TFLOPS |
| VRAM read (block loads) | 399 GB/s |

The rates stand in exact 1:2:4 ratios and match 128 fp16 FLOP per clock per EU at about 1.5 GHz
sustained; the driver reports a 2050 MHz maximum, the A770M's rated boost is 1650 MHz.

Layouts, each checked against a CPU reference: the B (weight) operand of fp16 `dpas` packs pairs of
consecutive k per column, s8 groups of 4. With s8 activations and s4 weights, B packs groups of 8
consecutive k per column (one dword), not 4; groups of 4 give wrong sums.

Decision: prefill GEMMs quantize activations to int8 per 32-element block, as llama.cpp's MMQ path
does, and feed the Q4_0 nibbles to `dpas` as s4 (q - 8 is the nibble with bit 3 flipped), applying
the weight and activation block scales after each K=32 `dpas`. The scale work hides under the XMX
pipe; unpacking to fp16 is 8x slower. fp16/bf16 `dpas` stays for attention.

What it means for the targets: the 12B's weight GEMMs cost about 22 GFLOP per token, ~4,500 tok/s
at half the int8 rate, so the 1500 tok/s prefill target at 16k leaves room for attention. Decode
reads ~6.5 GB per token: 399 GB/s caps one stream near 60 tok/s.

Measurement notes: the first runs used 11-29 ms kernels and came out 25-50% low because the clock
was still ramping; each kernel now runs once untimed and is timed best of three at ~90 ms. A
`memset` of 0x01 had also made the fp16 inputs denormal.

## 2026-10-24 — the oracle: llama.cpp's CPU backend, and its noise floor

`eklow-oracle` (tools/ref/oracle) links the llama.cpp fiona serves (the fleet's ea0c4c2c), built
for AVX2, and runs one CPU forward pass over a prompt with an fp32 KV cache and no flash
attention, dumping any graph tensor by name prefix plus the logits of every position.

Two llama.cpp backends on the same GGUF set the scale for "correct": on a 25-token Gemma 4 chat
prompt the CPU and CUDA builds agree on the top-1 token at 24 of 25 positions, mean KL 4.7e-3
(max 3.9e-2); per-layer outputs drift from 2% relative L2 at layer 0 to 18% at layer 47, with
cosine never below 0.98. eklow against the oracle should land in that band.

A false alarm on the way: on the raw text "The capital of France is", both backends predict
digits ("011111111111"). That is the instruction-tuned model off its chat format, not a bug; with
the chat format both put probability 1.0 on "The". Checks use chat-formatted prompts.

## 2026-10-24 — the tokenizer follows Hugging Face, not llama.cpp

Google's `tokenizer.json` for Gemma 4 (in e-desktop's Hugging Face cache with the bf16 weights)
defines: the 24 added tokens split out first; spaces replaced by U+2581; a pre-tokenizer that
splits on spaces, of which none remain, so each stretch between added tokens is one BPE word; BPE
with byte fallback, lowest merge rank first and leftmost first among equal ranks. llama.cpp also
splits on newlines before merging; eklow does not. The GGUF holds everything needed: its 17
control and 7 user-defined tokens are exactly the 24 added tokens, and its 256 byte tokens the
fallback.

`tools/ref/tok_compare.py` runs Hugging Face's `tokenizers` on `tokenizer.json` against
`eklow-tok`: hand-written edge cases (whitespace runs, CRLF, every script at hand, emoji with ZWJ
and modifiers, combining marks, control characters, partial and adjacent special tokens), the same
wrapped in the chat template, 20,000 random strings over a mixed alphabet, and five real files
whole and line by line. 27,607 strings, 1.34M tokens: no difference in encoding or decoding.
Reversing the tie-break among equal ranks gives 9 differences in 3,142 strings, so the comparison
catches the rule that matters. Encoding runs at 1.5M tokens/s on one core; loading takes 0.10 s.

## 2026-10-24 — the chat template is ported, not interpreted

The plan was the official Jinja template through an embedded interpreter, most likely llama.cpp's
own engine (common/jinja, ~6,500 lines, MIT). Its record on Gemma 4 argued against it:

- #21547 (open since April): Gemma 4 requests with tools fail with "NotImplemented: map:
  filter-mapping not implemented", the `map` filter this template uses.
- #28249 (open): the engine can mark request text so it cannot become special tokens, but
  llama.cpp never wired it up; #24382 showed `A<|turn>B` in a user message tokenized as a real
  turn boundary.
- #30834 (open): deeply nested JSON in a request overflows the stack in the engine's value layer
  and kills the server; #29706: nested `range` loops ran 2^N iterations.
- The engine is from January 2026 (b7756) and still taking fixes in features this template uses
  (`select`/`selectattr`, #31059, after the pinned revision).

The tool-call bugs reported against Gemma 4 (#21384, #22786, #21660, #29089) were in llama.cpp's
output parser and grammar, which eklow replaces either way.

eklow serves one model family, as unholy serves one model; unholy ported DeepSeek's Python encoder
rather than embedding Python. So `src/text/chat_gemma4.cpp` ports Google's template (390 lines,
"published 2026-07-09"; the GGUF's copy is byte-identical to the Hugging Face repo's) statement by
statement, with the Jinja2 and Python semantics it depends on: `{{ x }}` is Python's `str()` (float
repr, list and dict repr for list-typed schemas through `| upper`), `dictsort` is case-insensitive
and stable, `trim` strips Python's Unicode whitespace, Undefined differs from None (`x['k']` versus
`x.get('k')`; Undefined iterates as empty and is a "sequence"), tool-response names resolve with
`None == None`. Case mapping covers Latin, Greek and Cyrillic; JSON numbers keep Python's int/float
distinction. JSON nesting is capped at 128 levels.

`tools/ref/chat_compare.py` renders with transformers 5.17 `apply_chat_template` (Jinja2 3.1.6)
and with `eklow-chat`: 264 hand-written combinations of each branch (system/developer, tools,
tool calls and responses, legacy `tool_responses`, thinking channels, reasoning fields, images,
continued assistant turns; generation prompt, `enable_thinking`, `preserve_thinking`), 4 inputs
both must reject, son-of-anton's real requests (the dieted and pre-diet prompts with their full tool
schemas) and probe transcripts, and 20,000 random conversations with random tool schemas and
argument values. 20,416 cases: identical text on every one that renders, both reject the 4.
Making `dictsort` case-sensitive gives 568 differences in 2,268 cases.

The render comes back in parts, template text and request text. Tokenization finds special tokens
only in template text and runs BPE over everything between them, so it equals Hugging Face's
tokenization of the joined prompt whenever no request text spells a special token; checked on
3.82M tokens against an independent reference built on Hugging Face's tokenizer. `A<|turn>B` now
tokenizes as A, <, |, turn, >, B. A GGUF whose `tokenizer.chat_template` is not this template
(FNV-1a fingerprint) is refused rather than rendered wrong; a new Google template means a new port
and a new comparison run.

## 2026-10-24 — the reference forward pass matches the oracle within its noise floor

`src/kernels/ref.cpp` holds plain SYCL reference kernels (fp32 activations and accumulation,
Q4_0 and Q6_K dequantized as ggml stores them, RoPE angles computed on the host in double since the
A770M has no fp64, every launch split well under xe's 5 s timeout) and `src/model/gemma4.cpp` the
12B's forward pass, following llama.cpp's gemma4 graph: embeddings times sqrt(3840); q/k norms with
weights, v norm without; V is K's projection, before K's norm, on the global layers; attention scale
1; NeoX RoPE, base 1e4 on sliding layers and 1e6 divided by `rope_freqs` on global ones; sliding
layers see the last 1024 positions; GeGLU with tanh gelu; post-attention and post-FFN norms;
`layer_output_scale`; tied Q6_K head with a 30 softcap. `eklow-ref-run` dumps in the oracle's format.

| | eklow reference vs CPU oracle | CUDA llama.cpp vs CPU oracle |
|---|---|---|
| 25-token chat prompt: layer outputs, relative L2 | 0.7-2.6% (cosine >= 0.9997) | 2-18% |
| 25-token chat prompt: top-1, mean KL | 25/25, 3.9e-3 | 24/25, 4.7e-3 |
| 2,616 tokens (DESIGN.md as a user turn): layer 35 / 46 | 10.8% / 8.8% | 9.8% / 8.5% |
| 2,616 tokens: top-1 over the last 32, mean KL | 31/32, 1.9e-2 | 30/32, 1.75e-2 |

The first matmul already differs by 0.4%, which is the oracle quantizing activations to Q8_0 for
Q4_0 matmuls where the reference stays in fp32. On the long prompt the error grows with depth and
with position for eklow and for CUDA alike, with no step at position 1024, so the sliding window and
long-range RoPE are right; the drift is the quantized model's own sensitivity, which two llama.cpp
backends show against each other. The reference runs 25 tokens in 12 s and 2,616 in 135 s on the
A770M; speed is M4's job.

## 2026-10-24 — the output parser reads tokens, not text

Gemma 4 writes `<|channel>thought\n...<channel|>`, then `<|tool_call>call:NAME{ARGS}<tool_call|>`
calls, then content, ending at `<turn|>`, `<eos>` or `<|tool_response>`. ARGS is the template's
format_argument with bare keys and strings between `<|"|>` tokens. llama.cpp parses the decoded
text and has broken on strings holding braces or commas (#21384, #29655); `src/text/output_parser.cpp`
works on token ids, where `<|"|>` is one special token, so string contents never confuse it. Text is
released only as whole UTF-8 characters; the template's newline before `<channel|>` is held back
until the next token shows whether the channel closes. Keys holding `:` or `,` cannot be recovered
(the template does not escape keys).

`tools/ref/parse_compare.py` renders random assistant turns after a user turn with the verified
template port, tokenizes them, feeds the generated part to `eklow-parse` one token at a time, and
compares: 2 x 20,000 turns (reasoning, 1-3 tool calls with nested arguments of every JSON kind,
content) recovered exactly. Keeping the template's trailing newline in the reasoning shows up as
974 differences in 2,000.

## 2026-10-24 — the first XMX matmuls, and what limits them

`src/kernels/xmx.cpp`: Q4_0 weights are repacked at load into dpas tiles (8 columns x 32 K, 128
bytes, signed nibbles in groups of 8 along K, K-block-major so that threads working on the same K
step read adjacent memory) with fp16 scales; activations are quantized to int8 per 32-block by
eklow's own kernel straight into 8-row tiles with fp32 scales. `eklow-kernel-test` runs real
layer weights: every sampled output matches a CPU emulation of the quantized arithmetic to ~1e-6.

- One register file only: the 256-register mode (`grf_size<256>`) is ignored on DG2 (IGC dump:
  `numGRF=128`), so 16 x 32 output tiles are the largest that fit without spilling; 32 x 32 spills
  3.3 KB and runs at 15 TOPS.
- Decode (1-8 rows), a K-split GEMV: 110-240 GB/s of weights (ffn_down 243 GB/s), against 399 the
  card reads. Interleaving the weight tiles K-block-major gained 10-20%.
- 16-256 rows, a column-group kernel (each thread applies one weight tile to up to 64 rows): ~11
  TOPS; the tile GEMM was ten times slower there, rereading weight tiles for every 16 rows.
- 2048 rows, the 16 x 32 tile GEMM: 28-53 TOPS. Enough for the weight GEMMs to run at ~1,200-2,000
  tok/s, short of the 1,500 tok/s prefill target with attention on top; the fix is the standard one,
  work-group tiles staged through shared local memory, in M4.

## 2026-10-24 — the serving forward pass

`src/engine/engine.cpp` runs the 12B over a step: a list of chunks, each a prefill run or one decode
token of one of the engine's slots, continuing where that slot left off. Q4_0 matrices go through
the XMX kernels; everything else is a batched kernel in `src/kernels/fast.cpp` (embedding, RMS norm,
NeoX RoPE from a position array with fp32 angles as llama.cpp and Hugging Face compute them, GELU,
residuals, softcap) or the attention kernels.

- KV cache: fp16 in 256-position pages. Global layers take pages from a pool through per-slot page
  tables. Sliding layers keep a ring per slot of window + max_chunk positions (2,048 by default),
  so a step writes its chunk's K/V before attending and every key comes from the cache; the
  alternative, reading the chunk's own keys from the step's buffers, made the kernel branch per key.
- The output head (the tied Q6_K embedding, 806 MB) is split at load into aligned arrays of low
  nibbles, high bits, scales and super-block scales: the same bits and values, but a lane's loads
  are aligned and contiguous. The first version, a thread per 256-weight block over the raw 210-byte
  blocks, took 69 ms of a 124 ms decode step; the split layout takes 3.4 ms.
- Logits only for the rows asked for (the last token of a prefill chunk, each decode token).

Against the llama.cpp oracle on the 2,616-token prompt (the CPU-vs-CUDA floor: top-1 30/32, mean KL
1.75e-2): one chunk 30/32, 1.49e-2; 512-token chunks 31/32, 1.40e-2; 1,000-token chunks then 32
decode steps 31/32, 1.30e-2; with a second slot running the same prompt a step behind, 30-31/32 and
0.99-2.43e-2 for the two slots. On the 25-token chat prompt 24/25, 4.9e-3. Runs that differ only in
how the work was batched differ from each other by about as much as from the oracle: an int8
activation that rounds the other way after a last-bit difference perturbs the next layer, and 48
layers amplify it. One sequence prefilled in 900- and 1,000-token chunks gives bit-identical logits
(the GEMM is independent of the chunk), so the spread comes only from different kernels (GEMV for 1
or 2 decode rows, K-splits that depend on the batch's rows).

The GEMM chose its K-split and its row tiles from the activation buffer's allocated rows, not the
rows of the call: every prefill chunk was computed at the engine's full batch. Fixed in
`xmx::quantize`, which now records the padded rows of each call.

## 2026-10-24 — attention on the matrix units, and what a DG2 thread waits on

`src/kernels/attention.cpp`. The cache stores K and V as fp16 dpas operands (K: 8 positions x 16
dims, V: 16 positions x 8 dims, VNNI), each a contiguous 256-byte tile. Query rows are (token, head)
pairs sharing a K/V head, 8 to a tile; a work-group of head_dim/64 threads takes a tile, each
thread a 64-dimension slice of Q and of the output (DG2 has 128 registers of 32 bytes per thread,
so an 8 x 256 fp32 output does not fit one thread). Per 16 keys: partial Q.K^T on each slice,
summed through shared local memory, the online softmax by one thread per row, P.V on each slice.
Long key ranges split across work-groups and merge (flash-decoding). `eklow-attn-test` drives it as
the engine does (two slots, chunked prefill then decode, ring and page table) against
`ref::attention`: relative L2 1.0e-4 (sliding) and 3.5e-4 (global).

What the A770M made of it, from IGC's ISA dumps and a copy of the block loop with parts switched
off (`eklow-attn-test`, and a scratch micro-benchmark):

- Integer division by a runtime value is a library call on DG2, and 64-bit `/` and `%` in the
  kernel's index math (`__vc_builtin_sdiv_i64`, `srem_i64`) cost more than the attention itself:
  decode with one or two key blocks took 100-217 us. In 32 bits, with the query group size a
  template parameter, 35 us.
- Loads are the cost. Each 256-byte operand load is waited on before its dpas: ~375 ns per load
  from VRAM, ~125 ns from cache, so a 16-key block takes a thread ~7 us when its tiles come from
  memory, 0.9 us with them in registers (41-85 TFLOPS of dpas with no loads). Loading a block's
  tiles up front spills; L1 cache hints and prefetching the next block changed nothing measurable.
  Barriers and the softmax are minor (0.4 us per exchange).
- A dependent chain of dpas runs at ~230 ns per dpas: accumulators need independent chains.
- So decode wants many short splits, and their merging costs: at least 4 blocks per split, at
  most 32 splits beyond that, measured best.

Now (docs/bench/attn-fiona-2026-10-24.json): decode 92 us per sliding layer, 84 / 148 / 314 us per
global layer at 1k / 4k / 16k; prefill of a 1,024-token chunk 6.1 TFLOPS (sliding), 7.2-8.9 TFLOPS
(global). The engine (docs/bench/engine-fiona-2026-10-24.json): prefill 1,141 / 1,057 / 867 tok/s
over 1k / 4k / 16k prompts; decode 22.2 / 20.8 / 19.4 tok/s at 0 / 4k / 16k. At 16k, attention is
35% of prefill and the weight GEMMs at ~33 TOPS most of the rest. The next attention step is the
standard one: a work-group stages each K/V block through shared local memory with double buffering,
so several query tiles share one load and the next block's loads overlap this block's dpas.

## 2026-10-24 — fp16 GEMM

Taking the int8 GEMM apart the same way as attention (a copy with parts switched off): with every
load removed it still ran at 28-46 TOPS, and 67 with the per-block scaling removed too. Each s8 x s4
dpas is one Q4_0 block, and its 64 int32 results need converting and scaling by an activation and a
weight scale, about as much vector work as the dpas is matrix work; the vector side is the limit.

Prefill (more than 32 rows) now multiplies fp16 activations by weights dequantized to fp16 in
shared local memory: each Q4_0 block's tiles once per work-group of 16 x 4 threads (256 rows x 128
columns), the dpas accumulating in fp32 over all of K, so the scaling cost is per weight per
work-group instead of per output per block. Global loads for block b+1 go out before block b's dpas.
In isolation 48-52 TFLOPS on all four of the 12B's shapes (no loads, no barrier: 95). The products
are also closer to fp32: 2e-4 relative against the reference, against 1e-2 for int8 activations.
Gemma's matmul inputs stay well inside fp16 (largest 2,488, on the chat prompt's first FFN; 1,573
on the 2,616-token prompt). Decode stays on int8, where the weights' bytes are the cost.

## 2026-10-24 — prefill attention: shared K/V blocks, and where it stands

The target is the rate at 16k depth (DESIGN: ~25 GFLOP a token counting attention at 16k), which
`eklow-engine-bench --depth` now measures: a sequence filled to the depth untimed, then two chunks
timed. A 16k prompt from empty averages 8k of depth and flatters the number.

Prefill attention now runs a work-group per group of query tiles of one chunk and K/V head, 12
tiles (head 256) or 6 (head 512) with 16 loader threads: 64 threads, each 16-key K/V block staged
once in shared local memory. The sizes come from two measurements: an Xe-core holds 128 thread
slots, and gives shared local memory out in power-of-two sizes from 128 KB (a 33-64 KB work-group
lets two fit, 32 KB four), so 64 threads under 64 KB fill a core twice. Loaders and compute
threads run separate loops with the same barriers (one loop kept both register sets live and
spilled). 10.4 TFLOPS on sliding layers and 10.9 on global (from 6.1 and 7-9).

Timing the compute threads' phases with rdtsc: Q.K^T about a quarter of a block, P.V a fifth, and
each of the score exchange's two barriers about a sixth, waiting. The remedies that suggest
themselves do not fit head 512's shared memory: a double-buffered score exchange (one barrier a
block) or 32-key blocks would need 80-112 KB. Q kept in registers spilled 3 KB, skipping the output
rescale when no maximum moved spilled 1.7 KB; both ran slower.

At 16k depth the engine prefills 962 tok/s (2,048 tokens in 2.13 s): global attention 0.88 s at
~10.6 TFLOPS, the weight GEMMs 0.96 s at ~46.5 TOPS. 1,500 tok/s needs both: global attention near
20 TFLOPS and the GEMMs near 60.

## 2026-10-25 — the server, against what son-of-anton sends

`eklow-server` (tools/server, src/serve): /v1/chat/completions renders the request with the
template port, samples on the host and parses the output token by token; a scheduler thread runs
continuous batching over the slots (one decode token per generating sequence, then prefill chunks)
and gives a new request the free slot whose cached tokens share the longest prefix with its prompt.

The compatibility surface comes from a read of son-of-anton's client, not from OpenAI's spec:
- thinking is on unless the request says otherwise (reasoning_effort "none", think or
  chat_template_kwargs.enable_thinking false); llama.cpp's server thinks by default too (231 of
  239 baseline probe calls carried reasoning), and the agent's main turns send no reasoning field;
- reasoning goes in delta.reasoning_content, tool calls as indexed deltas, usage in a final chunk
  with empty choices and prompt_tokens_details.cached_tokens;
- an over-long prompt fails as llama.cpp's 400 exceed_context_size_error with n_prompt_tokens and
  n_ctx (the client matches the wording and compacts), while a max_tokens past the window is
  capped (the agent asks for 65,536 on a 64k window);
- image parts are refused with "image_url is not supported" / "does not support image input", which
  the client takes as "strip images for this session";
- /v1/models lists context_length first: the client takes the first context key it finds in an
  entry, which on llama.cpp's listing is n_ctx_train.

EmbeddingGemma 2 (llama.cpp's gemma-embedding2 graph: bidirectional attention, a symmetric
sliding window of 512 positions either side, gated per-layer inputs, a 768-wide projection, mean
pooling, L2 norm) runs on the reference kernels on its own queue; the house's llama.cpp embedding
server on fiona gives the same vectors to cosine 0.9996-0.99995.

## 2026-10-25 — int8 for the global layers' cache, and constrained tool calls

2 x 262k does not fit in fp16: the eight global layers' K/V would be 8.6 GB beside 6.5 GB of
weights and 1.3 GB of sliding rings. `--kv-int8` keeps them as int8 in the places the fp16 tiles
use, with an fp16 scale per position and 16 dimensions (2 x 262k: ~4.8 GB). Against fp16 on the
2,616-token prompt with decode the logits differ by mean KL 6.5e-3, under the oracle's noise floor
(1.75e-2). A single scale per position over all 512 dimensions would let decode skip the
per-element multiply (the K scale factors out of each score, the V scale into each probability)
but cost KL 2.1e-2 against fp16: K and V have outlier dimensions. Decode is slower with int8 (470
against 320 us a global layer at 16k; threads wait on loads, not bytes, and the conversion adds to
the chain), so fp16 stays the default and int8 is for contexts fp16 cannot hold. Prefill is
unchanged: its loader threads dequantize each block into shared memory.

Tool calls are constrained. Inside <|tool_call>...<tool_call|> the scheduler samples only tokens the
tool-call grammar allows (src/serve/tool_grammar.cpp): a pushdown automaton over the syntax the
output parser accepts, with the name limited to the request's tools and nothing but <tool_call|>
ending a call. A token is allowed if its bytes run through the automaton; the 262k-token vocabulary
is bucketed by first byte, inside strings everything but other special tokens is allowed outright,
and allowed sets are cached by state (mode, open containers, and the name or word so far) across
requests. eklow-grammar-test on the vocabulary: 5,000 random well-formed calls accepted token by
token; 4,997 random walks through the allowed sets closed, and every one parsed into a call of a
declared tool.

## 2026-10-26 — 2 x 262k by default

`eklow-server` and the NixOS module now give both slots Gemma's full 262,144-token window, with
the global layers' K/V in int8 (`--kv-fp16` for fp16). fp16 cannot hold it: the global layers alone
would take 8.6 GB beside the weights. With int8 the card carries 6.48 GiB of weights, 5.75 GiB of
KV (both slots' global pages and sliding rings) and 0.27 GiB of EmbeddingGemma 2, 12.5 of the 15
GiB it allocates.

End to end, through the server as the module runs it (`tools/server/needle.py`,
docs/bench/needle-2x262k-fiona-2026-10-26.jsonl): two prompts of 259,623 and 258,916 tokens
(son-of-anton's Python in two orders, each with a one-line note giving a passphrase, 2% and 55% of
the way in), sent at once. Both prefilled together in 36 min (first tokens at 2,172 and 2,184 s:
237 tok/s for the two, from empty, so about 18 min for one), with no xe job timeout, and each
answered with its own passphrase and an accurate summary of the code. Decode at 259k is about 11
tok/s per sequence with both decoding (the first slot's 8.0 includes steps that also carried the
other's last prefill chunks): each token reads the whole global cache. What int8 costs where fp16
also fits (`eklow-engine-bench`, docs/bench/engine-int8-fiona-2026-10-25.json): decode 31.6
against 31.9 tok/s at 0, 26.8 against 28.0 at 16k; prefill at 16k depth 943 against 965.

maitred lists the model as `eklow/gemma-4-12b` with a 262,144 window (the id names the engine,
as `unholy/` and `radiance/` do). son-of-anton asks for "auto", which takes the strongest serving
model whose window fits the conversation, so a long conversation can now stay on Gemma: a cold one
near the full window costs ~18 min of prefill, a cached one only its new tokens. For scale, a
10.6k-token prompt, the size of son-of-anton's prefix, takes 8.5 s to the first token cold and 0.2
s with the prefix cached (`tools/server/ttft.py`, 2026-10-25).

The same run shows embeddings starving behind chat: the three /v1/embeddings requests sent during
the prefill each timed out after 600 s; on an idle card they take 50-100 ms, and maitred gives the
embed upstream 120 s. The embedding model runs on its own queue, which keeps it out of the
scheduler's steps but evidently not from waiting on them. Why, and the fix: the next entry.

## 2026-10-26 — embeddings beside a long prefill

Timing each phase of `EmbedGemma2::embed` while a 49,836-token prompt prefilled
(`tools/server/embed_contend.py`, an embedding request every 5 s) cleared the first suspect, the
per-call device allocations and frees (0.0 ms). The time was all in the kernels: each of the ~650
in the 24 layers was waited for from the host and took ~90 ms to come back (0.1 ms on an idle
card), so an input took 60 s and finished only when the prefill did. xe gives each queue 1 ms
timeslices on the card's one compute engine (`ccs_mode` 1), but taking the engine back from a
running prefill costs tens of milliseconds, and every host wait paid that again.

On the same prefill (embedding latency during it; chat alone on a 10.6k-token prompt, first token
and decode, 2 x 262k int8):

| | embedding during the prefill | chat alone |
|---|---|---|
| as deployed | 60 s, one in the whole prefill | 8.68 s, 27.3 tok/s |
| chat queue at low priority | median 60 ms, worst 109 ms | 8.92 s, 24.1 tok/s |
| embedding queue at high priority | 60 s (ignored, unprivileged) | |
| no waits per kernel | 0.70 s, 1.45 s; 32 inputs a request 22-36 s | unchanged |
| no waits, and the scheduler held | 0.69 s, 1.43 s; 32 inputs 2.3 s, 3.1 s | 8.71 s, 27.4 tok/s |

Low priority for chat is the simplest fix for embeddings but costs decode 12%, for reasons not
looked into, so chat stays at normal priority. Instead the reference kernels no longer wait (every
queue here is in-order; the callers already waited before reading results or freeing buffers), the
embedding model builds its RoPE tables once with its activation buffers and runs a request's
inputs back to back with a single wait, and the endpoint holds the scheduler while it embeds
(`Scheduler::Hold`): the step under way finishes, no new one starts until the embeddings are done,
and a step always runs after each hold, so requests back to back cannot starve chat. An embedding
then waits at most for the step under way: 0.06-3.8 s at 135k tokens of depth, where steps take
~4 s; at 2 x 262k, with steps near 15 s, it should stay under 20 s (estimated), inside maitred's
120 s. Chat pays the embeddings' own time on the card, ~50 ms an input: 352 inputs during the 50k
prefill made it 18 s longer (80.3 against 62.3 s).

Unchanged by it: `eklow-embed`'s vectors identical to the bit on the four inputs of the comparison
with llama.cpp's server, 50 ms each on an idle card; the reference forward bit-identical to its
2026-10-24 dump on the 25-token chat prompt (all 48 layer outputs and the last row of logits);
`eklow-attn-test` and `eklow-kernel-test` as recorded.

## 2026-10-26 — decode attention: more splits need a cheaper merge

Decode attention reads its cache at 25-107 GB/s of the card's 399, and with the int8 global cache
the server now uses it set decode at long contexts (~11 tok/s at 259k). The reading was that too
few threads run: a decode token on a global layer gave 2 tiles x 32 splits x 8 threads = 512
threads of 4,096, each walking 32 blocks at ~7 us a block. More splits alone made it worse (global8
at 16k: 470 us with today's cap of 32 splits, 526 with splits of 4 blocks, 780 with 2) and slowed
short contexts by up to 40%, because the merge's work-items each loop over every split: with 128
splits the merge was half of the decode time (a timing run with it skipped).

So splits stay as they were up to 4k keys (the sliding layers, 40 of 48, always have ~1k) and are
at most 8 blocks beyond, and past 32 splits a kernel folds each group of 8 into one partial in the
same layout before the merge. A single-kernel rewrite of the merge, with the per-split weights
computed once per row, was slower: 16 work-items looped over 128 splits. eklow-attn-test at 16k keys:
global8 470 -> 302 us a layer, global 311 -> 306; 1k and 4k unchanged; splits of at most 4 blocks
gave 366. Engine decode with the int8 cache at 16k 26.8 -> 27.8 tok/s, 24.8 at 64k. The decode
kernel is now most of those 302 us, at ~111 GB/s: what limits it is how much one thread keeps in
flight, not how many threads run.

The work was done by Qwen 3.8 27B through son-of-anton one-shot runs, from step-by-step specs with
acceptance checks (`~/eklow-perf` on fiona holds the benchmark and oracle-check scripts the runs
used, with a lock so that two never share the card).

## 2026-10-26 — what holds the prefill GEMM: shared-memory load latency

The fp16 GEMM runs at 36-47 TFLOPS of 98.8. Per 32-K block a thread reads 12 x 256 bytes of shared
local memory for 16 dpas, 192 bytes a dpas, which looked like more than SLM delivers. Measured
(`eklow-xmx-bench`, 8,192 threads reading 256-byte blocks): SLM ~214 bytes a clock per Xe-core at
1.5 GHz, L1 ~204, both at once ~173, so bandwidth is not the limit and moving activations to L1
cannot help (SLM and L1 share a port).

Knockouts, each removing one cost (results wrong on purpose; TFLOPS at 2,048 rows averaged over
the six shapes `eklow-kernel-test` now runs, from 41.4):

| removed | speed-up |
|---|---|
| the inner loop's SLM loads (one A pair and one B reused) | +45% (to 68 on qkv) |
| the next block's global loads | +28% |
| the dpas | +18% |
| the barrier | +15% |
| the dequantization | +13% |

Without any dpas the kernel reaches only ~48 TFLOPS of loads and stores: the matrix units wait on
the staging. Each B tile is loaded from SLM right before its dpas, so every one of the 12 loads a
block is waited on in turn; the global loads compete for the same port. Next: fewer, larger SLM
loads (both K halves of a tile in one 512-byte load) and the next tile's load issued before the
current dpas.

## 2026-10-26 — decode GEMVs in one kernel; the GEMM at the engine's 1,024 rows

Each int8 GEMV was a flat grid of ~8,192 threads, one per (K split, 8-column group), writing
partial sums, plus a second kernel adding them; for the small matrices (attention output, 8.9 MB,
~22 us of reading) the two launches and the partials made it ~77 us. Now a work-group of T threads
per column group splits K and adds the partials in shared local memory. T must follow the shape:
a fixed T = 8 lifted the narrow matrices (attention output 124 -> 166 GB/s) but took the stacked
gate|up, 3,840 column groups and ~10 ms of a decode step, from 302 to 245 GB/s, so decode got 2%
slower overall. With T the largest power of two under target / column groups, one row aiming at
4,096 threads and 2-32 rows at 8,192 (4,096 left the two-row gate|up at T = 1, 232 GB/s): decode
+3.1 / +2.7 / +2.2% at 0 / 4k / 16k with one slot, +4.4 / +4.1 / +3.3% with two (`ab.sh`, three
rounds alternating with main).

The GEMM's B tiles are now loaded one column tile ahead (+4% in kernel-test at 2,048 rows, nothing
measurable in the engine alone), and loading both K halves of a tile at once ran out of registers
(-51%). The engine prefills one sequence in 1,024-token chunks, which kernel-test did not measure
until now: there the 256 x 128 work-group tile gives the narrow matrices (N 3,840) 120 groups,
under two waves of the card's 64; a 128 x 128 tile below 256 groups gives prefill +1.1-1.5% on
every row of the engine bench (963.8 tok/s at 16k depth). The smaller tile on every shape lost 1-3%:
the doubled weight traffic costs more than the tail saves. Two lessons from the round: kernel-test
at 2,048 rows twice predicted gains the engine did not show, so keep rules now use `ab.sh`; and a
geometric mean over shapes weighs a 9 MB matrix like a 236 MB one.

## 2026-10-26 — decode: weight tiles column-group major, and what did not help

The one-row GEMV's knockouts (`eklow-kernel-test`, six shapes) put its time in the arithmetic chain
(dpas, int-to-float, scale, add: +29% without it) and in the non-weight loads (+15%). Splitting the
accumulator four ways gave decode +0.7-1.1% and a gather of four blocks' scales was mixed (this
ESIMD's `gather<uint32_t, 16, 4>` returns its 4-dword groups transposed), so neither was kept. The
knockout that mattered read four tiles in one 512-byte load: +68% on average (partly cache overlap
between neighbouring threads), because the K-block-major layout put a thread's consecutive tiles
ng * 128 bytes apart, every one a separate message. With the tiles column-group major ([N/8][K/32],
through one `tile_at(b, g, kb)` for the repack, the GEMM and both GEMVs), the layout alone gave
decode +3.0 / +3.7 / +2.8% at 0 / 4k / 16k and the 512-byte loads another +5.8 / +6.0 / +5.7%;
prefill unchanged. The same four-tile load in the 2-32-row GEMV gave two-slot decode +1-2%, not kept.

Also tried and not kept: a compact one-row activation form (one 128-byte and one 16-byte load per
four blocks): kernel-test faster, engine decode 3-4% slower. Several columns per sub-group for the
Q6 output head (3.4 ms a decode step at ~237 GB/s): register spills, +1.5% and +63% slower. A
32-dimension slice for the global layers' decode attention removed its 768-byte int8 spill and was
21-26% faster at 1-4k keys but 4-6% slower at 16k with the int8 cache, where it matters. For the
sliding layers (head 256) the same slice removed a 928-byte spill: 83 -> 69 us a layer (fp16), 114 ->
75 (int8), engine decode +0.6-2.1% (kept).

Decode at 4k context now spends ~27 of ~33 ms in GEMVs (gate|up 11, down 5.6, qkv 3.6, head 3.4,
attention output 3.1), so they remain the lever; the card's launch gaps are ~1.15 us x ~650 kernels,
~0.75 ms.

## 2026-10-26 — Gemma 4 26B A4B: the reference, its noise, its routing

`model::reference_forward` runs the 26B (30 layers; 25 sliding with 8 K/V heads, 5 global with 2;
every layer a dense GeGLU of 2,112 plus 128 experts of 704, 8 used) as llama.cpp's gemma4 graph
does: dense path normed by ffn_norm / post_ffw_norm_1; experts on rmsnorm(attn_out) *
pre_ffw_norm_2; router on rmsnorm(attn_out) / sqrt(n_embd) * ffn_gate_inp.scale, softmax over 128,
top 8 renormalized (floor 2^-14), each expert's output times ffn_down_exps.scale; the sum normed by
post_ffw_norm. Against llama.cpp's CPU backend: chat 23/25, mean KL 3.7e-2; 2,616 tokens 31/32,
2.5e-2. That is inside the 26B's own noise, which is ~8x the 12B's: llama.cpp CUDA (a 4090, the
oracle built against llama.cpp's cuda package) against CPU gives 25/25 at 3.6e-2 and 31/32 at
1.9e-2, final-norm rel L2 11.8% (eklow 12.2%), presumably near-tied routes going to different
experts. The 26B's band: long top-1 >= 30/32 and mean KL <= 3.5e-2, chat <= 5e-2.

Routing (`eklow-ref-run --routing`, `tools/ref/routing_stats.py`, ~15k tokens of eklow's notes, two
Python sources and a chat prompt) is skewed per layer: each layer's busiest 64 of 128 experts take
89% of its selections (76-94% by layer, 85-89% held out), 96 take 98% (97-98% held out), 112 take
99.6%. With weights at 13.4 GiB the card holds every expert only at short contexts; at 2 x 128k about
76% fit, so ~2-3% of expert work would go elsewhere, at 2 x 262k (~52%) 11-15%.

For that rest, `eklow::cpu::gemv_q4` (AVX-VNNI on fiona's i7-12700H, a persistent pool) computes one
expert's gate_up + GeGLU + down in ~100 us from DRAM (~33 GB/s, flat from ~6 threads) or ~60 us
cached, against ~290 us to copy it over PCIe.

The worker on these tasks moved from Qwen 3.8 27B to Sonnet subagents in the evening, to let the
rack's R9700s rest.

## 2026-10-26 — the 26B in the engine; its yardstick is the fp32 reference, not llama.cpp

The engine runs the 26B's MoE layers as the reference does, on a slow path for now: router logits
through `ref::matmul`, routing on the host, then one expert at a time (gather its tokens' rows,
GeGLU, down, scatter-add), every expert repacked on the card (13.4 GiB in all). An expert's rows
are padded to 33 so that its matmuls take the fp16 path. The int8 GeGLU takes any width that is a
multiple of 64 (sub-groups of 8; the experts are 704 wide, the dense FFN 2,112), and attention
dispatches (512, 8) for the global layers' 2 K/V heads. Speed, for the record: prefill 1,540 tok/s
at 1,024 tokens and 1,736 at 4,096; decode 18.9 / 18.3 tok/s at 0 / 4k (a wait per expert per layer).

Against llama.cpp's CPU dumps the long prompt missed the band set above (30/32, mean KL 4.1e-2
against <= 3.5e-2). The band was wrong, not the engine. llama.cpp quantizes activations to int8 per
32-block before every Q4_0 matmul (Q8_0 on the CPU, Q8_1 in CUDA's MMQ); the engine's prefill
GEMMs take fp16. At layer 0's attention output llama.cpp (CPU and CUDA) and the engine's own int8
path are 6.8e-3 from eklow's fp32 reference forward, its fp16 path 3e-4. The router turns such
differences into different experts wherever the 8th and 9th logits nearly tie (margins of
0.0005-0.008): at layer 0 of the 2,616-token prompt, 90 positions route differently between
llama.cpp CPU and the engine, but only 16 between llama.cpp CPU and CUDA, whose int8 rounding is
the same. So llama.cpp's two backends agree with each other far better than either does with fp32,
and their distance understated the 26B's noise. Over the long prompt's last 256 positions against
the fp32 reference (the engine's last 64 decoded):

| | top-1 | mean KL |
|---|---|---|
| llama.cpp CPU | 220/256 | 7.5e-2 |
| engine, fp16 expert matmuls (kept) | 249/256 | 1.7e-2 |
| engine, int8 expert matmuls up to 32 rows | 244/256 | 3.6e-2 |

(On its last 32 positions alone llama.cpp CPU happened to land at 2.5e-2.) The chat prompt's 25
positions tell these apart poorly: llama.cpp CPU 23/25 at 4.2e-2, CUDA 23/25 at 2.3e-2, the engine
23/25 at 6.4e-2 (int8 experts 22/25, 5.9e-2). Int8 experts are as close to fp32 as llama.cpp's at
layer 0 (ffn_moe-0 6.0e-3 for both; fp16 2.7e-3), so the decode GEMVs may stay int8: it doubles the
engine's distance from fp32 but keeps it at half llama.cpp's.

The 26B is judged from here by `check26.sh` (in the fiona harness): the engine against
`eklow-ref-run`'s dumps on those 256 positions, inside llama.cpp CPU's own distance (>= 220/256,
mean KL <= 7.5e-2; chat >= 22/25, <= 8e-2). The 12B keeps its check against llama.cpp: without
routing the same int8 difference stays small (long 31/32, 1.3e-2).

## 2026-10-26 — the 26B's decode MoE on the card

For steps of at most 4 tokens (T x 8 pairs <= 32) the MoE no longer touches the host:
- `fast::matmul_f32_small` computes the router logits. `ref::matmul`'s generic F32 path, one
  work-item per output, had taken 58% of a decode step.
- `fast::moe_route` does softmax, top 8, renormalization and the down scales, one sub-group per
  token; ties go to the lowest expert id.
- The expert input is normed and quantized to int8.
- `xmx::matmul_geglu_grouped` and `xmx::matmul_grouped` run the gate_up and down GEMVs over all
  pairs at once. They are gemv1 with each pair's weight looked up in per-layer device tables of
  the experts' tile and scale pointers (the experts stay separate allocations), and the pair's
  activation row at p / row_div.
- `fast::moe_combine` takes the weighted sum in a fixed order.

Prefill keeps the per-expert host path.

Decode measured with `bench.sh engine26`, against the host path in the same runs:

| | at 0 | at 4k |
|---|---|---|
| one slot, tok/s (host path) | 50.5 (11.5) | 46.4 (11.3) |
| two slots, tok/s per sequence | 41.4 | 38.1 |

The 18.9 tok/s quoted above came from different bench settings. With int8 experts at decode,
check26 gives 245/256 at mean KL 2.6e-2, inside the band.

A profiled decode step at 0 takes 23.9 ms; the marks cost ~20%. The MoE takes about half of it.
The biggest section is the grouped gate_up + GeGLU, at 5.8 ms over the 30 layers: ~190 us a layer,
or ~94 GB/s. The kernel test, with cold experts, gives 75-95 us (~185 GB/s), and the grouped down
runs in the engine as fast as in its test (~50 us). The gap is unexplained. A layer is now ~25
launches, of which the small MoE kernels take ~3 ms of the step.

Prefill: 1,014 tok/s at 1k and 973 at 4k depth, the per-expert loop with a host wait per expert.

## 2026-10-26 — the 26B's decode step in fewer kernels

The gate_up "gap" above was the profiler's doing. With the kernels around it fused, the grouped
gate_up profiles at ~92 us a layer, the same as the kernel test. `--profile`'s `mark()`s wait on
the queue after every section, so a short kernel's section also carries its neighbours' launch and
ramp. Small decode sections must be judged by ab.sh deltas, not by the profile. The grouped GEMV's
work-item count, swept 2,048-32,768: 14.9 / 14.6 / 14.8 / 15.4 / 17.3 ms a step. 8,192 is kept.

Decode steps of the 26B (T x 8 <= 32) now run 10 launches a layer outside attention, from 18:
- **`fast::residual_norm_quant3`:** one kernel takes the post-attention residual and one rmsnorm,
  then writes the dense FFN's int8 input, the experts' int8 input and the router's fp32 input.
- **The dense FFN's gate|up rides in the grouped GEMV as three more "experts".** Its 4,224
  interleaved columns are 3 x 1,408, and in the column-group-major layout each third is a
  contiguous range of tiles, so the thirds are just pointer offsets in the expert table. One GeGLU
  launch then serves the experts and the dense FFN.
- **`fast::moe_tail`:** one kernel per row does the dense norm, the experts' weighted sum, its norm,
  the add, the residual and the next layer's quantize.

| decode, tok/s | at 0 | at 4k |
|---|---|---|
| one slot (stage 2b) | 68.2 (51.0) | 61.9 (46.9) |
| two slots, per sequence (stage 2b) | 53.9 (41.3) | 48.3 (38.1) |

One slot at 0 is 14.7 ms a step, from 19.6. check26 gives 247/256 at mean KL 2.6e-2; the 12B is
unchanged. Folding the GeGLU into the grouped GEMV's epilogue gave wrong logits and no gain
(14.73 against 14.64 ms), so it was dropped.

The grouped GEMVs read at ~180 GB/s against the card's 399. A profiled step at 0 (18.3 ms with
marks): gate_up (experts and dense) 3.8 ms, head 2.8, qkv 1.9, wo 1.75, expert down 1.6.

## 2026-10-26 — the 26B's prefill MoE on the card: grouped expert GEMMs

Steps of more than 4 tokens now keep the MoE on the card too:
- `fast::matmul_f32` computes the router; it stays fp32, since routing is sensitive to it.
- `fast::moe_route` picks each token's experts.
- `fast::moe_group` stable-sorts the (token, slot) pairs by expert, pads each expert's segment to
  the row tile (64 rows), and builds the tile list.
- `fast::moe_gather` writes the expert inputs in sorted order (fp16).
- Two grouped fp16 GEMMs run: `Gemm16Kernel` with each work-group's row tile and expert taken from
  the list and its weights from the `ExpertTable`. One is gate_up with the GeGLU epilogue, the other
  down into fp32 rows.
- `fast::moe_combine` sums each token's 8 rows in a fixed order.

The host path and its buffers are gone. Against per-expert `xmx::matmul` the grouped GEMMs are
bit-identical.

The row tile was measured by prefill at 1k: TM 32 / 64 / 128 / 256 gave 2,450 / 3,126 / 3,044 /
2,465 tok/s, so 64 is kept. Padding rows are computed at full price, ~46% extra at TM 64. Two forms
of skipping idle work halved the kernel: an early return for idle work-groups before the K loop,
and an `if` over idle 8-row subtiles inside it. Idle groups now run zero blocks, and only the
padding rows' epilogue is skipped. The workspace is ~312 MB at max_batch 2,048; the fp32 down rows
share memory with the fp16 inputs.

A 1,024-token chunk profiles at ~330 ms. The expert GEMMs are 82 + 45 ms of it (~26 / 21 TFLOPS on
real rows in the kernel test), attention 44, qkv and wo 57, the router 17 (its weight reads are
uncoalesced), gather and sum 18.

| 26B, `bench.sh engine26` at main with stage 2d | one slot | two slots |
|---|---|---|
| prefill 1k / 4k, tok/s | 3,130 / 2,821 (1,014 / 1,003) | 3,123 / 2,821 |
| prefill at 4k depth, tok/s | 2,525 (970) | 2,521 |
| decode at 0 / 4k, tok/s per sequence | 68.1 / 61.4 | 53.9 / 48.2 |

check26 gives 242/256 at mean KL 2.8e-2 (chat 23/25, 6.9e-2); the 12B is unchanged.

Through `eklow-server` the 26B answers and makes tool calls at 2 x 8k (batch 1,024). At 2 x 32k
the first request fails with UR_RESULT_ERROR_OUT_OF_RESOURCES: 13.43 GiB of weights, 1.48 GiB of
KV and the workspace exceed the card. Longer contexts need the experts placed by the routing
profile, with the rest off the card.

## 2026-10-27 — the 26B with cold experts on the CPU (M6 stage 3a)

The routing profile is a file, `data/gemma-4-26b-a4b-experts.json` (`tools/ref/expert_profile.py`
over the four 2026-10-26 recordings: per-layer selection counts, 30 x 128). With
`Config::expert_profile` and `experts_on_card` = N, each layer's N busiest experts (ties to the lower
id) are repacked onto the card, rank by rank across the layers; the others stay in the GGUF mapping
(touched at load so a request does not wait on the page cache) and are computed by `cpu::gemv_q4`'s
AVX-VNNI kernels on a 16-thread pool. A cold expert is an `ExpertTable` entry with null tiles. With
N = 128 nothing changes: the decode path has no host wait (ab.sh against main: 26B -0.1 / +0.2% decode,
-0.1 / -0.0% prefill; 12B within 0.3%; check26 identical to main's).

Decode (up to 4 tokens). After `moe_route`, one kernel (`fast::host_pack`) writes the ids and the
experts' int8 input row (the card's own `act_exp_`, so the CPU runs the same quantization) straight into
pinned host memory; the hot experts' kernels are enqueued; then the host waits on the pack kernel's event,
computes the cold pairs (one expert's gate_up, GeGLU, int8 requantize, down; ~230 us a pair, 100 us being the DRAM floor,
split over the pool) and `fast::cold_scatter` copies the rows into `gx_` for `moe_tail`. The grouped
GEMVs skip cold pairs by an early return of the whole work-group (null tiles), leaving their output
rows alone. Memcpys (three for the routing and the input row, one per cold pair for the rows) instead of the two kernels cost ~0.5 ms a step (each is a serialization point
on the in-order queue). The pool's workers spin 400 us after a job during decode (a futex wake is
50-100 us, a whole expert's GEMV); that took the CPU's share of a step from 2.8 to 1.6 ms at N = 112.
Prefill turns the spin off: it only took cores from the host thread.

Prefill. `moe_group` leaves cold experts out of the tile list (`row_of_pair` = -1 for their pairs),
`moe_gather` and `moe_combine` skip them. The expert input rows go to the host as int8
(`fast::quantize_rows`, a quarter of the fp32 bytes; the D2H copy sits in the queue ahead of the hot
kernels and was 1-2 ms a layer at fp32). The host groups the cold pairs by expert and runs
`cpu::gemv_q4_multi`, which unpacks each weight block once for four inputs (4M MACs per input-expert
matrix in ~90 us on one thread; an expert's rows are read from DRAM once, not once a token), sums each
token's cold experts weighted in slot order, and uploads only the rows of tokens that have any; `moe_combine`
adds them. About 20 us a pair with 16 threads when an expert has dozens of rows, so N = 64 prefill is
CPU-bound: ~600 tok/s on real text. Streaming the busy cold experts over PCIe instead (3.3 MB, ~290 us,
against ~26 us a row on the CPU) would win above ~12 rows an expert; not done.

Fit. Allocations succeed past what the card holds and the first kernels then fail, so the engine reads the
driver's free memory (`rt::free_memory`, Level Zero Sysman; the nix shell and package set its variables)
before and after each rank of experts and stops when the free memory less the margin (1 GiB) cannot hold
another rank of the size the last one took (101 MiB; the weights are 96 MiB, allocation rounding the rest).
The server loads the embedding model first, with its activations reserved for 8,192 tokens, so the
placement sees it. Card: 15.11 GiB reported, 15.05 free at start. A 2 x 262k server: 6.41 GiB of KV, 6.08 GiB
free after the rest, N = 51 (the margin left 1.03 GiB). Margins tried at 2 x 262k with two long requests
(88k and 167k tokens): 1 GiB and 0.5 GiB run clean, and at 1 GiB (N = 51) so do 224k and 30k tokens; 0.04 GiB loses the device (DEVICE_LOST) once the
long request is deep, so the margin pays for what the first long requests allocate later (kernel scratch,
the attention partials) and the driver keeps.

## 2026-10-27 — streaming the busy cold experts to the card for prefill (M6 stage 3b)

Measured (tools/copy_bench, tools/copy_bench/tax.cpp; fiona, PCIe 4.0 x8): a cold expert is 3,345,408 bytes.
Host to card, per expert: 360 us from the GGUF's pageable mapping (9.3 GB/s), 307 us from pinned memory (10.9
GB/s), 358 us from the mapping "registered" with prepare_for_device_copy (no gain: the driver still stages it, and a
Level Zero copy-engine append from it blocks the host for the whole copy). Under the cold GEMVs' load the pageable
copy takes ~530 us, pinned stays at 300. The card has one compute queue and one copy-only queue (blitter): a SYCL
queue's memcpy runs on the compute engine and serializes with kernels; a Level Zero immediate command list on the
copy group (src/rt/copy_engine.cpp) runs by itself and its fence can be a SYCL dependency (make_event), so the host
only issues the copies.

The finding that shapes everything: PCIe traffic slows every kernel on the card, copy engine or not. A VRAM-streaming
kernel runs x1.07 / 1.26 / 1.98 / 5.8 beside DMA at 1.2 / 3.2 / 7 / 11.4 GB/s; the grouped GEMMs 2.5x; ALU-only
kernels and card-to-card copies are untouched; every section of a prefill chunk slows 1.3-1.9x under continuous DMA
(all-hot prefill 2,750 to 995 tok/s). The loss is roughly proportional to the bytes moved (~65 us of card time per
MB), so a streamed expert costs ~0.3 ms of DMA that is mostly not free; overlap with the hot GEMMs gained little
over serial. Streaming later (after the hot GEMMs) was worse than overlapped (1,685 against 1,939 tok/s at N = 64).

Design. With streaming, the cold experts are copied once into pinned host memory (7.2 GiB at N = 51); the CPU
computes from that copy too (decode unchanged). After the router, the host reads the ids, counts pairs per cold
expert, and picks the busiest (at least stream_min_rows = 16 pairs, at most stream_slots) up to the point where
slots x 300 us exceeds the CPU's 22 us a pair on the rest. The copy engine moves them into raw slots; the card
repacks them (35 us an expert; kept raw so that pinned memory is the only copy) into repacked slots, a second
fast::moe_group (group_of, row_base) numbers their pairs after the hot experts' rows, the same GEMM kernels run
them over a second tile list, and moe_combine takes both from one row table (the pairs' inputs are gathered into
att_, dead during the MoE). The CPU takes the other cold pairs meanwhile. A layer's experts also share one slab now.
Rejected: warm repacked pinned copies (reach 64: 2,070 against 1,940 tok/s at N = 64, but 2x host memory or
profile-limited coverage: reach 32/48 carried 61/73% of cold pairs); speculative prefetch of the next layer (more
DMA, and DMA is what costs).

Results (`engine26` on real text, prefill at 1k / 4k / at 4k depth in tok/s; decode unchanged within noise):

| N | before | streamed |
|---|---|---|
| 51 | 516 / 487 / 516 | 1,734 / 1,730 / 1,644 |
| 64 | 609 / 610 / 669 | 1,931 / 1,907 / 1,792 |
| 96 | 1,441 / 1,429 / 1,643 | 2,526 / 2,417 / 2,228 |
| 112 | 2,381 / 2,354 / 2,321 | 2,788 / 2,572 / 2,342 |

40 slots (255 MiB, paid for by the slab, so N stays 51 at 2 x 262k); 24 / 32 / 40 / 48 slots gave 1,467 / 1,692 /
1,730 / 1,733 tok/s at N = 51. A 1k chunk at N = 51:
- hot GEMMs 248 ms, ~3x their undisturbed time, the DMA tax;
- copy wait and repack 89 ms;
- streamed GEMM 39 ms;
- CPU wait 20 ms;
- attention and the dense layers ~210 ms.

The server at 2 x 262k with the embedding model takes a 106,708-token prompt to its first token in 140 s (298 s
before), held back by attention at depth. check26 at N = 51 with 40 slots gives 243/256 at 2.9e-2 (chat 22/25,
5.1e-2), inside the band; with every expert on the card it is unchanged. 2,048-token chunks would halve the DMA per
token (2,196 against 1,682 tok/s at N = 51 on a 4k prompt), but the sliding rings hold the window plus one chunk,
so they cost card memory (~0.4 GB at two slots, about 4 ranks of experts); the server keeps 1,024.

## 2026-10-27 — global prefill attention: where its time goes (measured, nothing kept yet)

At 32k depth the 26B's global attention is 61% of prefill (1,016 ms of 1.66 s for 2,048 tokens,
from 5 of 30 layers); in the 12B at 16k it is ~45%. `FlashGroup` (head 512) runs at ~11 TFLOPS of
the 98.8 the fp16 dpas offer. Copies of it with parts switched off (results wrong on purpose;
`eklow-attn-test`, a 1,024-token chunk, the 12B's group of 16, int8 cache) took:

| removed | 4k keys, ms | 16k keys, ms | at 16k |
|---|---|---|---|
| nothing | 10.9 | 47.2 | |
| the two barriers a block | 7.5 | 31.9 | -32% |
| barriers and the score exchange | 6.9 | 29.9 | -37% |
| the loaders' work | 9.3 | 39.4 | -17% |
| Q.K^T (dpas and K loads) | 8.8 | 43.9 | -7% |
| P.V (dpas and V loads) | 9.2 | 41.1 | -13% |
| Q.K^T and P.V together | 2.6 | 12.8 | -73% |
| all of the above | 0.8 | 2.5 | -95% |
| the softmax arithmetic | 11.1 | 47.3 | 0 |

The 26B's group of 8 behaves the same (barriers -32% at 16k), and the fp16 cache runs within 2% of
the int8 one, so the int8 dequantization costs nothing. What the table says:
- The kernel is latency-bound through chains of stages, not bandwidth-bound: shared memory runs at
  about a third of its bandwidth.
- The barriers are the largest single item, worth at most ~1.45x. The two halves of the matrix work
  are strongly super-additive, each hiding behind the other.
- The 128-register wall is what holds it: the output accumulators take 64. Each attempt to add
  independence spilled 2.6 KB and ran 2-2.5x slower:
  - Q.K^T's B operands in two 1 KB loads: 91.5 ms;
  - four Q.K^T accumulators: 116 ms;
  - both: 105 ms.
- The baseline already spills 288 B (fp16 cache) or 416 B (int8). A per-row rescale factor instead
  of a broadcast changed nothing (47.4 ms).

Reasoned out, not built:
- **One barrier a block** needs K and V double-buffered (64 KB), leaving no room for the scores.
  Staging int8 and dequantizing in the compute threads adds work to the threads that are already
  latency-bound.
- **Int8 Q.K^T** is worth at most its ~12% share, with an accuracy risk and a cache format change.

Left to try: a group of 12 query tiles (112 threads, partial scores exchanged in fp16, one
work-group a core, sharing the barriers and loads over twice the rows). It builds within 64 KB,
but its first run hung (2026-10-27). Beyond it, the likely remaining lever is a deeper restructure
that splits the 512 dimensions so each thread holds fewer than 64 accumulator registers.

## 2026-10-27 — production on the 26B, and the card is the service's

fiona's eklow.service serves the 26B at 2 x 262k from 09:03. N = 51 of 128 experts a layer are on the card, with
40 streaming slots and 7.2 GiB pinned, as the startup line reports. Through it, by unholy's method
(`tools/bench/serve_perf.py`; `docs/bench/serve-perf-26b-fiona-2026-10-27.txt`):
- prefill 1,578 / 1,257 / 493 / 352 tok/s at 8k / 32k / 128k / 252k (734 s to the first token at 252k);
- decode 37.6 / 34.9 / 30.9 / 26.7 tok/s;
- GSM8K 33.4 / 41.9 tok/s aggregate, one and two at a time.

Embeddings (60-78 ms) and llama.cpp's titles on the Iris Xe (368 ms idle, ~460 ms busy) run beside it.

A second eklow-server started beside the live one died at startup on pinned memory, but took card memory first.
The live service then answered every request with UR_RESULT_ERROR_OUT_OF_RESOURCES until a restart, 14 minutes later.
Once a running server has hit an out-of-resources launch, it stays broken. `bench.sh` and `tools/bench/serve-perf.sh`
now refuse to run while the service is active.

## 2026-10-27 — global prefill attention as two GEMMs

The global layers' prefill attention (head 512) now runs a chunk over the cache in segments of 2,048 keys, each as
two kernels in the shape of xmx.cpp's fp16 GEMM (src/kernels/attention.cpp, `run_segments`):
- SegQK: S = Q K^T, 256 rows x 128 keys a work-group, the int8 K tiles dequantized into shared local memory as
  the GEMM does its weights; its epilogue masks keys past each row's position, takes the row's maximum over the 128
  keys and its running maximum, and writes P = exp(S - m) in fp16 (the A layout) with that maximum and the sum;
- a combining step: per row, the segment's maximum, the running output's factor, each 128 keys' factor, the sum;
- SegPV: O = alpha O + (beta P) V, 256 rows x 128 dimensions, the probabilities scaled as they are staged and the
  running output kept in fp32 in device memory between segments;
then a division by the sums. Chunks under 64 tokens (decode, short prompts) keep the flash kernels, and a decode
token beside a long chunk in the same step runs through the split kernel on its own tile range.

Why. The micro-benchmarks behind it (scratch tools on fiona, `~/eklow-micro`):
- dpas with operands from shared local memory reach 81-92 TFLOPS when each thread holds 8 accumulators (2 x 4
  tiles, 192 bytes loaded per dpas), and 72-81 with a barrier every 8 dpas: neither bandwidth (~10 TB/s from
  shared memory or L1) nor barriers hold FlashGroup;
- a 256-byte load from shared local memory takes 170 ns idle, 250 ns under load; from L1, 70 / 100 ns; a dependent
  dpas 44 ns;
- FlashGroup's ISA waits on every load right before the dpas that uses it, and all 128 threads of a core reach
  the same phase together, so per 16-key block a thread runs a chain of load, dpas, store, barrier, exchange
  loads, softmax, store, barrier, load, dpas: ~13,500 clocks for 16 dpas.
Kept out: a version of the flash kernel with the work split by role (32 Q.K^T threads holding Q in registers, 64
P.V threads that also ran the softmax, 32 loaders; the next block's scores beside this block's P.V) ran at the
same ~9-10 TFLOPS: per block it still exchanged partial scores through shared memory with two barriers, the
loaders alone cost 45%, and a 128-thread work-group of it hung (a 128-thread micro-benchmark does not, so not the
work-group size; not found). Rescaling the output only when a correction is not 1 made the compiler keep two
copies of the 64 output registers and spill 1 KB; unconditional is free.

Measured (eklow-attn-test, a 1,024-token chunk, int8 cache; TFLOPS counting 4 x 512 per row and key):

| shape | keys | FlashGroup | segments |
|---|---|---|---|
| 26B (8 heads a K/V head) | 16k | 10.3 | 30.5 |
| 26B | 131k | 10.3 | 31.2 |
| 12B (16) | 16k | ~10.9 | 33.3 |

At 131k on the 26B's shape: Q.K^T 31 ms (~35 TFLOPS), combining 2 ms, P.V 37 ms (~29), the division 0.1.
Segments of 4,096 keys gave 5% more for twice the probabilities' memory (128 MB for the 26B), 1,024 10% less. P.V
as 64 rows x all 512 dimensions, so that each row's probabilities are read once rather than four times, ran 10%
slower. Rounding: within the noise of the old kernel (global rel L2 3.6e-4 / int8 9.0e-3 against ref::attention;
check26 long 245/256 at 2.38e-2, chat 23/25 at 6.87e-2; check 31/32 at 1.93e-2, chat 24/25 at 5.2e-3).

The buffers (probabilities 2 bytes per row and key of a segment, statistics and the running output ~2.2 KB per
row; ~100 MB for the 26B's 1,024-token chunks) are allocated when the engine starts, before the experts take the
card's free memory (`attn::reserve`): at 2 x 262k the server now places N = 50 experts a layer (51 before).

Engine (engine26 real text, N = 51, profile; tok/s and global attention's time per 2,048 tokens):

| depth | before | now |
|---|---|---|
| 32k | 957 (1,007 ms, 47%) | 1,398 (332 ms, 23%) |
| 128k | 396 (4,048 ms, 78%) | 787 (1,438 ms, 55%) |

Through the server with production flags (`docs/bench/serve-perf-26b-segments-fiona-2026-10-27.txt`), prefill as
time to first token on unique text:

| depth | before | now |
|---|---|---|
| 8k | 1,578 tok/s (5.2 s) | 1,631 (5.0 s) |
| 32k | 1,257 (26.1 s) | 1,529 (21.5 s) |
| 128k | 493 (266 s) | 1,040 (126 s) |
| 252k | 352 (734 s) | 703 (367 s) |

GSM8K is unchanged (33.2 / 41.8 tok/s aggregate, 1 / 2 at a time). Decode is untouched (a decode token beside a long
chunk still takes the split kernel): main and this tree, alternated on one card state, decode the same in the
engine (46.2 / 41.5 tok/s at 0 / 8k) and through the server (35.6 at 8k); the server run's decode, ~10% under the
morning's at every depth, came after hours of load on the card. N = 50 against 51 moves decode < 1%.

What is left at depth: global attention is still 55% of prefill at 128k. P.V (~29 TFLOPS) with its pieces knocked
out one at a time (the beta scaling, the V dequantization, the V loads, the running output's read) gives back at
most 5% each, so no one of them holds it. Beyond it: 2,048-token chunks (open), and the sliding layers' prefill
attention (FlashGroup, ~10 TFLOPS, 4-6% of prefill).

## 2026-10-27 — 2,048-token prefill chunks by default

eklow-server's `--chunk` default is now 2,048 (from 1,024); the NixOS module does not set it. A chunk is the prefill
tokens of one sequence in a step, and the step stays at most 2,048 tokens (`--batch`), decodes first, so a sequence
prefilling beside another's decode takes 2,047.

Cost: the sliding layers' rings hold the window and one chunk, ~0.4 GB more at two slots of 262k. The segmented
global attention now runs a chunk's K/V heads one after the other on one set of buffers, so they stay ~100 MB
rather than doubling (at 2,048-token chunks one head's rows fill the card; per head is +1.6% against both heads at
once there, -3.8% at 1,024-token chunks, engine A/B at 32k depth). The server at 2 x 262k places N = 46 experts a
layer (50 with 1,024-token chunks).

Gain: twice the rows per expert GEMM, and half the steps (and PCIe streaming) per token. Through the server with
production flags (`docs/bench/serve-perf-26b-chunk2048-fiona-2026-10-27.txt`), prefill as time to first token on
unique text, against today's 1,024-token run:

| depth | 1,024 (N = 50) | 2,048 (N = 46) |
|---|---|---|
| 8k | 1,631 tok/s (5.0 s) | 1,865 (4.4 s) |
| 32k | 1,529 (21.5 s) | 1,794 (18.3 s) |
| 128k | 1,040 (126 s) | 1,177 (111 s) |
| 252k | 703 (367 s) | 765 (338 s) |

Alternated on one card state at 32k: 1,741 / 1,758 against 1,535 / 1,534 tok/s (+14%), decode 32.6 against 33.0.
GSM8K two at a time 40.2 tok/s aggregate (41.8-41.9 at N = 50-51), the CPU's larger share of two streams' cold
experts. A long prefill step now takes about twice as long, so another slot's decode waits longer between tokens
while a prompt prefills. check26 with 2,048-token chunks is identical to 1,024 (245/256, 2.38e-2; chat 23/25,
6.87e-2): every kernel computes each row on its own.

## 2026-10-27 — EmbeddingGemma 2 in GEMMs

The embedding endpoint ran ~900 tok/s through production while Open WebUI reindexed (the server's log): the model ran
on the reference kernels, one input at a time, every matrix a per-output dot product over Q8_0 weights. Now
(`src/model/embed_gemma2.cpp`) a request's inputs go through together in passes of up to the reserved 8,192 tokens,
RoPE at each row's position within its input, attention input by input (still `ref::attention_bidir`), each input
averaged on the card. Every matrix runs on xmx's fp16 GEMM, which gains two weight forms (`xmx::repack`): Q8_0, tiles
of int8 already in B-operand order dequantized in shared local memory as Q4_0's are, and F16 (from F16, BF16 or F32
files; EmbeddingGemma's one BF16 matrix, the per-layer projection). Each layer's per-layer input is made from the
scaled embeddings when the layer needs it: precomputing all 24 layers' took 400 MB of the card at 8,192 tokens.

Through the server with production flags (`tools/bench/embed_bench.py`: unholy's 32k Pile document cut into
1,800-character chunks with EmbeddingGemma's document prefix, Open WebUI's shape; main against this, one card state):

| | before | now |
|---|---|---|
| 16 inputs a request (~470 tokens each) | 883 tok/s | 3,717 |
| 1 input a request | 890 | 2,335 |
| ~5,900-token inputs, 4 a request | 425 | 610 |

The vectors are the old ones to six places (cosine 1.000000, the least over 98 inputs), and check26 is unchanged
(the Q4_0 path is the same code). The activations at 8,192 tokens fell from ~0.9 GB to ~0.45, so the 26B at 2 x 262k
places N = 50 experts a layer again (46). What holds it now is attention on the reference kernel, a work-group
reduction per key (long inputs barely moved); the engine's attention kernels with a key range per token, which image
input needs too, are next.

## 2026-10-27 — a key range per token

Attention's tokens were causal: each saw the keys from its window's start (or 0) to its own position. Two things need
other ranges. An image's tokens on the 26B's sliding layers see the whole image (llama.cpp runs Gemma 4's vision
tokens bidirectionally on the sliding layers only), and EmbeddingGemma 2's inputs see themselves both ways (within
window/2 on its sliding layers), which still ran on `ref::attention_bidir`, a work-group reduction per key, after the
GEMMs had made the rest of the model fast. `attn::Tokens` now optionally carries each token's first and last key
(`lo`, `hi`; neither may decrease within a chunk), and `TileList::add_chunk` the chunk's key range. The kernels read
the last key where they read the position (the host passes `hi` or `pos`), the segment kernel masks keys before `lo`
as it masks those past `hi`, and a chunk's segments start at its first key. The split kernel (decode) takes the
ranges as a template parameter: reading `lo` there cost the int8 kernel registers (spill 768 -> 928 bytes) and
global8 decode 6%; without them it is the old kernel. `eklow-attn-test` runs each kind again (`+img`) with every token
carrying its range and a quarter of each slot's second chunk an image seeing to its end, those rows against a host
reference in double: within the kinds' bands (rel L2 1.0e-4 and 3.6e-4 fp16, 8.9e-3 and 9.0e-3 int8, as without).

EmbeddingGemma 2 now runs on these kernels: a pass's inputs back to back in one slot of an fp16 cache (identity page
table), each input in chunks of up to 2,048 tokens that see their own input, at most 256 inputs a pass (the bounds
keep the segment buffers and query tiles to ~120 MB with the cache at 8,192 tokens). Its global layers, one K/V head
of 4 query heads at head 512, get their own instantiation. Through the server with production flags (as in "in
GEMMs"):

| | before | now |
|---|---|---|
| 16 inputs a request (~470 tokens each) | 3,717 tok/s | 23,201 |
| 1 input a request | 2,335 | 4,374 |
| ~5,900-token inputs, 4 a request | 610 | 18,416 |

The vectors are main's to six places (cosine 1.000000, the least over 98 inputs). One input a request is now the
request's own overhead (497 tokens in 0.106 s). The cache and scratch cost the 26B one expert at 2 x 262k: N = 49
(50). check26 is unchanged (245/256, 2.377e-2; chat 23/25, 6.872e-2), check too (31/32, 1.93e-2; chat 24/25,
5.24e-3). Alternating `eklow-attn-test` runs against main: decode the same (global8 at 16k 302-306 us against
305-308), prefill the same but the int8 sliding layers' 1024-token chunk at 16k, 1.71 ms against 1.67-1.68 (the group
kernel reads `lo` at run time; ~0.15% of a prefill chunk).

## 2026-10-27 — Gemma 4's vision encoder, on the reference kernels

Image input for the 26B and EmbeddingGemma 2 starts from llama.cpp's projector `gemma4v` (both models' mmproj files:
the 26B's 27 layers of 1,152, 16 heads of 72, BF16, out 2,816; EmbeddingGemma 2's 16 of 768, 12 heads of 64, Q8_0,
out 512). `model::VisionGemma4V` (from `m7/vision`) follows `tools/mtmd/models/gemma4v.cpp` and `build_vit` at the
oracle's revision on the reference kernels: the patch embedding, x/y position tables, 2D NeoX RoPE (base 100, a head's
halves by column and row), unweighted V norm, attention scale 1, post norms, 3 x 3 average pooling, sqrt(n_embd),
std_bias / std_scale, an unweighted RMS norm and the projection. Neither file sets `use_gelu`, so the FFN is
llama.cpp's fallback, gelu_quick. `image::prepare` (from `image-input`) decodes with the stb_image llama.cpp vendors
and resizes as mtmd does (a token budget, 70 to 1,120, default 280; Pillow's bicubic in fixed point). The oracle gains
`--image-tokens N --encode-only` (mtmd's encoder on the CPU, rows and taps), `eklow-vision` encodes an image, and
`tools/ref/compare_rows.cpp` compares rows.

Token counts equal llama.cpp's on every image. Against the stock oracle the rows miss the gate on their tail rows
(26B min cosine 0.994-0.998, total rel L2 1.2-1.9e-2; EmbeddingGemma 2 to 0.32 on one row of one image, 3-9e-2): ggml's
CPU backend rounds activations to bf16 / q8_0 and gelu and im2col through fp16, and the stock oracle differs from the
same oracle on F32-converted weights by as much as eklow does from it. Against the F32-weight oracle (280 tokens):

| | cosine min / mean | rel L2 worst row / total |
|---|---|---|
| 26B, test-1 / tall / wide | 0.99715 / 0.999932, 0.99986 / 0.999983, 0.99954 / 0.999995 | 7.6e-2 / 1.2e-2, 1.7e-2 / 5.7e-3, 3.0e-2 / 3.3e-3 |
| EmbeddingGemma 2, the same | 0.99985 / 0.999997, 0.99994 / 0.999997, 0.99997 / 0.999999 | 1.7e-2 / 2.5e-3, 1.1e-2 / 2.7e-3, 8.2e-3 / 1.2e-3 |

Layer by layer (26B, tall) the difference grows smoothly from 1e-4 to 1.4e-2, no step. The encoder is judged against
the F32-weight oracle; the 26B's one row at 0.997 is left to the end-to-end check (the model's answers about images).
The reference kernels are correctness only: 7.5 s for 72 tokens of the 26B, 41 s for 270, EmbeddingGemma 2 148 s for
1,080 (llama.cpp's CPU: 4-19 s); one work-item per output and a serial attention.

## 2026-10-27 — the vision encoder on the matrix units

The reference encoder took 41 s for a 270-token image of the 26B. Now (`src/model/vision_gemma4v_fast.cpp`, the
default; `--ref` and the constructor flag keep the reference path) every matrix runs on xmx's fp16 GEMM (BF16 as F16,
Q8_0 as Q8_0; Q, K, V as one weight, gate and up as one, the FFN padded 4,304 -> 4,352), attention on a new dense
kernel (`src/kernels/vision_attn.*`: the long-prefill path's two GEMMs per segment of keys, cut for heads of 64 and
72, the latter padded to 96, several heads a launch, the segment length chosen so a launch has ~128 work-groups), and
the elementwise work in a few fused kernels (a prep kernel for the per-head norms and 2D RoPE writing the attention's
tiles; post-norm, residual and the next norm after each GEMM; pooling, std scale and norm together). The weights stay
in pinned host memory (1.1 GB for the 26B), converted once at load, and each layer is copied into one of two staging
buffers on the card while the layer before computes; the card holds the encoder only while it encodes (`release()`
frees it), and `reserve()` / `card_bytes()` let a server count it.

| | tokens | now | reference |
|---|---|---|---|
| 26B | 72 / 130 / 253 / 270 | 0.136 / 0.171 / 0.271 / 0.28 s | 7.5 / 13.2 / 34.7 / 41 s |
| 26B | 1,080 (budget 1,120) | 1.40-1.47 s | > 900 s |
| EmbeddingGemma 2 | 130 / 270 / 1,080 | 0.047 / 0.082 / 0.51 s | - / 6.8 / 148 s |

Against the F32-weight oracle the rows are closer than the reference path's (26B worst rows 1.4-2.4e-2 rel L2 from
1.7-7.6e-2, totals 3.3-5.3e-3; EmbeddingGemma 2 totals 1.4-1.9e-3): every mean cosine and total passes the gate.
Card memory while encoding: the 26B 282 MiB at the 280-token budget, 432 at 1,120 (staging 2 x 40.6, attention operands
94 and scratch ~82, residual 47, GEMM scratch 80); EmbeddingGemma 2 183 and 264; at rest 8.4 and 1.7 MiB. Where a
253-token 26B image's 270 ms go: attention 62-73 ms, GEMMs 76 (28-41 TFLOPS), elementwise ~55, and ~70 that is the
streaming: the copies (1.1 GB at ~12 GB/s) overlap compute in time, but DMA slows the kernels beside it (without the
copies, as a diagnostic, 195-210 ms; the same with the copies issued up front, 2 or 3 buffers ahead, on the copy engine
or a second queue). At 1,080 tokens attention is 61% (~14 TFLOPS counting the real 72 dims): its K blocks are 3 dpas
deep against 16 at head 512, so the epilogue weighs more; that and a resident-weights option are what is left.

## 2026-10-27 — image input through the server

`eklow-server --mmproj GGUF` (chat) and `--embed-mmproj GGUF` (embeddings), `--image-tokens N` (70-1,120, default 280,
Google's `max_soft_tokens`; llama.cpp's server defaults to the projector's 1,120). Chat takes OpenAI `image_url` parts
with base64 `data:` URLs (JPEG, PNG, GIF, BMP; WebP and http(s) refused with a 400, nothing is fetched); embeddings take
an input item that is an array of `text` / `image_url` parts or llama.cpp's `{"content": [parts]}`.

What llama.cpp does, from its source at the oracle's revision and checked by running it (llama-server and the oracle,
CPU): the server turns an `image_url` part into a media marker in the message's text (text parts joined by newlines,
none around a marker), the template runs on that string, and mtmd tokenizes the text before and after each marker on
its own with `<|image>`, the rows and `<image|>` between, no newlines, BOS (and EOS for embeddings) added. Image rows
are fed unscaled; the 26B has no per-layer inputs, and EmbeddingGemma 2 makes its per-layer inputs from the rows like
from any row. Gemma 4's `non_causal_type` is SWA-only: on the sliding layers each image row sees the whole image (and
the window back), the global layers stay causal.

eklow: `Chunk::images` (spans of rows in place of lookups; on the sliding layers those tokens' `hi` is the span's last
position, through `attn::Tokens::lo, hi` when a step holds any), the scheduler never splits an image across chunks and
cuts a reused prefix back to an image's start, and an image's positions hold ids below zero derived from a hash of its
bytes (and budget) and the row, so that prefix reuse tells images apart. Each image is encoded on its request's thread
with the scheduler held (`Scheduler::Hold`), one at a time per encoder, and the host rows of the last six are kept by
hash (a conversation resends its images every turn). The encoders' card memory is reserved before the experts are
placed: encoding inside the 1 GiB margin and releasing after each image would keep the experts, but the margin is what
long requests allocate into later (stage 3a: 0.04 GiB lost the device), and an image can arrive during one. 26B 282 MiB
at 280 rows; EmbeddingGemma 2's projector at 1,120 rows, 264 MiB, because `reserve(280)` on it once gave NaN embeddings
for some images (test-1, tall; `reserve(400)`, `reserve(1120)` and no reserve did not). That did not reproduce in three
later server runs at `reserve(280)` (fresh, and after chat images, test-1 / tall / wide twice): the workaround stays
until it is understood. On the 26B at production flags the encoders cost N = 44 experts a layer (49 without them), 41
with `--image-tokens 1120`.

Against llama.cpp: token ids and image spans equal for one image, two, and a conversation with an image in an earlier
turn (llama-server's `prompt_tokens` 160, 354, 109, as eklow's). The 26B's logits over the 90 positions after a
130-row image, from the oracle's own rows: top-1 77/90, mean KL 6.3e-2 (within check26's band); from eklow's rows
(1.6e-2 from the stock oracle's) 0.12; with the image forced causal 0.25. A two-image prompt reads 0.25 (median per
position 0.02) from either row set, and eklow's two runs with the two row sets differ from each other by the same
0.26: the 26B's routing is chaotic at this size, not a different computation. Embeddings of images against
llama-server: cosine 0.99966-0.99996, token counts equal; string inputs against main: 1.000000. check, check26 and the
attention test unchanged.

End to end at production flags: an image encodes in 0.14-0.18 s at 280 rows (1.44 s at 1,080), first token 0.3 s
after a 130-row request; a second turn reuses the prefix with the image (`prompt 297 (149 cached, 130 image)`); two
different same-size pictures are told apart. The 26B described test-1 as the New York Times front page of July 21,
1969, "MEN WALK ON MOON", and a 1,080-row IDE screenshot as a C++ file in an editor with a build log, both right.

## 2026-10-27 — structural tokens only where they parse

The 26B, through son-of-anton at 46k tokens of context (request `chatcmpl-48ecc99c`, 21:25), wrote `<channel|>` in the
middle of a word of its answer ("doesn'"): the end of a thought channel, with no channel open. The output parser
refuses a special token its state cannot take and the server shows the refusal in the content, so the answer ended in
"[malformed tool call: unexpected <channel|> in content]". The model does this by itself (the owner has seen such
slips under llama.cpp); eklow's arithmetic is within the oracle's noise.

Gemma 4 has 24 special tokens (17 control, 7 user-defined), all structural. `OutputParser::banned()` lists, for the
parser's state, the ones it would refuse: in content all but `<|channel>`, `<|tool_call>` and the turn's ends; in a
channel's name all but the ends; in reasoning all but `<channel|>` and the ends; in a tool call all but `<tool_call|>`
and `<|"|>`. The sampler drops them before anything else (from the tool grammar's allowed set too), so the model
takes its next choice instead. llama.cpp samples them and its parser copes as it can. `eklow-grammar-test` checks that
in each state the banned set is exactly what the parser refuses (96 of 96 state and token pairs).

The sampler took 1.2-1.8 ms a token (on the host, between two decode steps of ~27 ms): every one of the 262,144
candidates went into an array for `nth_element`. Dropping the bans from that array cost another 0.33 ms, as did
setting them to -inf (`nth_element`'s pivots on that data). Top-k now keeps the k best in a heap during one pass over
the logits, skipping the bans by comparing each id with the next one: 0.21 ms with or without bans, and the same picks
as before (900 of 900 against main's sampler over greedy, top-k 64 and none, top-p, min-p and penalties, ties
included).

## 2026-10-31 — Qwen3.6-35B-A3B in place of Gemma 4, with DFlash 2

The owner asked to drop Gemma 4 12B and 26B A4B for Qwen3.6-35B-A3B finetunes served with DFlash 2 speculative
decoding, trying several; Ornith-1.5-35B-A3B (ornith-ai, revision 10fbf86f) first. Its model card claims large gains
over stock Qwen3.6 on agentic coding (SWE-bench Verified 79 against 73.4, Terminal-Bench 2.1 67.8 against 52.5), but
every number there is the vendor's own, its Qwen3.6 baselines included, and no independent comparison or
contamination check existed on this date (one private 30-task test: 15 against 13). So both are served and measured
here: stock `Qwen/Qwen3.6-35B-A3B` (995ad96e) and Ornith, the same architecture (their configs differ only in metadata,
their tokenizers not at all), with eklow's fidelity checks and the owner's own evals, and the numbers published.
EmbeddingGemma 2 stays (production embeddings use it), and with it Gemma's tokenizer and vision encoder.

**The model** (llama.cpp's `qwen35moe`, which the oracle's pin ea0c4c2c runs, with DFlash 2 since PR 27342): 40 layers
of hidden 2048; every 4th (3, 7, ..., 39) gated attention with 16 query heads and 2 K/V heads of 256, IMRoPE over 64
dims at base 1e7, the output scaled by a sigmoid gate from the query projection; the other 30 Gated DeltaNet (16 key
heads and 32 value heads of 128, a 4-tap causal conv, a 128 x 128 fp32 state per value head); every layer 256 routed
experts of 512 (softmax, top 8, renormalized, SwiGLU) beside a shared expert of 512 under a sigmoid gate; an untied
head over 248,320 tokens. 35B parameters, 3B active a token; the routed experts are 32.2B of them.

**Memory at 2 x 262,144.** KV exists only for the 10 attention layers: 10 x 2 x 2 x 256 values a token, 5.6 GiB for
both slots in int8 with fp16 scales (the 26B's was 6.4). The DeltaNet state is ~60 MiB a slot. The experts are 18.1 GB
at 4.5 bits a weight, so after ~1.5 GB of dense weights (at 8.5), the head (0.4 GB, Q6_K), the KV, the draft (~0.5 GB)
and the 1 GiB margin, roughly 70-80 of each layer's 256 stay on the card, chosen by a routing profile as the 26B's
were, and the rest (~13 GB) are computed by the CPU from pinned memory: on fiona's 30 GB that fits, tightly.

**Weights.** The format is chosen by quality per byte among those the card runs well, and eklow gets the kernels for
it (the owner: what matters is what the hardware supports, not what eklow implements today). Decode reads every
weight it uses once a token at up to 399 GB/s, so bits per weight decide its speed; the matrix units take int8 and
int4 operands 32 deep, so formats with 32-weight sub-blocks and a scale (Q4_0, Q4_1, Q4_K, Q5_K, Q8_0) go straight
into the int8 decode path, a min costing one more term from the activations' block sums; Q6_K (16-weight
sub-blocks) and IQ4_XS (a 16-value table per nibble) need an unpack step first, which decode's spare arithmetic
covers; prefill dequantizes any of them to fp16 in shared memory. K-quant kernels also let eklow serve the published
Q4_K_M files of other finetunes as they are. The candidates (the published Q4_K_M, Q4_K_S, IQ4_XS and Q4_0, and
mixes made with the oracle's converter and quantizer under bartowski's importance matrix) are measured by KL against
Q8_0, with the experts' bytes (what fits on the card, what the CPU reads per cold expert) and the dense bytes (what a
decode token reads) counted apart (`tools/weights/`, `qwen/weights` branch). If the winner is a file of our own,
the owner hosts it on Hugging Face (uploaded from son-of-anton, which holds the key).

**DFlash 2** (Inco AI, August 2026; z-lab `dflash/model.py`): a 6-layer Qwen3 draft over the target's hidden states
from layers 1, 6, 11, 16, 22, 27, 32, 37 (concatenated, projected by `fc`, normed, written as K/V into the draft's
sliding cache once a token is committed), drafting a block of [last token, MASK x (B-1)] in one pass, non-causal within
the block, with a two-tap grouped dynamic convolution around each layer's attention and MLP, and a selector that walks
the top 16 candidates at each position with low-rank codebook scores (predecessor x hidden x successor). The target
verifies the block; acceptance is rejection sampling against the selector's distribution. Ornith's own draft
(ornith-ai/Ornith-1.5-35B-A3B-DFlash) is DFlash 1, not 2. Two DFlash 2 drafts fit: `incoai/Qwen3.6-35B-A3B-DFlash2`
(51ef7b69, the authors', trained on stock Qwen3.6; block 8, window 2,048; 5.21 / 4.90 / 4.41 tokens accepted a verify
on GSM8K / HumanEval / MT-Bench at temperature 1, SGLang) and `jzinno/Ornith-1.5-35B-A3B-DFlash2` (9b4852c0, a
community draft trained on Ornith's outputs; block 16, window 4,096; ~4.0 greedy at 10 drafted tokens). The owner: use
Inco's, and the community one if it is better; llama.cpp's acceptance for the four pairs is measured first as the
reference eklow's implementation will be held to. Both drafts use sliding attention in every layer, so their cache
stays a few tens of MB however long the context.

**The DeltaNet on the card.** Each column of a value head's state updates independently given that token's k, q, gate
and beta, so one recurrent kernel can serve prefill, decode and verify alike: a thread holds a slice of columns and
walks its slot's tokens in order. By estimate ~0.2-0.3 us a token, 30 layers of a 2,048-token chunk ~15 ms against
~400 ms for the rest of the chunk, so the chunked (WY) form is left until measurements ask for it (`qwen/gdn` measures).
A verify block must leave the state as if only its accepted tokens had run: rather than copying states, a step keeps
the inputs of tokens it leaves pending and the next step replays the accepted ones onto the committed state before its
own tokens. Prefix reuse cannot truncate a recurrent state, so the server will keep snapshots of a slot's state (~60
MiB, copied to pinned host memory in ~6 ms) where conversations diverge (the end of a prompt); Ornith's template
re-renders earlier reasoning exactly as generated, which helps.

**The card.** Development needs fiona's A770M for long stretches, and the owner chose to stop production for the
duration: `eklow.service` (the 26B) stopped 2026-10-31 17:40. The work happens on `qwen/*` branches merged into
`qwen/main`; main keeps the 26B until the new model serves, then the Gemma 4 chat code goes.

## 2026-10-31 — the Gated DeltaNet's serving kernels

`src/kernels/gdn.*` (`qwen/gdn`, merged): everything between a DeltaNet layer's input matmuls and `ssm_out`, for steps
holding several slots' tokens. Two forms with one layout and interface: for up to 16 new tokens a slot (decode, verify
blocks) one fused kernel, a work-group per (slot, value head) in 32 KB of shared memory (conv, silu, l2 norm, the
recurrence, the gated norm, the quantization for `ssm_out`); for longer steps three (prepare, scan, gated norm), the
scan's threads each holding two columns of a head's state in registers and walking the slot's tokens. The recurrence is
llama.cpp's with the decay folded in (`kv = eg S^T k; d = beta (v - kv); o = eg S^T q + d (k.q); S = eg S + k d^T`);
value head h reads key head h % 16 (the converter's tiled order).

Rollback: a verify block runs with `commit = 0` (outputs from the committed state walked through the block in
registers, nothing written back, the tokens' post-conv inputs and raw rows saved as pending); the slot's next step says
how many were accepted and the scan replays them first through the same loop. Against a twin that ran only the
accepted tokens: 1,524 of 1,524 comparisons bit-identical per form (blocks of 2-16, every acceptance count, 200-block
random chains), and a mutated replay fails it. A separate replay loop did not stay bit-identical (IGC fused the
multiply-adds differently), hence the one loop. The fused and split forms agree to a few ulp, not bitwise. Against a
double emulation in llama.cpp's op order over 4,200 tokens: rms error / rms signal 1.4e-7 on the output, 1.3e-7 on the
state, no drift; 4e-6 at the edges (decay from 0 to below -100, beta saturated).

Measured (`eklow-gdn-test`, fiona, GPU time for 30 layers): decode 0.59 ms (0.66 wall), two slots 1.0 ms; verify blocks
of 8 and 16 tokens 0.79 and 0.96 ms; a 2,048-token prefill chunk 84 ms (138 ms for two slots at once); a slot's
state (64 MiB) to or from pinned host memory in 6 ms, exact. Decode sits at about twice its state traffic (2 MiB read and
written a layer, 316 us for 30 layers at 399 GB/s). Prefill is the weak part: ~1 us a token and layer, not the 0.2-0.3
estimated, about 17% of the ~400 ms the rest of a chunk was estimated at. The scan is bound by its threads' loads of k and
q (each thread takes its own 1 KB a token; an Xe-core delivers 64 B a clock); with them removed it runs at 0.58 us.
Four columns a thread halve that traffic but leave one slot only 1,024 threads (slower for the common case). Untried,
in order: carrying the decay's running product instead of rescaling the state every token, k and q in fp16, the chunked
form on the matrix units.

## 2026-10-31 — Qwen's weight formats on the card and the CPU: what each costs

`qwen/mm`. Every format the `qwen/weights` candidates use now has kernels on both: Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS
beside Q4_0, each at the bytes per weight of ggml's own (8.5, 4.5, 5.5, 6.5625, 4.25 bits; Q4_0 4.5). Raw output of
every number below: `docs/bench/qwen-mm-*` and `xmx-fiona-2026-10-31.*`; the tools are `eklow-xmx-bench`,
`eklow-qfmt-test` (card) and `eklow-cpu-qgemv-test` (CPU).

**What the matrix units take** (`eklow-xmx-bench`, extended). Every integer operand pair runs and every one at the rate
of its larger operand, s8 x anything 197.6 TOPS, s4 x s4 and u4 x u4 395.3: s8 / u8 activations against s8, u8, s4,
u4, s2 and u2 weights (a 2-bit operand does not double the rate against s8). B's layout follows one rule, a dword
holds 32 / bits consecutive k of one column, dword (k / G) * 8 + n, for all of them (the s8 x s4 finding generalizes;
checked against a CPU reference for all 16 pairs). fp16 x bf16 mixed, and tf32, are refused by the compiler's
static_asserts; the 16-wide execution size compiles and runs on DG2 (native is 8; not checked further). This is what
makes the formats cheap: Q4_K and Q5_K feed the nibbles to the u4 dpas as they are (the minimum comes off with one
more dpas against a tile of ones, which sums the activation block), Q5_K's fifth bit goes through a u2 dpas whose
operand is two bit-masks of one stored word, and Q6_K's low 4 bits and high 2 bits through a u4 and an s2 dpas (the
xor of the stored field makes q - 32 = low + 16 s2), each on one 16-weight half of the tile (the other half of the B
operand zero), so no format unpacks to bytes. Only IQ4_XS needs a lookup.

**Decode GEMV** (int8 activations per 32-block as before; `Weight` repacked per format at load into tiles of 8 columns
x 32 K plus per-superblock records, `src/kernels/xmx_fmt.hpp`; one schedule for all: a work-group of T threads per
8-column group splits K and merges in shared local memory; 1 row dpas with repeat count 1, 2-32 rows 8-row tiles).
GB/s of weight read, one row (the card reads 399): attn_qkv 2048 -> 8192: Q4_0 279, Q8_0 303, Q4_K 269, Q5_K 286,
Q6_K 295, IQ4_XS 161; the head 2048 -> 248,320: 367, 364, 354, 358, 357, 218. Every format but IQ4_XS reads at the same rate as
Q4_0's, so a decode token's time follows the bits per weight; the small matrices (an expert's 0.6-1.2 MB) are
launch and latency bound at ~8-9 us a call whatever the format. The grouped GEMVs of the experts (256 experts,
distinct ones read, P = 8 pairs, gate|up + SwiGLU): 196 (Q4_0), 243 (Q8_0), 178 (Q4_K), 194 (Q5_K), 208 (Q6_K), 122
(IQ4_XS) GB/s, so per byte Q4_K costs 10% more than Q4_0 and per weight (bits / rate) Q5_K +23%, Q6_K +37%, Q8_0 +52%,
IQ4_XS +52%. At 16 and 32 rows
(a verify block) the K-quants' scale work shows: attn_qkv at 32 rows 98-107 GB/s against Q4_0's 134 and Q8_0's 176.
- **IQ4_XS** is bound by its table: the 16-value int8 table is looked up per packed byte (a 256-entry table of int8
  pairs in shared local memory, one gather lane for two weights, 16-bit entries +3-4% over 32-bit). With the gather
  taken out (wrong results) the kernel reads 238 / 341 GB/s (qkv / head) instead of 161 / 218. Register-indirect
  `iselect` as the lookup is slower still (211 GB/s as an arithmetic ceiling, in registers with free memory), a
  16-bit select tree 358, the gather 730; all the chunk's gathers issued together before the dpas: -8%. At 4.25 bits it
  costs as much time as Q8_0 does at 8.5 on the grouped GEMVs.
- The Q6_K head: the dpas GEMV (int8 activations) reads at 357 GB/s at 1-8 rows, `fast::matmul_q6` (fp32
  activations, one sub-group a column) at 253 GB/s at one row, 150 at two, 46 at eight: 1.4 / 2.4 / 7.6x faster. The
  price is int8 activations on the head (1e-2 of the output vs fp32 activations); not wired into the engine.

**fp16 GEMM** (dequantized to fp16 in shared memory per format, `GemmDec` in `xmx_fmt.hpp`; scales rounded to fp16 as
Q4_0's, so ~4e-4 of the fp32 product, against ~2e-4 for Q4_0): at 2,048 rows attn_qkv 54.5 (Q4_0), 51.2 (Q8_0), 49.8
(Q4_K), 49.1 (Q5_K), 49.6 (Q6_K), 47.8 (IQ4_XS) TFLOPS; the grouped expert GEMMs (2,048 tokens x 8 of 256 experts,
tile 128, gate|up + SwiGLU epilogue, TFLOPS on real pairs) 27.1, 24.8, 26.5, 23.9, 24.1, 16.4. The K-quants cost 8-9% of the
GEMM at the big shapes, IQ4_XS 12% there and 40% on the experts. The 32-row-tile grouped kernel spills 256-1,216 bytes
for the new formats (the Meta registers); tiles 64 and 128 do not.

**SwiGLU**: `matmul_geglu`, `matmul_geglu_grouped`, `matmul_geglu_grouped_dense` and `matmul_geglu_grouped16` take a
`Glu` (default Gemma's GeGLU, existing callers unchanged); the GEMM epilogue and the int8 requantizing kernels branch
on it. Checked against the fp32 silu(gate) * up of the dequantized halves.

**CPU** (fiona's i7-12700H, AVX-VNNI, ggml's bytes read in place; `src/cpu/qgemv.cpp`; the same int8 activations):
its two DDR4 channels read 43 GB/s (8 threads and up; 25 on one). One cold expert's FFN (gate|up GEMV, SwiGLU,
requantize, down GEMV; 1.67-3.34 MB), best of 1-16 threads, one input: Q4_0 44 us (40 GB/s), Q4_K 45, IQ4_XS 42, Q5_K
53, Q6_K 64, Q8_0 77 us (43.5 GB/s): every format reads at the DRAM rate, so time follows bytes (the pshufb lookup of
IQ4_XS costs nothing here). With 8 and 16 inputs (tokens of a verify block that pick the same expert) it is arithmetic
bound: 122-156 us and 233-290 us, 15-19 us a token against 42-77 for one: sharing the read makes a block of eight cost ~3
singles. Q4_0 is the fastest there (233 us at 16 inputs), Q8_0 next (251: its sign trick has fewer ops than the K-quants'
scale work), then Q4_K 267, IQ4_XS 278, Q6_K 280, Q5_K 290.

**Correctness**: every kernel against ggml's own dequantization at the fp32 activations (1e-2 up to 32 rows, 2-5e-4
above) and an exact emulation of the arithmetic on the card's own int8 activations (<= 1 float epsilon of the sum of
absolute terms, ~1e-6), on real tensors (Gemma 12B requantized by llama-quantize to each format) and random valid
blocks, plus grouped, interleaved gate|up, `rows_of` views, and the grouped GEMMs against the dense path (bit-equal).
An early emulation that quantized the activations on the host showed 2-4e-4 outliers: a quantization tie rounds either
way by an ulp of the reciprocal, the same as the old 5.8e-4 at `attn_output` 16 rows. Gates: `bench.sh kernels`
unchanged (same numbers as main), `attn` all ok.

**Which formats are cheap enough** (card and CPU costs alone): the card reads Q4_K, Q5_K, Q6_K and Q8_0 at Q4_0's
rate, so an expert in Q4_K costs 10% more decode time than in Q4_0 at the same bytes and the CPU none; Q5_K and Q6_K
cost about their bytes (+22% and +46% on the CPU, +23% and +37% on the card's grouped GEMVs); Q8_0 is for the dense matrices
(1.9x the bytes of 4.5 bits) and is the fastest per byte on the card; IQ4_XS saves 6% of the bytes and costs 1.7x the
card's decode time and 40% of its expert prefill, though the CPU reads it as fast as Q4_0. The dense matrices and
the head are 1.5 GB of the ~20, read once a token at 300-360 GB/s whatever the format: their cost is their bytes.

## 2026-10-31 — Qwen3.6's text layer

`qwen/text` (merged): the tokenizer (`src/text/tokenizer_qwen.*`), both chat templates (`chat_qwen36.*`: stock
Qwen3.6's and Ornith's, chosen by the template's exact text, anything else refused), the output parser
(`output_parser_qwen.*`) and the tool-call grammar (`src/serve/tool_grammar_qwen.*`), held to Hugging Face as the
Gemma ones were (transformers 5.17, tokenizers 0.23.2). The rule from the Gemma port stays: request text never becomes
an added token, special or not (`<think>` or `<tool_call>` typed by a user are characters).

- **Tokenizer**: added tokens, NFC, the pre-tokenizer's regex written by hand over code points, byte-level BPE. Against
  `tokenizers`: 648,044 strings / 14.4M tokens encoded and 1.36M decodes, 0 differences; every code point in 17
  contexts (18.9M strings), 0. 26-31M tokens/s on one core. Hugging Face's NFC is Unicode 9 (the Rust crate's data),
  not 16: with Python's full tables 371 of 10.2M probes differed. The generator leaves out what the installed
  `tokenizers` does not know (120 combining classes, 21 decompositions, 21 compositions), so eklow matches Hugging
  Face; regenerate if `tokenizers` moves (`tools/ref/qwen_classes_check.py` shows it). The GGUF marks 33 tokens
  special against tokenizer.json's 26 (7 audio / TTS ones, plus 243 unused `[PAD...]`): those are plain text in encode,
  nothing in decode, and never sampled.
- **Templates**: 39,177 cases per variant (5,177 written for the branches, 34,000 random), 0 differences, and 7.8M
  tokens of ids, 0. Ornith's repo ships stock's `tokenizer_config.json` byte for byte, stock template inside, while its
  own is `chat_template.jinja`, which transformers uses; llama.cpp's converter takes the former, so **an Ornith GGUF
  converted as-is carries stock's template** (it drops earlier reasoning that Ornith's keeps). And the official Ornith
  GGUFs (`ornith-ai/Ornith-1.5-35B-A3B-GGUF`) carry a third, Unsloth's edit of Ornith's (a `developer` role, two
  system messages merged, arguments by mapping test). So the server takes the template variant as an option when the
  file's is not one eklow knows, and renders the model repo's own template.
- **Parser**: generation starts in the reasoning (the prompt ends `<think>\n`), then content, then
  `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>` calls. Values go
  back to JSON by the request's schema, after vLLM's `qwen3_coder` parser with three differences: a string parameter's
  "null" stays the string, 5.0 stays 5.0, a value that does not parse as its type stays text (vLLM makes a bad boolean
  False). 40,000 rendered turns (60,078 runs, 72,022 calls) parse back exactly. One hole no parser can close: a string
  value containing `</parameter>` followed by `</function>` or `<parameter=`.
- **Grammar**: a byte automaton keeping calls in the template's shape: declared tools and parameters (each once,
  required ones before `</function>`), free text for string parameters, JSON of the declared kinds for the rest, enums
  exact. 20,432 valid calls accepted token by token as Hugging Face tokenizes them, 12,000 mutated ones refused at
  their first bad token, 40,000 random walks closed into calls the parser accepts; bans equal refusals on 828 of 828
  (state, special token) pairs.

## 2026-10-31 — Qwen3.6's reference forward, and what the engine is held to

`qwen/ref` (merged): `src/model/qwen35.*`, `eklow-ref-run` on qwen35moe, and the reference kernels it needs
(`ref.*`: the causal conv, l2 norm, the gated delta rule, the gated norm, SwiGLU, the MoE's gathers; `ref::matmul`
dequantizes Q4_K, Q5_K and IQ4_XS as ggml does, bit-identical to the gguf package on real tensors for Q4_0, Q4_K, Q6_K,
Q8_0). A layer's weights (~450 MB) go to the card as the layer runs: the file is larger than the card.
`eklow-oracle` runs qwen35moe unchanged; `nix/oracle-cuda.nix` builds it against llama.cpp CUDA for e-desktop's 4090.

Layout facts (llama.cpp's graph and converter): attention layers are those with (l + 1) % 4 == 0; `attn_q` interleaves
256 query and 256 gate columns head by head; DeltaNet value head h reads key head h % 16; the GGUF's norms carry the
+1 except `ssm_norm`; "attn_post_norm" is the pre-MoE norm (`x2 = x + attn(rmsnorm(x)); x = x2 + moe(m) + shared(m)`,
m = rmsnorm(x2) * post_attention_norm), no norm on sub-layer outputs; RoPE is NeoX over the first 64 of 256 dims at
base 1e7 (IMRoPE with equal position components); the MoE renormalizes its top 8 by their sum (floored at 2^-14), the
shared expert is scaled by sigmoid(m . ffn_gate_inp_shexp) and added.

Checks (prompts tokenized by the oracle: `long`, DESIGN.md as a user turn with thinking on, 2,573 tokens; `chat`, 27):
- A tiny random qwen35moe in F32 (4 layers, the real tensor names): every tensor of every layer within 1e-7..5e-6 of
  llama.cpp CPU, logits 27/27 at KL 1.7e-11: no head order, norm or rope convention is off.
- The real files: layer 0's dense tensors within fp32 rounding of llama.cpp CPU (4e-7..5e-6 at `long`, where its CPU
  matmuls run in float); the first difference is the routed experts (8e-3, ggml's int8 activations), and `l_out` then
  grows smoothly to ~9e-2 at the last layer, with no step at a layer-type boundary.
- Logits, last 256 positions of `long` / all of `chat` (stock EK8): llama.cpp CPU against CUDA 231/256 top-1, mean KL
  9.7e-2 (median 6.8e-3) / 26/27; CPU against the reference 243/256, 1.18e-1 (4.1e-3) / 26/27, 3.5e-4; CUDA against the
  reference 228/256, 1.51e-1. Ornith EK8, a less certain model on the same text: 203 / 214 / 203 of 256. The mean is a
  few positions' (the digits of dates in DESIGN.md, 1-9 nats of entropy, where another set of experts flips a digit).

So, as with the 26B, llama.cpp's two backends are no closer to each other than either is to the reference, and the
fp32 reference is the engine's ground truth. The gate for the engine against it (from the CPU-CUDA distance, stock
EK8): `long` top-1 >= 225/256, mean KL <= 1.2e-1, median <= 1e-2; `chat` top-1 >= 25/27, mean KL <= 2e-3; Ornith
`long` >= 195/256, mean KL <= 2e-1. Judge by top-1 and median: three positions move the mean ~5x. Dumps on fiona:
`~/eklow-oracle-qwen36/`, `~/eklow-ref-qwen36/` (`NOTES.txt` has the files' sha256). The reference takes 19 s on
`chat` and 139-163 s on `long`.

## 2026-10-31 — the DFlash 2 draft on the card, and lossless acceptance

`qwen/dflash`. `src/model/dflash2.*` (config, weights from the draft GGUF, `Dflash2Ref` the fp32 reference forward,
`Dflash2` the serving forward in `dflash2_fast.cpp`), `src/kernels/ref_dflash.*` and `dflash.*`, `src/serve/spec.*`
(walk over the selector's lattice, greedy and rejection-sampling verify), `tools/dflash_test/` (`eklow-dflash-test`
torch|fast|accept|matmul|time, `eklow-spec-test`, `ref_torch.py`). Shared files touched: `attn::attend` gets head 128 with
4 query heads per K/V head (fp16 ring only: three lines), `Sampler` gets `distribution()` (sample() draws the same
tokens as before: 55,000 of 55,000 equal to the previous implementation).

**Checks.** Reference vs z-lab's model.py in PyTorch fp32 on real target features (eklow-oracle on stock Q8_0, a 523-token
chat, layers 1, 6, ..., 37; BF16 draft file): hidden rel error 3-6e-6, lattice 1e-6, 8 of 8 greedy paths equal, for Inco's
draft at B = 8 and 16, jzinno's at B = 16, and with the window cut to 64 and 100 (ring and window logic). model.py's
draft predicts the text well (7 of 7 tokens at several positions), which also confirms the layer indices: the GGUF's
`target_layers` are the layer outputs plus one (llama.cpp reads layer inputs). Serving vs reference: the matmuls on int8
activations equal the reference on the same rounded activations to 2e-7; the whole forward is chaotic at int8 (a 1e-7
perturbation of the input moves the logits ~5%, the same as serving vs exact), so judged by what the draft does: mean
tokens agreeing with the text, 100 blocks of 8: exact fp32 3.570, serving 3.580; B = 16 Inco 4.393 vs 4.518, jzinno 4.143
vs 4.143, window 100 2.375 vs 2.375; whole greedy drafts equal in 41-97% of blocks, the rest differ at near-ties.
**Acceptance:** chi-square over 11 sampler configurations (temperature, top-k, top-p, min-p, penalties, bans, grammar,
all of them) with a poor and a near-target drafter: all pass; two deliberately broken verifies (accept-all, no residual)
fail every time; greedy sequences equal plain greedy in 20,000 of 20,000 per case.

**Timings** (A770M, Inco Q8_0, 780 MiB on the card with two slots): context injection 3.7 us a row at 1,024-2,048 rows,
0.4-0.5 ms for 1-16 rows; a block of B = 8 5.6 ms (layers 3.1, head 1.6, selector 0.8), B = 16 6.3 ms; two slots at B = 8
6.4 ms, at B = 16 11.5 ms (the head's 32-row GEMV 5.8).

**Where model.py and llama.cpp differ.** llama.cpp drafts n_max tokens from a block of n_max + 1 (the block size is the
caller's), applies an optional p_min cut on the walk, and runs its sliding window in a unified KV cache; the target-layer
ids in its GGUF are +1. Same math otherwise (the conv taps, the lattice layout, ties to the first candidate).
**Not done:** a token-for-token comparison with llama.cpp's draft (its draft graph needs a target context and the
private `llama_get_embeddings_nextn`); BF16/F16 draft files only run in the reference (xmx::matmul_geglu cannot form
fp16 outputs for few rows).

## 2026-11-01 — the serving engine for Qwen3.6-35B-A3B

`qwen/engine` (merged): `src/engine/engine.*` rewritten for qwen35moe; the Gemma 4 chat engine and its reference
(`src/model/gemma4.*`) are gone (EmbeddingGemma 2, the vision encoder and Gemma's text code stay). Steps of prefill
chunks, decode tokens and verify blocks (B <= 16 tokens with every logits row, the DeltaNet tokens left pending until the
slot's next chunk says how many were accepted, the K/V past them dropped); capture of layers 1, 6, 11, 16, 22, 27, 32,
37's outputs for the draft; `settle`, `snapshot` / `restore` of a slot's recurrent state for prefix reuse. Weights in
their file's formats (EKK8: Q4_K experts, Q8_0 dense, Q6_K head through the dpas GEMV); experts placed rank by rank by a
routing profile (`data/qwen36-experts.json`, `data/ornith-1.5-experts.json`) in the card's free memory less the 1 GiB
margin and a 1.2 GiB reservation for the draft; the cold ones on the CPU from pinned memory, the busiest streamed for
prefill. `eklow.service` stayed stopped; `server` is out of the build until the next task rewires it.

**Fidelity** (`checkq.sh`, against the fp32 reference on the 2,573-token prompt's last 256 positions, six ways: chunks of
1,024 and 2,048, the last 64 decoded, verify blocks of 8 accepting 3, mixed acceptances, blocks of 16 accepting 5): stock
EK8 238-245/256, median KL 2.2-4.5e-3; stock EKK8 237-246, 1.7-3.5e-3; Ornith EK8 201-221, 2.2-3.6e-2; `chat` 27/27,
27/27, 25/27 (mean KL 8.6e-4, 9.8e-4, 1.4e-2). Verify with replay is within the noise of plain decode. An apparent 10x
gap between EKK8's and EK8's `chat` KL (2.2e-3 against 2.2e-4) came from an earlier build and from placement: on 27
tokens the KL moves 10x with how many experts sit on the card (EK8 1.5e-4 to 1.6e-3 over 0-96 of them), in both files.

**At the production shape** (2 x 262,144, int8 KV): 6.46 GiB of weights and 5.84 GiB of KV and DeltaNet state on the
card, 7.16 GiB free before the experts, **71 of 256 experts a layer on the card**, ~12.2 GiB of cold experts in pinned host
memory. `eklow-engine-bench`, no profiling (prefill: 4,096 tokens after the depth; decode per sequence):

| | stock EKK8 | stock EK8 | the 26B in production |
|---|---|---|---|
| prefill from empty (2,048) | 1,297 tok/s | 1,402 | |
| prefill at 8k / 32k / 128k | 1,071 / 848 / 393 | 1,189 / 808 / 408 | 1,865 / 1,794 / 1,177 |
| decode, one slot, at 0 / 8k / 32k / 128k | 41.3 / 39.6 / 36.8 / 31.4 | 41.7 / 40.3 / 39.1 / 31.9 | 36.6 at 8k, 34.0 at 32k, 30.5 at 128k |
| decode, two slots, per sequence | 32.4 / 32.1 / 28.6 / 24.5 | 33.0 / 32.9 / 29.8 / 24.6 | |
| verify block of 8 / 16 at 8k, one slot | 70.9 / 112.8 ms | 67.6 / 106.4 ms | |

Decode matches or beats the 26B; prefill is behind it everywhere and a third of it at 128k. Where the time goes
(`--profile`): decode is launches plus the round trip to the CPU's cold experts (half the pairs are cold at 71 a layer:
9.3 ms of CPU a step, and the card waits 9.4 ms for routing); a verify block of 8 costs 2.8 decode steps and is bound by
the CPU (43.8 ms of cold experts; the card finished first in 38 of 40 layers), with `moe_sum` 35% of the card's part;
prefill is the streamed experts' copy and repack (41% from empty, 36% at 8k) and, deeper, the attention layers' prefill
attention (37% at 32k, 63% at 128k: the two-GEMM segments, DECISIONS 2026-10-27, exist only for head 512, and Qwen's
heads are 256). Those four are the levers.

## 2026-11-01 — prefill attention at depth for Qwen3.6: the segment path for head 256, group 8

The 26B's two-GEMM segment path (2026-10-27, "global prefill attention as two GEMMs") now also serves Qwen3.6's 10
attention layers (16 query heads over 2 K/V heads of 256, int8 or fp16 pages): `attn::reserve` takes the group, and
`run` takes the segment branch for D = 256, G = 8 when a chunk has 64 tokens or more; shorter chunks and decode keep the
flash kernels. The engine's change is the one `reserve` argument: its scratch (128 MB for a 2,048-token chunk) is
allocated before the experts are placed, so the placement's free-memory reading counts it.

- `eklow-attn-test` `qwen8` / `qwen`, 2,048-row chunk (was flash): 13.4 -> 27.6-28.3 TFLOPS at 16k, 64k, 128k and 256k
  keys; two slots' chunks at once 27.6-27.7. 4,096-key segments (kSeg, shared with head 512, whose numbers did not
  move: 27.4) against 2,048: 27.6 vs 25.6 at 16k, 27.7 vs 23.8 at 128k, so 4,096 for both heads (twice the
  probabilities' memory: 128 MB). P.V's fp16 tail mask as scalar dword masks per row removed a spill. SegQK still
  reports 32 bytes of spill, with no measurable cost.
- `bench.sh engineq` (2 x 262,144, int8 KV, 2,048-token chunks), prefill at depth 8k / 32k / 128k, tok/s:
  1,091 / 851 / 390 -> 1,180 / 1,032 / 539 (+8% / +21% / +38%); the 128k chunk's attention is ~3.9 s of 8.2 s. Decode at
  0 / 8k / 32k / 128k: 24.5 / 25.4 / 25.6 / 31.5 ms -> 24.3 / 24.9 / 25.4 / 31.2 ms; verify blocks unchanged. Cold-expert
  waits (5-7 s of the 128k prefill) are now the larger share and are the MoE worker's.
- Decode attention of these layers (split-K): the first level's blocks were fine (main kernel 585 us of 685 at 128k
  keys, ~460 GB/s of K/V), the cost was the fold between the split levels, 92 us of 750 at 128k: its work-items now run
  the dimensions fastest (128-byte reads of the partials) and folds by 8 from 8 splits up, level by level between the two
  partial buffers (fold and merge 12 us each). `qwen8` decode 128k 755 -> 690 us, 256k 1,196 -> 1,124 us, 16k 275 -> 126 us
  (391 / 478 GB/s of K/V counting the merges); a step's saving ~0.7 ms of 31 at 128k (10 layers), so the decode step at
  depth is the experts', not the attention's. Splits' count and blocks per split (kPerSplitMax 8 vs 4..16) were not
  better elsewhere.
- Gates: `bench.sh attn` every kind ok; `checkq ekk8` long 248/256 (1,024 chunks), mean KL 3.5e-2, median 2.0e-3, chat
  27/27, 9.8e-4; `checkq oek8` long 216/256, mean KL 1.08e-1, chat 25/27; `kernels` unchanged. Raw output in
  `docs/bench/*-fiona-2026-11-01.txt` (the "before" 128k profile's attn row overflowed; its engineq rows are good).

## 2026-11-01 — the MoE's speed for Qwen3.6: what bounds it (measured; one CPU kernel change kept)

`qwen/moeperf`. Raw output in `docs/bench/qwen-moeperf-*-2026-11-01.txt`.

**The cold experts' GEMVs are at the DDR wall in decode and verify.** A multithreaded AVX2 read of 2 GiB gives 38-41 GB/s
on fiona's i7-12700H at 4-20 threads (`mb/bw.cpp`: 41.2 at 8, 38.8 at 16), and the microbenchmark of a verify layer's cold
work (18 distinct experts, 33 pairs, `mb`) runs at 41 GB/s. In the engine a verify block of 8 reads 712 distinct cold experts a
step (1.26 GB) in 41.7 ms of CPU: 30 GB/s; decode 160 experts in 9 ms, 33 GB/s. So the CPU phase is ~75-80% of the wall and
what is left is barriers and imbalance between the gate|up, SwiGLU and down phases. The software prefetch and the 2-3 input
passes of 708e456 already took what the cores' own latency left. Consequences: (1) copying a block's busiest cold experts
to the card does not remove bytes from DDR (the copy reads them too, once, as the CPU does), it moves the compute; (2) nothing
that is a kernel makes a verify block's CPU phase much shorter, only fewer distinct cold experts (more on the card) does;
(3) `moe_sum` in the verify profile (33-45%) is not the combine: it is the mark after `cold_prefill`, i.e. the card
waiting for the host (the combine is a few rows).

**Prefill's CPU phase is compute-bound, not bandwidth-bound**: the pairs that are not streamed (~1.8k a layer over ~120
experts of ~15 rows each) run at 8 GB/s and ~15 us a pair. The Q4_K dot now builds the superblock's 8 scales and minimums as
vectors once and takes each input's scale products through the stack as broadcasts, with the minimum terms accumulated as a
vector: **14.7 to 10.2-11.8 us a pair** (`mb`, 120 experts x 1,800 pairs; 18.9-19.2 to 16.2-16.5 at 400 pairs), results
unchanged (`eklow-cpu-qgemv-test` vs emul 1e-6; checkq ekk8 241/256 median KL 3.5e-3, ek8 238/256 4.5e-3, oek8 201-203/256,
all inside the DECISIONS 2026-11-01 ranges). In `engineq` it moves prefill from empty within noise (1,297 before, 1,315
after; CPU phase 1.07 to 0.93 s, the card's wait for the routing up by the same): at this operating point the CPU and
the card paths are balanced, so a faster CPU alone shifts the balance rather than lifting the throughput.

**The streaming cost model is at its optimum** (prefill 2,048 from empty, tok/s): `stream_cpu_us` 5 / 7 / 10 / 15 / 20 / 30 =
1,085 / 1,172 / 1,239 / 1,202 / 1,144 / 1,119; `stream_copy_us` 200 / 270 / 350 = 1,224 / ~1,240 / 1,160; `stream_min_rows` 8
the same as 16. Streaming more makes the card's path (copies, their DMA tax on every kernel, repack) the longer one
(waiting on the routing 0.4 to 1.0 s), streaming less the CPU's (1.1 to 1.4 s). Chunks of 4,096 do not help either:
the activations cost ten ranks of experts (61 of 256 on the card instead of 71) and the run gives 1,225 tok/s (CPU 2.43 of 3.34 s).
Prefill from empty: the copy of 63 experts a layer (~4.5 GB a chunk, 410 ms at the link's 10.9 GB/s) plus the repack is the
41%; the DMA tax of DECISIONS 2026-10-27 makes it also a cost on every other kernel, so the copy bytes are the lever. A
repacked pinned copy would remove the repack and the raw slots but needs a second 12 GiB of pinned memory; fiona has 30 GB.

**Not done / left**: (a) the iGPU of the 12700H (96 EU, int8 dp4a, same DDR) as a second compute device for the
non-streamed pairs; (b) a SYCL command graph or fused kernels for the decode layer's ~25 launches (the card's critical chain
between two CPU phases is ~0.25 ms a layer, 10 ms a step); (c) a smaller hot KV footprint for more experts on the card, which
is the only thing that shortens verify (each rank is 40 experts, ~71 MB, and one fewer distinct cold expert a layer); (d) the
profile `--profile` of a verify block with timeline per layer.

`engineq` after (no profile; before = the 2026-11-01 table): prefill 1,315 (1,297) / 8k 1,135 (1,071) / 32k 867 (848) / 128k
395 (393) tok/s; decode 41.3 / 39.5 / 37.4 / 31.3 (41.3 / 39.6 / 36.8 / 31.4); verify 8 at 8k 72.2 (70.9) ms, 16: 113.6 (112.8). All within run-to-run noise (fiona's
CPU is shared with the other workers' server tests): the kernel change is a CPU saving that these paths do not turn into tok/s.

## 2026-11-01 — eklow-server on Qwen3.6, with DFlash 2 and snapshots of the DeltaNet state

`qwen/serve`: `eklow-server` and `eklow-prompt` are back in the build on the qwen35moe engine, linking `eklow_spec` (sampler
and acceptance). Chat uses Qwen's tokenizer, template (stock or Ornith, from the GGUF or `--chat-template`), parser and
tool grammar; images are refused with a clear 400; sampling defaults come from `general.sampling.*`. Engine changes: none
beyond reading `Engine::head_weight` for the draft (which shares the target's head) and a 1.3 GiB `draft_reserve_bytes`.

**Speculation.** A generating slot's step is a verify chunk of its sampled token and B-1 drafted ones; `serve::verify`
decides with the slot's sampler and a grammar and parser cloned per row; two slots draft in one pass. The block is a
trade the card sets: a verify row beyond the first costs ~8.5 ms (the cold experts' CPU time grows with the distinct
experts the rows touch). GSM8K, one stream at 8k: plain 35.4 tok/s, blocks of 4 / 6 / 8 / 12 / 16 56.3 / 54.5 / 53.1 /
50.1 / 42.7 (3.5 / 4.6 / 5.3 / 6.6 / 6.5 tokens a verify); prose at 8k: 4 beats 8 by a third. Default block 4 (or the
draft's if smaller); `"speculative": N` per request (0 or false: plain). With two streams the blocks of 4 and 8 finish
the same 16 requests in the same time (449 against 428 s on GSM8K at temperature 1), so 4 costs nothing there.
Acceptance with blocks of 8, temperature 1, against llama.cpp's on the same pair: GSM8K 5.75 (5.24), HumanEval 5.43
(4.98), MT-Bench 5.02 (4.53); eklow's is higher, not lower. Through the server, 3,000 completions at temperature 1 with the
draft against 3,000 without: chi-square 17.1 on 32 degrees of freedom, p = 0.985. At temperature 0 the outputs agree for
hundreds of characters and then part at a near-tie (the int8 activations depend on the step's shape; a request alone and
beside another do the same): that is the engine's noise, not the acceptance's.

**Snapshots.** 64 MiB each in pinned host memory under `--snapshot-mib`, at the starts of the request's messages (the
prefix a next turn shares), before the generation prompt, at the last two paragraph breaks before the last message (a
document and then another question), every `--snapshot-every` tokens of a long prefill, and at the end of a generation;
a new request takes the slot and snapshot that leave the least to prefill. A 10k conversation: 9.2 s cold, next turn 0.61 s
(stock; 105 tokens prefilled) or 0.26 s (Ornith, which keeps the reasoning); a question on a read 100k document 0.28-0.31 s
against 146-159 s. Finding: the end-of-generation snapshot is unusable when the template's re-rendering of the answer
tokenizes differently from what was sampled (a sampled " D" + "amas" against the tokenizer's " Damas"; Ornith's third turn
in the bench lost 677 tokens, +1.1 s). The server now logs where a slot's sequence and a prompt part. A snapshot every
~256 generated tokens would bound the loss; not done (each needs the verify's pending state settled mid-generation).

Gates and the tables are in README "Performance" and `docs/bench/serve-*-qwen-*`: whole and streamed chat, reasoning,
tool calls, stop strings, seeds, two at once, cancel, reuse (`serve_test.py basic`, all ok with the draft, without it,
and with Ornith); needle at 88k and 167k found with two requests and embeddings at once (embeddings 91-238 ms beside the
prefills).

## 2026-11-01 — the draft for both models, and the files on Hugging Face

**The draft.** llama.cpp's acceptance (tokens per verify, temperature 1, top-p 0.95, top-k 20, thinking on, 32
requests each; `docs/bench/qwen36-dflash2-llamacpp-2026-11-01.txt`): on stock Qwen3.6 (EKK8) Inco's draft gives 5.24 /
5.08 / 4.59 on GSM8K / HumanEval / MT-Bench at block 8 and 6.58 / 6.14 / 5.49 at block 16; jzinno's (trained on Ornith)
4.59 / 3.76 / 3.87 and 5.49 / 4.08 / 4.23: Inco's is clearly better there. On Ornith (EK8) the two tie at block 8 (Inco
5.21 / 5.01 / 4.01, jzinno 5.23 / 5.00 / 3.92) and jzinno's leads a little at block 16 on two of three (6.51 / 6.27 /
4.49 against 6.43 / 6.04 / 4.59). The protocol check reproduces Inco's own numbers (5.24 / 4.98 / 4.53 against 5.21 /
4.90 / 4.41 on SGLang). On this card a verify row costs ~8.5 ms of the CPU's cold experts, so eklow runs short blocks
(the server's sweep: block 4 best, 56.3 tok/s on GSM8K at 8k against 53.1 at 8 and 42.7 at 16), where the drafts tie on
Ornith. The owner's rule ("use Inco's, the community one if it is better") gives **Inco's draft for both models**: one
draft file. Worth revisiting if verify rows get cheap enough for blocks of 16.

**The files** (the owner: no "eklow" in the names, the quant style instead; public, so fiona's Nix fetch needs no token;
uploaded from fiona, the draft's repo created by the owner):
- `ethanwtodd/Qwen3.6-35B-A3B-Q4_K-Q8_0-GGUF` @ 8db5016e: `Qwen3.6-35B-A3B-Q4_K-Q8_0.gguf` (EKK8), sha256 48cf98f4...
- `ethanwtodd/Ornith-1.5-35B-A3B-Q4_K-Q8_0-GGUF` @ a89886e0: `Ornith-1.5-35B-A3B-Q4_K-Q8_0.gguf` (EKK8 with Ornith's
  own chat template), sha256 25a68129...
- `ethanwtodd/Qwen3.6-35B-A3B-DFlash2-Q8_0-GGUF` @ 65aaab95: `Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf` (Inco's draft through
  the pinned converter), sha256 986b8f24...

The model cards carry the KL tables: each file beats the published Q4_K_M of its model (stock 0.0134 against bartowski's
0.0168 at 4k; Ornith 0.0354 against bartowski's 0.0460 and the official 0.0596). Working copies live on fiona
(`~/models`, `~/models/drafts`); e-desktop's home filesystem was at 99% and the owner had them deleted there after their
sha256 matched fiona's.

## 2026-11-02 — Qwen3.6's vision encoder (Ornith-1.5), checked against llama.cpp

Projector `qwen3vl_merger` (`model::VisionQwen3VL`, `src/model/vision_qwen3vl*.cpp`, `src/image/qwen3vl_image.*`,
`eklow-vision-qwen`): 27 layers of 1,152 (16 heads of 72), LayerNorm with bias, fused qkv with bias, "vision M-RoPE"
(pairs (i, i + 36) of a head turn by the patch's row for i < 18 and by its column for i >= 18, base 10,000), scale
1/sqrt(72), gelu (tanh) FFN of 4,304, the learned 48 x 48 table bilinearly resized to the grid with align_corners (ggml's
float arithmetic), a post LayerNorm, then four neighbours side by side (4,608) -> mm.0 -> gelu -> mm.2 -> 2,048-wide rows.
The two conv kernels (two frames) see the same picture for a still image, so they are one weight, their sum. Patches are
kept in the model's merge order (a 2 x 2 block consecutive), so output row r is the merged grid row by row.

**The projector.** `convert_hf_to_gguf.py --mmproj --outtype bf16` at the oracle's revision on Ornith-1.5-35B-A3B @
10fbf86fed7e (only `model-00001-of-00016.safetensors`, sha256 250b3b09..., holds the 333 `model.visual.*` tensors; the
converter was given a directory of the configs, that shard and an index cut to it). `~/models/mmproj-Ornith-1.5-35B-A3B-
bf16.gguf` on fiona, 902,821,920 B, sha256 5a1ad8ff16aa66f4e538b34976b36c6551c0279b06112e61e26658e110871b23 (334
tensors: the patch kernel is split in two; BF16 matrices, F32 vectors, patch kernels and position table). Against bartowski's
`mmproj-Ornith-1.5-35B-A3B-bf16.gguf` @ 64b0493d34: all 334 tensors byte-identical, only `general.*` metadata differs
(name, basename, license, tags). An F32 conversion (1.79 GB) is the oracle's projector for the checks. No `image_min/max_pixels`
keys are written: llama.cpp's own limits apply (8 to 4,096 tokens).
Stock Qwen/Qwen3.6-35B-A3B (@995ad96e, visual tensors in its shards 1-2 of 26): all 333 `model.visual.*` tensors are byte-identical to Ornith's (compared by range requests, `tools/vision/cmp_towers.py`): Ornith did not touch the tower, so one projector serves both models.

**Preprocessing** is mtmd's `dyn_size`: stb decode to RGB, `calc_size_preserved_ratio` with align 32 and the pixel limits
min/max tokens x 1,024 (llama.cpp's `--image-min-tokens` 8 / `--image-max-tokens` 4,096; eklow's tool defaults to a max of
1,024), Pillow bicubic into the target centred on black, then `(x / 255 - 0.5) / 0.5` in float. `image::qwen3vl_size` gives the
size (and so the token count) from the dimensions alone. The token grid equals llama.cpp's on all 17 images x budgets tried (up
to 4,096 tokens): 1 x 1, 17 x 9, 48 x 36, 2400 x 60, 5000 x 20, 20 x 3000, 70 x 1500, 6000 x 4000, grayscale, RGBA PNG, 16-bit
PNG, palette GIF, JPEGs. Patch embeddings agree with the oracle's to 1-2.5e-4 (its im2col rounds to fp16), so the pixels are the same.

**Encoder.** Reference: fp32 on `ref::` kernels, all weights on the card (861 MiB). Fast: xmx fp16 GEMMs (BF16 as fp16; qkv,
o, up (4,304 padded to 4,352), down (K padded to 4,320), and the merger as three more streamed pieces: mm.0's halves and mm.2),
`vattn` attention with heads of 72 padded to 96 and the 1/sqrt(72) folded into Q, fused LayerNorm/bias/residual/gelu kernels, the
picture cut and normalized on the card from the RGB bytes, the position table (pinned host) interpolated on the card. Weights are
streamed a unit at a time from pinned host memory into two 30.6 MiB staging buffers as Gemma's (`--resident` keeps all 30
units on the card instead).

| budget (big.jpg) | tokens | patches | streamed | resident | card, streamed / resident |
|---|---|---|---|---|---|
| 256 | 238 | 952 | 146 ms | 63 ms | 210 / 1,027 MiB |
| 1,024 | 986 | 3,944 | 387 ms | 299 ms | 267 / 1,084 MiB |
| 4,096 | 4,071 | 16,284 | 2.90 s | 2.83 s | 456 / 1,273 MiB |

(A run of the same binary on another day varied by 10%: 132 ms at 256 earlier; read the table as +-10%.) Streaming costs a near
constant ~65-85 ms (0.9 GB at ~13 GB/s) and saves 817 MiB, i.e. ~11 experts a layer of 256: it is the default. At 1,024 tokens
(profile, streamed): attention 136 ms (~14 TFLOPS on the real 72 dims), GEMMs 118 (27 TFLOPS), elementwise ~60, copy waits 78.
GEMM chunks of 2,048 rows beat 1,024 (+8%) and 4,096 (+4%). The card memory while encoding is mostly attention scratch (~75 MiB),
Q/K/V tiles, residual, GEMM output and the staging; the encoder frees all but 3 MiB on `release()`.

**Checks** against `eklow-oracle --encode-only` with the F32 projector (`tools/vision/check-qwen.sh`; the oracle now loads
only the vocabulary in that mode, 1.3 s instead of 20 s and gigabytes of repacked experts). The encoder is chaotic in some
rows: shifting every pixel of an image by one level (+0.4%) moves eklow's own rows by 0.08-0.12 total relative L2, with single
rows at 0.5-1.0; the stock BF16 projector in the oracle moves the oracle's rows from its F32 run by 2.0e-2 (tall, 64 tokens)
and 8.7e-2 (test-1, 256), worst row cosine 0.78. Layer by layer (tall, reference) the difference grows smoothly from 2e-4
to 6.6e-3, no step. Against that: reference vs F32 oracle, 64 tokens: total relative L2 1.1-5.6e-3, mean cosine >= 0.99999,
worst row cosine 0.9997; fast: 2.1-4.5e-3 (mean cos >= 0.99999); at 256 tokens the reference 1.6e-3..3.3e-2 and fast
2.2e-3..1.3e-2; fast at 1,024: 2.2e-3..3.6e-2 (gray.png and the alpha PNG 3.1e-2 and 3.6e-2, one row each at cosine 0.88-0.92);
at 4,096 tokens (6000 x 4000, 4,056 rows) 4.3e-3, mean cosine 0.999992. The band for the fast encoder: mean cosine >= 0.9993 and
total relative L2 <= 4e-2 against the F32-weight oracle, inside the oracle's own BF16-vs-F32 spread and its sensitivity to
a pixel level. Fast against reference: 1.9e-3 (test-1, 64 tokens) to 4.4e-2 (test-1, 256, the chaotic image).
Not done: the model's answers about images (the text side is `qwen/imgserve2`'s).

**Interface for the server**: `model::VisionQwen3VL enc(q, gguf::File::open(mmproj))`; `spec = enc.spec(max_tokens, min_tokens)`;
`image::qwen3vl_size(w, h, spec)` -> pixels, tokens = (W/32) x (H/32); `QwenImageRows r = enc.encode(bytes, spec)` (or
`encode(prepare_qwen3vl(decode(bytes), spec))`) -> `r.rows` (`DeviceRows`: fp32 `[n][2048]` on the card, shared_ptr) and
`r.grid_w, r.grid_h` (merged patches; n = w * h); `reserve(max_tokens)`, `card_bytes(max_tokens)`, `release()` as VisionGemma4V's.

## 2026-11-02 — image input for Qwen3.6 through the engine and the server

`qwen/imgserve2`. The language-model side of images (the encoder is `qwen/vision`'s, DECISIONS above), checked against
llama.cpp at the oracle's revision on Ornith-1.5 (EKK8) with bartowski's mmproj.

**What llama.cpp does** (mtmd.cpp, mtmd-helper, llama-kv-cache.cpp, ggml-cpu rope): the media marker becomes
`<|vision_start|>`, the rows, `<|vision_end|>` (the template's `<|vision_start|><|image_pad|><|vision_end|>` gives the same
ids). An image of nx x ny rows takes n = nx * ny K/V cells but max(nx, ny) positions; row i has the three rotary
components (p, p + i / nx, p + i % nx) and the text after continues at p + max(nx, ny); text tokens are (p, p, p). IMRoPE
sections [11, 11, 10, 0] interleave the 32 rotary pairs: pair j takes the time component when j % 3 == 0, the row's when
j % 3 == 1, the column's when j % 3 == 2. Qwen3-VL images are decoded causally (`mtmd_decode_use_non_causal` is false for
it; the rows share a time position, and the mask then falls back to raster order), the DeltaNet layers just see the rows.

**Engine.** `Chunk::images` (spans with their grid, rows from the host, never split across chunks) and `Chunk::rope_delta`
(sequence index minus rotary position at the chunk's start); K/V index stays the sequence index (`pos_`), the rotary
positions go to `attn_heads` as `rpos_` [3][tokens] with the config's sections. Text-only steps are bit-identical to before
(checkq ekk8: long 248/244/245/244/245/242 of 256, medians 1.9-3.6e-3, chat 27/27 at 9.5e-4). `Config::vision_reserve_bytes`
for an encoder loaded after the engine (one loaded before is in the free memory the placement reads).

**Draft.** As llama.cpp's DFlash path: the draft's positions are the target's rotary ones (time component), image rows are
not injected, and a block is drafted at the rotary position. Our draft restarts its context at the gap an image leaves
(`Dflash2::inject` with a later position), where llama.cpp's windowed cache keeps the text before the image; acceptance
after an image is therefore from the text after it (2.4-2.75 tokens per verify, blocks of 4, in the server tests below).

**Server.** `image_url` parts (base64 data: URLs, JPEG/PNG/GIF/BMP; http(s), file: and WebP refused) become the
template's image item; each `<|image_pad|>` is expanded to the image's rows, named in the prompt by ids below zero
derived from the image's hash, its budget and the row (`image_row_id`), so prefix reuse and snapshots tell images apart;
snapshot points never fall inside an image, a prefix never ends inside one, a prefill chunk never splits one (an image
needs `--chunk`/`--batch` >= its rows). Images are encoded on the request's thread with the scheduler held, the last six by
hash cached. `--mmproj GGUF` turns it on (checked: qwen3vl_merger, projection width = the model's), `--image-max-tokens`
(1,024 by default, 8-4,096, at most the chunk) is the encoder's budget, `--vision-reserve-mib` for a late encoder;
without `--mmproj` an image part gets a 400. The encoder is loaded before the engine, so its weights and scratch (267 MiB
at 1,024 rows) come out of the experts' share (N = 144 of 256 on a 32k-context two-slot test server). The module has
`mmproj` and `imageMaxTokens`. `--image-rows-dir` serves llama.cpp's own rows for known pictures (test source).

**Checks against llama.cpp** (`tools/ref/image_logits_compare.py`; text positions after the first image; llama.cpp's own
oracle with M-RoPE positions for the image chunks; 256-row budget): prompts `one` (1 image, 16 positions after it), `two`
(2 images, 27) and `turn` (an image in an earlier turn, 42). Token ids and image spans of eklow-prompt equal the oracle's
in all three (254, 401, 291 tokens).

| top-1 / median KL after the image | llama.cpp CPU vs CUDA (the band) | engine, CPU's rows | engine, eklow's encoder |
|---|---|---|---|
| one | 13/16, 1.0e-2 | 16/16, 8.5e-3 | 15/16, 1.0e-2 |
| two | 21/27, 5.9e-2 | 23/27, 5.2e-2 | 21/27, 6.5e-2 |
| turn | 38/42, 2.8e-2 | 34/42, 9.5e-3 | 36/42, 1.0e-2 |

Chunks of 300, 20 tokens decoded after the prompt, and verify blocks of 8 (accepting 3) after it stay in the same range
(turn 36/42 and 38/42, medians 7.8e-3 to 9.5e-3). The 4090 run needed the userspace driver of the loaded kernel module
(595.112.07; the 595.104.02 in the task text no longer matches). The CPU oracle against itself (a rerun with other
threading) lands in the same range, so these are the noise of this model on short texts.

**Server tests** (Ornith EKK8 + Inco's draft, 2 slots, 32k, through the HTTP API): descriptions of the NYT front page
(correct headline, date, Aldrin photo) and of a llama.cpp logo, a comparison of two images, a second turn that cites
the picture's colours, one text-only follow-up after an image turn, two image requests at once on the two slots, tall and
wide pictures told apart. Prefix reuse with images: a second turn of a 480-token prompt cached 461, a repeat 315 of 322
(prompts under snapshot_min = 256 tokens reuse nothing, as for text). Encoding 0.12-0.31 s at 120-800 rows.
Errors: http(s) 400, undecodable bytes 400, no `--mmproj` 400 (`image input is off`).

## 2026-11-03 — layer-major prefill: a long prompt's chunks run layer by layer, so each cold expert crosses the link once per group

`qwen/layermajor`. Raw output in `docs/bench/layermajor/` (`console-excerpts-lost-logs.txt` holds the runs whose files an
`rsync --delete` removed). Tokens from `~/eklow-qe/prof/prose.json`, stock EKK8, 2 x 262,144 with int8 KV.

**What it is.** `Config::max_group` (a multiple of `max_chunk`; `eklow-engine-bench --group N`, `eklow-server --group N`): a lone
non-verify prefill chunk of up to that many tokens is cut into near-equal sub-chunks of at most `max_chunk` and run layer by
layer (`Engine::step_group`). Each layer, every sub-chunk in turn does its mixer, router, hot experts and shared expert and
adds them into its rows of the residual stream in place (no tail kernel; the next layer's input norm is made at the start of
its mixer). The layer's cold experts then go once for the whole group (`Engine::cold_group`): the streamed set is chosen from the
group's counts with no slot cap, it passes through the 80 slots in waves (~144 experts a layer at G = 8, 2.1 waves), and for
each wave every sub-chunk's pairs of those experts run before the next wave's copy (started as soon as the wave's repack has read
the raw slots) lands. The CPU takes what is not streamed (~3,800 pairs a layer at 16k tokens, against ~80,000 streamed) on a
thread of its own. Kept per sub-chunk beyond the 2,048-token scratch: the residual stream in fp32, the MoE input in fp16 for the
waves, the routing (~25 MB per 2,048 tokens). The attention and DeltaNet kernels are unchanged; a sub-chunk's layer l runs after
the previous sub-chunk's, so the recurrent state and K/V are what plain chunks leave. New kernels: `qwenk::moe_accumulate`,
`qwenk::to_half`, an fp16-source `fast::moe_gather`, `xmx::repack_format_batch_into`.

**Two things found on the way**
- The streamed experts were repacked by a launch per expert and matrix (~225 us for 1.8 MB: 1,024 work-items, far less than
  the card). One launch per layer (plain path) or wave (group) took the repack from 1.29 s to 0.49 s of a 16k group, and is
  worth **+19%** on plain prefill, with no group involved: 2,048 from empty 1,333 -> 1,576 tok/s, 4,096 at depth 8k 1,247 ->
  1,456 (medians of 3). It ships with or without groups.
- Starting a layer's copies once the whole group is routed and enqueueing the hot experts after (`group_early_copy`) beats finishing
  each sub-chunk's layer first at G = 4 (1,878 / 1,742 / 1,663 against 1,637 / 1,499 / 1,466 at 8k / 16k / 32k, single runs) and
  ties it at G = 8; kept.

**Prefill** (`bench.sh engineq`, tok/s, medians of 3 alternating rounds; plain includes the batched repack; the depth rows time
4,096 tokens for plain and one group of 16,384 for G = 8):

| | 8k | 16k | 32k | depth 32k | depth 128k |
|---|---|---|---|---|---|
| plain | 1,486 | 1,438 | 1,292 | 1,028 | 582 |
| G = 8 | 1,805 | 1,786 | 1,577 | 1,103 | 727 |
| gain | +21% | +24% | +22% | +7% | +25% |

The plain path before the repack change was 1,253 / 1,215 / 1,151 / 981 / 497 (same method). Through `eklow-server` at the release
shape (README method, `serve_perf.py depth`, one cold request, Inco's draft, EmbeddingGemma 2): plain 1,216 / 1,284 / 784 / 570 tok/s at
8k / 32k / 128k / 252k (README before: 1,124 / 1,151 / 749 / 564), `--group 8` **1,605 / 1,855 / 997 / 708** (TTFT 5.1 s / 17.6 s /
131 s / 356 s; 252k was 442 s). The gain over batched plain is +32% / +44% / +27% / +24%, over the README rows +43% / +61% / +33% /
+26%. The server rows are single cold requests (the engine rows are medians of 3), so the 32k gap (+44% against +22%) is partly noise. Grouped runs move up to 25% between rounds while plain moves ~10%; it
follows the card (the host's wait for the group's routing is 218-245 ms a layer in the slow rounds and 154-173 in the fast, the CPU
task is 45 +- 2 ms and its wait after the waves under 10 ms), and plain was slow in the same round, so I read clocks, not
the host threads.

**Where the time goes** (profile, G = 8, 16k, after the repack fix, card time of 7.43 s): stream_gemm 1.59 s (21%), copy and repack
0.49 s (6.5%), attention 0.88 s, DeltaNet projections and kernel 1.4 s, router 0.53 s (the fp32 256-expert matmul: 6%), moe_group 0.40 s,
hot GEMMs 0.78 s. Copies are no longer the cost; the card's own GEMMs are. At 128k, attention is 35% of a group.

**Memory and decode.** Group buffers: 185 MB at G = 8, ~25 MB per 2,048 tokens more than plain. Experts a layer on the card at the
production flags (Ornith, draft, projector, EmbeddingGemma 2): 51 plain and at G = 2, 50 at G = 4, **48 at G = 8**; at the engine bench
69 / 68 / 67 / 66. Decode with the smaller placement, one slot, 0 / 8k / 32k / 128k: plain 41.1 / 41.1 / 40.0 / 32.3, G = 8 40.8 / 40.7 /
38.9 / 32.6 tok/s; verify blocks of 8 at 8k 70.9 against 68.4 ms. The loss is within noise (0-3%); through the server at the
release shape (57 experts a layer with `--group 8`, 59 plain) decode with the draft at 8k / 32k / 128k / 252k was 44.2 / 42.6 / 37.3 / 33.7 tok/s grouped against 41.5 / 44.1 / 38.7 / 30.0 plain: the acceptance moves both ways.

**Fidelity.** `checkq` ekk8 (top-1 of 256, median KL against the fp32 reference): plain chunks of 1,024 / 2,048 248 / 244, 1.9e-3 /
2.2e-3; groups of 2 sub-chunks 246, 1.8e-3; a prompt as one group of 3 sub-chunks 247, 2.1e-3 (decoding its last 64: 247, 2.0e-3);
oek8 216 / 208 plain, 216 and 215 grouped (medians 2.3e-2 to 2.6e-2 against 2.4e-2). A 23,477-token prompt, plain chunks of 2,048
against one 16,384-token group step, last 256 positions: top-1 agreement 1.000, mean KL 3.7e-4. `eklow-gdn-test`, `eklow-qfmt-test`,
`eklow-cpu-qgemv-test`, `eklow-spec-test`, `bench.sh attn` pass; `serve_test.py basic` and `image_test.py` pass against a server at the
production shape with `--group 8` (both `--group-busy` settings).

**The scheduler** (`--group N`, `--group-busy TOKENS`; off by default): a step whose only work is one slot's prefill with more than a chunk
left takes up to N chunks of prompt as a group; a group is the step's only chunk. While another slot generates, the group is at
most `group_busy` tokens (0: plain chunks, decode first) and a generating slot gets a step between two groups. A first version that
skipped decode on every group step starved the stream for the whole prefill (longest gap 5.8 s at 8k, 21.9 s at 32k). With the
alternation, a 1,102-token stream plus an 8k / 32k document arriving 4 s in (`tools/bench/serve_stall.py`): plain TTFT 8.2 s / 32.5 s,
the stream's longest gap 2.1 / 2.3 s; `--group-busy 4096` 5.9 s / 24.4 s and 4.0 / 4.9 s; `--group-busy 16384` 5.6 s / 18.5 s and
4.6 / 9.6 s. A group costs the generating slot its whole time; 4,096 buys 25-28% of the document's TTFT for a stall twice as long.

**Did not pay / left.** Starting the first wave's copy from the counts of the first sub-chunks (the routing wait is 70-600 ms a
layer and the first wave's copy begins after it) is not done; the copies are hidden anyway once the hot experts are enqueued behind them. The
profile's next costs are the card's GEMMs, the fp32 router (6%) and, deep, attention. Groups pay least where attention
dominates (the 4,096-token depth rows), and cost 3 experts a layer at G = 8. Whether to ship them (and with what `--group-busy`) is the owner's call.

## 2026-11-03 — Gemma 4 26B A4B back beside Qwen3.6: one `eklow-server`, either model

`gemma/restore` (off `main` 39aa4df; host-side work done on e-desktop, the card checks are listed below and not run yet).
The owner wants the 26B servable again next to the Qwen3.6 finetunes, switched on fiona by `llm-mode` (two units of one
package, as unholy's one engine serves DeepSeek-V4-Flash and GLM-5.3-Flash). The 26B's last state is `76d8588` (2026-10-27,
production with image input); the Qwen port had rewritten Gemma's files in place and retired the rest (`81b3154`/`f15d04b`,
`80fd39b`, `d8006ec`).

**Beside, never instead.** Every restored file is 76d8588's, under its own name, and nothing of Qwen's changed:
`engine/engine_gemma4.*` (`eklow::engine::gemma4::Engine`), `serve/scheduler_gemma4.*` and `serve/openai_gemma4.*`
(`eklow::serve::gemma4`), `serve/tool_grammar_gemma4.*`, `text/output_parser_gemma4.*`, `text/chat_gemma4.*`,
`model/gemma4.*` (config, weights, the fp32 reference forward), `kernels/gemma_fast.*` (the six kernels `fast.cpp` lost:
`embed`, `qkv_heads`, `residual_norm_quant`, `softcap`, `residual_norm_quant3`, `moe_tail`, in `eklow::fast`, whose names
nothing else uses), `data/gemma-4-26b-a4b-experts.json`. The types Qwen's port had pulled out of Gemma's headers are used
as they are (`text::ChatPart`/`ChatError`/`join` in `text/chat.hpp`, `text::ToolCall`/`OutputDelta` in `text/output.hpp`,
`model::DumpSink` in `model/dump.hpp`); the sampler, the BPE tokenizer, `embed_gemma2`, `vision_gemma4v`, `image/gemma4_image`,
attention, xmx, `cpu/q4_gemv` and `rt` are shared. Engine, scheduler and request layer are the three that collide with
Qwen's names, hence the `gemma4` inner namespaces; the rest has distinct names.

**One binary.** `eklow-server --model X.gguf ...`: `main()` in `tools/server/main.cpp` reads `general.architecture`
(`gguf::File::open` only parses the header) before any flag is parsed: `qwen35moe` runs today's server (its `main` is now
`qwen_server_main`, untouched), `gemma4` runs `gemma4_server_main` (76d8588's `main`, in `tools/server/gemma4_main.cpp`),
anything else is an error naming both. Without `--model` the Qwen server runs and says what it always said; a file whose
header cannot be read is an error before either starts. The Gemma side names the Qwen-only flags it refuses (`--draft`: "Gemma 4 has no DFlash draft";
`--draft-block`, `--chat-template`, `--snapshot-*`, `--group`, `--group-busy`, `--image-*`, `--vision-reserve-mib`). The
Gemma flag set is a subset of Qwen's, so the Qwen side has nothing of Gemma's to refuse.

**Tools** (own binaries, `-gemma4`, installed): `eklow-engine-run-gemma4`, `eklow-engine-bench-gemma4`,
`eklow-grammar-test-gemma4`, `eklow-chat-gemma4`, `eklow-parse-gemma4`, `eklow-prompt-gemma4`;
`tools/ref/gemma4_chat_compare.py` and `gemma4_parse_compare.py` call them. `serve_test.py` takes `--family auto|qwen|gemma`
(auto: "gemma" in `/v1/models`' id) and reports instead of failing the one check Gemma's grammar cannot meet (typed
tool arguments: its grammar fixes the structure and the name, not the schema's types); `image_test.py` ran unchanged.

**Host checks** (no card; the 26B's GGUF header from Hugging Face at d1c082be, vocab-only copy in `~/eklow-qwen-data/gemma4-header/`,
Google's tokenizer files and `chat_template.jinja` (18,683 bytes, the one `is_gemma4_template` hashes) in
`~/eklow-qwen-data/gemma4-hf/`; transformers 5.17.0, Jinja2 3.1.6):
- `eklow-grammar-test-gemma4`: 2,000 of 2,000 random well-formed calls accepted token by token; 1,997 random walks closed (3
  hit the length cap), 0 failed to parse or got stuck; 96 of 96 (state, special token) pairs banned exactly when refused.
- `gemma4_chat_compare.py --random 20000 --gguf`: 20,268 cases (264 hand-written, 4 both must reject, 20,000 random): 20,264
  identical text, 4 rejected by both, 0 differences; 3,184,441 tokens of 20,264 prompts, 0 differences. (76d8588 added 148
  cases from son-of-anton's real requests, files that are not in this tree.)
- `gemma4_parse_compare.py`, seeds 5 and 6, 20,000 turns each: all recovered exactly.
- The dispatch: both vocab-only GGUFs reach "no Level Zero GPUs" (the card is the next thing they need); an EmbeddingGemma 2
  GGUF gets "architecture gemma-embedding2; eklow serves qwen35moe ... and gemma4 ..."; `--draft` and `--group` on the Gemma GGUF
  are refused by name.

**Shared code that changed since 76d8588 on the 26B's paths** (the checks on the card judge them):
- `kernels/attention.cpp` (2b0b48b, be6e2b2, be4bcb0): the key segments for head 512 went from 2,048 to **4,096 keys**
  (`kSeg`), so the global layers' long-prefill probabilities buffer doubles (32,768 rows x 4,096 halves = 268 MB at the 2 x
  2,048-token chunks, was 134 MB; `attn::reserve` allocates it before the experts are placed, so the placement gives up ~134 MB
  of experts instead of failing) and the softmax is accumulated over different segments (fp32 rounding only); the decode
  split-K fold now folds by 8 at more than 8 splits instead of 32 (a different grouping of the same merge, dimension-fast
  reads), for sliding and global layers; the fp16 P.V tail mask is a scalar dword mask per row (same values, no spill; only
  `--kv-fp16`). `attn::reserve` gained a `group` parameter (default 0: the old test).
- `kernels/xmx.cpp`: `WeightFormat` has five more members and `Gemm16Kernel`/`geglu` take `silu` (defaults: Gemma's GeGLU, the
  same arithmetic as before; the old formats' instantiations carry an empty placeholder where the new formats keep their metadata). `matmul_geglu*` take `Glu act = Gelu`.
- `kernels/fast.cpp`: `moe_route` takes `ld` (0: n_expert) and a null `down_scale` (Gemma passes both as before);
  `matmul_f32_small` goes to 16 tokens (for 1-4 tokens the same code as before, instantiated for 4); an fp16 `moe_gather` overload.
- `serve/sampler.cpp`: the top-k pass skips ids that cannot enter (same set), greedy returns the first of the sorted candidates
  (same token); `ref.cpp`, `image_rows.hpp` (`nx`/`ny` default 0), `gguf.cpp` (a file with no tensors): additive.
- Unchanged: `cpu/q4_gemv`, `rt`, `embed_gemma2`, `vision_gemma4v*`, `image/gemma4_image`, `text/tokenizer`, `pyfmt`.

**Fixes since 76d8588 ported to the Gemma side**: the prefix divergence log line (655209e, in `admit`; image rows have no bytes,
so ids below zero are skipped); the two test fixes (66e29b3 broken image part, 655209e stop string from the model's own answer)
were already in `serve_test.py`. Left: the `developer` role as `system` (Gemma's template already reads `developer` as
`system` in first place and 76d8588 had that test), the image error wording for video and audio parts (Gemma's 400 for any
other part type stands), `general.sampling.*` from the GGUF (the 26B's file says temperature 1, top-k 64, top-p 0.95: what
`SamplingParams` already defaults to), per-request `speculative`, `usage.speculation`, snapshots, groups (Qwen only).

**Not run on the card.** The owner chose to try the 26B in production instead of a card window ("all them tests ain't
necessary, let me just try it"). What a window would run, should something look wrong (fiona `~/gemma-window.sh` does it all,
detached, from `~/eklow-wt-gemma`): `bench.sh check26` with and without the profile (band: long >= 220/256 and mean KL <=
7.5e-2; chat >= 22/25 and <= 8e-2; 76d8588: 243/256 at 2.9e-2 with N = 51, 242/256 at 2.8e-2 with every expert on the card),
`bench.sh attn` and `kernels`, `serve_test.py basic` and `image_test.py` against the Gemma server at the production shape and
`basic` against the Qwen server, `serve_perf.py` at 8k and 32k against `docs/bench/serve-perf-26b-chunk2048-fiona-2026-10-27.txt`.

**Serving both.** The NixOS module serves named instances (`services.eklow.instances.<name>`, unit `eklow-<name>.service`,
each conflicting with the others; the embedding model shared on one port), and the house's `llm-mode` switches fiona between
`ornith` (8081) and `gemma` (8083), as it switches son-of-anton between unholy's instances.

## 2026-11-03 — speculative decoding for the 26B: verify blocks and capture in the Gemma engine, the draft path in its server

**Built and checked on e-desktop only** (it compiles, the host checks pass; nothing of it has run on a card, which production
holds). The card commands, and what each should show, are at the end.

**The engine** (`engine_gemma4.*`, no kernel changed). `Config::capture_layers` / `max_capture_rows` and `Chunk::capture_rows`
are Qwen's: after layer l's tail the residual stream (`l_out`, the buffer `fast::moe_tail` or `residual_norm_quant` just wrote)
of the rows a chunk asks for (its last `capture_rows`) is gathered by `qwenk::gather_rows` into a device buffer
[row][layers x 2816] fp32 in step order, `Engine::capture()` with the rows' slot and position. Layer numbers are the GGUF's
`target_layers` as Qwen's engine takes them (`Dflash2Config::target_layers`, passed through unchanged). A verify chunk
(`Chunk::verify`, 2 to 16 tokens) is a chunk with logits for every row; Gemma has no recurrent state, so there is no pending
state: the caller rewinds with `truncate(slot, start + 1 + accepted)` after the step (the Qwen engine's `accept` field has no
use here). Why the rewind is safe: a sliding ring holds `ring_pages x kPage` positions, window + max_chunk or more; a block of
B tokens writes position p + j over p + j - ring, which a query at p + a + 1 (a accepted) has left behind the window if
ring - window >= B - a - 2, and `ring_slack()` is >= max_chunk; `step` refuses a verify chunk longer than slack + 1 (it only
matters for a max_chunk under 15). The global layers' pages past the rewound length are freed and taken again by the next
chunk; their stale K/V is overwritten before it is read (a causal read never goes past the chunk).

*Which path a verify block takes.* No new one: `step` picks by rows. T x 8 pairs <= 32 (`kFp16Rows`), that is a block of up to 4
tokens of one slot, takes the fused decode path (grouped GEMVs, routing and the weighted sum on the card, the cold experts
overlapped by the host); more rows (two slots' blocks of 4, blocks of 8 or 16) the prefill path (sort by expert, 64-row
tiles, the cold pairs on the CPU: streaming needs 16 pairs for one expert, which 8 to 32 rows rarely give). The pool spins as at
decode for a verify step. Cost I expect: a block of 4 is a decode step plus three rows of the cold experts' CPU time (the
Qwen 35B measured 8.5 ms a row beyond the first; the 26B has 8 of 128 experts per token and N = 51 on the card, so its share
that is cold is lower, I would guess 2 to 5 ms), the attention and dense matmuls of 4 rows costing little more than 1; two
slots' blocks (8 rows) leave the fused path, which may cost more than two fused steps. `eklow-engine-bench-gemma4 --verify
1,2,4,8,16` measures exactly this (per row, per row beyond the first, with the cold experts' time) at 8k and 32k with 1 or 2
slots; if 8 rows cost more than 2 x the 4-row step, the cheaper path is to run each slot's block in its own fused pass (the MoE
section looping over groups of 4 tokens); not done, since it cannot be judged without the card.

*The head.* The draft needs the target's head as an `xmx::Weight`; Gemma's was `fast::Q6` (fp32 activations). With
`Config::head_dpas` (off by default, so plain serving is exactly as before; `--draft` turns it on) the engine's head is
`xmx::WeightFormat::Q6_K`, one copy (605 MB) shared with the draft through `Engine::head_weight()`; the final norm output is
quantized to int8 per 32 and the logits come from `xmx::matmul` as Qwen's head does. The embedding lookup then reads the
GGUF's mapped rows (a gather of T x 2,310 bytes per step into pinned memory, `ref::embed` on the card), so the table is not
on the card either, and the draft gets the table as host memory (`Engine::embedding_table()`, `Dflash2Target::host_table`). What
this costs in accuracy (int8 activations on the head, where the fp32 head was kept for the 26B's softcapped logits) and in speed
is for `check26` with `--head-dpas` and the decode bench to say; if the accuracy is outside the band, the fallback is the
draft carrying its own copy (605 MB, ~6 experts a layer).

*The draft's card memory.* `Config::draft_reserve_bytes` is kept from the experts' placement as in Qwen's engine; the server's
`--draft-reserve-mib` (default 1,200: the draft's 5 layers at hidden 2816 and its cache, to be read off the startup line and set
tighter) and the capture buffer (min(chunk, draft window) + slots x 16 rows x 6 x 2816 fp32) are counted before the placement.

**The server** (`scheduler_gemma4.*`, `openai_gemma4.*`, `gemma4_main.cpp`) ports Qwen's speculative path: the draft step (one
pass per block size, 32 rows at most), the verify chunks, `serve::verify` with the sampler's every feature and a clone of the
output parser and tool grammar per row (`RowState`), `on_token` returning why a request ends so that a stop string, an end token
or `max_tokens` in an accepted block ends it at that token (the block's tail is dropped), the rewind and the draft's context
injection of the accepted rows, per-request `"speculative"`, `usage.speculation`, the log's draft fields and per-step timings,
`--draft`, `--draft-block` (default min(trained block, 4)), `--draft-reserve-mib`; the draft's context follows prefix reuse
(`truncate` at admission, at the end of a request, `reset` after a failed step). Not ported, because Gemma has none of it:
snapshots, the pending-accept protocol, layer-major groups, rotary deltas of images. Differences: the draft context takes an
image's rows like any others (their hidden states are real); the block's rejected rows are cut by `Engine::truncate` in the step
that verified them, not by the next chunk.

**Needs `gemma/draft`.** The target's embedding for the Gemma draft is scaled by sqrt(2816) and its head's logits are softcapped
(30), neither of which `model::Dflash2Target` on main says; `gemma4_main.cpp` builds the target as Qwen's (`{table, head, true}`)
and must set the two new fields when that branch lands. Until it does, a Gemma draft run would embed and score wrongly.

**Host checks** (e-desktop): the tree and `nix build path:.` build; `eklow-grammar-test-gemma4` (2,000 calls, 1,997 walks closed,
96/96 bans), `eklow-grammar-test-qwen` (2,000/2,000, 828/828), `gemma4_chat_compare.py` (368 cases, 0 differences, 33,969 tokens),
`gemma4_parse_compare.py` (100/100), `eklow-spec-test` all ok.

**Card commands, in order** (fiona, in a window, from `~/eklow-wt-gspec` after building there; GGUFs and the profile as in
`~/gemma-window.sh`): (1) `bash ~/eklow-perf/bench.sh check26` with and without `--expert-profile data/gemma-4-26b-a4b-experts.json
--experts-on-card 51`, unchanged code path (band: long >= 220/256 at mean KL <= 7.5e-2; chat >= 22/25 at <= 8e-2; 76d8588: 243/256 at
2.9e-2); then the same with the engine-run call inside check26 given `--head-dpas` (the shared head's accuracy; the harness script is on fiona and I could not see whether it passes extra flags through). (2) `eklow-engine-run-gemma4 --model <26B> --out <dir>
--tokens-json <a 2-3k prompt> --chunk 1024 --verify-last 64 --verify-block 4 --accept 1,2,4,3 --capture-layers 1,6,11,17,22,27
--head-dpas [--expert-profile ... --experts-on-card 51]`, and again with `--verify-block 16 --accept 5,16,2` and `--verify-block 8`
(the rewinds and the 8- to 16-row prefill-shaped path): expect mean KL under 0.05, top-1 agreement over 95%, captures identical
for the prefill and relative RMS under 0.05 for verify rows. (3) `eklow-engine-bench-gemma4 --model <26B> --prefill 1024 --decode-ctx
8192 --verify 1,2,3,4,6,8,16 --verify-ctx 8192,32768 --slots 1 [--capture --head-dpas]` and `--slots 2`, with the profile and N = 51
(the per-row cost; compare B = 1 with the plain decode step, and with `--head-dpas` off for the head's speed). (4) `serve_test.py
basic` against the Gemma server without `--draft` (unchanged behaviour) and with `--draft <gemma draft> --draft-block 4`
(after `gemma/draft`). (5) the lossless check through the server: `serve_test.py sample --n 3000 --out A.json` against the server
without the draft and with it, then `serve_test.py chi2 A.json B.json` (Qwen's was 3,000 completions each); `basic --save` on
both and `compare`.

## 2026-11-03 — z-lab's DFlash draft for the 26B: llama.cpp's acceptance, the reference's, and the draft in eklow's code

TASK gemma/draft (branch `gemma/draft`; the speculative path itself is `gemma/spec`'s). The owner wants speculative decoding for
the 26B; the plan is z-lab's published `gemma-4-26B-A4B-it-DFlash` first, no training, and its acceptance at the short blocks this
card favours before deciding on a draft of our own. The card was not touched: everything ran on e-desktop (the 4090 for
llama.cpp, the CPU for the rest).

**Files** (`~/eklow-qwen-data/gemma/`, `MANIFEST.txt` has the sha256s). Draft: `z-lab/gemma-4-26B-A4B-it-DFlash` @ 77d42027
(plain DFlash, arXiv 2602.06036, not DFlash 2: 5 layers, 4 sliding (2,048) then 1 full, hidden 2,816, 32 heads / 8 KV of 128, ff
5,632 silu, block 16, 0.43 B parameters, BF16). Target: `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` @ d1c082be, sha256 as pinned.
`~/eklow-qwen-data/gemma4-hf/config.json` is byte-identical to google/gemma-4-26B-A4B-it's (main @ 4d7ae498), not only the
tokenizer. `tools/weights/make-draft.sh gemma` converts with the pinned converter (BF16 and Q8_0, 875 / 472 MB). The GGUF's
metadata against config.json: `dflash.target_layers` [2, 7, 12, 18, 23, 28] (each id + 1, as for Qwen), `block_size` 16,
`attention.sliding_window` 2,048, `sliding_window_pattern` [T, T, T, T, F], `embedding_scale` 53.066 (= sqrt(2,816)),
`final_logit_softcapping` 30, `tokenizer.ggml.mask_token_id` 4, rope base 1e6, eps 1e-6; no `attention.causal` key, no convolution
or selector keys, no embedding or output tensor (the target's, tied: the 26B has no `output.weight`, its `token_embd` is Q6_K).

**What z-lab's code does that the GGUF cannot say.** model.py makes a layer causal exactly when it is sliding
(`is_causal = layer_type == "sliding_attention"` when the config has no `is_causal`), and vLLM's Gemma 4 DFlash PR (#41703) does
the same (`causal_attn_metadata` for the sliding layers): the four sliding layers see the block's earlier positions only, the full
layer sees all of it, the draft embeds with the target's table times sqrt(hidden) and applies the final softcap. llama.cpp at the
pin has one flag for the whole model, unset here, so it runs all five layers non-causal. Its draft is also deterministic: it takes
the top candidate of each position and the target's own sampler decides (`common_sampler_sample_and_accept_n`; the rejection variant is for drafters that fill a q, this one does not), so at
temperature > 0 a drafted token is kept with probability p(d).

**Acceptance, llama.cpp** (pin ea0c4c2c CUDA on the 4090; 26B Q4_0 QAT target, draft Q8_0 with `dflash.block_size` rewritten for 8
and 4 as the Qwen matrix did; z-lab's GSM8K / HumanEval / MT-Bench prompt sets via `dflash2_accept.py`, 16 requests each, thinking
on, 4,096 new tokens; tokens per verification step, `(n - 1) / steps`; `tools/bench/dflash-gemma-matrix.sh`; raw in
`docs/bench/gemma-dflash/`). **One request at a time** (these are the numbers to use):

| sampling | block | GSM8K | HumanEval | MT-Bench |
|---|---:|---:|---:|---:|
| greedy | 16 | 6.18 | 6.38 | 4.93 |
| greedy | 8 | 5.16 | 5.07 | 4.08 |
| greedy | 4 | 3.42 | 3.42 | 2.98 |
| T=1, top-k 64, top-p 0.95 | 16 | 5.28 | 5.18 | 4.55 |
| T=1, top-k 64, top-p 0.95 | 8 | 4.94 | 4.43 | 3.85 |
| T=1, top-k 64, top-p 0.95 | 4 | 3.24 | 3.17 | 2.91 |

Four requests at a time (what Qwen's matrix did) gave much less, 5.20 / 4.46 / 2.86 at block 16 greedy and 4.06 / 3.47 / 2.63 at
temperature 1: llama.cpp's multi-slot DFlash loses a quarter to a third of the acceptance (single requests fall to ~1.0 outright;
the mechanism is not looked into). Those are the `gemma26b-zlab-b*` files without `-conc1`; the Qwen matrix's numbers may carry
the same loss. z-lab's card (vLLM, bf16 target on a B300, greedy, block 16): 7.71 GSM8K, 7.80 HumanEval, 4.33 MT-Bench. Decode
tok/s in the files is for the 4090 with this target fully on the card (330 median for GSM8K, one request, block 16); there is no
no-draft run to divide by.

**Acceptance, the reference** (z-lab's model.py in fp32 on the CPU, `tools/dflash_test/accept_torch_plain.py`; teacher forced on
the 26B's own greedy answers to one GSM8K, one HumanEval and one prose prompt, 360 positions at stride 5, the target's real
hidden states from `eklow-oracle` on the same GGUF, answers of 400 to 700 tokens, so short context): block 16: GSM8K 7.76,
HumanEval 7.01, prose 3.28; block 8: 5.99 / 5.19 / 3.24; block 4: 3.60 / 3.39 / 2.64 (the same with every layer non-causal, as
llama.cpp runs them: 7.64 / 6.78 / 3.15 at 16, no difference at 8 and 4). So the draft does what z-lab's card says on this QAT
target, llama.cpp with one request at a time gets 80 to 90% of the reference on code and math (more on MT-Bench-like prose), the
non-causal sliding layers cost 2 to 4% at block 16, and what eklow's forward must reproduce is model.py's, which the code now does
(below). Not measured: the serving forward's int8 activations (the card check), more than three prompts.

**The full layer at depth.** The one full-attention layer sees the slot's whole context; eklow's draft cache for the other
layers is a 2,048 ring. llama.cpp can cap only by making every layer sliding at 2,048 (the pattern all true; `dflash-gemma-depth.sh`):
prompts of about 7,000 and 24,000 tokens, greedy, thinking, 1,024 tokens, 8 each, block 16: acceptance 2.60 -> 2.53 at 7k and 2.77
-> 2.68 at 24k (-3%). In model.py with the full layer's mask limited to the last W positions (`capW`; the 6.3k-token prompts of
`accept_torch_plain.py`, 142 positions): 3.69 for the whole context, 3.48 at W = 2,048 (paired -0.21, se 0.10), 3.39 at W = 512
(-0.30). The layer is worth 3 to 6% at these depths in prose analysis and quoting; deeper than 24k is not measured. Memory at the
production shape (2 slots), per full-attention layer, the ring including a block and a page of slack: fp16 K/V 2.00 GiB at 262,144
positions, 1.00 at 131,072, 0.50 at 65,536, 0.25 at 32,768; int8 (the engine's K/V format: a scale per position and 16 dims)
1.13 / 0.57 / 0.28 / 0.14 GiB; the four sliding layers 80 MiB in fp16; the weights 0.44 GiB and the scratch ~0.15 GiB (computed from
the allocations, not measured on the card). **Proposal: the full layer as an int8 ring of 32,768 positions per slot** (0.14 GiB,
the default of `Options::full_context`), which keeps what the measurements say it is worth for contexts into the tens of thousands;
262,144 in int8 (1.13 GiB, the whole context) only if a long-context acceptance measurement on the card says so, and it also needs
the target's features for every prompt row (67.6 KB a row in fp32, 150 MFLOP a row through `fc` and the K/V projections), where
the capped ring needs the last `reach()` rows.

**The draft in eklow's code.** `Dflash2Config::from_gguf`, `Dflash2Weights`, `Dflash2Ref` and `Dflash2` take plain DFlash drafts
(`Dflash2Config::plain`): no convolutions, no selector; per-layer sliding/full attention with their own key ranges (sliding layers
causal in the block, the full layer not); the target's embedding times `embed_scale`; the head's logits, top 16 per position by
`dflash::topk16`, then the softcap on the 16 on the host (monotone, so the same 16); a tied head (`token_embd.weight` when the
target has no `output.weight`); the vocabulary from the tokenizer's length, checked against the target's table. The lattice has the
same row of scores for every predecessor (`plain_lattice`), so `serve::walk` and `serve::verify` are unchanged: a position is
sampled from the softmax at the request's temperature over its 16 candidates, `q` is that distribution, acceptance is the lossless
rule of `spec.hpp` for every sampler feature (penalties, bans, grammar enter p only). One thing the spec worker should try: at
temperature > 0 llama.cpp's deterministic draft keeps p(d) per token; sampling from q keeps sum min(p, q), which is lower when the
draft is sharper than the target; `draft(..., temperature)` with a small value (1e-3: q is one-hot, `verify` then accepts with
probability p(d)) is the same lossless rule with llama.cpp's draft, and the acceptance of each can be read on the card. Never
temperature 0 with a sampling request: a greedy block carries no q. The full layer's cache is a ring of `Options::full_context`
positions (default 32,768), int8 (`full_int8`) or fp16; a context beyond it is seen through its last positions (a capped window).
`Dflash2::reach()` is the rows a caller must capture for the draft: that, not `window()`. `Options::sliding_causal` (-1 the draft's
own) runs the sliding layers non-causally as llama.cpp does, for an A/B on the card. `attn::attend` takes an int8 cache for
128-wide heads (it was fp16 only; the instantiation compiles for dg2). The public API of `model::Dflash2` is unchanged (additive
fields and methods only). The DFlash 2 path is untouched in arithmetic: the reference forward on the host (SYCL native_cpu,
`tools/dflash_test/host-build.sh`, 4 sources, no card) gives the same bytes before and after on Inco's draft (a random Q8_0 target
for its embedding and head; two configurations, sha256 `2af90f70...` and `c273c410...`); the serving forward makes the same
calls in the same order for a draft without a full layer (`r0 = 0`, one tile list, one cache shape), checked by reading and by the
card check below, not run.

**Checked against z-lab's model.py** (`tools/dflash_test/ref_torch_plain.py`, fp32 PyTorch on the CPU, the draft's BF16 weights, fixed
random features, the 26B's Q6_K embedding dequantized as embedding and head): `Dflash2Ref` (BF16 GGUF) on the same inputs: final
hidden rows 7e-6 relative (ctx 60, 100 with window 32 so that the sliding mask cuts, and 2,500 with the draft's own 2,048: 7e-5),
softcapped top-16 scores 1e-4 absolute, greedy tokens equal in every block, 2 of 720 candidates swapped at a near tie; with the
window ignored the same comparison is 0.83 relative (the test sees the masks). The card side compares the serving forward with the
reference: `eklow-dflash-test plain`.

**Card commands** (fiona, `~/eklow-wt-gdraft`; nothing was run there). Build: `nix develop path:. -c bash -c 'cmake -S . -B build -G
Ninja -DCMAKE_CXX_COMPILER=clang++ && cmake --build build --target eklow-dflash-test eklow-server'`. Inputs from e-desktop's
`~/eklow-qwen-data/gemma/` (the two GGUFs under `work/gguf/drafts/`, `target/`, and `host/`):
1. Qwen identical, serving forward: build `main` (95d2912) and this branch, then with each
   `eklow-dflash-test dump --draft Qwen3.6-35B-A3B-DFlash2-inco-Q8_0.gguf --target <extract_head.py's GGUF of the Qwen target> --ctx 200 --block 8`
   and `diff` the two outputs (hashes of the lattices).
2. Plain draft, serving against reference, random features: `eklow-dflash-test plain --draft gemma-4-26B-A4B-it-DFlash-zlab-Q8_0.gguf
   --target gemma-4-26B_q4_0-it.gguf --feats host/t3/feats.f32 --anchors 106,5555,200000 --ctx 2500 --block 16` (the draft's own window,
   so the ring wraps), and `... --feats host/t2/feats.f32 --anchors 2,1000,77777 --ctx 100 --window 32`.
3. The same on the target's real features: `--feats host/real-gsm8k-ctx300.f32 --anchors 236812,236743,578 --ctx 300`, and
   `--feats host/real-deep-analysis-ctx4500.f32 --anchors 669,26886,528 --ctx 4500 --full-context 1024` (the capped ring against the
   whole one; `--no-int8` for fp16). Expect the three pairs of `fast` (serving vs exact within int8-activation noise, as for Qwen),
   and every greedy token equal at the capped/whole pair only where the cap does not matter.
4. `eklow-dflash-test dump` on the Gemma draft before and after any further change to the full layer's cache; and `Options::sliding_causal`
   0 against -1 on real acceptance.

## 2026-11-03 — z-lab's draft on the card: correct, lossless, and not worth its memory here

`gemma/dflash` (the merge of `gemma/spec` and `gemma/draft`), measured on fiona 19:28-20:31 with production paused
(`fiona:~/gdflash-window.sh`, log `~/eklow-perf/log/gdflash-window*`). The 26B at the production shape unless said: 2 x
262,144, int8 K/V, both image encoders, EmbeddingGemma 2; z-lab's draft in Q8_0, blocks of 4.

**Correct.**
- Qwen's draft is unchanged: `eklow-dflash-test fast` on Inco's draft (fiona's saved inputs) prints the same bytes from
  main's build and this one.
- The head on the matrix units (`--head-dpas`, what `--draft` turns on) keeps the 26B in its band: `check26` at 51 experts
  a layer gives long 248/256 at mean KL 1.92e-2, chat 22/25 at 5.13e-2. On 2026-10-27: 243/256 at 2.9e-2, chat 23/25.
- Verify blocks against the same tokens decoded one at a time (`eklow-engine-run-gemma4 --verify-last 64`):
  - blocks of 4: top-1 90/100, mean KL 0.064 (worst 1.88);
  - blocks of 8: 107/117, 0.034;
  - blocks of 16: 115/125, 0.037.
  - Captured rows drift from 0.4% (layer 1) to 9-14% (layer 27) relative RMS.
  This is the 26B's routing magnifying a step's shape, not a wrong computation: the acceptance and the lossless test
  through the server match the reference. It was not compared with the fp32 reference directly (the tool compares
  verify with decode).
- Acceptance through the server (`serve_perf.py accept`, z-lab's prompts, 8 each, two at a time, temperature 1), tokens a
  verify against llama.cpp's one-request numbers:

  | block | GSM8K | HumanEval | MT-Bench | llama.cpp |
  |---|---:|---:|---:|---|
  | 4 | 3.26 | 3.14 | 2.90 | 3.24 / 3.17 / 2.91 |
  | 8 | 4.74 | 4.33 | 3.50 | 4.94 / 4.43 / 3.85 |

- Lossless: 1,500 sampled completions with the draft against 1,500 without, chi-square 6.3 on 10 degrees of freedom,
  p = 0.787.
- `serve_test.py basic` passes with and without the draft, except "same seed, same output" in both. That test is new since
  the 26B last served. The second request reuses the first's cached prompt, so its first step has another shape, and at
  temperature 1 a near-tie flips; Qwen passes it.

**Not worth it on this card.**
- The draft takes the 26B from 42 experts a layer on the card to 27:
  - the draft is 788 MiB of the 1,200 MiB reserved for it;
  - the capture buffer (2,048 rows x 6 layers, 138 MB) and the head's move to the matrix units take the rest;
  - cold experts pinned: 9.44 GiB instead of 8.04.
- Without the draft, 42 is 2 fewer than on 2026-11-02, the cost of the 4,096-key attention segments inherited from Qwen's
  port.
- Through the server, one stream, Pile text (`serve_perf.py depth`, median of 3; tokens a verify in brackets):

  | | 8k | 32k |
  |---|---|---|
  | decode, plain | 34.9 tok/s | 32.4 tok/s |
  | decode, with the draft | 33.9 (2.37) | 30.3 (2.26) |
  | prefill, plain | 1,593 tok/s (5.1 s) | 1,612 (20.3 s) |
  | prefill, with the draft | 966 (8.5 s) | 1,040 (31.5 s) |

- Two streams at block 4 decode 21.9-23.7 tok/s each on the acceptance prompts (block 8: 18.5-23.8); the 26B without a
  draft did ~20 each on GSM8K (2026-10-27, 46 experts). Each step of two such streams:
  - engine 112-127 ms, against 74 ms in `eklow-engine-bench-gemma4` at 51 experts;
  - the draft 4.6 ms;
  - host sampling 10-16 ms.
- What a verify costs at 51 experts (`eklow-engine-bench-gemma4 --verify`):
  - one slot at 8k: decode 23.3 ms; 2 / 3 / 4 / 6 / 8 / 16 rows 29.2 / 36.5 / 41.9 / 65.0 / 73.5 / 104.0 ms, 6.5-8.6 ms a row
    beyond the first;
  - one slot at 32k: decode 26.0 ms, 4 rows 45.8;
  - two slots at 8k: decode 32.2 ms, 4 rows each 74.0, 8 each 105.3.

So the draft's acceptance is what llama.cpp gets and its output is exact, but its card memory costs the 26B more than the
draft saves. It is a wash on decode at an acceptance of ~2.3 (prose), and prefill loses ~40%. The owner (2026-11-03):
drop z-lab's draft, and "take the sliding window draft as the win". What stays is the 26B's verify, capture and speculative
path, and plain DFlash with per-layer sliding/full attention in the draft code, all off without `--draft`. A draft of our
own would be shaped for this card: every layer sliding, small (z-lab's full layer is worth 3-6% at <= 24k, its 0.44 GB of
weights about five experts a layer), and trained for blocks of 4. The reserve should be fitted to what the draft takes
(1,200 MiB kept, 788 used: four experts a layer).

Not run: the draft's serving forward against its reference (`eklow-dflash-test plain` stopped at once: `OwnedTarget` wanted an
`output.weight`, fixed in e950282, a tied head being the table) and the sliding layers' causal A/B (skipped). The Gemma
server does not exit on SIGTERM while a request runs or while it loads. systemd killed production after 90 s when the
window began. A test server still loading at the end held the pinned memory, so production's first start failed ("out of
pinned host memory") and its restart 6 s later came up clean at 42 experts.

## 2026-11-07 — a keep-alive on the streams, so a long tool call does not look like a dead connection

fiona's eklow logged a request "cancelled" at 10:26:47: 125k prompt, 120k cached, 17,911 tokens of completion at 29.3 tok/s over ~10.3 minutes, then the client hung up (1 of 65 requests in 24 hours; no restart, no kernel error). The server wrote an SSE chunk only when a token added text, and a tool call goes out whole once it closes (`ChatResponse::chunks`), so a long call, a file through `write_file` say, sent nothing from its first token to its last. son-of-anton abandons a stream after 10 minutes without a byte (`provider.go`, `IdleTimeout`), maitred after its idle timeout (300 s by default). A cold long prefill was silent the same way (~6 minutes at 252k). Strong inference, not proven: the client's log is not on this account, and eklow does not log what it generated.
The fix: `tools/server/keepalive.hpp`, both servers. While a stream has sent nothing for `--keepalive` seconds (default 15, 0 off), it writes an SSE comment, `: keep-alive`. Every client skips such lines (son-of-anton keeps only `data: ` lines), and any byte resets their timers (son-of-anton's `idleReader`, maitred's `relay`). Streaming a tool call's arguments as they are generated, as OpenAI does, would also do it, but touches the parser and the grammar.
Checked on the host (`eklow-keepalive-test`): the timer's rules, and a real HTTP stream on loopback with 3.5 s of events that add no text. The longest gap between bytes was 1.00 s with a 1 s keep-alive and 3.60 s without; a data-only parser gets the same payloads both ways. `eklow-server` builds. Not run on the card: `~/eklow-qwen-data/keepalive/card-check.sh` (a test server with `--keepalive 2`, a cold ~40k-token prompt, `serve_test.py basic`) is ready for a window.

## 2026-11-07 — Sage-A1.5's chat template, a third next to stock and Ornith

The owner is putting InternScience/Sage-A1.5 (a Qwen3.6-35B-A3B finetune, HF revision `0e3205cf`; config and tokenizer are stock's) in Ornith's place on fiona. eklow renders chat templates itself and refuses a GGUF whose template it does not know, so `QwenTemplate::Sage` joins Stock and Ornith. Sage's `chat_template.jinja` (9,025 bytes, no final newline; InternScience's GGUFs embed exactly these bytes, checked on the Q4_K_M) is stock's plus a `verification` switch (the `diff` is the three hunks the task named: the block after the macros, and one line in each system branch). `qwen36_template_of` recognises it by size and FNV-1a (also the 9,026-byte `tokenizer_config.json` copy with a trailing newline); `eklow-chat check` on the Q4_K_M says "sage".
Semantics, as Jinja has them: `verification` is on when defined and truthy (true, a non-empty string, a non-zero number, a non-empty list or object; null, "", 0, [] and {} are off). On, a string other than true/1/yes/on (any case) raises ("false" is on, and then raises); a missing first system message, or one blank after trimming, raises; otherwise the trimmed system content gets "\n\nVerification protocol: enabled" unless it already ends with that text, in both system branches. The server maps the raises to a 400 as for every template error. `QwenChatOptions::verification` is an optional JSON value (nullopt is Undefined), so the string and number cases render and raise as Jinja would. The request reads `verification` at the top level and in `chat_template_kwargs` (the latter wins), for stock and Ornith it is ignored as their templates ignore it. `--chat-template stock|ornith|sage`; `--verification on|off` (default off) is the value for a request that sends none, a request may still send false, and `on` with another template is refused at startup; the startup line names the choice.
Compared against Hugging Face's `apply_chat_template` (transformers, `tools/ref/qwen_chat_compare.py`, 8,017 hand-written cases, of them 2,840 new: 27 conversations x 26 verification values (absent, true, false, "true", "True", "YES", "On", "1", "false", "maybe", "", "0", "no", "off", " true", 1, 0, 2, -1, 0.0, 1.5, null, [], [0], {}, {"a": 1}) x with and without tools x preserve_thinking, over plain, padded, blank, None, missing, late, part-list, image and already-triggered system messages and reasoning turns, plus the other options with the switch on; and 20,000 random conversations, half carrying a random verification value). Sage: 28,017 cases, 14,076 identical, 13,941 rejected by both, 0 differences. The same cases on the stock template (18,257 identical, 9,760 rejected by both) and on Ornith's (same counts), 0 differences each, so the old comparisons and the ignoring of `verification` hold. With tokens (3,000 random, stock's vocabulary GGUF): 6,066 prompts, 1,503,451 tokens, 0 differences. Nothing is deployed and nothing ran on the card.
Found on the way: InternScience's Q4_K_M has no `tokenizer.ggml.normalizer.nfc` key, so `QwenTokenizer::from_gguf` (the server's loader too) refuses it ("does not say it normalizes to NFC"). A Sage GGUF made for fiona (the EKK8 script quantizes from InternScience's Q8_0) needs that key set to true, as the stock and Ornith files have it; not changed here.
Addendum, same day (found on fiona's card): `--verification on` made every request without a system message a 400 ("verification=true requires a non-empty system message"), so serve_perf.py's depth and gsm runs, which send none, failed. A server default must not reject requests the client never asked to verify. The rule now: the default applies only when the conversation's first message is a system message whose content, rendered and trimmed, is non-empty (`text::qwen36_has_system_text`, checked in `parse_chat` where the default is filled in); for any other conversation it is as if absent (rendered like stock, no error). A value the request sends itself, top level or in `chat_template_kwargs`, keeps the template's exact semantics, both raises included, so a request's `true` without system text is still a 400. `render_qwen36` is unchanged and stays byte-for-byte Jinja. Host test `eklow-verification-test VOCAB_GGUF` (tools/prompt/verification_test.cpp; there was no harness for `parse_chat` before), 18 checks, 0 failures: default on with system text (trigger), with none and with a blank one (as without), with the request sending false (top level and kwargs; off), a request's true without system text (400, default on and off), its string "false" (400). The Hugging Face comparison is unchanged: sage 28,017 cases, 14,076 identical, 13,941 rejected by both, 0 differences; stock and Ornith 18,257 / 9,760 / 0.

## 2026-11-07 — Sage-A1.5 on eklow: the behaviour test, the file, the draft, the speed

The owner, before more work on Flash-Next: try dropping in Sage-A1.5, a Qwen3.6-35B-A3B finetune meant for orchestration, in Ornith's
place on the engine as it is. This entry is the case for it, measured; the template is the entry above. Raw output:
`docs/bench/sage-2026-11-07/`.

**Behaviour, on fiona's own work.** `replay_fiona.py` (outside the repo) replays one real session of fiona's at three decision points:
the first move, and two turns after the owner corrected how work is handed to a worker. Each request is the chat as it stood (stored
reasoning dropped or replayed), 3 samples each, 3 passes, so 18 requests a point. A move is right if it is the one the owner wanted.
Most runs were on the 4090 under one llama.cpp server (0.8.0-dev, CUDA), Ornith being production's own file. Counts are right
moves out of 18 at the three points:

| model | first move | point 2 | point 3 | ran out at 8,000 tokens (point 2) | median tokens, points 2 / 3 |
|---|--:|--:|--:|--:|--:|
| Ornith-1.5 EKK8 | 18 | 2 | 6 | 6 | 7,508 / 4,214 |
| Sage Q4_K_M (InternScience) | 8 | 4 | 8 | 0 | 2,506 / 2,094 |
| the same, verification on | 4 | 2 | 14 | 0 | 1,977 / 2,636 |
| Sage Q8_0, verification on | 7 | 2 | 8 | 0 | 1,741 / 2,108 |
| **Sage EKK8 in eklow on fiona, verification on** | 6 | 2 | 9 | 0 | 1,298 / 2,187 |

Fisher exact, two-sided:
- **Sage never thought itself into the cap** (0/72 against Ornith's 6/18, p = 1.2e-4 on the 54 llama.cpp runs) and writes about a
  third of the tokens.
- **Ornith's first move is better** (18/18 against 19/54, p = 5e-7).
- **At point 3 Sage leads but not significantly**: 30/54 against 6/18, p = 0.17. Q4_K_M's 14/18 against Q8_0's 8/18 (p = 0.09) is
  noise, and so is any step-3 gain from verification.
- **The quant does not show**: Q8_0 is not better than Q4_K_M here, so no case for spending decode speed on bits.
- **eklow's Sage behaves as llama.cpp's**: no errors, the same prompt length (5,901 tokens with the trigger) and the same spread.

**Bits against speed, measured** (`expert-formats/`, `eklow-engine-bench` on fiona, stock Qwen3.6 at 8k, 2 slots of 16k, experts on
the card at the bytes production's card budget or a halved K/V leaves): Q4_K 48 / 92 experts 36.1 / 40.4 tok/s; Q5_K 39 / 75 31.8 /
36.0; Q6_K 32 / 63 29.6 / 32.8. Q8_0's streamed prefill has no batched repack (`xmx: batched repack is for the K-quant formats`), and its
cold experts would not fit fiona's 32 GB of pinned RAM at production's context anyway. With no gain in behaviour, the experts stay Q4_K.

**The file** (`tools/weights/make-sage.sh`): EKK8, from InternScience's Q8_0 (`1cbe2925`, sha256 `f7247f6f`) with mradermacher's
importance matrix for Sage (`6dd4c710`). Only the 123 expert tensors (with the MTP block's) and the head are requantized; the other 629
come out byte-identical to the Q8_0, checked tensor by tensor. Two keys are added: `tokenizer.ggml.normalizer.nfc` (eklow's tokenizer
requires it) and `general.sampling.*` (temperature 1.0, top-p 0.95, top-k 20; without them eklow defaulted to top-k 64). The MTP block
stays; eklow skips it. `ethanwtodd/Sage-A1.5-Q4_K-Q8_0-GGUF` @ `d89116d8`, 21,170,203,232 bytes, sha256 `6d25f141`; `make-sage.sh`
rebuilds it byte for byte. The first upload (`b89cbc0f`, sha256 `d50f428b`) had the same tensors, but its header's
`quantize.imatrix.file` held the imatrix's path on the machine that made it (a home directory). llama-quantize records the path it
is given, so the script now runs from the inputs' directory with the bare file name. The file was replaced the same day; the
repository's history still holds the first one.

KL against that Q8_0, tools/weights/kl.sh's protocol (wikitext-2 at 4k, 20 chunks; a Pile document at 32k, 2 chunks):

| file | mean KL 4k / 32k | 99th pct 4k / 32k | same top token 4k / 32k |
|---|---|---|---|
| this EKK8 | 0.0127 / 0.0524 | 0.119 / 0.652 | 95.5% / 94.4% |
| InternScience's Q4_K_M | 0.0442 / 0.1169 | 0.365 / 2.498 | 91.4% / 90.1% |

**The draft: Inco's DFlash 2 stays** (`draft/`). Sage ships an MTP head trained on itself; Inco's draft was trained on stock. Measured
in llama.cpp on the EKK8 (tokens a verify, temperature 1.0, 16 requests a dataset, GSM8K / HumanEval / MT-Bench):

| draft | tokens a verify |
|---|---|
| DFlash, blocks of 4 | 3.29 / 2.93 / 3.06 |
| MTP, 3 drafted | 2.83 / 2.63 / 2.74 |
| DFlash, blocks of 8 | 4.73 / 4.05 / 4.49 |
| MTP, 7 drafted | 3.75 / 3.18 / 3.44 |

DFlash accepts 11-30% more. MTP would also cost eklow an MoE layer and the head for each drafted token, where DFlash drafts a block in
one pass.

**Images:** InternScience's `Sage-A1.5-mmproj.gguf` holds Qwen3.6's tower. Every tensor equals the projector production serves with
Ornith within F16 rounding (222 bit for bit, the rest within 4e-7 relative), so that projector stays.

**Through the server on fiona** (production's shape: 2 x 262k int8, draft, both image encoders, EmbeddingGemma 2; `--chat-template
sage --verification on`, 48 experts a layer):
- Decode with the draft: 43.2 tok/s at 8k, 41.3 at 32k.
- Prefill: 1,636 tok/s at 8k, 1,922 at 32k.
- GSM8K one at a time: 50.9 tok/s.
- With `--kv-pool 262144` (branch `serve/kv-pool`): 52.9, 45.9 and 60.8.

`serve_test.py basic` fails six checks with Sage that pass with stock. They are the test's greedy decoding against Sage's longer
thinking: "why is the sky blue, in one sentence" thinks past the 700-token cap, and greedy tool calls repeat until 1,500. They are the
same with verification on and off, and none happened in the 162 sampled replay requests. Its developer-role check did find a bug in the default: a `developer`
message got no trigger, because the default looked at the roles before `parse_chat` maps developer to system (22 tokens against
27). Fixed, with two more checks in `eklow-verification-test` (20, 0 failures; 2 without the fix).

**A dense model for comparison, the owner's curiosity, same day:** Qwen3.8-27B at 3 bits (unsloth's UD-Q3_K_XL, `4ca72078`, 13.1 GB) on
the same replay, 18 requests a point, on the 4090.
- Right moves: 10 / 6 / 7 at the three points (Sage, all 72 of its runs: 25 / 10 / 39 out of 72; Ornith 18 / 2 / 6).
- Its best showing is point 2 (6/18 against Sage's 10/72, p = 0.081). It thinks like Ornith: medians 6,362 and 5,668 tokens, and 6 of
  36 at the 8,000-token cap against Sage's 0 of 144 (p = 4.5e-5).
- A dense model also reads all its weights every token. On fiona's A770M in the fleet's Vulkan llama.cpp (`149f564`; Mesa calls the
  Xe kernel driver experimental), with every layer on the card, it ran at 3.4 tok/s decode and ~110 tok/s prefill, so it was moved to
  the 4090.
- The 4090 gave 59-63 tok/s at 6k and 50-52 at 45-60k, ~83% of what its 1 TB/s allows for 13.1 GB of weights plus the K/V.

## 2026-11-07 — one K/V pool for the slots: `--kv-pool`, idle slots give pages back, requests wait, a starved sequence ends with "length"

**Why.** On fiona the Qwen3.6 engine gives each of its 2 slots 262,144 positions of int8 K/V: 5.84 GiB of the card's 15.1. That memory decides how many routed experts a layer stay on the card; the rest run on the CPU from DDR4, the slow part of decode. Measured today on fiona with `eklow-engine-bench` (stock Qwen3.6, decode at 8k; logs in `~/eklow-qwen-data/sage/fiona-bench-2026-11-07/`): Q4_K 48 experts on the card 36.1 tok/s, 92 experts 40.4; Q6_K 32 experts 29.6, 63 experts 32.8. Halving the K/V is what buys each second row. Production's log says it can be halved: both slots together held at most 187k positions (median 58k) over two days, one request at a time in every busy sample. The owner chose this shape for Flash-Next (2026-11-05, "the context shape: two slots, one pool", branch qwen/flash-next); this is the same change on the Qwen3.6 engine, where it can be measured now.

**What.** `engine::Config::kv_pool` (positions for all slots together, rounded up to a page of 256, at most `n_slots x max_ctx`; 0 = `n_slots x max_ctx`, today's allocation bit for bit) sets `n_pages_`; `max_ctx` stays the per-slot limit and the page table stays `n_slots x max_pages`. `Engine::free_pages_` was already one free list for every slot, so only its size changed. The K/V is allocated before `load_experts()` reads the card's free memory (`experts_on_card = -2`), so the freed memory goes to experts with no placement change; the startup line reports the pool, and the experts line the count. `server --kv-pool N`; the Gemma 4 server refuses it by name (its engine has sliding rings beside the global pages and its own scheduler: not the same few lines).
- The engine: `pool_pages()`, `free_pages()`, `slot_pages()`, and `pages_short(chunks)`: the pages a step's chunks take beyond the free ones, counting those that settling each slot's pending verify tokens gives back, in the order `step()` takes them. `step()` asks it after validation and throws `KvPoolExhausted` (a `runtime_error`) before anything changes, where `ensure_pages` used to throw in the middle of a step with the slots half advanced. The scheduler asks first, so that never fires; if it does, `run()` fails the requests as for any engine error.
- The scheduler, policy: (a) before a step, if its chunks need pages the pool does not have free, idle slots (no request: their content is only a prefix cache) give pages back, least recently used first, each cut from its end by as little as will do. The DeltaNet state exists only at snapshots, so a cut keeps the longest snapshot position that still leaves enough and puts that state back (`Engine::restore`, which frees the pages past it); with none that fits the slot is emptied (`release`). Snapshots past the kept position are dropped. The draft is not touched: the next admission truncates its context as before. (b) A request is admitted only if its prompt (less what its slot keeps) plus a step's growth (16 positions with a draft, else 1) fits the free pages, the other idle slots' pages, and its own slot's pages past what it keeps, less what running requests still need to finish their prompts; else it waits at the head of the queue, one log line naming the numbers, and goes in once pages free up. A prompt that cannot fit the whole pool is refused at `submit` as over the context (it would wait forever). Growth in generation is not reserved. (c) If the chunks still do not fit (both slots running, nothing idle to take from), the last chunk whose removal helps is dropped and its sequence ends with `finish_reason` "length" and a log line naming the pool (`stats.kv_ended`); the others go on. A verify block's rows are in the chunk, so a block of 16 is accounted like any other chunk; `spec.cpp` (acceptance) and the capture rows (the draft's context, a buffer of their own) take no pages. The stats and the periodic line report the pool: positions held, free, reclaimed since the start, and requests that waited / sequences ended.
- `src/serve/kv_pool.hpp` holds the decisions as functions over numbers (`plan_reclaim`, `admission_fits`), so they test on the host: `eklow-kvpool-test` (plans for one and two idle slots, the edges of a snapshot's room, a running slot never touched, admission with a running prompt's unfinished part reserved, and 20,000 random plans against the invariants).

**Not done.** Writing an idle slot's pages, pooled keys and snapshot to NVMe instead of dropping them (a re-prefill of a long conversation costs minutes, 3.4 GiB of Flash-Next's pool is seconds to write, estimated in its plan; its `spill.{hpp,cpp}` row). A slot whose content is cut keeps a prefix only at a snapshot, so a conversation without a snapshot before the cut is emptied; snapshots every 16k tokens and at message boundaries make the cut cheaper, but an extra snapshot at the cut point itself is not taken (the live state is at the slot's end). A verify chunk that does not fit is dropped, not shrunk to a plain token. Admission is first come first served: a big prompt at the head blocks a small one behind it.

**Estimates, not measurements.** The memory freed by a pool of 262,144 for two slots is about half of the 5.84 GiB (the K/V is linear in pages; the DeltaNet state is per slot and unchanged): ~2.9 GiB, and the table above (measured, engine bench, halved K/V) is what it buys: Q4_K 48 to 92 experts on the card and 36.1 to 40.4 tok/s, Q6_K 32 to 63 and 29.6 to 32.8. The server places fewer (59 against the bench's 71), so the gain through the server will differ. Not run yet: everything on the card. The checks, `tools/server/kv_pool_test.py` (record at the default pool, check at `--kv-pool`): a pool of 2 x 4096 positions over two slots with A trimmed and re-prefilled, a pair outgrowing the pool, a request that waits; and `serve_test.py basic` at `--kv-pool 262144 --slots 2 --ctx 262144`.

**Measured on fiona's card, same day** (`docs/bench/kv-pool-2026-11-07/`; this branch merged with `sage/template` as `test/sage-pool`, built
on fiona; the owner had the card free):
- `checkq ekk8` at the default pool (stock EKK8, eklow-engine-run): every path inside the gate. Long top-1 242-247/256, median KL
  1.8e-3 to 3.6e-3; chat 27/27, mean KL 9.5e-4. The engine is unchanged at the default.
- `kv_pool_test.py` with Sage-A1.5's EKK8 and the draft, a pool of 8,192 for two slots of 8,192 against the default pool: all checks ok.
  - trim: an idle slot was cut back to its 1,490-position system-prompt snapshot and re-prefilled the rest correctly.
  - exhaust: two 2,600-token generations outgrew the pool. One ended with "length" after 1,165 characters, a prefix of its
    default-pool text; the other finished with its default-pool text.
  - wait: a prompt that did not fit waited 7.6 s for the running one, then gave the default pool's text.
  - The log has the cut, wait and end lines.
- Production shape (`--slots 2 --ctx 262144 --kv-pool 262144`, the draft, both image encoders and EmbeddingGemma 2, Sage-A1.5 EKK8):
  K/V and state 3.03 GiB against 5.84, and **91 experts a layer on the card against 48** (the bench's halved K/V gave 92). Through
  the server (`serve_perf.py`), one stream with the draft:

  | | default pool (48) | one pool of 262k (91) | |
  |---|--:|--:|--:|
  | decode at 8k | 43.2 tok/s | 52.9 tok/s | +22% |
  | decode at 32k | 41.3 tok/s | 45.9 tok/s | +11% |
  | prefill at 8k / 32k | 1,636 / 1,922 tok/s | 1,825 / 2,005 tok/s | +12% / +4% |
  | GSM8K, 48 requests one at a time | 50.9 tok/s | 60.8 tok/s | +19% |

  Tokens a verify are the same (2.81-2.83 at 8k, 3.37-3.41 on GSM8K).
- `serve_test.py basic` at that shape: every check ok with stock Qwen3.6 EKK8. Sage fails six checks with the pool and without
  (the same six with verification on and off). They come from Sage's longer thinking under the test's greedy decoding and tight caps
  (700 tokens on "why is the sky blue, in one sentence"; repeated get_weather calls up to the 1,500-token cap), not from the server.

## 2026-11-07 — Gemma 4 out of eklow again: Qwen3.6 and its finetunes only

The owner: "we can remove gemma entirely from here. just qwen 3.6 and finetunes for now." Gemma 4 26B A4B had come back
beside Qwen on 2026-11-03 (`d9ffaf0`, the restore) and gained its speculative path the same day (`9775e98`); fiona now
serves only Sage-A1.5, a Qwen3.6 finetune, and /etc/nixos keeps one instance (`ornith`) with the instances pattern. No
fault in the 26B was found. `d9ffaf0` and `9775e98` hold its last state; the entries of 2026-11-03 ("Gemma 4 26B A4B
back beside Qwen3.6", "z-lab's draft on the card") and `docs/bench/**` stay as they were.

What went (branch `cleanup/gemma-out`; the first removal, `f15d04b`, `80fd39b`, `d8006ec` of 2026-10-31/11-01, was the
model): everything that existed only to run Gemma 4 as the chat model. The engine (`engine_gemma4.*`), its reference
forward (`model/gemma4.*`), the fast kernels (`gemma_fast.*`), the request layer, scheduler and tool-call grammar
(`*_gemma4`), the chat template and output parser (`chat_gemma4`, `output_parser_gemma4`), the Gemma server
(`tools/server/gemma4_main.*`), the tools (`eklow-engine-run-gemma4`, `-engine-bench-gemma4`, `-grammar-test-gemma4`,
`-chat-gemma4`, `-parse-gemma4`, `-prompt-gemma4`) and their reference comparers (`tools/ref/gemma4_{chat,parse}_compare.py`),
the 26B's routing profile, the `dflash-gemma-*` bench scripts and the gemma mode of `make-draft.sh`. Two tools that read
only a Gemma 4 chat GGUF went too: `eklow-kernel-test` (the Q4_0 matmul and grouped-GEMV checks on the 12B's and 26B's
tensors; the same kernels run in the Qwen engine and are checked by `eklow-qfmt-test`, `eklow-attn-test`,
`eklow-gdn-test` and `checkq`) and `eklow-cpu-gemv-test` (the Q4_0 CPU GEMV on the 26B's layer 0; `eklow-cpu-qgemv-test`
covers the CPU GEMVs of Qwen's formats). `serve_test.py` lost its Gemma family detection; `image_test.py`, `ttft.py` and
`embed_contend.py` their Gemma names. In the NixOS module the `gemma` instance example and every description naming
Gemma 4 or the 26B are gone (the named instances, `autoStart` and the conflicts stay); `flake.nix`'s description says
Qwen3.6. The README is Qwen-only again (with Sage, the shared K/V pool, the keep-alive and the verification switch);
STATUS.md has a line where Gemma's section was.

`eklow-server` still reads `general.architecture` before anything else: `qwen35moe` runs the Qwen server (flags and log
unchanged); anything else is refused, before a device is opened, with a message that names Qwen3.6 and its finetunes.

What stays, and why:
- EmbeddingGemma 2: `model/embed_gemma2.*`, the Gemma tokenizer in `text/tokenizer.*`, the gemma4v vision tower and
  `image/gemma4_image.*` that its mmproj uses, `--embed-model`, `--embed-mmproj`, `--image-tokens`. fiona's RAG
  embeddings depend on it.
- Generic code that a Gemma model motivated and that the Qwen engine, the draft or the embeddings still call: the Q4_0
  and fp16-GEMM formats and the GeGLU kernels in `xmx`, `cpu/q4_gemv` (under `cpu/qgemv`), and the plain DFlash draft
  path (`model/dflash2*`, `kernels/attention.cpp`, `kernels/ref.cpp`: per-layer sliding/full attention, a tied head, the
  embedding scale, the softcap) with its tests in `tools/dflash_test`. z-lab also publishes plain DFlash drafts for
  Qwen3.6, and the owner wants the sliding-window draft kept. Their comments no longer say "Gemma's"; their code is
  unchanged. The plain-draft tests' `--draft` modes still name z-lab's Gemma draft, so they need such a file fetched.
- `SamplingParams`' defaults (temperature 1, top-k 64, top-p 0.95, from Gemma 4's card) are only the fallback: every
  Qwen file eklow serves sets `general.sampling.*` (top-k 20), which the server reads first.

Checks (host only, e-workstation): the tree and `nix build path:.` build with the same 16 warnings as `main`; the package
has no `-gemma4` tools and only the Qwen profiles; the module evaluates with named instances. `eklow-grammar-test-qwen`
(2,000/2,000 walks, 828/828 bans on stock, Ornith and Ornith's jinja vocabularies), `eklow-spec-test`,
`eklow-kvpool-test`, `eklow-keepalive-test` and `eklow-verification-test` (20/20 on each vocabulary) pass;
`qwen_chat_compare` (stock, Ornith: 8,317 cases, 0 differences), `qwen_tok_compare` (0), `qwen_parse_compare`
(310/310), `qwen_grammar_compare` (75/75, 20,000/20,000 mutated calls refused) and the Gemma tokenizer's `tok_compare`
(0) as before; the draft's host build gives the same output hashes as `main`'s. A Gemma 4 GGUF is refused with rc 1; a
Qwen vocabulary GGUF gets as far as on `main` (no card on this host). Nothing ran on the card: the Qwen server's code is
unchanged.

## 2026-11-08 — allocate up front: the card margin from 1 GiB to 256 MiB

**Why.** The routed experts that do not fit on the card run on the CPU from DDR4, the slow part of decode, so a MiB the card does
not need is a MiB of experts. `load_experts()` places experts until the driver's free memory less `--card-margin-mib` (1,024) is
used, and the margin existed because some memory was allocated after the placement (2026-10-27, "Fit.": 0.04 GiB lost the device
once a request went deep, 0.5 and 1 GiB ran clean). The owner: allocate up front, as llama.cpp does, and stop paying a gigabyte.

**What grew after startup, measured** (fiona, `main` cc4b4b5, production's exact flags on test ports, the server's card memory sampled
each second from DRM fdinfo `drm-total-vram0`, `tools/margin/measure.sh` + `poll.py` + `stages.py`; the owner's run of the same day
gave 455 MiB, mine 459; `docs/bench/margin-2026-11-08/baseline-stages-trace0.txt`):

| stage | growth | what it was |
|---|--:|---|
| the first 252k request (prefill, then decode at depth) | +121 MiB | (a) attention scratch growing by `grow()`: split partials `part` 8.1 MiB, `part2` 3.0, query tiles 1.5 and 0.4, each regrown by doubling when a larger shape came (the two-long stage: `part` 16.3, `part2` 4.1, 0.8), 13 and 21 MiB allocated; (b) the rest, ~100 MiB, **is not ours**: kernel-driver buffer objects the user-mode driver creates on a kernel's first launch (below) |
| two long prompts at once (88k + 167k) | +12 MiB | the partials again (`part` 16.3 MiB) |
| the first chat image (Qwen vision) and its embedding (EmbeddingGemma 2's projector) | +156 MiB | attention scratch of the vision encoder grown beyond `reserve()` (29.9 MiB: its plan, heads in flight and keys a segment, depends on the padded row count, so a smaller image takes a larger scratch than the largest one), the per-image buffers (a 10.1 MiB copy of the position table, the pixels, the 7.7 MiB of rows, allocated and freed per image), and driver buffers on the first launches of the vision kernels |
| the second image and its embedding (a tall one) | +177 MiB | the same, other sizes: the driver keeps what is freed |
| everything else (EmbeddingGemma at 8k tokens, GSM8K two at a time, small images) | 0 |

How I found the sources: `tools/margin/zetrace.c`, an `LD_PRELOAD` shim that logs every `zeMemAlloc*`/`zeMemFree` with the caller's frames in
the executable (symbolized with `tools/margin/zesum.py`) and every kernel-driver buffer object (`DRM_IOCTL_XE_GEM_CREATE`, size and
placement) the same way. The BO list attributes the driver's memory: at the first prefill and decode (d8k), 92 MiB in VRAM: `ref::embed`
32 MiB twice (once from `step_group`, once from `step`), `fast::cold_scatter` 19 MiB, and 2 + 2 + 1.75 + 1.1 + 1.1 + 2 x 0.5 MiB for
the attention, `add_norm_quant`, `gemm16`, the copy engine and the grouped GEMVs; at the images, 306 MiB: the Qwen encoder 40 + 40 + 3 x 20 +
4.5, the projector 40 + 40 + 80 (`docs/bench/margin-2026-11-08/bo-trace-before-vision-warm.txt`). 32 MiB is 8 KiB x 4,096 hardware threads: these look like
per-thread scratch space for kernels with private arrays (my reading, not checked in the driver). What matters: they appear on a kernel's
first launch, in whatever queue launches it, and they stay.

**What I changed** (no kernel changed; `checkq ekk8` is bit for bit the pool branch's record):
- `src/kernels/attention.cpp`, `.hpp`: `split_count()` is the launch's own rule for the number of splits, used by the launch and by
  `reserve()`, which now takes `max_keys` and sizes `part` and `part2` for the worst case over every tile count up to `max_tiles` at
  `max_keys` (about 9 + 1 MiB at 262,144 keys: computed, not printed) and writes every buffer once (a zero fill). The engine passes
  `max_ctx + 256`, the DFlash 2 draft its ring reach + block (`dflash2_fast.cpp`), EmbeddingGemma 2 its 8,192 tokens (`embed_gemma2.cpp`).
- `src/kernels/vision_attn.cpp`: `reserve()` and `scratch_bytes()` take the largest scratch over every padded row count up to the
  reserved one (`max_sizes`), so no image grows it; zero-filled.
- `src/model/vision_qwen3vl_fast.cpp`, `vision_gemma4v_fast.cpp` (and the `Fast` structs): `ensure()` allocates, once, what an encode
  used to allocate and free per image: the position table copy and RoPE angles, the pixels, and the rows (a buffer handed out as a
  `shared_ptr` while no caller holds the previous encode's rows; if one does, or a picture is stranger than 4:1 for the projector's
  position rows, that one allocation is made as before, and logged under `EKLOW_ALLOC_TRACE`).
- `VisionQwen3VL::warm(tokens)`, `VisionGemma4V::warm(tokens)`: one synthetic image of the largest size through the whole encoder at
  startup, before the experts are placed (0.4 and 0.5 s), so the driver's buffers for their kernels exist when `load_experts()` reads the
  free memory. The server's log says what the driver took ("the driver took 0 MiB / 162 MiB": the Qwen encoder's was already there from
  `reserve()`'s zero fills and repacks).
- `src/rt/device.cpp`, `.hpp`, `tools/server/main.cpp`: `EKLOW_ALLOC_TRACE=1` makes the server log each card allocation made after startup
  (`rt::startup_done()`, called before it listens): the `grow()`s and the per-image fallbacks. None was logged in any run below.
- `tools/server/main.cpp`: `--card-margin-mib` defaults to 256 (the engine's own default stays 1 GiB for the benches).

**Residual, measured after all that** (same flags, this branch, margin 1,024 for the first two runs so that nothing was held back,
`docs/bench/margin-2026-11-08/residual-m2.txt`, `residual-m3.txt`; MiB of growth since the server was ready):

| stage | grew |
|---|--:|
| first prefill + decode at 8k (the engine's first launches) | 99 |
| images: a large and a tall JPEG, a PNG, each chat and then embedded | 5 |
| 8,000-token embedding | 0 |
| the 252k request, decode at depth | 4 |
| two long prompts (88k + 167k); a 100k + a 131k prompt both generating (when not the first stage: it took the 100 when it was) | 0 |
| verify blocks of 16 at depth ("speculative": 16 through `serve_perf.py --block 16`) | 4 |
| GSM8K, two at a time | 0 |
| total | 108 |

Another run of the first stage gave 94-100, the one before the vision warm-up 109. Everything from the first prefill on is the driver
creating its buffers for kernels launched the first time; the vision encoders' share (306 MiB before) is now inside the placement.
The shared pool's reclaiming (`kv_pool_test.py`, below) added nothing beyond the same ~100.

**The margin: 256 MiB.** 108 MiB measured, the largest single buffer of this kind 32 MiB, so 256 is 2.4 times the whole residual and
8 times the largest buffer, and the draft's unconditional slack (it reserves 0.85 GiB and takes 0.76) comes on top: the server starts
with 0.31 GiB free and the stress run below ended with ~0.2 GiB (estimate: 0.31 GiB less 103 MiB). 0.04 GiB lost the device when ~455 MiB
came after it; here 108 MiB come after 256 + 60. Not a warm-up of the engine: it needs the experts present (the MoE kernels, the cold
path), so it would run after the placement; running it before needs a second placement pass. The ~100 MiB it would save is 1.5
ranks of experts; `--card-margin-mib` still overrides.

**Experts and decode, before and after** (Sage-A1.5 EKK8, the draft, both projectors, EmbeddingGemma 2, 2 x 262,144 with the pool;
`serve_perf.py depth --repeats 5 --plain 5`, measured the same evening; `perf-base.txt`, `perf-new.txt`):

| | main cc4b4b5 | this branch | |
|---|--:|--:|--:|
| free before the experts / margin | 8.15 GiB / 1.00 | 7.75 GiB / 0.25 | the eager buffers and warm-ups took 0.40 |
| experts on the card, of 256 a layer | 91 | **96** | +5 (+0.35 GiB net) |
| decode at 8k / 32k, plain | 39.5 / 37.2 | 40.3 / 38.1 | +2.0% / +2.4% |
| decode at 8k / 32k, with the draft (5 repeats) | 56.1 / 48.0 | 55.1 / 50.0 | -1.8% / +4.2% |
| tokens a verify at 8k / 32k | 2.83 / 2.74 | 2.72 / 2.73 | |
| prefill at 8k / 32k | 1,814 / 2,002 | 1,840 / 2,011 | |

Five ranks of 256 are 3% of the cold work, so the gain is small, and the draft's rows are inside the acceptance noise (the tokens a
verify differ between the two placements: the experts that move run on the card instead of the CPU, and the logits differ in the
last bits; not investigated). The brief's premise is right (a MiB of margin is a MiB of experts) but most of the gigabyte was not
the lazy allocations: 0.40 GiB of it is what the server now holds from the start (the eager buffers and the driver's
buffers for the vision kernels), and the margin itself is 0.25. The biggest single item is EmbeddingGemma 2's projector: 264 MiB reserved for
1,120 rows (because `reserve(280)` gave NaN rows for some images) plus the 162 MiB the driver took at its warm-up, 0.42 GiB together. If the
reserve could be cut to the 280 rows the server actually sends (a fault to find first), that is ~6 more ranks (estimate: 0.42 GiB x 0.7 / 68 MiB).

**Tests on the card** (`docs/bench/margin-2026-11-08/`):
- `bash ~/eklow-perf/bench.sh checkq ekk8`: identical, line for line, to the pool branch's record (`kv-pool-2026-11-07/checkq.txt`);
  long top-1 242-248/256, median KL 1.8e-3 to 3.6e-3, chat 27/27.
- `serve_test.py basic` with stock Qwen3.6 EKK8 (`--chat-template stock`, production's other flags): all ok. Its stage: 96 MiB.
- `kv_pool_test.py record` (default pool) and `check` (two slots over 8,192 positions), Sage-A1.5 EKK8, the draft, both projectors, at the
  new margin (136 and 138 experts: the K/V is small): all ok, the same trim / exhaust / wait results as 2026-11-07; the card grew 100 MiB in each
  run (the first launches).
- The stress run (`stress-stages.txt`): deep (252k) + two long + images and their embeddings + an 8,000-token embedding + verify blocks of 16
  at depth + two generating at 100k and 131k, then the same again (each 252k prompt re-prefilled: the two long ones evict it), then GSM8K two
  at a time. 103 MiB of growth, all of it in the first stage; the second round 0; no late allocation logged; no OUT_OF_RESOURCES or
  DEVICE_LOST in the server log. `journalctl -k`: three xe forcewake timeouts (20:36:31, 20:37:23, 20:37:35) while the card was idle between two
  runs, in a runtime-PM resume (`xe_pm_runtime_resume`, via the audio component's power get); none during any run, and the next runs were fine.
  It is the failure `/etc/nixos` 432377be kept the card out of runtime suspend for (the device's `power/control` reads `auto` now).

**Not done.** An engine warm-up before the placement (above). The server's `--draft-block 16` flag itself was not run: blocks of 16 were
asked per request at the default server block of 4 (the same engine path, `max_pending` 16 already). The projector's 264 MiB (above).
Every allocation site is not instrumented under `EKLOW_ALLOC_TRACE`: the `grow()`s and the per-image fallbacks are; the shim covers the rest.

## 2026-11-08 — GET /metrics, for llmtop

The chat port serves `GET /metrics` (Prometheus text, unauthenticated like `/health`, prefix `eklow`) so llmtop, the terminal
monitor that scrapes every second, shows eklow beside unholy: slots, running and waiting requests, the K/V share held by requests,
step, token, speculation, snapshot and embedding counters, and three accounting counters llmtop's per-stream speeds need
(`*_sequence_seconds_total`, `first_token_seconds_total`). Nothing served changes: the additions are counters updated where
the scheduler already counts (plus two timestamps a step) and a read of `Scheduler::stats()` per scrape; scheduling, batching,
kernels, sampling, snapshots, the pool and every output byte are as before, and the log lines are untouched. The rendering is a
pure function (`tools/server/metrics.hpp`, tested on the host by `eklow-metrics-test`).

## 2026-11-08 — keep earlier turns' reasoning by default: `--preserve-thinking`

**What happened.** After Sage-A1.5 replaced Ornith on fiona (2026-11-07), the owner's turns sat for minutes before their first
token. fiona's journal from 2026-11-07 22:11 to 2026-11-08 07:55 shows several causes. One of them is the template.

Sage's template is stock's. It renders an assistant message's reasoning only after the last user query. When the next user
message arrives, every assistant message of the turn before it loses its `<think>` block, so the prompt parts from what the slot
holds at the first assistant message of that turn. The whole turn is prefilled again. Ornith's template always keeps the reasoning.
- 00:15:38: the turn after one of 16 tool calls and an answer reused 5,712 of its 8,201 tokens (the system prompt and the first
  messages). The prompt was 1,315 tokens shorter than the slot's sequence.
- The same applies to every longer turn: a new user message after a turn of N tokens of tool calls costs N tokens of prefill.
  (Corrected the same day: the two three-minute waits at 01:03 and 02:21, first put down to this, had the cause below.)

The night's other causes, not changed here:
- The client's step cap and `tool_choice: "none"`. The model called son-of-anton's `relay` tool with `{"action": "status"}` on the
  worker it had just started 493 times in a row (00:41-01:03, every ~2.7 s; 12 distinct results), about 374 tokens a call.
  That is how one conversation went from 5.6k to 195k tokens. son-of-anton ends a turn after 500 tool steps with one request
  with `tool_choice: "none"`. eklow renders no tools for `tool_choice: "none"`, so that prompt lost the system message's tool
  block: 190,577 tokens against the slot's 195,017, parting in the system message. Nothing was reused: 180 s to the first token
  (01:06:18). The model, with no tools in its prompt, still wrote a tool call. The client counts that as an empty reply, sent
  the same request twice more, and closed the turn as "[response failed]". At 02:21 the next turn (a worker's report, tools
  back) parted in the system message from the slot that held the tools-off render. The slot that held the tools-on one had
  been emptied for it at 01:03, so that turn waited 181 s too.
- A restart empties the cache: the reboot at 05:30 and the deploy at 07:38. At 07:51 the same 193k conversation took 184 s to its
  first token.
- Two conversations larger than the pool together (125k + 165k against 262,144, 23:30-00:08) cut each other back on every
  turn: 60 to 300 s to the first token.

**What.** `--preserve-thinking on|off` (module `preserveThinking`; default off, the template's own) is the template variable
`preserve_thinking` for a request that sends none. A request's own value, top level or in `chat_template_kwargs`, wins. On,
earlier assistant turns are rendered with their reasoning as the client sent it back (`reasoning_content`, or `<think>` in the
content; an empty block when it sends none), as Ornith's template does always. The next turn then shares the prompt up to the
previous generation prompt, where the scheduler keeps a snapshot. Ornith's template ignores the flag. The startup line says
which applies.

**Cost.** A conversation grows by the reasoning the client sends back. The model also sees past reasoning that Sage's own
template drops. Qwen3.6's template has the switch for agents, and Ornith (the same base) ran this way in production from
2026-11-02 to 2026-11-07. Sage's behaviour with it is not measured.

**Checks.** `eklow-verification-test` (host, Qwen3.6 vocabulary) adds 7 checks. The turn's own prompt is identical either way.
With preserve on, the next turn shares the prompt up to its generation prompt; with it off, it parts inside the turn. A
request's `preserve_thinking`, false or true, top level or in kwargs, overrides the default. Nothing ran on the card.

## 2026-11-08 — tool_choice none: the tools stay in the prompt, calls are never sampled

**Why.** `tool_choice: "none"` used to leave the tools out of the template, so the system message, where Qwen3.6's template
writes them, changed. The prompt then shared nothing with what the slot held past the first few tokens. On fiona that request
was the last step of son-of-anton's 500-step turn (the client sends it with the same tool list on purpose, to keep the prefix
cached). It was prefilled whole, 190,577 tokens in 180 s. The model, with no tools in its prompt, still wrote a tool call, so
the client counted the reply as empty, retried twice, and closed the turn as failed. The next turn, with tools again, met a
slot holding the tools-off render and was prefilled whole too (181 s). See "keep earlier turns' reasoning" above.

**What.** `tool_choice: "none"` renders the tools exactly as `"auto"` does, so the prompt is the same tokens and the slot's
prefix is reused. The request carries `calls_allowed = false`: its output parser bans `<tool_call>` in the content as well (the
sampler never picks a banned id, in plain decode and in the draft's verify rows alike, which take the parser's ban list).
The model can only write text or end the turn. No tool specs are attached, so no tool grammar is built. In the OpenAI API,
`"none"` means the model will not call a tool and generates a message instead, not that it does not see the tools.

**Checks.** `eklow-verification-test` (host): the `"none"` prompt is identical to `"auto"`'s and to no `tool_choice`. The
parser with calls off bans `<tool_call>` and not `<|im_end|>`, and its ban list stays ascending (the sampler needs that).
Nothing ran on the card.

## 2026-11-10 — images prepared as Hugging Face does, and the Gemma tower's FFN in tanh gelu

**Why.** Against the model's own reference (`google/embeddinggemma-2` through sentence-transformers 6.2, fp32 on a CPU),
production's (4b4bc40) text embeddings agree to cosine 0.99987-0.99995 at every length to 6,989 tokens, but its image
embeddings to only 0.953-0.986. Fed pictures already at the size Hugging Face picks, so that neither side resizes, the
tower gives 0.9989-0.9998: the encoder was right, the preparation was not. The image path followed mtmd at the oracle's
revision (ea0c4c2c, 2026-10-17), and llama.cpp has since changed three things there or the reference differs:

- Letterboxing. `resize_padded` scaled a picture to fit inside the target and centred it on black; Hugging Face's
  processors (Gemma4ImageProcessor, Qwen-VL's smart_resize) resize straight to the target size. llama.cpp dropped the
  padding for Qwen-VL in f711c8f30 (#30736, 10-19) and for Gemma 4 in 7bd180830 (#30922, 10-31). A 2939 x 2499 photo at
  280 tokens became 847 x 720 between two black strips in an 864 x 720 picture; this is most of the difference.
- The tower's FFN. The projector GGUF carries no `use_gelu`, so mtmd at the oracle's revision fell back to gelu_quick;
  the model's activation is gelu_pytorch_tanh, which llama.cpp has written into converted files and set for GEMMA4V
  since 5ba3b9fd3 (#30882, 10-20).
- The size. mtmd keeps a picture whose sides already fit the budget at roughly its own size (rounded to 48 pixels,
  scaled up only below 70 tokens); Gemma4ImageProcessor always scales to the largest whole number of 48-pixel tokens
  under the budget, up as well as down. A 240 x 488 picture at 280 tokens was 72 tokens here and in llama.cpp (still,
  at 7d7f028) and is 253 in the reference. This one llama.cpp has not changed.

Smart_resize also rounds a side's halves to even (Python's round()); mtmd has done the same for Qwen-VL since f711c8f30.

**What.** `image::fill` is Hugging Face's get_aspect_ratio_preserving_size, in double as the Python is; `image::fitted`
resizes straight to its size, and `prepare` cuts that. `Spec` loses `min_patches` (the reference has no minimum).
Qwen-VL's `fit` rounds with nearbyint, and `prepare_qwen3vl` resizes without padding. `resize_padded` is gone. The
Gemma tower's FFN uses the tanh approximation on both paths (`ref::gelu_mul`, and the same arithmetic in the fast
path's elementwise kernel); `ref::gelu_quick_mul` had no other user and is gone. The resampler stays Pillow's bicubic
in fixed point: Hugging Face's default (torchvision) processors resize with antialiased bicubic, which follows Pillow.

One difference is kept: `fit` still makes each side at least one 32-pixel tile before it checks the minimum, as mtmd and
Qwen's own `qwen_vl_utils` do, where transformers' copy of smart_resize does not. Only a picture with a side under 16
pixels tells them apart (1000 x 10: 992 x 32 here, 928 x 32 in transformers).

`eklow-image-prep` (host only) writes the picture each preparation hands on, and `tools/vision/prep_compare.py` holds
it against the processors themselves (Gemma4ImageProcessor's resize, Qwen2VLImageProcessor's), built from the
projectors' settings, so no model files are needed.

**Checks.** `prep_compare.py` on the four test pictures (a 2939 x 2499 photo, two newspaper JPEGs
of 240 x 488 and 640 x 488, a 1280 x 640 PNG) and eight synthetic PNGs (1 x 1 to 5000 x 3000, 4000 x 20, 20 x 4000,
1000 x 10): every Gemma size equal to Gemma4ImageProcessor's at 70, 280 and 1,120 tokens, every Qwen size equal to
Qwen2VLImageProcessor's at 8:1024 and 8:256 but the 1000 x 10 above; PNG bytes within 2 of torchvision's (mean 0.000-0.010), JPEG
bytes within 4 (mean 0.009-0.086), which is stb_image against Pillow's decoder (the decoded pictures alone: within 3,
mean 0.008-0.066).

The server at production's flags (eklow-sage.service's, Sage-A1.5, the draft, both projectors, `--image-tokens 280`),
EmbeddingGemma 2 against the reference, cosine:

| | this | 4b4bc40 | llama.cpp CPU, 7d7f028 |
|---|---|---|---|
| texts, 20-6,989 tokens | 0.99987-0.99995 | the same, to the bit | 0.99986-0.99991 |
| the four pictures as sent | 0.99977, 0.99987, 0.99979, 0.99994 | 0.97865, 0.96324, 0.95268, 0.97847 | 0.99953, 0.95210, 0.95455, 0.99992 |
| text + picture | 0.99958 | 0.98580 | 0.99944 |
| the pictures pre-sized (no resize anywhere) | 0.99974-0.99993 | 0.99891-0.99977 | 0.99955-0.99989 |

The pre-sized row is the tanh gelu alone. Token counts equal the reference's on every input (the two small JPEGs 257 and
270, from 76 and 134). `image_test.py` (Sage): the newspaper read as the New York Times of July 21, 1969, its 240 x 488
strip as the same page cut off, the PNG as the "LLM+" logo, the second turn's prefix reused (473 of 496 cached),
same-size pictures told apart, the refusals unchanged. The text path is untouched (no `checkq`); `check-qwen.sh`
against the oracle no longer applies to pictures the oracle letterboxes.

## 2026-11-10 — Nemotron-3.5-Bolt-E4B: the model, and its reference forward against transformers

The owner wants NVIDIA's Nemotron-3.5-Bolt-E4B (a post-trained Gemma 4 E4B, 64K context) to become fiona, the house's
Signal assistant, in Sage-A1.5's place, served by eklow (no llama.cpp stopgap). Branch `gemma/bolt-e4b`, off `main` bff9d5f.

**The model** (the BF16 repo's text_config; the GGUF says the same): 42 layers of hidden 2,560, a dense GeGLU of 10,240
(tanh gelu), 8 query heads over 2 K/V heads; five sliding layers (window 512, head 256, RoPE base 1e4 over all of it) to every
global one (head 512, base 1e6, proportional RoPE: `rope_freqs` turns the first 64 of 256 pairs and leaves the rest, factors of
1e30); V projections on the global layers too (`attention_k_eq_v` false, unlike the 12B and 26B); tied head, softcap 30.
Two things neither Gemma 4 that eklow served had:
- **Per-layer inputs** (PLE, as EmbeddingGemma 2 has half of): a 256-wide input per layer, `(rmsnorm_256(per_layer_model_proj .
  x / sqrt(2560)) * proj_norm + per_layer_token_embd[token][layer] * 16) / sqrt(2)`, from a table of 262,144 x 10,752 (Q8_0,
  2.9 GiB of the file); each layer then adds `rmsnorm(proj . (gelu(inp_gate . x) * P[layer])) * post_norm` after its FFN and
  before `layer_output_scale`.
- **Shared K/V**: the last 18 layers (24-41) have no K/V of their own; transformers' `store_full_length_kv` keeps the K/V of the
  last layer of each kind before them, so sliding layers read layer 22's and global layers (29, 35, 41) layer 23's, with their
  own queries. The GGUF still carries those layers' K/V projections (the BF16 repo's `model-frozen-shared-kv.safetensors`,
  which transformers drops on load); eklow never loads them. Only 24 layers keep a cache.

NVIDIA's file mixes Q4_K (most matrices), Q6_K (some V and down projections), Q8_0 (the token table and the per-layer table) and
BF16 (`per_layer_model_proj`); 6.18 GB, 5.71 GiB of what the forward reads.

**The reference** (`model/gemma4.*`, `eklow-ref-run` on a gemma4 GGUF): transformers' `Gemma4TextModel` in fp32 on the reference
kernels, weights dequantized as ggml stores them. **The yardstick** (`tools/ref/bolt_hf_ref.py`): transformers 5.22.2 itself, fp32
on the 4090 (TF32 off, chunks of 2,048 through its DynamicCache, the two tables and the head on the CPU), either on the BF16
checkpoint or on the GGUF's own tensors dequantized by the gguf package, so that both sides run the same numbers. The mapping
checks itself: every GGUF tensor against the checkpoint's, norms identical, quantized matrices 2-20% relative L2, so the
converter folded nothing into the values.

Prompts (Bolt's tokenizer and template, thinking on): `chat` (54 tokens: a system line and a question) and `long16k` / `long32k`
(16,384 / 32,768 tokens: eklow's README, DESIGN and DECISIONS as a user turn with a question after them). Over all positions of
`chat` and the last 256 of the long ones:

| | chat (54) | 16k (last 256) | 32k (last 256) |
|---|---|---|---|
| eklow's reference vs transformers, GGUF weights, fp32 | 54/54, mean KL 3.1e-11 | 256/256, 5.3e-8 (max 1.3e-6) | not run (below) |
| transformers in bf16 vs fp32, GGUF weights | 54/54, 8.2e-4 | 251/256, 9.3e-4 | 256/256, 8.4e-4 |
| transformers on the BF16 checkpoint vs the GGUF's weights, fp32 | 50/54, 1.6e-1 | 230/256, 1.2e-1 | 230/256, 1.0e-1 |

So the reference is transformers' arithmetic (the rest is fp32 rounding), and Q4_K_M itself moves the logits 100 times more than
bf16 activations do. The 16k run took 7,255 s on the card (the reference attention is a work-group per query and head, a group
reduction per key); 32k was not run on it, and the engine at 32k is held to transformers directly (next entries).

## 2026-11-10 — Nemotron-3.5-Bolt-E4B's text layer: Bolt's chat template beside Google's

`gemma/bolt-text` (off `main` bff9d5f; host only, e-workstation; merged into `gemma/bolt-e4b`). Bolt is NVIDIA's post-trained
Gemma 4 E4B, served from `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf` (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB @ 1db54d5b, sha256
c8af2b8a...). That file's `tokenizer.chat_template` is the BF16 repository's `chat_template.jinja` byte for byte
(nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 @ 49843eed, 20,161 bytes). Its tokenizer is Google's (`tokenizer.json` is the 12B's
byte for byte): `tok_compare.py` on the GGUF found 0 differences in 25,133 strings (1.41M tokens). The template port, output
parser and tool grammar removed in `cc4b4b5` are back from `cc713a0`, unchanged except as follows.

**Template.** Bolt's is Google's (18,683 bytes) with three changes. The port takes them as a variant, `Gemma4Template::Bolt`.
`gemma4_template_of` recognises either file by FNV-1a and length and refuses anything else.
- `conversational_mode` (`ChatOptions::conversational_mode`) makes the system message its own trimmed text, a blank line, then
  "You are having a spoken conversation with the user. Respond as briefly as possible while still addressing their questions
  fully." With no system or developer message, the instruction becomes the system message. If the text already is the
  instruction, nothing is added. List content is joined first. A null or numeric content raises (Jinja iterates it); without
  the switch it renders nothing.
- An assistant message with tool calls renders its content after its reasoning and before the calls, instead of after their
  responses.
- With thinking off, the generation prompt ends at `<|turn>model\n`, without the empty `<|channel>thought\n<channel|>`.

`gemma4_chat_compare.py` against transformers 5.22.2: for Bolt 21,014 cases (1,008 hand-written, every branch crossed with
tools, generation prompt, thinking, preserve_thinking and conversational_mode; 6 that both must reject; 20,000 random): 20,915
identical, 99 rejected by both, 0 differences, and the 3,381,625 tokens match Hugging Face's. Seed 12: 20,923 identical, 91
rejected by both, 0 differences. Google's template: 20,504 of 20,508 identical, 4 rejected by both, 0 differences. Undoing each
change gives 6,411, 7,337 and 7,046 differences.

**Parser.** Nothing was needed for Bolt's order. It gains tool_choice "none": `OutputParser(tok, in_thinking, calls=false)`
bans and refuses `<|tool_call>` in content as well. The turn ends on generation_config's eos_token_id, 1 `<eos>`, 106
`<turn|>` and 50 `<|tool_response>`. `gemma4_parse_compare.py` (now also reading turns from inside the thought channel)
recovered all 20,000 turns of seed 5 and of seed 6 exactly.

**Grammar**, on Bolt's vocabulary: 2,000 of 2,000 and 5,000 of 5,000 calls accepted token by token; 1,997 and 4,991 walks
closed, none failed to parse; 120 of 120 bans exactly when refused, and the ban lists are ascending.

**Open: a closed turn after content and a call.** When the last messages are an assistant message with content and tool calls
and then its tool responses, both templates write `<turn|>\n` after the responses (`has_content` counts the content wherever it
was written), and the generation prompt opens no new turn: the prompt ends `…<tool_response|><turn|>\n`, plus
`<|channel>thought\n` with thinking on. Hugging Face and vLLM render it so, and so does the port.

## 2026-11-10 — Bolt's serving forward: the Gemma 4 engine back, dense, with per-layer inputs and shared K/V

`engine/engine_gemma4.*` is the 26B's engine of `cc713a0` without its MoE (routing, cold experts, streaming, placement: Bolt is
dense and all 5.71 GiB of it go on the card), with what Bolt needs:
- The file's formats on the matrix units through `xmx::repack_format` (Q4_K, Q6_K, Q8_0 as Q8_0I; BF16 as F16, which has the
  fp16 GEMM only: `per_layer_model_proj` runs as an fp16 GEMM whatever the rows). Q, K and V stack only while their types
  agree (some V are Q6_K beside Q4_K Q and K), each part into its own block, and `fast::qkv_heads` takes each from its columns.
- The per-layer inputs: the embeddings' projection, then `fast::ple_inputs` (per-layer norm, the token's Q8_0 table row on the
  card, the scales) in place; per layer `inp_gate` on the layer's output, `fast::ple_gate` (gelu times the layer's slice,
  quantized for the next matmul), `proj`, and the norm, residual, layer scale and next attention norm in one
  `residual_norm_quant`.
- K/V sharing: only the first 24 layers own a cache (20 sliding rings of window + chunk, 4 page pools), the last 18 attend over
  their source's with their own queries and write nothing.
- Attention for 8 query heads over 2 K/V heads: `run<256, 4>` (sliding, fp16) and `run<512, 4>` in int8 too (fp16 existed for
  EmbeddingGemma 2). `eklow-attn-test --heads 8 --only bolt-*` against `ref::attention`: sliding rel L2 1.0e-4, global 3.6e-4,
  global int8 8.9e-3, all ok, with and without image spans.
- The head is always the matrix units' (Q8_0I) and the token rows come from the GGUF's mapping, so a draft can share both.

**Against transformers** (fp32, the GGUF's weights; the band is transformers' own bf16 against its fp32, the precision it is
usually served in), `eklow-engine-run-gemma4`:

| | top-1 | mean KL | the bf16 band |
|---|---|---|---|
| chat, one chunk (fp16 GEMMs) | 54/54 | 3.2e-5 | 54/54, 8.2e-4 |
| chat, a 30-token chunk then 24 decoded (int8 activations throughout) | 54/54 | 4.5e-3 (decoded: 1.1e-3) | |
| 16k, chunks of 2,048 | 255/256 | 3.8e-5 | 251/256, 9.3e-4 |
| 16k, chunks of 1,024, the last 64 decoded | 255/256 | 4.6e-4 (decoded: 63/64, 1.7e-3; bf16 on those 64: 62/64, 9.9e-4) | |
| 16k, int8 global K/V | 255/256 | 6.1e-5 | |
| 32k, chunks of 2,048 | 255/256 | 2.8e-5 | 256/256, 8.4e-4 |

A second slot running the same prompt a chunk behind gives the same logits bit for bit (`--twin`: 256/256, KL 0). Verify blocks
of 4, 8 and 16 (accepting 1-16 tokens, rewound with `truncate`) against the same tokens decoded one at a time pass the run's
checks (mean KL under 0.05), the captured rows of the draft's layers 5, 11, 17, 23 and 35 within 0.8-1.8% relative RMS of the
plain run's. The int8 activations of the small-batch matmuls make a 30-row chunk and a decode step the noisiest paths, as for
Qwen: the gate for Bolt is top-1 >= 250/256 and mean KL <= 2e-3 over a long prompt's last 256 positions, <= 5e-3 over decoded
ones.

**Speed** (`eklow-engine-bench-gemma4`, fiona, real text, chunks of 2,048):

| | 1 slot, fp16 K/V | 2 slots of 65,280 | 1 slot, int8 K/V |
|---|---|---|---|
| prefill of 8k / 32k from empty | 3,606 / 3,063 tok/s | 3,601 / - | 3,599 / - |
| prefill at depth 8k / 32k / 61k (two chunks) | 3,304 / 2,541 / 1,999 tok/s | 3,281 / 2,525 / - | - / 2,529 / 1,927 |
| decode at 0 / 8k / 32k / 65k, tok/s per sequence | 50.1 / 46.1 / 40.3 / 36.0 | - / 43.5 / 35.5 / 29.6 | - / 45.2 / 40.8 / 38.1 |

A decode step at 8k (profiled, 23.6 ms with the marks): the gate|up GEMVs 5.5 ms (~225 GB/s of their 1.24 GB), down 3.2 ms, the
per-layer inputs 3.5 ms (five small launches a layer), sliding attention 2.4 ms (69 us a layer over 512 keys), the head 2.0 ms
(335 GB/s of 671 MB), Q/K/V 1.6 ms, the output projection 1.5 ms. About 3.2 ms of each step is the host enqueueing ~720 launches.

**On the card** (fiona, the production shape: 2 x 65,536 fp16, EmbeddingGemma 2 and its projector, Bolt's projector; 5.71 GiB of
weights, 2.20 GiB of K/V, the projectors 354 + 269 MiB): `serve_test.py basic` all ok (whole and streamed, reasoning_content, a
tool call with typed arguments though Gemma's grammar does not enforce types, the tool's answer, stop strings, max_tokens,
seeds, two at once equal to their solo runs, cancel, prefix reuse, the developer role). `image_test.py`: the ducks photo read as
"a serene mountain lake ... a few ducks are swimming near the edge", the fruit bowl as a table with berries, the second turn
cached 341 of 360, two same-size pictures told apart, the refusals unchanged, an image embedding beside it. An image took
11.3-11.6 s to encode then: Bolt's tower (Google's E4B tower) clamps every linear's input and output (`use_clipped_linears`; bounds
as tight as +-1.9 on some layers' attention output), which `VisionGemma4V`'s matrix-unit path refused, so it ran on the reference
kernels, which in turn never found the bounds (they looked for `NAME..input_max`). Both fixed (`6eb97f3`): the matrix-unit path
clamps where each GEMM's input is written and its output read (q, k and v share their input's bounds, as gate and up do, checked
at load). The ducks photo: fast against the fixed reference rel L2 2.2e-3 (row cosine >= 0.99993); against transformers'
Gemma4VisionModel and embedder in fp32 on the picture pre-sized as a PNG, rel L2 1.9e-3 (>= 0.99997); as the JPEG, 8.5e-2 with a
median row cosine of 0.9994 and a few sky rows at 0.83-0.90, which is stb_image and the resize against Pillow, amplified by the
clamps (the reference path gives the same). 0.10 s an image.

**Qwen unchanged.** The whole tree builds; on fiona `eklow-grammar-test-qwen` (stock and Ornith: 2,000/2,000 walks, 828/828 bans),
`eklow-spec-test`, `eklow-kvpool-test`, `eklow-keepalive-test`, `eklow-verification-test` (34 checks) and `eklow-metrics-test` pass,
and `bench.sh checkq ekk8` is identical, line for line, to `docs/bench/margin-2026-11-08/checkq-ekk8.txt` (long 244-248/256, chat
27/27).

Through the server (`serve_perf.py depth`; documents of 8,192, 32,768 and 61,440 Bolt tokens cut from one text, so each deeper
one reuses the last's prefix: the rates are the server's own, over the uncached part):

| | 8k | 32k | 60k |
|---|---|---|---|
| prefill (uncached tokens, from what the slot held) | 3,549 tok/s (8,207 from 11; TTFT 2.3 s) | 2,920 tok/s (24,591 from 8,203) | 2,273 tok/s (28,687 from 32,779) |
| decode, median of 3 | 44.8 tok/s | 39.3 tok/s | 35.6 tok/s |
| the next question on the same document | TTFT 0.11 s | 0.15 s | 0.21 s |

## 2026-11-10 — Bolt in eklow-server: the Gemma 4 server back, dense, beside Qwen's

`eklow-server` reads `general.architecture` first, as it did from 2026-11-03 to 2026-11-07: `qwen35moe` runs the Qwen server
(unchanged), `gemma4` the Gemma server (`tools/server/gemma4_main.cpp`, `serve/{openai,scheduler}_gemma4.*`, restored from
`cc713a0` and adapted), anything else is refused naming both. What changed against the 26B's server:
- No experts: no profile, placement, streaming or card margin; `--expert-profile`, `--experts-on-card`, `--card-margin-mib`,
  `--draft-reserve-mib` and `--verification` are refused by name with the Qwen-only flags. Defaults: `--ctx 65536` (Bolt's
  window; more is refused), fp16 K/V (`--kv-int8` halves the global layers').
- The template is recognised as Bolt's or Google's by fingerprint; `chat_template_kwargs.conversational_mode` and
  `preserve_thinking` (top level too) reach it; `--preserve-thinking on|off` sets the default.
- `tool_choice: "none"` renders the tools as `"auto"` does and bans `<|tool_call>` (the parser's `calls=false`; no grammar),
  as the Qwen server does since 2026-11-08, so son-of-anton's last step of a long tool loop reuses the cached prompt.
- An image's rows are causal: Gemma 4 E2B and E4B leave `use_bidirectional_attention` unset, and transformers masks their images
  as text on every layer (the 26B let an image see all of itself on the sliding layers). Their per-layer inputs take the pad
  token's table rows, as transformers' Gemma4Model does.
- Bolt's vision tower is Google's Gemma 4 E4B tower unchanged: all 657 tensors of its 16 blocks and the projection compared equal,
  bit for bit, between the BF16 checkpoint and ggml-org's `mmproj-gemma-4-E4B-it-BF16.gguf` (ggml-org/gemma-4-E4B-it-GGUF @
  27cd6836, sha256 fc1c6a1b...), which `--mmproj` therefore takes.

`eklow-prompt-gemma4` (back from `cc713a0`) renders a request as the server does: each of the ten points of fiona's replay (5,326 to
192,998 tokens: the play, house and ricky system prompts with son-of-anton's tool list, tool calls with content, tool results,
thinking on) is token for token what transformers' `apply_chat_template` gives.

## 2026-11-10 — NVIDIA's DFlash draft for Bolt: lossless, twice the decode

`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash` @ 0949a2eb (`Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf`, 737 MB): a plain DFlash
draft (no convolution or selector) of five Qwen3-style layers, hidden 2,560, 32 heads over 8 of 128, all sliding (window 1,024),
block 8, reading the target's layers 5, 11, 17, 23 and 35 (`dflash.target_layers` [6, 12, 18, 24, 36] is each id + 1, as for
the other drafts; the NVFP4 repo's config.json says `target_layer_ids` [5, 11, 17, 23, 35]), no token table or head of its own:
it embeds with the target's table times sqrt(2,560) and scores with the target's head. Quantized to Q8_0 with llama.cpp's
`llama-quantize` (399 MB, sha256 46968a8f...), since the serving forward takes Q8_0; the eklow draft code ran it unchanged
(its host reference on random features first) but for one thing:
- The file says `attention.causal` false, and NVIDIA's card says the block is drafted "in a single non-causal forward pass";
  eklow had made a plain draft's sliding layers causal inside the block (z-lab's model.py, whose GGUFs carry no such key).
  `Dflash2Config::block_causal` now follows the key when there is one.

Tried and dropped: the target's soft-cap (30) on the draft's 16 candidates (the draft scores through the target's head, and its
file names no soft-cap of its own). Acceptance fell from 3.05 to 1.30 tokens a verify on GSM8K: the draft was trained on raw
logits.

Through the server (fiona, production's shape plus the draft: 547 MiB on the card, 5.38 GiB still free; one stream unless said,
temperature 1, thinking on; `serve_perf.py`):

| | plain | blocks of 4 | blocks of 8 (the default) |
|---|---|---|---|
| prose at 8k, decode tok/s (tokens a verify) | 43.7-44.8 | 77.4 (2.49) | 90.8-96.7 (2.96-3.15) |
| prose at 32k | 38.5-39.3 | 64.3 (2.38) | 80.9-87.9 (3.13-3.42) |
| prose at 60k | 35.6 | | 64.6 (2.83) |
| GSM8K, 48 requests one at a time, aggregate | 44.0 | 89.3 (2.80) | 92.2 (3.05) |
| GSM8K two at a time, aggregate | | | 158.0 (3.89) |

Prefill is unchanged by the draft (3,495-3,510 tok/s at 8k). NVIDIA's card (llama.cpp, draft length 7, an RTX 5090, MT-Bench):
3.63 tokens a step at temperature 1 overall, 2.92 on writing, 5.67 on math.

**Lossless.** `serve_test.py sample` (the first answer token of a high-entropy prompt at temperature 1): with the draft against
without, 1,500 + 1,500 p = 0.062, then 3,000 + 3,000 p = 0.026, the largest cells moving in opposite directions between the two
runs (Sloth 128 / 91, then 177 / 234); pooled, 4,500 + 4,500 p = 0.226. Plain against plain (1,500 and 3,000) p = 0.233. The
soft-capped variant against plain, 3,000 + 3,000, p = 0.206. Greedy outputs are not identical token for token: a verify block's
rows are computed in another shape than a decode step's (the int8 GEMVs' K-splits and the attention's tiles depend on the rows),
so the logits differ in their last bits and a near-tie can go the other way. `serve_test.py compare` on the four greedy
prompts: one identical, two parting after 696 and 1,117 characters, and the haiku prompt's very first choice (to think or not)
flipped: with the draft it answers without reasoning, alone and beside another request alike. Plain decoding carries the same
caveat between step shapes (DECISIONS 2026-10-24, the serving forward pass), though on Bolt the plain server's two requests at
once matched their solo runs in full. Identical greedy output with a draft would need every int8 kernel's arithmetic to be
independent of the rows in a step: not done.

## 2026-11-10 — fiona's replay on eklow's Bolt

The private replay set on e-workstation (ten real moments of fiona's chats, P1 to P10 here: four from house, two from
play, four from ricky; with today's system prompts and son-of-anton's tool list, graded by rule or by a person), against
`eklow-server` on fiona through an ssh tunnel: production's shape (2 x 65,536 fp16, EmbeddingGemma 2 beside), no draft, six
samples a point, one request at a time. Sampling is the GGUF's and the card's: temperature 1, top-p 0.95, top-k 64 (llama.cpp
adds its own min-p 0.05 by default; eklow does not). Every request's prompt was checked first: eklow renders each point token
for token as transformers does. The ten prompts are 5,326-58,670 tokens (P10, 192,998, exceeds the 64K window and gets
llama.cpp's 400, as on llama.cpp).

Two runs of 6 samples a point, the answers a person grades read by me to the owner's standard for llama.cpp's run, against
llama.cpp CUDA's run of the same file (with the owner's readings):

| point | llama.cpp | eklow, run 1 | eklow, run 2 |
|---|---|---|---|
| P1 (house) | 0 | 0 | 1 |
| P2 (house) | 4 | 3 | 1 |
| P3 (house) | 5 | 3 | 3 |
| P4 (house) | 5 | 3 | 4 |
| P5 (play) | 0 | 0 | 0 |
| P6 (play) | 0 | 0 | 0 |
| P7 (ricky) | 6 | 6 | 6 |
| P8 (ricky) | 6 | 6 | 6 |
| P9 (ricky) | 6 | 6 | 6 |
| P10 (ricky, 192,998 tokens) | error | error | error |
| **of 54** | **32** | **27** | **27** |

54 of 108 (50%) against 32 of 54 (59%): a difference of 1.1 standard errors, so within noise, but both runs sit below, and all of
it is in P2-P4, where the same kinds of answer come out in both engines at other rates.

The text layer's open quirk (a turn closed after content and a call) is in two of the points: P8's and P9's prompts end
`<tool_response|><turn|>\n<|channel>thought\n`, as transformers renders them. All 12 answers to them passed on eklow, and all 12 on
llama.cpp, so the port keeps rendering it as Hugging Face does.

One difference between the two engines is sampling: llama.cpp's server adds min-p 0.05 to the GGUF's temperature, top-k and
top-p unless told otherwise; eklow (and the model card) has none. P2-P4 again with `"min_p": 0.05` added to every request by a
forwarder in front of eklow (my readings likewise): P2 2, P3 5, P4 4, 11 of 18 against 9 and 8 without it and llama.cpp's 14.
Suggestive, not shown at 6 samples a point. A request may send `min_p` itself; whether eklow should default to 0.05 for Bolt is
the owner's call (not changed).

## 2026-11-10 — vega's checker: laya's System One on the card

**Why.** son-of-anton's end-of-turn checker (son-of-anton `daemon/end-of-turn-checker`, 69047723) sends a draft reply,
with the turn's tool calls and the user's message, to laya's System One (`POST <base>/systemone`) as three yes/no
questions (claim, unchecked, offtopic), and sends the draft back when one comes back at or over its cut-off (0.7325,
0.5916, 0.4387). The answers it was fitted on are laya's (3a38cbe) with vega underneath (`laya.Agent(vegaml=True)`,
vegaml 0.16.1, `nandakishorm/vega-U` at 4d205028 over `Qwen/Qwen3.5-0.8B` at 2fc06364) and a policy fitted on fiona's
replay (`save_calibration`'s laya-policy/1: TTT heads for unchecked and offtopic, a temperature of 17.694 for offtopic,
claim left to vega's zero-shot engine). The owner wants everything on fiona to run on eklow; laya beside eklow would be a
second program on the card, which starves the server (README, "Hardware assumptions").

**What.** `src/vega` and `eklow-vega`:
- the reader (`reader.*`): Qwen3.5-0.8B through layer 19, the last layer vega reads, from its GGUF; pooled as
  Perception.pooled pools (the state, question and last token at layers 13 and 19, the options at 19, the state cut into
  16 memory chunks at 19). Its DeltaNet layers run `kernels/gdn_seq.*`, a prefill-only form for any head count with the
  state carried per sequence (kernels/gdn.* is Qwen3.6's 16 key and 32 value heads, slots and rollback); its attention runs
  kernels/attention.hpp's flash kernels, which gain the head-256 group-4 instantiation it needs; its matrices are xmx's
  fp16 GEMMs over F16 tiles of the BF16 weights (the gate and up halves interleaved for the SwiGLU epilogue). Prompts
  whose state reaches 4,096 tokens share their prefix as vegaml's `_pooled_prefix` does; the others of a request go
  through side by side, their tokens packed into each pass's rows, each with its own DeltaNet state and its own pages of
  the cache;
- the prompt (`prompt.*`): vegaml's `build_prompt` and `option_texts`, template 0, the question first under 4,096
  state tokens, the cuts at 32 tokens an option and 256 for the instructions;
- the engine (`engine.*`): UniversalEngine's standardization and port, VegaEngine's forward with halting and the memory
  reader, and the thermal calibration, on the CPU in double (14M parameters, about a millisecond a question);
- the policy (`policy.*`): laya-policy/1 verified as laya verifies it (every file's SHA-256 against the manifest, heads
  and calibration named by it, the engine's SHA-256 against the one the policy names, the calibration's own checksum,
  which means writing its JSON as Python's json.dumps does); TTT heads; Calibration.apply's rescale; heads chosen per
  question as vegaml's "auto" chooses them (`_head_worth_using`);
- System One (`checker.*`, `tools/server/systemone.hpp`): laya's request and answer, noul only.

**Decisions.**
- **The reader from a GGUF** (llama.cpp's converter at the oracle's pin, `--outtype bf16 --no-mtp`,
  `tools/vega/make-reader.sh`; 1.5 GB, sha256 4f4a6b43...). eklow's GGUF loader and Qwen tokenizer take it as it is (the
  tokenizer now accepts a file with no BOS id; Qwen3.5's 26 added tokens sit at Qwen3.6's ids, and its prompts tokenize
  as Hugging Face's do, below), the weights stay exact (BF16 to fp16 tiles loses nothing), and the converter's transforms
  (norms with the +1, ssm_a = -exp(A_log), the conv taps) are the ones eklow's Qwen3.6 code already reads. vega's own files stay as published (safetensors, npz,
  JSON): a policy names its engine by the SHA-256 of engine.safetensors.
- **Held to an fp32 reference, not to bf16's rounding.** vegaml runs the reader in bf16 on a CUDA card, so the policy's
  heads and son-of-anton's cut-offs were fitted on bf16 features. That arithmetic is not reproducible by another
  implementation: laya itself, on the same 29 replay turns, moves this far from the probabilities it was fitted to
  (the private replay set's, which laya's bf16 run reproduces to the digit) when only the reader's kernels change:

  | laya, the reader as | claim | unchecked | offtopic | flags that differ |
  |---|---|---|---|---|
  | bf16, eager attention instead of SDPA (CUDA) | 0.0375 | 0.0347 | 0.0032 | 1 |
  | bf16 on the CPU | 0.0165 | 0.0196 | 0.0027 | 1 |
  | fp32 (CUDA, TF32 off) | 0.0117 | 0.0356 | 0.0023 | 1 |

  (the largest |delta| of each question; the flag is one turn's offtopic, 0.438971 against the cut-off
  0.4387, which every other implementation puts below). The TTT heads whiten 6,144 features into 128 directions, and the
  last token's vector in bf16 is only 0.99972 (cosine) from fp32's. So eklow computes what fp32 computes (fp32 residual
  stream, norms, recurrence and pooling; fp16 GEMM operands), and is held to the fp32 reference to the policy's own
  rounding; the bf16 one is reported beside it.
- **In the server, not an instance of its own**: one process owns the card (DESIGN). `eklow-server --checker-*` loads
  the checker before the experts are placed, warmed by two requests so its kernels' driver buffers exist, and serves it
  on a port of its own with the scheduler held while a request reads, as embeddings are. `eklow-vega serve` is the
  checker alone, for development.
- **Prompts of up to 16,384 tokens by default** (`--checker-max-tokens`, the cache is 10 KiB a token): vegaml reads up
  to 73,728, but past ~16k the reader takes longer than son-of-anton's 3 s timeout, which lets the draft stand anyway; a
  longer state is answered 413 at once, with the same effect and no card time.
- **noul only** (422 for choice and score, which the engine also runs: `eklow-vega` exercises them against the reference);
  a signed policy is refused (eklow has no Ed25519), an unsigned one with a manifest is checked, one without loads
  unverified, as in laya.

**Checks** (`tools/vega/ref_vega.py` on e-workstation's 4090: vegaml and laya themselves; `eklow-vega` on fiona;
`compare.py`). States: nine synthetic ones (`synthetic_states.py`, 86 to 11,898 tokens: under 128 tokens, the question
first, past 4,096, CRLF, CJK, emoji, a combining mark) with the checker's three questions and a choice, a score and a
labelled yes/no; and the 29 replay turns of 2026-11-10 (485-4,807 tokens; kept on fiona and e-workstation, not in the
repository).
- Prompts: 141 of 141 equal to vegaml's, ids and spans.
- The reader against vegaml's Perception.pooled, every vector (state, question and last token at both layers, every
  option, every memory chunk; 1,032 vectors synthetic, 1,542 replay), cosine:

  | | state | question | last token | options | chunks |
  |---|---|---|---|---|---|
  | against fp32, the lowest | 1 - 2e-8 | 1 - 8e-8 | 1 - 4.8e-7 | 1 - 1.3e-7 | 1 - 1.6e-8 |
  | against bf16 (what the policy was fitted on), the lowest | 0.999989 | 0.999964 | 0.99972 | 0.999954 | 0.999993 |
  | vegaml's fp32 against its bf16, the lowest | 0.999989 | 0.999964 | 0.99972 | 0.999955 | 0.999993 |

  The engine on eklow's vectors against vegaml's on its own fp32 ones: largest |dp| 1.6e-3 (141 questions of all types).
  `eklow-vega check` holds the reader and engine to the fp32 answers for the synthetic states (`tools/vega/golden.json`,
  2e-3; 6.2e-4 measured), with no Python.
- The engine on identical vectors (the reference's own): largest |dp| 1.3e-6 over 141 questions of all three types.
- The policy on identical vectors (the reference's bf16 ones): every noul equal to laya's to its last (sixth) digit.
- End to end, the 29 turns, noul against laya's (the largest |delta| of each question, and the flags at son-of-anton's
  cut-offs):

  | eklow against | claim | unchecked | offtopic | flags that differ |
  |---|---|---|---|---|
  | laya with an fp32 reader | 0.00062 | 0.0014 | 0.00016 | 0 |
  | laya as fitted (bf16 on CUDA; the private replay set's) | 0.0117 | 0.0357 | 0.0023 | 1 (the same turn's offtopic, 0.437065 against 0.438971; cut-off 0.4387, 0.00027 away) |

  The second row is the table above's: eklow lands where laya's own fp32, eager-attention and CPU runs land, and flips the
  same flag they all flip. The same through son-of-anton's own client (`check.Review` and `ask` in a throwaway test against
  eklow-server, not committed): every turn's `State(in)` equal to the state the probabilities were fitted on, every flag
  `Review` raised the one the probabilities say.

**Speed** (the A770M, the three questions of a turn, after one warm-up; median of three; `eklow-vega predict`): over the
29 turns (1,846-14,648 prompt tokens a turn) p50 271 ms, p90 502 ms, max 521 ms. Through eklow-server and son-of-anton's
client (an SSH tunnel between): p50 293 ms, p90 544 ms, max 564 ms; son-of-anton allows 3 s. Where it went
(`EKLOW_VEGA_PROFILE=1`, which waits after every stage, on three prompts of ~3,000 tokens): first the norms, which ran
one row a work-item in `ref::rmsnorm` (317 ms of 908; now `dense::norm_quant`, a work-group a row with the residual add and
the fp16 activations fused: 23 ms), then the DeltaNet scan (its operands now loaded a token ahead: 219 to 171 ms); what is
left is GEMMs (~265 ms), the scan and attention (96 ms). Batching a request's prompts side by side took the p50 from 483 to
447 ms before those two.

**Card memory** (free memory before and after eklow-server loads and warms it, on fiona): 1,197 MiB with
`--checker-max-tokens 16384` (fp16 weights of 20 layers 0.83 GiB, the cache 160 MiB, activations for 1,024-row passes, four
DeltaNet states, the driver's buffers). Prompts of 8,192 would save 80 MiB; Q8_0 weights ~0.4 GiB, at a precision nobody
has measured yet.

## 2026-11-10 — Qwen3-Reranker on eklow: llama.cpp's /v1/rerank on the card

**Why.** fiona reranks for maitred (`rerank/qwen3-reranker-0.6b`) and son-of-anton's recall (`<base_url>/rerank`, a 2 s
budget; session_search 10 s) with llama.cpp on the Iris Xe (port 8083, `--reranking`, ctx 8192 over 2 slots, batch =
ubatch 4096, a q8_0 K/V cache, ggml-org's Qwen3-Reranker-0.6B Q8_0 GGUF at a02f48bb, sha256 22c9979c...). The owner wants
embeddings, Bolt, the checker and reranking served by eklow together on the A770M. son-of-anton keeps candidates scoring
at least 0.01, so the low end of the score matters, not only the order.

**What.** `src/model/rerank_qwen3.*`: llama.cpp's `qwen3` with rank pooling as its server scores a pair (7d7f028, the
fleet's): the GGUF's rerank template with `{query}` and `{document}` replaced in one scan, tokenized with special tokens
and no BOS; 28 layers, attention with q and k RMS-normed per head and NeoX RoPE over all 128 dims at 1e6
(`kernels/dense.*`, shared with the reader now), SwiGLU; the score `softmax(cls.output . output_norm(h_last))[0]`, P(yes).
Weights are xmx's Q8_0 tiles under fp16 activations; the head runs on the host in double. Pairs go through whole, packed
into passes of up to `--rerank-max-tokens` rows (4,096: llama.cpp's ubatch on fiona, which also bounds a pair), each
attending to its own tokens through the attention kernels' per-token key ranges, so a pass needs one layer's K/V at a
time. The tokenizer takes Qwen3's vocabulary (pre-tokenizer `qwen2`: marks are not letters, the 26 added tokens at
151643 on, found by their text). `tools/server/rerank.hpp`: `POST /v1/rerank` (also `/rerank`, `/v1/reranking`,
`/reranking`) in llama.cpp's request and answer, TEI's `texts` shape too; `eklow-server --rerank-*`, `eklow-rerank
serve|score|tokens`, module `services.eklow.reranker`.

**The reference.** llama.cpp is not one number either: its CPU backend multiplies Q8_0 weights by int8-quantized
activations, and fiona's deployment keeps a q8_0 K/V cache. `tools/rerank/ref_rerank.py` runs the same Q8_0 weights in
fp32 through transformers' Qwen3 (nothing else quantized) as the yardstick. On the synthetic requests
(`tools/rerank/synthetic_pairs.py`: relevant, near-miss, indirect and unrelated documents, German, Japanese, emoji, and
8 and 24 documents of ~1,200 characters):

| | largest \|d\|, scores under 0.1 | above 0.1 | order per query |
|---|---|---|---|
| eklow against fp32 | 0.00036 | 0.00007 | the same but two of latency-24's 24, 1.3e-7 apart |
| eklow against llama.cpp, f16 K/V (CPU, 7d7f028) | 0.0021 | 0.00015 | the same but two of latency-24's, 8.5e-7 apart |
| eklow against llama.cpp, q8_0 K/V (fiona's flags, CPU) | 0.0075 | 0.0054 | 3 of 6 requests differ, among documents at most 4.2e-4 apart |
| llama.cpp q8_0 K/V against its f16 K/V | 0.0096 | 0.0019 | 3 of 6 differ, at most 1.0e-3 apart |
| llama.cpp f16 K/V against fp32 | 0.0020 | 0.00015 | latency-24 differs, 2.1e-6 apart |

The gate (0.005 under 0.1, 0.02 above, the same order) holds against llama.cpp with an f16 cache but for one swap of two
documents whose scores differ by less than a millionth; against the q8_0 cache fiona runs, no implementation holds it,
llama.cpp's own f16 one included (the dentist's near miss: fp32 0.0381, eklow 0.0381, llama.cpp f16 0.0360, q8_0 0.0456).
Tokens: the 60 prompts equal llama.cpp's /tokenize, Japanese, German and emoji included; `tools/ref/qwen_tok_compare.py`
finds 0 differences against Hugging Face's Qwen3 tokenizer.json on its 20,802 strings (1.38M tokens, the combining marks
the two pre-tokenizers split differently among them), and still 0 for Qwen3.5's (1.47M tokens).

**Speed** (the A770M, through eklow-server, median of five): a query with 8 documents of ~1,200 characters (2,214 tokens)
101 ms, with 24 (6,640 tokens) 264 ms, ~25k tokens/s; the short requests (642-801 tokens) 42-50 ms. son-of-anton's recall
allows 2 s, session_search 10 s.

**Card memory**: 796 MiB with `--rerank-max-tokens 4096` (Q8_0 weights 0.47 GiB, activations for 4,096 rows, one layer's
K/V, the driver's buffers), measured as the checker's was.

**All four on the A770M, every cache fp16** (the owner's decision, 2026-11-10: fp16 K/V for everything in fiona's
deployment). The checker's and the reranker's caches are fp16 and have no int8 form. Measured in one eklow-server on fiona
(stock Qwen3.6 in Bolt's place, one slot of 32k): the checker 1,197 MiB, the reranker 796 MiB, each as the free memory
before and after it loads and warms. The Bolt branch measured Bolt at 2 x 65,536 with an fp16 cache (about 2 GiB of it
K/V) at 5.71 GiB and EmbeddingGemma 2 at that shape at 2.20 GiB. Together: 5.71 + 2.20 + 1.17 + 0.78 = 9.86 GiB of the
card's 16, leaving ~5.5 GiB before the server's margin for Bolt's draft, its vision tower and whatever it sizes to the
free memory. It fits; nothing needs int8. The side models load first and come out of what the chat model then finds free,
so the server's own placement keeps the sum honest.

## 2026-11-11 — llama.cpp's sampler, exactly, for every model

**Why.** Neither the replay nor son-of-anton sends sampling fields (son-of-anton sends a temperature only when one is configured),
so the server's defaults are production's behaviour, and eklow's were not llama.cpp's: it fell back to temperature 1, top-k 64,
top-p 0.95 and min-p 0, applied the temperature before min-p and top-p, and counted presence and frequency penalties over the
whole completion. Bolt's replay on llama.cpp scored 32 of 54 and on eklow 27 and 27 (entry above), Sage's 37 against 31 (2026-11-08).
The owner: "min_p and every other sampling parameter llama would use".

**The reference.** The llama.cpp that scored Bolt's 32: `/nix/store/lmx91mgr7w5crghv2ji6p76a04admga4-llama-cpp-cuda-0.0.0` (llama.cpp
0.7.0-dev, ggml 0.27.0, built from `/nix/store/qa9sw7gaykrg203s0q6n3d0zk4a74zdp-source`, no commit recorded in it). Its
`common/sampling.cpp`, `common/common.h` and `tools/server/server-common.cpp` are upstream's of 2026-10-19/20 byte for byte (blobs
564fa9c4, 0c2d5e46, 5577c339; e.g. upstream 0ce8cd114), though no single upstream commit matches every file (a patched or merged
tree). What it does, read from that source:
- Defaults (`common_params_sampling`): temp 0.8, top_k 40, top_p 0.95, min_p 0.05, typ_p 1, top_n_sigma -1, xtc 0 / 0.1,
  dynatemp 0 / 1, penalty_last_n 64, repeat 1, freq 0, present 0, dry 0 (base 1.75, allowed 2, last_n 64), mirostat 0 (tau 5,
  eta 0.1), min_keep 0.
- The GGUF over them (`common_init_sampler_from_model`, unless set on the command line): `general.sampling.sequence`, `top_k`,
  `top_p`, `min_p`, `xtc_probability`, `xtc_threshold`, `temp`, `penalty_last_n`, `penalty_repeat`, `mirostat`, `mirostat_tau`,
  `mirostat_eta`. A request's fields over both (`server-schema.cpp`).
- The chain (`common_sampler_init`): the logit biases (the request's, and the vocabulary's suppressed tokens: Bolt's file has none,
  eklow reads none), then penalties, dry,
  top_n_sigma, top_k, typ_p, top_p, min_p, xtc, temperature on the untempered logits, then a draw from the softmax, or greedy when
  the chain ends in a temperature of 0 or a top_k of 1; mirostat replaces the chain by a temperature and its own pick. The
  server feeds every prompt token into the sampler first (`init_sampler`), so the penalties' window starts in the prompt.

**What changed.** `serve::Sampler` follows that stage for stage (each stage's arithmetic as `src/llama-sampler.cpp` does it,
float where it uses float); `apply_gguf_sampling` and `apply_request_sampling` take the GGUF's keys and llama-server's request
fields (`top_k`, `min_p`, `typical_p`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `top_n_sigma`,
`xtc_*`, `dynatemp_*`, `mirostat*`, `min_keep`, `samplers` as names or letters, `logit_bias` as pairs or an object, ids or
text, `seed`) for the Qwen and the Gemma servers alike; the schedulers feed the prompt in. Not implemented, refused with a 400
when asked for: DRY with a multiplier, adaptive_p, infill (all off by default). Speculative decoding stays lossless: verify takes
each row's distribution with the drafted tokens before it in the penalties' window, XTC's random removal as the mixture it is; a
mirostat request decodes plain (its state moves with each pick). eklow's own constraints (the tool grammar's mask, the parser's
banned tokens) still come first.

What it changes in production: Bolt's file sets temp 1, top_k 64, top_p 0.95, so Bolt gains min-p 0.05; Sage's (`make-sage.sh`)
sets temp 1, top_k 20, top_p 0.95, so Sage gains the same min-p 0.05 and nothing else (at temperature 1 the filters see the same
values before and after it). Neither sets a penalty.

**Checks.** `tools/sampler_test`: `llama-sampler-ref` (`llama_ref.cpp`, built by `build-llama-ref.sh` against that build's
libllama) and `eklow-sampler-test` on the same synthetic rows (`common.hpp`), `compare.py`: on 13 deterministic chains (the
defaults, Bolt's and Sage's settings, penalties over 64 and over 8, typical 0.7, top-n-sigma 1.5, top-k 0 with top-p 0.9, min-p
0.2 with min_keep 5, dynamic temperature, logit biases, greedy, a reordered chain) the candidates after the chain are the same ids
with the same probabilities, bit for bit, over 262,144 and 4,096 tokens; 20,000 draws of each of those and of XTC, mirostat 1 and
mirostat 2 pass a chi-square against llama.cpp's (|z| < 1.8). `eklow-spec-test`: draft + verify against plain sampling's exact
distribution for 17 chains (the 10 before and llama.cpp's defaults, typical, top-n-sigma, XTC, dynamic temperature, a repeat
penalty over the last 2 tokens so that the window runs into the block, a reordered chain), all |z| < 2.5, the broken variants
caught; greedy with a draft equals plain greedy.

## 2026-11-11 — Bolt under llama.cpp's sampler: the replay, the draft, and `preserve_thinking`

**The replay**, as on 2026-11-10 (same harness, shape and points, six samples a point, no draft, no sampling fields sent, so
the server's defaults: the GGUF's temperature 1, top-k 64 and top-p 0.95 over llama.cpp's min-p 0.05), graded by the same
standard, my readings kept with the private replay set:

| point | llama.cpp | eklow before (2 runs) | eklow now, run 1 | run 2 |
|---|---|---|---|---|
| P1 (house) | 0 | 0, 1 | 1 | 1 |
| P2 (house) | 4 | 3, 1 | 2 | 2 |
| P3 (house) | 5 | 3, 3 | 3 | 4 |
| P4 (house) | 5 | 3, 4 | 6 | 5 |
| P5 (play) | 0 | 0, 0 | 0 | 0 |
| P6 (play) | 0 | 0, 0 | 0 | 1 |
| P7-P9 (ricky) | 18 | 18, 18 | 18 | 18 |
| **of 54** | **32** | **27, 27** | **30** | **31** |

61 of 108 (56%) against llama.cpp's 32 of 54 (59%): 0.3 standard errors, where the old sampler's 54 of 108 was 1.1. The gap
was mostly the sampler; what is left is within noise.

**The draft.** The chi-square of 2026-11-10 again, 3,000 completions with NVIDIA's draft against 3,000 without, two at a time,
now under the default chain (min-p 0.05 from the server, since the check sends none): p = 0.000. Every answer agrees within noise
except two: "Elephant" 0 plain against 15 drafted, "Badger" 0 against 14. This is not the acceptance. The first token decides the
answer, and min-p's hard cut-off sits on two of its candidates:
- Transformers (fp32, the GGUF's weights) puts the first token's `Elephant` at 0.066 of the top token's probability (`P`, of
  Panda) and `Gir` at 0.048: min-p 0.05 keeps one and drops the other, by 0.28 and 0.03 nats.
- eklow's engine puts `Elephant` at 0.048 and `Bad` at 0.033 when the prompt is one 17-token step, and at 0.056 and 0.050 when the
  prompt's last token is a step of its own, as the server feeds a repeated prompt (it reuses the prefix and feeds the last token
  again). KL from transformers at this position is 0.010 and 0.020; between the two shapes it is 0.009. The small-batch matmuls'
  int8 activations depend on the step's shape (2026-11-10 "Bolt's serving forward"), and this position is a high-entropy one.
- One request at a time, where the first token always comes from a one-token step, plain and drafted serving give the same
  3,000 answers seed for seed, `Elephant` 83 and `Badger` 72 in both. Two at a time, the plain server's first token shares a step
  with the other request's decode, and neither appears. The drafted server's first token sometimes shares a step with the other's
  verify block, and they appear 29 times.
- Without a cut-off (`serve_test.py sample` now sends `min_p` 0 unless `--min-p` says otherwise; temperature 1, top-k 0, top-p 1),
  two at a time: chi-square 13.5 on 25 degrees of freedom, p = 0.969. On fixed logits, `eklow-spec-test`'s 17 chains (min-p
  among them) stay exact (entry above).

So a token at a cut-off's edge is kept in one batch shape and dropped in another: plain serving does it too, one request against
two. That is the engine's int8 noise meeting a discontinuous filter, and the draft only changes which shapes occur. Not changed.

**`preserve_thinking` for Bolt.** The owner leans to on and asked for it tested first.

*Quality: not measured.* The replay's chats carry no reasoning: the private replay set's extraction does not copy
son-of-anton's `messages.reasoning`, and the databases it reads are root's. Its harness has two opt-in flags for the run once
the data has it: one sends each stored assistant row's reasoning back as `reasoning_content`, as son-of-anton's agent.go does,
the other sends `chat_template_kwargs.preserve_thinking`. Without them the requests are as before.

*Latency* (`eklow-server` at production's shape, no draft, the replay's chats with Bolt's own reasoning from the replay runs on
every assistant row as a stand-in). Request A is a turn's last tool step. Request B is the next user message, `max_tokens` 1,
and its time is about the time to the first token:

| turn | B's prompt, off / on | prefilled again, off / on | B's time, off / on |
|---|---|---|---|
| T1 | 19,125 / 20,383 | 13,742 / 426 | 4.29 / 0.23 s |
| T2 | 18,343 / 21,210 | 865 / 590 | 0.37 / 0.29 s |
| T3 | 29,915 / 35,962 | 3,488 / 134 | 1.35 / 0.20 s |
| T4 | 39,928 / 48,109 | 3,648 / 761 | 1.55 / 0.41 s |
| T5 | 53,870 / 65,317 | 2,134 / 393 | 1.14 / 0.37 s |
| T6 | 59,503 / 62,138 | 35,713 / 2,535 | 15.01 / 1.33 s |

Off, the next user message re-renders the last turn's tool loop without its reasoning, so the prompt parts from the slot at that
turn's first assistant message. What gets prefilled again is the whole loop with its tool results: 1-4k tokens in four of the
six, 14k and 36k (4.3 and 15.0 s) in the two whose loops returned long results. On, the prompt parts only after the slot's last
generation, so B prefills its new message and the stored answer.

*The window.* Kept reasoning is about 300 tokens an assistant message (the stand-in's mean over 123 answers). Over each chat's
whole history less the fixed system prompt and tools (5.4-5.8k), it grows the conversation 1.2-1.7x, the most where tool
calls are densest. So the 64K window fills 1.2-1.7x faster. In this run two turns at 61k and 63k without it got the 400 for
exceeding the context with it on.

Not changed: `--preserve-thinking` stays the owner's to set per instance. On buys the turn-after-a-loop latency. Off keeps the
window. The quality side waits for the data.

## 2026-11-11 — fiona's milestone: Bolt, EmbeddingGemma 2, the checker and the reranker on one card

**What.** `fiona/milestone` is `gemma/bolt-e4b` with `vega/checker` merged into it. On top of the merge:
- the Gemma 4 server takes the Qwen server's `--checker-*` and `--rerank-*` flags;
- the model files are derivations (`nix/models.nix`);
- the module takes a private checker policy from root-only files.

The owner's settings for it:
- every cache fp16;
- Bolt at 2 x 65,536 with NVIDIA's draft in blocks of 8;
- `preserve_thinking` on for Bolt (its effect on answers is the owner's own test, once the replay set has the stored
  reasoning);
- the min-p edge of the int8 activations accepted as it is (entry above; fp16 activations only if it turns out to matter).

**Sage's path after the merge.** vega's branch edited the shared attention dispatch and the Qwen tokenizer.
- `bench.sh checkq ekk8`: line for line the 2026-11-08 record.
- `bench.sh attn`: every correctness line is the tree's before the merge, and the timings are within noise (Qwen3.6's
  decode 63.2 / 82.5 / 162.8 us at 1k / 4k / 16k against 63.2 / 83.4 / 160.2).
- `tools/ref/qwen_tok_compare.py`, run with the merged `eklow-tok` on stock Qwen3.6's GGUF against Qwen3.6's tokenizer.json
  (the same file as Qwen3.5's): 20,802 strings, 1.47M tokens, 0 encode differences, 0 of 81,604 decodes.
- The host tests pass: `eklow-verification-test` 34 checks; `eklow-grammar-test-qwen` 2,000 walks and 828 bans; the K/V pool,
  keep-alive and metrics tests.
- `serve_test.py basic` against stock Qwen3.6 EKK8 at Sage's production flags (pool, draft, both projectors), with the
  checker and the reranker beside it: all ok. The side models' 1.95 GiB come first, and the card keeps 67 experts a
  layer.
- Both branches had added the same attention case (head 256, group 4, fp16): one serves both now.

**On the card** (fiona's A770M, `eklow-server` from this tree). The parts, as the server reports each:

| | card memory |
|---|---|
| Bolt's weights | 5.71 GiB |
| Bolt's K/V, 2 x 65,536 fp16 | 2.20 GiB |
| the draft | 547 MiB |
| Gemma 4's projector, 280-row images | 203 MiB |
| EmbeddingGemma 2 | 0.27 GiB |
| its projector, 1,120-row images | 269 MiB |
| the checker, 16,384-token prompts | 1,193 MiB |
| the reranker, 4,096-token pairs | 796 MiB |

That leaves 3.23 GiB free. The process's total from the xe driver (`drm-total-vram0` in its fdinfo) is 12.67 GiB after
startup and 12.73 GiB after the run below.

Side requests, idle (median of five) and while Bolt streams (three each, 1.5 s apart). Bolt's stream ran alone at 66
tokens/s (the draft, a ~6k-token prompt), its steps at most 32 ms apart at the 99th percentile. The last column is its
longest pause while the side request ran:

| side request | idle | while Bolt streams | Bolt's longest pause |
|---|---|---|---|
| checker, a median turn (4,366 tokens) | 270 ms | 279-292 ms | 267-269 ms |
| checker, the longest turn (14,648 tokens) | 405 ms | 413-433 ms | 346-405 ms |
| rerank, 8 documents (2,214 tokens) | 97 ms | 98-104 ms | 94-95 ms |
| rerank, 24 documents (6,640 tokens) | 263 ms | 255-275 ms | 141-249 ms |
| embedding, one sentence | 62 ms | 72-90 ms | 60-61 ms |
| embedding, 1,648 tokens | 122 ms | 130-156 ms | 118-123 ms |

A side request holds the scheduler, so Bolt stops for about the side request's own card time and then goes on. Over the
run with side requests its rate was 45 tokens/s against 66 alone.

**The checker end to end.** The 29 replay turns went through `POST /v1/systemone` on that server. The reader was the
flake's `vega-reader`. The policy was vega-cv32, laid out as the module lays out `policyFiles`: three 0400 files in a 0500
folder. The server checked it at startup: integrity, engine and calibration checksum.

Against the probabilities laya-fp32 gives with that policy:
- largest |delta|: claim 0.00063, unchecked 0.0011, offtopic 0.00017;
- no flag differs at the policy's cut-offs (0.7342, 0.4858, 0.4399);
- p50 270 ms a turn, max 519 ms.

**`serve_test.py basic` on the deployment** (`--preserve-thinking on`): every check passes but three.
- The three: the streamed answer equals the whole one at temperature 0, its usage, and the same seed giving the same
  output. They fail identically, character for character, on `gemma/bolt-e4b`'s tree with the same flags, so the merge
  and the side models do not cause them.
- The second request of each pair reuses the first's prefix. Its steps, and the draft's context, then have other shapes,
  the int8 rounding moves, and a near-tie goes the other way. Plain decoding passes all three (2026-11-11, above).
- With a draft eklow is lossless in distribution, not token for token, which the owner accepted.
- "Two at once" fails now and then, at the near-tie between thinking and not thinking (2026-11-11).

**Model files** (`nix/models.nix`, flake packages):

| package | what | license |
|---|---|---|
| `bolt-e4b` | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` @ 1db54d5b, `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf` | NVIDIA OpenMDW-1.1 |
| `bolt-e4b-mmproj` | `ggml-org/gemma-4-E4B-it-GGUF` @ 27cd6836, `mmproj-gemma-4-E4B-it-BF16.gguf` | Apache-2.0 |
| `bolt-e4b-dflash` | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash` @ 0949a2eb's BF16 GGUF, quantized to Q8_0 by the flake's llama-quantize | NVIDIA OpenMDW-1.1 |
| `vega-reader` | `Qwen/Qwen3.5-0.8B` @ 2fc06364, converted to BF16 by the flake's `convert_hf_to_gguf.py` (`--no-mtp`) | Apache-2.0 |
| `qwen3-reranker` | `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` @ a02f48bb | Apache-2.0 |

EmbeddingGemma 2 and its projector (Apache-2.0) and vega-U (Apache-2.0) stay the module's fetches.

The two built files, against the copies the measurements ran:
- The draft is byte-identical: sha256 46968a8f, made before by a CUDA build of llama.cpp 0.7.0-dev. Q8_0 is ggml's
  reference quantization in every build.
- The reader is not. It is sha256 2781f548 against `make-reader.sh`'s 4f4a6b43. The two differ in 22 values of 12 `ssm_a`
  tensors, by one float32 ulp each (relative 1e-7).
  - The converter computes -exp(A_log) with torch.
  - The earlier conversion ran under a pip torch 2.15, and nixpkgs' torch 2.13 rounds exp differently: each torch,
    applied to the checkpoint's A_log, reproduces its own file.
  - The checker run above used the built reader.

**The private policy in the module.** In production the policy comes from agenix: three root-only files. eklow's units
run as a DynamicUser. systemd's credentials would be the natural carrier, but systemd 262 refuses one of 1 MiB or more
(1,048,575 bytes load; 1,048,576 stop the unit with 243/CREDENTIALS), and `heads.npz` is 6.4 MB.

So `checker.policyFiles = { heads; calibration; manifest; }`, absolute paths as strings that never enter the store, works
like this:
- a `+` ExecStartPre (root, outside the sandbox) copies them into the unit's runtime directory as
  `/run/eklow-<name>/checker-policy/{heads.npz,calibration.json,manifest.json}`, owned by the dynamic user, 0400 in a 0500
  folder;
- `--checker-policy` points there;
- systemd removes the folder when the unit stops.

The unit evaluates and passes `systemd-analyze verify`. The copy step, run against a scratch directory, gives the
layout the server accepted above.

## 2026-11-11 — GET /metrics on the Gemma 4 server

**Why.** llmtop scrapes every engine's `/metrics`. Bolt's server answered 404, so llmtop showed nothing for fiona's chat
model.

**What.** The Gemma 4 server now serves `GET /metrics` on the chat port, unauthenticated like `/health`.
- The text comes from the same `render_metrics` (`tools/server/metrics.hpp`), with the same names, prefix and types.
  `render_metrics` is now a template over the scheduler's Stats, since the Qwen scheduler's Stats and Gemma 4's name these
  counters alike.
- `gemma4::Scheduler` accounts as the Qwen scheduler does (2026-11-08, "GET /metrics, for llmtop"):
  - busy seconds are each run-loop iteration's dt;
  - prefill and decode sequence-seconds take that dt once for each sequence, by the phase of its chunk (verify blocks are
    decode);
  - first-token time runs from submit to the first event pushed to the reader;
  - the chat handler counts requests and the ones it answers with an error.
- Nothing served changes.

**Where Gemma 4 differs.**
- `kv_usage_ratio` is over the global layers' page pool: slots x context positions, with pages taken as a sequence grows.
  That pool is the K/V that bounds a context. The ratio is held minus the idle slots' positions over the pool, as for
  Qwen. The sliding layers' rings (window + chunk a slot, allocated at startup) are not in it: they are a fixed cost.
  `Engine::pool_pages()` and `free_pages()` are the Qwen engine's accessors.
- No snapshot gauges. Gemma 4 keeps no snapshots, so `eklow_snapshots` and `eklow_snapshot_bytes` are left out rather than
  reported as 0. llmtop reads neither.
- The draft's counters mean what Qwen's do: verify blocks, tokens drafted (the block less one a verify), and of them
  accepted.
- The model is dense and whole on the card, so there is no expert offload to report, and the contract has no metric for it.

**Checks.**
- `eklow-metrics-test` now renders Gemma 4's Stats too. Every contract name appears once, there are no snapshot gauges,
  every value is numeric, the ratio comes from the global pool, and the draft and second counters come through.
- llmtop 0.2.0, at /etc/nixos's pin 06a2451, run with `--dump` against two renders of Gemma 4's Stats one second apart,
  reads:
  - kind eklow and the model's name;
  - 2 slots and 65,536 context;
  - per-stream decode 90 tok/s from the sequence-seconds, the rate the second render implies;
  - busy 99.7%, TTFT 0.13 s, cache 91.7%, speculation 28.6%.
- Not run on the card. fiona's `eklow-bolt.service` has been live since 2026-11-10 22:48. A first attempt started a
  second server beside it, and the service's one running request fell to 0.9 tok/s for six minutes, until that server was
  killed. A check with a server from this tree waits for a pause of the service: a few requests, then their usage
  against the counters' deltas.

## 2026-11-11 — the Qwen3.6 chat path leaves eklow

**Why.** Bolt has served fiona in production since 2026-11-10 22:48, and the owner finds it better at the job than Sage-A1.5
was. eklow's reason to exist is now utility: a reliable small assistant (Bolt) and the tools beside it on the same card
(embeddings, the end-of-turn checker, reranking), with text-to-speech and speech-to-text planned. The Qwen3.6-35B-A3B path (the
MoE engine and its expert offload, its server, template, parser and grammar, DFlash 2, snapshots of the DeltaNet state)
was most of the code and none of what fiona runs. The owner decided to remove it.

**Where it is.** `main` at **32152a6** (2026-11-11, "server: GET /metrics on the Gemma 4 server") is the last commit with
the Qwen3.6 path complete and working; DECISIONS from 2026-10-31 to 2026-11-08 document it. To serve Sage or Ornith again,
start from there.

**What went** (about 19,000 lines; `git diff --stat 32152a6`):
- the model and its forward passes: `src/model/qwen35.*`, `src/engine/engine.*` (the MoE engine: expert placement by routing
  profile, cold experts on the CPU, prefill streaming, layer-major groups, the K/V pool, DeltaNet snapshots), `src/cpu/*`
  (the AVX-VNNI expert GEMVs), `src/kernels/gdn.*` (Qwen3.6's Gated DeltaNet with slots and rollback), the routing
  profiles in `data/`;
- the kernels only the MoE used, cut out of shared files: the router, grouping, gather, combine and cold-expert kernels of
  `kernels/fast`, the MoE tail and its quantizing epilogues of `kernels/qwen_fast`, the expert tables with the grouped
  GEMVs and GEMMs of `kernels/xmx` and `xmx_fmt` (the fp16 GEMM kernel loses its `Grouped` form), the Qwen3.5/3.6
  reference kernels of `kernels/ref` (DeltaNet, conv, gated norm, MoE scatter), and Qwen3.6's head-256 group-8 attention
  case;
- the server and text layer: `src/serve/openai.*`, `scheduler.*`, `kv_pool.hpp`, `tool_grammar_qwen.*`,
  `src/text/chat_qwen36.*` (stock's, Ornith's and Sage's templates, the verification protocol), `output_parser_qwen.*`,
  `tool_schema.*`; `tools/server/main.cpp`'s Qwen server (the Gemma 4 server is now `main.cpp`, and refuses any other
  architecture by name);
- DFlash 2: the convolutions and the candidate selector in `src/model/dflash2*` and `kernels/dflash`, `ref_dflash`
  (Qwen3.6's drafts were DFlash 2; Bolt's is a plain DFlash draft), and `eklow-dflash-test`'s torch and fast commands with
  `tools/dflash_test/ref_torch.py`;
- Qwen3-VL's vision encoder and image preparation (`src/model/vision_qwen3vl*`, `src/image/qwen3vl_image.*`);
- tools: `eklow-engine-run` and `-bench`, `eklow-chat`, `-parse`, `-prompt`, `eklow-verification-test`,
  `eklow-grammar-test-qwen`, `eklow-gdn-test`, `eklow-cpu-qgemv-test`, `eklow-copy-bench`, `eklow-kvpool-test`,
  `eklow-vision-qwen`; `tools/weights/` (the Qwen GGUFs: make-gguf.sh, make-sage.sh, make-draft.sh and the KL tooling);
  the Qwen reference comparisons (`tools/ref/qwen_chat_compare.py`, `qwen_grammar_compare.py`, `qwen_parse_compare.py`,
  routing and profile scripts); the check-source, DFlash 2 acceptance and release benchmarks; the card-margin scripts for
  Sage's shape; the server image and K/V pool tests;
- the module's Qwen-only instance options `expertProfile`, `prefillGroup`, `prefillGroupBusy`, `chatTemplate`,
  `snapshotMiB`, `kvPool` and `verification`, and the server flags they set (`--expert-profile`, `--group`,
  `--group-busy`, `--chat-template`, `--snapshot-mib`, `--snapshot-every`, `--kv-pool`, `--verification`,
  `--experts-on-card`, `--card-margin-mib`, `--image-max-tokens`, `--image-rows-dir`, `--vision-reserve-mib`,
  `--draft-reserve-mib`), which the server now refuses with a message saying they left.

**What stayed and why.**
- The Qwen tokenizer (`src/text/tokenizer_qwen.*`): vega's reader and the reranker use it.
- `kernels/gdn_seq` and `kernels/dense`: vega's reader runs its DeltaNet layers and norms on them; the reranker its norms.
- From `kernels/qwen_fast`: `attn_heads` (vega's reader has Qwen3.5's gated attention) and `gather_rows` (Bolt's engine
  gathers the hidden states its draft reads); the file keeps its name.
- `kernels/fast::matmul_f32`: vega's reader's DeltaNet alpha and beta.
- All weight formats (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) and their GEMVs and GEMMs: they are GGUF format support, and
  Bolt's file and its draft use several.
- The DFlash draft classes (`Dflash2`, `Dflash2Ref`; their names keep DFlash 2's "2") and `serve/spec.*`: Bolt's draft.
- The attention cases of the Gemma 4 26B and 12B, removed on 2026-11-07 (head 512 groups 8 and 16, head 256 group 2), are
  still in `attend`, tested by `eklow-attn-test`. They are not Qwen's and are left for a later cleanup.
- `DESIGN.md` is the original design document, kept as history; README and STATUS describe what runs now.

**Checks** (without the card: fiona's A770M serves production, and nothing may start beside it).
- Builds: every remaining target (`ninja`, all 25 binaries) and the package (`nix build .#eklow`).
- Host tests: `eklow-metrics-test`, `eklow-spec-test` (17 sampler chains), `eklow-keepalive-test`,
  `eklow-grammar-test-gemma4` on Bolt's GGUF (1,997 walks closed, 0 failed; 120 bans).
- The draft's reference forward on the CPU (`eklow-dflash-host`, SYCL native CPU; its build script gains the JSON sources
  the sampler now needs) on NVIDIA's BF16 draft and Bolt's GGUF, 2 blocks of 8 at position 100: byte-identical before and
  after the cut (sha256 899d79f5...).
- The module evaluates for fiona's deployment (Bolt with the draft, the checker with `policyFiles`, the reranker), and an
  instance that still sets a removed option fails evaluation as an unknown option.
- The reranker's reference for the card run: llama.cpp's server (the oracle build, ea0c4c2c, on the CPU, f16 cache) on the
  synthetic pairs. Gating the last eklow record against it gives a largest difference of 0.0027 under 0.1 and 0.0001
  above, and one swap of two documents 1e-6 apart in the 24-document request, as on 2026-11-10.
- On the card, in a pause of the service, a script outside the repository (it reads the private replay set; about 15
  minutes) runs:
  - the attention and weight-format kernel tests;
  - the draft's lattice hashes and EmbeddingGemma 2's vectors from this build and from 32152a6's;
  - the checker's golden states and its 29 turns against laya-fp32 with vega-cv32;
  - the reranker against that llama.cpp reference;
  - `serve_test.py basic` and decode at 8k through the full deployment.

  Not run yet.

## 2026-11-22 — the disk prefix cache, prefill-only requests, and the rings' rewind

**Why.** fiona's two slots serve the chat of every son-of-anton instance (work, play, house, ricky, markets and now parents),
so a conversation that comes back has usually lost its slot to another one and prefills its whole prompt again: ~7 s for 20k
tokens, ~20 s for 50k (3,549 / 2,920 / 2,273 tok/s at 8k / 32k / 60k). son-of-anton is also to read a group chat's untagged
messages as they arrive (stored in the session, no reply) and have their prefill done before fiona is tagged. The owner chose
disk over the host-RAM spill DESIGN's M3 planned: barely slower, and as large as the disk. fiona's disk is a 1 TB Kingston NV3
NVMe (333 GB free) with ext4 and no LUKS, and the pages are conversations, so they are sealed.

**The rings' rewind** (its own commit, before the rest). A new prompt reused `keep` positions of a slot's sequence; when the
slot gave back more than `ring_slack()` positions, `admit` kept `window` fewer and prefilled them again. That does not restore
anything: a sliding ring holds the last ring_pages x 256 positions (2,560 for Bolt), so the window before `keep` is gone, and
so is the window before `keep - window`, which the re-prefilled positions' sliding layers read (each position looks 511 back).
Those positions were computed against another sequence's K/V, and every sliding layer above them carried it on. It happens
whenever a slot changes conversation past a shared stretch: a slot holding one chat's 30k tokens, and another chat sharing its
first few thousand. Now such a rewind starts the sequence over (`ring_safe_keep`, serve/prefix_policy.hpp), or restores it
from the disk. The engine's comment on `truncate` said the same wrong thing and is corrected. On the card the bug reproduced
on main and the fix removes it (below, "On the card").

**What a page holds.** A page is 256 positions (attn::kPage), in two parts, each a file:
- *global*: the K and V of the 4 global layers that own K/V, as the pool holds them (2 heads x 512, fp16): **4 MiB, 16 KiB
  a position**;
- *sliding*: the K and V of the 20 sliding layers' rings (2 heads x 256, fp16): **10 MiB, 40 KiB a position**.

Every page of a stored sequence has its global part. A sliding part is needed only below a restore point (the window the next
chunk reads), so only those are stored: 56 KiB a position would be 3.5 times the disk for nothing.

**Keys.** A SHA-256 chain: the root hashes a fingerprint (the model file's resolved path, size and a hash of its first and
last MiB; the projector's, and the image budget, when there is one; `Engine::kv_fingerprint`: the layer layout, heads, head
dims, window, fp16 or int8, and `kKvRevision`, raised when a change makes the engine's K/V differ); page j's key hashes page
j-1's and its 256 ids. Equal keys are equal prefixes under the same model and cache. Image rows carry ids that name the image
(`image_row_id`), so they hash like tokens.

**Files** (`src/serve/prefix_store.*`). `<dir>/<2 hex>/<64 hex>.g` or `.s`: an 84-byte header (magic `EKPC`, version 1, the
part, the page's depth, the length, the key, the nonce, the tag) and the payload, AES-256-GCM sealed in place with a random
96-bit nonce under the key file's key, the header's first 56 bytes authenticated with it. The tag is the checksum: a file that
is short, renamed, flipped or under another key does not open, counts as a miss and is removed. Writes go to `tmp/` and are
renamed into place, without fsync (a crash costs a miss). The index lives in memory; a start rebuilds it from the headers and
the files' mtimes (a read touches them). OpenSSL's libcrypto does the SHA-256 and AES-GCM: eklow's first library beside the
driver and cpp-httplib, for code that must not be home-made.

**Writes.** After every step the global parts of the pages it filled are copied to pinned host buffers (48 of 4 MiB) on the
engine's queue, which is in order, so the copies run before the next step writes anything; a writer thread waits for each
copy, seals it in place and writes it. Without a free buffer a page waits in its slot for a later step (or the engine's idle
loop), and before a slot's sequence is cut or replaced, or the server stops, the rest go, waiting for buffers. Sliding parts are written at two moments, while the rings still hold them: when
a prompt's prefill ends and when a request ends. Each time the restore point is the full pages held less the draft's reach, and
the sliding parts of the `window_pages` (2) pages below it are stored: 20 MiB a point. A turn adds its new global pages and
up to two points.

**Restore.** At admission (the keys are hashed on the request's thread at submit) the store gives the deepest point t, at
most (P - 1) / 256 less the draft's reach in pages, with every global part below it and the sliding parts of [t - 2, t), and
never inside an image. The restore wins if the prefill it saves takes longer than 0.02 s + t x 256 / 100,000 positions a
second (prefill counted at 2,500 tok/s; the restore rate from the card, below): 20k positions from the disk are taken over a slot that holds 0, not over one that holds
19.8k. It goes into the free slot given a request least recently. The sliding parts are read first (a broken one leaves the
slot untouched), then the slot adopts t pages and the global parts are read 8 at a time by 8 threads and copied in; a broken
page releases the slot and the request prefills from 0 (`failed_restores`).

**The draft's state.** NVIDIA's DFlash draft keeps a state of its own per slot: a ring per layer (5 layers, all sliding,
window 1,024) of K/V it computed from the target's hidden states at layers 5, 11, 17, 23 and 35, which the target's K/V does
not hold. A restore does not bring it back. Instead a restore stops the draft's reach (4 pages) short of what the prompt
reaches, so that at least 1,025 positions are prefilled after it, and the scheduler's capture of a prompt's last `reach` rows
refills the draft's whole context, as for any prompt. Storing the draft's rings instead would take 5 x 2 x 8 heads x 128 x
fp16 = 20 KiB a position, 20 MiB a point, and an export and import in `Dflash2`.

On the card, a restored turn's first token came 0.553 s after it was sent, against 4.47 s without the cache. Of the 0.553 s,
~0.45 s is the 1,178 positions prefilled after the point at ~2,600 tok/s, which stored rings would mostly save. A reply on
Signal waits longer than that anyway (recall alone takes up to 2 s, then the reply's own decode), so the rings are not worth
it now. The draft's acceptance after a restore (1.43 tokens a verify, 3 accepted in 7) against a cold prefill (1.67, 4 in 6)
came from a 10-token answer, too few to tell anything. A restore does not change what the draft sees: either way its context
is the prefill's capture of the prompt's last 1,024 rows. A longer answer's comparison is open.

**Prefill-only requests.** `max_tokens` (or `max_completion_tokens`) 0, refused before as not positive, puts the prompt into a
slot and the disk and generates nothing, like llama.cpp's `n_predict` 0. The lowest priority:
- it starts only while no other request runs or waits, and the newest 8 wait (an older one is answered at once, held 0);
- it gets no tokens of a step while another request runs, and chunks of 512 (a request that arrives waits at most one such
  step, ~0.15 s);
- a request that finds no free slot takes its slot; it then ends where it got to, its full pages stored.

The answer is a normal completion with no content, `finish_reason` "length", and in `usage` eklow's
`"prefill": {"positions": N, "complete": true|false}` (N: the prompt's positions in the slot as it ended).
`prompt_tokens_details` gains `restored_tokens` beside `cached_tokens` for any request that restored. maitred forwards the body
as JSON and rewrites only `model`, a model's `request_overrides` and the reasoning effort (checked at /etc/nixos's pin
7e0e964), so 0 arrives as sent. son-of-anton should name `eklow/nemotron-3.5-bolt-e4b`, not the `fiona` route: routed to
another server (son-of-anton's own, while eklow is down) a `max_tokens` of 0 is refused, or worse.

**Measured on fiona's host** (CPU only, niced, beside the running service): AES-256-GCM seals 6.9 GB/s and opens 5.3 on one
thread; 80 pages (a 20k conversation's 320 MiB of global K/V) read and opened by 8 threads from the page cache in 34 ms
(600k positions a second). From the disk cold, the NV3's reads bound it (~3 GB/s, ~0.1 s); the copies to the card add 27 ms at
11.7 GB/s. So a 20k conversation should come back in ~0.15-0.25 s plus the 1,025 positions after it (~0.4 s) against ~7 s.
The card measured it (below).

**Module.** `services.eklow.prefixCache.{enable, keyFile, maxGiB}` (200 by default): the instance's StateDirectory
(`/var/lib/eklow-<name>/prefix-cache`, the dynamic user's) and the key through `LoadCredential` (`%d/prefix-cache-key`), so
an agenix file may stay root-only. The server's flags are `--prefix-cache DIR --prefix-cache-key FILE [--prefix-cache-gib N]`;
the cache needs a key.

**Host checks.**
- `eklow-prefix-store-test`: the chain, AES-GCM against flipped bits of the data, header, tag and key, the key file's forms,
  parts written and read back, dedup, a full queue, restore points, broken, truncated and renamed files, a restart's scan,
  eviction order (least recently used, then deepest, sliding before global), and the policy (the rewind limit; that a prompt
  extending a stored sequence reaches the sequence's point; that a restore leaves the draft's reach to prefill; the choice).
  Passes here and on fiona.
- Builds: every target (`ninja`) and the package (`nix build .#eklow`); the host tests (`eklow-metrics-test`,
  `eklow-keepalive-test`, `eklow-spec-test`) pass as before.
- The module evaluates with the cache on (the flags, StateDirectory, LoadCredential beside the checker's RuntimeDirectory),
  with it off (the unit as before), and asserts a key.

**On the card.** The checks ran in one pause of `eklow-bolt` on 2026-11-22, 15:43:58 to 15:48:29 CST (a script outside the
repository, run on fiona; production resumed and answered chat, embeddings, the checker and the reranker at 15:48:33).
- Two tools carry them:
  - `eklow-prefix-engine-test` drives the engine: three slots, the last 64 positions' logits;
  - `tools/server/prefix_serve_test.py` drives a server.
- The test servers had production's shape without the side models: Bolt at 2 x 65,536 in fp16, the draft in blocks of 8, the
  projector, `preserve_thinking` on.
- main's server is production's package; `cc69ee4` is the fix alone.

*The rewind, in the engine.* A is 8,192 tokens; B is A's first 3,000, then 3,000 others. "Valid" prefills B from main's point
(2,488) in a slot whose rings still hold the window, so it has main's chunk shapes, and main against valid is the stale K/V
alone.

| B's last 64 positions | top-1 | mean KL | worst KL | largest logit difference |
|---|---|---|---|---|
| valid against fresh (chunk shapes) | 64/64 | 8.1e-9 | 2.0e-7 | 0.10 |
| main's rewind against valid | 54/64 | 0.592 | 5.26 | 25.7 |
| the fix against fresh | 64/64 | 0 | 0 | 0 |

*The rewind, through the servers* (`rewind`: B fresh, then A, then B again; greedy, plain decode; three conversations).
- main's build reused 2,001, 4,123 and 2,883 positions. Two of its three second answers differ from the fresh ones, and both
  are wrong:
  - "The last function above is not provided in the text, so I cannot tell you what it does.", for a prompt that ends in one;
  - a description of `printf("%d\n",ans);` where the fresh answer described the `main` function around it.
- `cc69ee4` reused nothing and gave the fresh answers to the character, all three.
- The bug is in production, and the fix removes it.

*A restore, in the engine* (20,000 tokens; the point is 74 pages, 18,944 positions).
- Restored cold and restored warm each agree with the same slot rewound in place bit for bit: top-1 64/64, KL 0, largest
  difference 0. The pages read back equal the exported bytes. The slot rewound in place against the whole prefill: KL 4.0e-6
  (chunk shapes).
- Times:
  - prefill of 20,000 from empty: 6.16 s (3,246 tok/s);
  - export of 74 global parts to host memory: 0.030 s (10.25 GB/s, 0.41 ms a page);
  - sealing and writing 76 files (316 MiB) into the page cache: 0.106 s (3.14 GB/s);
  - the restore cold (the files dropped from the page cache): 0.127 s, **149k positions a second**;
  - the restore warm: 0.076 s, 250k.
- `RestoreCost::restore_pos_s` goes from 60,000 to 100,000: two thirds of the cold rate, for a disk busy with the cache's own
  writes.

*A restore, through the server* (`cold` on the branch without the cache, `cache` with it). A's second turn is 20,634 tokens,
sent after two 8k conversations took both slots.

| | without the cache | restored |
|---|---|---|
| prompt / cached | 20,634 / 6,837 | 20,634 / 19,456, all from the disk |
| first token | 4.47 s | 0.553 s |
| greedy text, plain | `iteratee`, `beforeSendPerformed`, `sendPerformed` | the same |
| the draft, tokens a verify | 1.67 (4 of 6, 10 tokens) | 1.43 (3 of 7, 10 tokens) |

The cold run reused 6,837 positions of another conversation's slot (the two test documents begin alike), so it prefilled
13,797; all 20,634 would take ~6.2 s. A restart of the cached server scanned back its 383 global and 19 sliding parts
(1.7 GiB) and restored the same turn: 19,456 from the disk, first token in 0.57 s.

*Prefill-only requests* (the same server).
- Before a turn: after two other conversations took the slots, a prefill-only request for A's third turn took 0.67 s (19,456
  restored, 1,204 prefilled) and answered `prefill` {positions 20,660, complete true}. The turn itself then had 20,659 of
  20,660 tokens cached and gave its first token in 0.047 s.
- Beside a request: a 23-token request sent 1 s into a cold 30k prefill-only request gave its first token in 0.041 s. The
  prefill-only request finished after it, complete (24,260 positions, 9.20 s).
- Given up: a prefill-only request (28,513 tokens) ran, then a 400-token request beside it, then a third request found both
  slots busy. The third answered in 0.050 s. The prefill-only request ended after 2.01 s with {positions 3,072, complete
  false}, and the long request went on (312 tokens).
- Their chunks of 512 prefill at 2,091-2,645 tok/s, against 3,000 and more in chunks of 2,048.

*The cost of storing* (`overhead`, the same requests on the branch without and with the cache): inside the noise. The export
is 0.41 ms a page on the engine's queue, ~3 ms in a step of 2,048.

| | without | with |
|---|---|---|
| prefill of 29,712, cold | 3,043 tok/s | 3,025 |
| decode at 8k, plain | 44.5 tok/s | 44.7 |
| decode at 8k, with the draft | 93.5 tok/s | 99.4 |

*The writer behind.* During the cold 29,712-token prefill the periodic line said "75 parts stored, 4 not".
- What happened: four calls of `store_pages` found all 48 buffers on their way to the disk. The prefill fills 8 pages a
  step, 12 a second, so the writer had fallen more than 6 steps behind for a moment.
- Nothing was lost. Such pages wait in their slot for a later call, and before a slot's sequence is cut they are stored,
  waiting for buffers.
- Two gaps, fixed after the run:
  - the line counted these deferrals as parts not stored. It now says "calls found no buffer free (their pages waited)",
    keeps "sliding parts not stored" for parts the rings no longer held, and shows the store's queue;
  - an idle slot never retried its waiting pages. `store_waiting` now runs after every step, while the engine is idle, and
    waiting at a stop.
- The server says when that happened: "N pages that waited for a buffer stored while idle" once an idle engine has stored
  the last of them, and "... stored at the stop". `--prefix-cache-buffers N` sets the buffers (48), so that a check can make
  pages wait on purpose with 2.
- Why the writer fell behind is not known. It seals and writes at 3.1 GB/s into the page cache, ~60 times what the prefill
  needs. The likely stall is the disk's writeback after 1.7 GiB in two minutes (fiona's NV3 has no DRAM); the queue in the
  line will show it.

*`serve_test.py basic`* fails three checks on main's build (production's package), with the same numbers on this branch with
and without the cache:
- "stream: same reasoning and content as whole" (725 against 833 characters);
- "stream: finish and usage";
- "seed: same seed, same output" (two adjectives swapped).

main's run also failed "two at once" (a near-tie). These failures are older than this branch: they come from the draft's
verify shapes against plain decode (int8 rounding depends on the step's shape). The other 22-23 checks pass.

## 2026-11-24 — Inkling 2 Mini as fiona's chat model: the decision, its architecture, the plan

**Decision (owner, 2026-11-24).** Inkling 2 Mini (thinkingmachines/Inkling-2-Mini) replaces Bolt as the chat model eklow
serves on fiona. Bolt keeps serving until Inkling wins on quality and speed through eklow.

**Why.** Bolt's mistakes in real chats were mostly harness-shaped (answering from recalled fragments instead of reading the
file, overwriting a day's row, a wrong time zone), and prompt and tool fixes did not remove them. A sandboxed replay of 21
real chat moments (private; each played to its end with son-of-anton's own file tools on copies of the files as they stood,
graded on the files, calls and reply) gave, at 6 runs a moment, on the 4090 with llama.cpp c74c71a6:

| model | quant | pass |
|---|---|---|
| son-of-anton's production model (reference, not eklow-sized) | | 73/74 |
| Qwen3.8-27B | UD-IQ3_S | 119/126 |
| **Inkling 2 Mini** | **UD-Q4_K_M** | **110/126** |
| Qwen3.6-35B-A3B | UD-Q4_K_M | 87/126 |
| Gemma 4 12B / 26B A4B (first 8 moments) | QAT Q4_0 / Q4_0 | 31/48, 29/48 |
| Bolt, through eklow (first 8 moments) | Q4_K_M | 16/48 |

The owner chose Inkling over the denser Qwen3.8-27B for its speed headroom: about 4B active parameters a token, an MTP
head, and MoE weights whose cold experts can sit on the CPU, as the Gemma 4 26B's did.

**The model** (config.json; llama.cpp `src/models/inkling2.cpp`, `inkling2-loop.cpp` at c74c71a6 are the reference to port).
- Text: 24 physical layers, hidden 2304, 24 query heads and 8 K/V heads of 128, vocabulary 201,024 (200,058 unpadded;
  logits beyond it dropped), final logit soft-cap 30. Token embeddings are RMS-normed (not raw image embeddings).
- **No RoPE.** A relative-position bias: per layer, R = W_rel·x (16 per head, clipped), projected on a learned table of the
  layer's extent (1,024 for the sliding layers, 1,024 for the full ones too: `rel_extent`) and gathered by distance.
- Attention: sliding window 1,024 on 20 layers, full on 4 (5, 11, 17, 23). Q, K and R are L2-clipped (Q and R after a
  per-channel scale); V is RMS-normed without a gain. The full layers multiply Q and R by 1 + 0.1·log(max(1, (pos+1)/8192)),
  and take separate Q, K and V input norms. A per-query sink logit from W_sink·x (softmax with an extra exp(t) term). The
  output is gated by sigmoid(W_gate·x).
- Short causal convolutions (kernel 4, with a residual and a 1/sqrt(n+1) scale) on K, V, the attention output and the FFN
  output; on the full layers K and V add input-dependent taps per head. Their last 3 inputs are recurrent state.
- "Attention residuals": every 6 layers a block closes; each layer's attention input (one for sliding layers, Q/K/V each for
  full ones) and FFN input are a softmax over the RMS-normed earlier block outputs and the current stream, with learned
  queries; the output is mixed the same way before the final norm.
- MoE: 128 routed experts, top-8, no shared expert, sigmoid gating with a bias, fused gate+up (width 1,152), the SITU
  activation (gate soft-cap 4, up soft-cap 25), route scale 8.
- **The loop:** layers 6-17 run 3 times. Pass 1 is plain; passes 2 and 3 restart from the prelude's output and take a
  "message" from the previous pass (a mix of its block outputs and output with a learned query per Q/K/V/FFN), applied by
  rank-64 controllers: (1 - tanh(forget))·x + tanh(gain)·message. Every pass keeps its own K/V and conv state: 48 cache
  slots, 8 of them full attention (5, 11, 17, 23, and 11 and 17 twice more), so a 64k context costs about 2 GiB of fp16
  K/V; the 40 sliding slots hold 1,024 positions each.
- MTP: 3 layers (2 sliding), drafting blocks of 8 with a Markov head (rank 256), reading target layers 5, 23, 41 and 48.
- Vision: a 23-layer encoder (hidden 1,024), 20-pixel patches, 2x2 merge, projected to 2,304.
- The released weights are NVFP4; the GGUFs are made from them. unsloth's UD-Q4_K_M (16.6 GB, rev 8078d149) is the one
  the replay ran; it does not fit the card beside the utility models, so cold experts go to the CPU (the looped core's
  experts are read three times a token: they stay on the card first).

**The plan** (each step checked against the one before, as the earlier ports were):
- M0: ground truth from llama.cpp CUDA on the 4090 (c74c71a6): per-layer activations and logits on fixed prompts (short,
  chat, long, past the sliding window and the log-scale floor), tokenizer vectors, rendered chat-template turns, parsed
  tool calls.
- M1: eklow's host reference forward (fp32) of `inkling2_loop` from the GGUF, the tokenizer, the chat template (ported, not
  Jinja) and the tool-call parser; in the band against M0.
- M2: the forward on the A770M (prefill and decode), against M1.
- M3: memory: hot and cold experts, the 48 K/V and conv slots, 64k, two slots, the prefix cache with conv-state snapshots.
- M4: eklow-server for Inkling (template, parser, grammar, sampling, metrics); the private replay through eklow must match
  the 4090's score.
- M5: vision (the owner: images before speed).
- M6: speed: the MTP block-8 draft, against Bolt's 90.8 / 44.8 tok/s at 8k (draft / plain).
- Then the NixOS instance and the switch; the owner deploys.

## 2026-11-24 — Inkling M0: the ground truth from llama.cpp c74c71a6

The reference every later step is checked against, from the llama.cpp the private replay ran (master c74c71a6, CUDA, on
e-workstation's 4090). `nix/oracle-inkling.nix` builds two tools against that build:
- `eklow-oracle` (tools/ref/oracle), extended: `--ubatch N` prefills in chunks through llama.cpp's own K/V and conv state,
  `--dump-last N` makes the final N positions the last chunk and dumps only it, `--generate N` decodes greedily and keeps
  each step's logits, router picks (I32) are dumped, and views of a dumped tensor are skipped. fp32 K/V, no flash attention,
  everything on the card, host ops never offloaded.
- `eklow-chat-oracle` (new): a chat request goes through llama-server's own `oaicompat_chat_params_parse` (linked from
  `libllama-server-impl`, `--jinja`, the server's defaults); it writes the rendered prompt and its tokens, the generation
  prompt, the tool grammar, and for each given model output the message after `finish()` and the deltas a stream would carry,
  fed one token at a time as the server feeds them. `--tokenize` writes llama.cpp's tokens of a list of strings.

`tools/ref/inkling/m0.py` writes the cases and renders the forward prompts; `m0.sh` runs both tools. Everything in them is
synthetic or eklow's own public files (DECISIONS.md and `src/core/json.hpp` at cc9e886). The forward prompts, rendered by
the server's path:

| prompt | tokens | what it reaches | dumped positions | greedy tokens |
|---|---|---|---|---|
| short: one question | 67 | | all | 64 |
| tools: a read-file loop, the file as its result | 1,339 | past the 1,024-position window | last 512 | 64 |
| long: a question on the log | 11,996 | past the 8,192 floor (log scale 1.038 at the end) | last 256 | 32 |
| deep: the same, longer | 32,950 | log scale 1.139 | last 128 | 32 |

Every one of the 48 slots (24 layers, layers 6-17's two extra passes as slots 24-47) dumps its stream (`l_out`, `ffn_inp`,
`ffn_out`, `attn_out`) and its router's picks and weights; 14 slots add Q, K, V, R, the attention output, the router logits
and the experts' activations; the short prompt adds every slot's bias, attention probabilities and expert gate/up. With the
logits of the dumped positions it is 4.4 GB, kept on e-workstation (`~/eklow-qwen-data/inkling-port/m0`). On a block's
first layer llama.cpp names the attention output `ffn_inp` (it is not added to the stream there), so 40 slots have an
`attn_out`. The greedy continuations read as sensible answers to each prompt.

The text layer's cases: 41 chat requests (roles, history with reasoning, content parts, Unicode, special-token text in a
user turn, every reasoning effort, tools with odd schemas, parallel and required calls, `tool_choice` none, tool results
named and matched by id, odd argument values and key orders, continuation of a final assistant message, a response format)
and 48 model outputs to parse, and 62 tokenizer strings.

What they show:
- **llama.cpp's tokenizer equals Hugging Face's** (`tokenizer.json` at c9d02830) on the 62 strings and on all four prompts.
  The pre-tokenizer is GPT-4o's regex with `ignore_merges` (a pre-token in the vocabulary is one token). No BOS.
- **The GGUF's template is Hugging Face's** `chat_template.jinja` byte for byte. It adds no generation prompt: the model
  opens its own `<|message_model|>` block. Before the first non-system message it writes a system block "Thinking effort
  level: X", 0.9 by default; `reasoning_effort` maps none/minimal/low/medium/high/xhigh/max to 0/0.1/0.2/0.7/0.9/0.99/0.99
  and an unknown one raises. `enable_thinking` changes nothing. Tools are declared as one JSON array (keys sorted, compact
  separators); a call in the history is written with its arguments' keys sorted, values compact.
- **The parser** (common/parsers/inkling.cpp) reads blocks `<|message_model|>` + thinking or text or a call, each closed
  by `<|end_message|>`. Several thinking blocks join into one reasoning text. Output that does not open with a header
  parses to nothing, and with `tool_choice` none a call parses to empty content. `<|content_model_end_sampling|>` (200006)
  ends the turn and is not part of the text.
- Running it: without flash attention llama.cpp reserves the attention scores for the whole context at the ubatch size, so
  a 1,024 ubatch does not fit beside the 16.6 GB of weights at 12k (256 does; 128 at 33k). Its default keeps the sliding
  layers' caches at full length too (10.3 GB at 33k); the oracle turns that off. All of M0 runs in about a minute.

## 2026-11-24 — Inkling M1, the text layer: tokenizer, chat template, output parser

Everything the model's text goes through, ported from llama.cpp c74c71a6 (the M0 reference) and checked against it, and
against Hugging Face where Hugging Face is the reference. `tools/ref/inkling/text_gates.sh` runs every gate below and
prints the counts. Host-only targets: `eklow-tok` (learned Inkling), `eklow-chat-inkling`, `eklow-parse-inkling`; the
fuzz generators are `tools/ref/inkling/chat_fuzz.py` (synthetic text, random numbers and Unicode; no chat content).
Opening the GGUF needs `NVFP4` (ggml type 40, 64 elements in 36 bytes) in `src/model/gguf.*`, which came with the
reference forward (the next entry).

**The tokenizer** (`src/text/tokenizer_inkling.*`, from the GGUF).
- GPT-4o's regex matched by hand over code points, the alternatives tried in order with the regex's own backtracking (the
  prefix character first and then not; `X*Y+` giving back characters one at a time when the next is not a lower-case
  letter: an upper-case run ending in a mark or Lm/Lo letter ends at it). It needs the case of letters
  (`src/text/unicode_case_tables.hpp`, generated by `tools/gen/gen_unicode_case.py`, Python's Unicode 16). No normalizer
  and no NFC. `ignore_merges`: a pre-token that is a token is that token. The 60 added tokens (199998-200057) are matched
  as `<|...|>` where special tokens are parsed; no BOS; request text never parses them (eklow's rule: `encode(pieces)`).
- Checked: identical ids to llama.cpp on the 62 strings in both modes and on all four prompts (67, 1,339, 11,996 and
  32,950 tokens); 0 differences from Hugging Face's `tokenizers` 0.23.2 on 9,246 strings (471 tracked files whole and as
  random slices cut at character boundaries, DECISIONS.md, edge cases, 5,000 random strings of mixed scripts, digits,
  white space, emoji, marks, apostrophes and the added tokens), and on decode of 594 id sequences (single-byte tokens,
  added tokens), skipping special tokens or not; the regex splits 1,112,063 code points in 39 contexts (43.4 million
  strings: next to lower- and upper-case letters, marks, digits, line breaks, slashes, contractions) as Hugging Face's
  Oniguruma does (`classes_check.py`, 2 minutes).
- Speed: the 32,950-token prompt encodes in 1.5-3 ms (a 3 MB text, 988,500 tokens, in 47 ms: 21 million tokens/s);
  Hugging Face's `tokenizers` takes 34 ms for the prompt. Loading the vocabulary takes 0.15-0.2 s.

**The chat template** (`src/text/chat_inkling.*`): the Jinja ported, not interpreted, and the request handling of
llama-server's `--jinja` path around it (`render_inkling_request`: message and tool validation, null content as "",
`developer` as system, arguments strings parsed, `reasoning_effort` and the kwarg, `tool_choice`, `response_format`, a
final assistant message continued: the blocks it opened end the prompt and are the parser's prefill).
- Checked against `eklow-chat-oracle` (llama-server's own `oaicompat_chat_params_parse`): the 41 M0 cases byte for byte,
  the one that raises raising with the template's own message; 10,000 random requests and 602 hand-written edge cases
  (2,150 refused before the template, 6,680 rendered, 1,772 raised in the template): 0 differences in prompt, error
  presence and text, generation prompt, and token ids (the prompt's parts tokenized with request text as plain text).
  The random ones: roles in any order, null/string/part-list content, reasoning, names, up to three calls with ids shared
  across messages, arguments as JSON text or objects (floats 1.0, 1e-07, 1e+21, -0.0, 5e-324; integers to 2^64 and past;
  Unicode, escapes, empty objects, arrays and strings, nesting), schemas with every kind of value, effort as the field
  and as the kwarg (levels, numbers, junk), tool_choice, continue_final_message, response_format, reasoning_format.
- Special-token text in a request (3,392 of the requests carry some): llama.cpp reads it as the tokens, eklow as text
  (the rule of `chat.hpp`); for 300 single user messages full of such text the ids are llama.cpp's own around its `plain`
  tokens of the text, and in every prompt the ids decode back to it.
- Where llama.cpp's engine is not Python's (what eklow follows). The same requests through Python's Jinja2 in Hugging
  Face's setup (`tojson` = `json.dumps(ensure_ascii=False)`, `generation` a no-op; the messages llama.cpp gives the
  template): 8,085 compared, 6,514 identical, 1,571 different, every one explained:
  - integers beyond 64 bits in a call's arguments or a schema (1,217): llama.cpp reads them as int64, so one up to 2^64-1
    wraps to a negative number (12345678901234567890 is -6101065172474983726) and a larger one is a double (1.2345678901234568e+29);
    Python keeps the digits;
  - the effort number (198, 37 of them together with the above): `{{ num }}` is `std::to_string` with the trailing zeros
    cut but one: 0.123456789 is 0.123457, 1e-05 is 0.00001, 1e-07 and 5e-324 are 0.0 (Python prints repr; 0 is still 0);
  - `| trim` of the effort key strips only ASCII white space in llama.cpp (120): U+00A0, U+0085, U+001C make "Unknown
    reasoning_effort" where Python strips them;
  - an effort that is a list or object (73): llama.cpp has no `float` filter for them and raises; Python gives 0.0.
  Also nlohmann refuses what eklow's parser would take (a float that overflows, 1e999; half a surrogate pair in a `\u`
  escape), and `parse_llama_json` refuses them too. In llama.cpp a tool result's header gets a name appended for every
  call with its id in every assistant message, so a repeated id writes both names (matched).
- Deliberate differences: request text never parses as special tokens; chat_template_kwargs other than reasoning_effort
  are ignored (llama.cpp lets "messages" or "tools" there replace the request's: 2 hand-written cases are exempt).

**The output parser** (`src/text/output_parser_inkling.*`, streaming, token by token; `message()` holds everything, the
deltas add up to it). llama.cpp's is a PEG run again on the whole output after every token, the message being the last
non-empty one; the port is the PEG written out (strict JSON with its number lookahead and escape rules, nesting stopped at
64, its UTF-8 reader), and keeps "the last non-empty message" where it shows.
- Checked against the oracle, which feeds each output to llama-server's session token by token (outputs tokenized from
  text, so the tokens are the real ones): the M0 outputs and 14,030 random ones under 14 requests, twice (seeds 11 and 12):
  0 differences in reasoning, content, each call's name and arguments text, and in whether finishing raised; the deltas
  plus the prefill's message equal the message; an end token ends the turn and what follows is ignored (800 turns). The
  requests: no tools, tools auto (parallel or not), required (parallel or not; six tool names, among them "é", `a"b` and
  ""), tool_choice none, a response format (with and without tools), reasoning_format none (with tools), continued
  assistant messages (text; thinking; both, with tools). The outputs: clean ones (thinking blocks, text, one to four
  calls, JSON for the response format), and mutated ones (cut at any character, a token dropped or inserted, junk after
  a call, a call's JSON wrong in many ways: keys out of order or missing, arguments that are not objects, 01, 1., "\x",
  raw newlines, `\u12`, unclosed, nested 60 to 70 deep).
- llama.cpp behaviours matched (the owner may want eklow to differ in some):
  - output that does not open with a header parses to nothing; a header followed by neither a thinking nor a text token
    ends the blocks, so with no tools (or tool_choice none: a call becomes empty content) everything after is ignored;
  - several thinking blocks join into one reasoning text with nothing between; reasoning of nothing but blanks (space,
    newline, return, tab) is dropped; with reasoning_format none the thinking block is content, markers included;
  - a call's name is the one inside the JSON, as written between the quotes (an escaped name stays escaped: `a\"b`) and
    without trailing blanks; the header's text before the call token is free and ignored (with required: absent or the
    tool's name, and the JSON name one of the tools'); the arguments are the JSON text as written (spacing, `1e-3`) or
    `{}` when it is not an object; the call must be `{"name":..,"args":..}` in that order with blanks between, and the
    end token right after the closing brace;
  - a call that is wrong or cut off is not a call, unless it is all the message has: then the message of the last token
    that had it stays (a call whose end token never came, or `}}x`, is delivered); a call cut off by the output's end is
    delivered with its arguments cut where they stopped (not JSON; `truncated`); with other content the wrong call is
    dropped; after a first call (not parallel: always) the text after the end token is ignored, and after a call text
    blocks are lost (the free "name" text of a later call swallows them);
  - with tool_choice required, output that is not blocks and calls fails as a whole: the message stays the last non-empty
    one and finishing reports it; with a response format likewise (the JSON content must be a whole value followed at
    once by the end token);
  - nesting deeper than 64 values stops the parser (llama.cpp throws; the message stays the one before it);
  - llama.cpp's *streaming diff* throws "Invalid diff: now finding less tool calls" when a call it had shown is dropped
    (a second call that goes wrong): a streaming server answers with an error there, a non-streaming one with the first
    call. 267-285 of 14,030 outputs do it; eklow drops the call quietly and is checked on the tokens before it.
- Deliberate differences: an end token (<|content_model_end_sampling|>, <|endoftext|>) ends the turn and is not text
  (llama.cpp's test harness, unlike its server, would put it in an open block); a prefill's text is request text, never
  parsed as special tokens; a malformed UTF-8 sequence is one U+FFFD as llama.cpp does, but an overlong form or a surrogate
  (only byte tokens make them) is one too, where llama.cpp lets it through (the message must be text); invalid UTF-8 cannot
  be tested against the oracle (its outputs are JSON text), only the PEG's reader was read.
- Speed: 1 microsecond a token in reasoning and text; a 17,000-token call 16 microseconds a token (the call's text is read
  again per token, as llama.cpp does, but only the current call); a decoded token takes milliseconds.

The tool-call grammar is M4.

## 2026-11-24 — Inkling M1: eklow's reference forward, against llama.cpp

`src/model/inkling2.*` and `src/kernels/ref_inkling.*`: the forward in fp32 and plain SYCL, op for op as llama.cpp
c74c71a6's `inkling2.cpp` and `inkling2-loop.cpp` build it, on the GGUF's weights as stored (NVFP4 experts with their
per-expert scale on layers 0-19, Q5_K and Q8_0 on 20-23, Q8_0 dense, BF16 sink and conv-tap projections, F32 router and
controllers). It runs on the card or, built by `tools/ref/inkling/host-build.sh`, on the host CPU (SYCL's native_cpu; it
refuses null pointers as kernel arguments, so optional inputs go as flags). M1 ran on e-workstation, beside M0's dumps;
the DG2 build compiles. `eklow-ref-run` runs it with two checks added: `--teacher DIR` continues every layer from an
oracle's stream instead of its own, and `--emulate-ggml-cpu` rounds every matmul's activations as ggml's CPU backend does
(q8_0 with an fp16 scale for Q8_0 and NVFP4 weights, q8_K for Q5_K, bf16 for BF16). `tools/ref/inkling/compare.py` sets a
dump beside M0's slot by slot.

**llama.cpp disagrees with itself widely on this model**, so "inside its band" is a loose check (top-1 and mean KL over the
dumped positions):

| prompt | CUDA against CUDA (window-sized sliding caches) | CPU against CUDA | eklow against CUDA | eklow against CPU |
|---|---|---|---|---|
| short (67) | | 60/67, 5.1e-2 | 62/67, 3.2e-2 | 63/67, 4.3e-2 |
| tools (1,339; last 512) | identical | 433/512, 0.46 | 436/512, 0.42 | 434/512, 0.43 |
| long (11,996; last 256) | 236/256, 3.9e-2 | 242/256, 7.0e-2 | 239/256, 9.6e-2 | 243/256, 3.0e-2 |

- A 0.4% difference at layer 0 (llama.cpp's 8-bit activations against fp32, or two cache layouts) grows to 10-15% by
  layer 23 over the 48 passes. Median KL stays near 5e-3; the mean is the tail.
- On the tools prompt's line-numbered file the tail is long: a tenth of positions differ by more than half their norm
  between any two of the three, with KL up to 17. Q and K are clipped at 22.6, so attention logits reach 45 and near-tied
  keys in repeated text flip on noise. All three pairs disagree alike, so no implementation is the wrong one there.
- The two CUDA runs differ only in the sliding caches' size (`swa_full`, M0's first run of the long prompt kept them
  whole), so even the order of llama.cpp's own sums moves this model by 3.9e-2.

**The tight checks.**
- Against llama.cpp's CPU backend with its activation rounding emulated and its streams fed in (`--teacher`): Q, K, V and
  R match to a median of 1e-7 on every slot checked (sliding and full layers, all three passes), the attention outputs to
  2e-6..5e-5, the router logits to 1e-5..1e-4, with the same 8 experts. That holds before and past position 1,024 on the
  tools prompt (the sliding window, and the full layers' bias table running out at 1,024). Where a token's stream is not
  exact it is off by one 8-bit rounding: a 1e-7 difference next to a rounding tie becomes a quantization step (~1e-3 of the
  vector). Layer 0 traced through: eklow, numpy and llama.cpp agree to 2e-7 through the expert products wherever the
  inputs are bit-identical.
- Without the emulation, fed CUDA's streams: 3-9e-3 a layer (llama.cpp's 8-bit activations), the same 8 experts at 93-100%
  of positions, and the output path exact (the final norm 7e-7; logits KL 1.1e-4, from the head's activations).
- Decode: llama.cpp CUDA's greedy continuations, scored step by step: eklow's top-1 is CUDA's at 64/64 (short, KL 1.4e-3),
  63/64 (tools, 3.7e-3) and 32/32 (long, 1.9e-3). llama.cpp's CPU against CUDA: 64/64 (1.4e-3), 64/64 (4.3e-3), and on
  long its own greedy leaves CUDA's after 24 of 32 tokens.
- The deep prompt (32,950) was not run: about four hours on the host. It runs in M2, with the same reference on the card.

On 32 host threads the reference takes 27 s for 67 tokens, 3-8 minutes for 1,339 and 30 minutes for 12,027.

What follows for the next milestones:
- Gates after this are relative: the card's forward against this reference should sit inside llama.cpp's own spread on
  each prompt, and the replay (M4) is the quality check. Int8 activations on the card, as Bolt's small-batch matmuls use,
  are the same kind of noise as llama.cpp's.
- The replay's llama.cpp ran with flash attention (the bias cast to fp16) and fp16 K/V; that is inside the same spread.
- Under noise the chosen experts change at 1-7% of (position, slot): the hot and cold placement of M3 must not lean on a
  token's route being stable.

## 2026-11-24 — Inkling M2: the biased attention on the card

`attn::attend` with a `Bias` (src/kernels/attention.*): Inkling 2 Mini's attention for head 128, 24 query heads over 8 K/V
heads (group 3), fp16 sliding rings and global pages, both paths: the prefill kernel (FlashGroup, K/V staged in shared
local memory) and the decode split and merge (Flash), the existing kernels with a compile-time switch, so the plain
`attend`'s kernels (Gemma's, Bolt's, the drafts') are the same code. The plain `attend` also gained a head-128, group-3
dispatch (the speed reference below).

**The design.**
- The score is `scale q.k + R[t][h] . table[t - j]` and the sink starts the softmax: `m = sink, l = 1` where the plain
  kernels start at `m = -1e30, l = 0` (with split decode only the first split holds the sink, the merge treats the rest as
  before). Tokens carry no keys of their own (`Tokens::lo, hi` refused).
- The bias is matrix work, not 16 MACs a score: R's 16 values are one dpas depth (K = 16). A thread's rows (4: two tokens,
  positions at most 1 apart) take every distance their block of 16 keys spans (at most 17 distinct, 3 tiles of 8) from 3
  dpas of repeat count 4, R as the A operand and the table as B. The table is stored reversed in `u = extent + 31 - d`,
  fp16, VNNI tiles of 8 consecutive u, with 4 tiles of zeros on each side (`bias_table`, 34 KB for extent 1,024): a row's
  16 keys are then 16 consecutive u, ascending with the key, so the row's values come out of the dpas result as one select
  at a runtime offset, no gather; distances at or past the extent read the zero tiles, so clamping the tile index into the
  table replaces every branch, and a block whose nearest distance is past the extent (most blocks of a full layer) skips
  the dpas.
- `Bias::table_tiles` takes the prepared table (the engine converts each layer's once at load); without it `attend`
  converts the table into `Scratch::tv` every call (one more tiny launch, +5 us in decode). R goes to fp16 A tiles
  `Scratch::rt` by a launch beside the Q tiles'. `reserve(..., bias_extent)` allocates both.
- Where the bias is computed matters more than what it costs: computed a block ahead (to overlap the P.V dpas) or before
  the scores were added, the kernels spilled 1.1-2.5 KB of registers and the prefill chunk took 5.3-6.9 ms; computed in the
  softmax step where it is added, with the rows' R reloaded from cache each block instead of kept in registers, they spill
  512 B (the plain kernel 192): 4.13 ms. Computing it 2 rows (4.63 ms) or 1 row (6.41) at a time was slower.
- FlashGroup's work-group is unchanged (24 compute threads + 16 loaders, shared local memory the same), decode's split
  count and merge too.

**Gates** (`eklow-attn-test --inkling`, fiona's A770M, DG2). Two slots of 33,000 positions each, K/V through `attn::write`,
steps of 2,048, 2,048, 1, 7 and 300 tokens (cycled), then 16 decode steps of one token and 8 of two a slot; sliding rings
(window 1,024, a ring of 12 pages, 3,072 positions) wrapped 10 times, the full layer's page table interleaved between the slots. Q and K are
drawn from 16 shared directions with noise and clipped to norms of 19-22.6 (so that half the rows reach a score of 40; the
largest seen is 55), R to 9.1, V RMS-normed, sinks N(3, 4), the table the GGUF's `blk.0.attn_rel_bias` (sliding; max 1.13)
and `blk.5` (full; max 1.73). The reference is a copy of `ref::inkling::attention`'s loop that takes a list of tokens (the
full thing at 33,000 tokens is hours; the copy matches `ref::inkling::attention` to 0 on 2,600 tokens, both layers), run on
the card over each slot's contiguous fp16-rounded K/V and the unrounded Q, R and table; per step every token of a short
step, else the first, the last and 62 random ones, per slot. Relative L2 per (token, head) row, |g - r| / (|r| + 1e-3):

| layer | rows | median | p99 | max |
|---|---|---|---|---|
| sliding | 74,880 | 1.9e-4 | 6.2e-4 | 1.7e-3 |
| full | 74,880 | 2.2e-4 | 7.2e-4 | 2.9e-3 |

By step kind the medians are 1.6-2.2e-4 (decode of one and two tokens, chunks of 1, 7, 300, 2,048); the gate was 2e-3
median and 1e-2 max. The floor in the metric is for rows the sink swallows: a row whose largest weight is e^-17 or less
below the sink has an output of 1e-8, where fp16 P (below) is off by 2x, and by the plain L2 that row is "100% wrong".
- **What the error is** (`--attribute`, sliding): against the reference run on the kernel's own fp16 Q x scale the median
  falls from 1.6-1.9e-4 to 1.3-1.6e-4, and with R and the table rounded to fp16 as well to 0.5-1.0e-4 (max 2-4e-4). In
  quadrature (prefill) Q's rounding is 1.0e-4 (a score of 45 is wrong by up to ~0.02, a 2% weight on that key), R and the
  table 1.3e-4, and what is left 1.0e-4: fp16 P, and the fp32 sums in a different order. The operands' fp16 is the larger
  part; the R and table term is what an fp32 bias (two fp16 halves of each, twice the dpas) would remove, not needed at this level.
- **fp16 P at scores near 45.** P is `exp(s - m)` with m the running maximum (the sink included), so it is at most 1 and
  never overflows however large the scores; the denominator is summed from the fp32 probabilities and P.V uses their fp16
  roundings (relative 5e-4 a weight, unbiased). What fp16 loses is the tail: a weight below 6e-8 of the maximum (17 nats
  down) underflows, 6e-8 to 6e-5 keeps fewer than 11 bits. A thousand keys at that level are 1e-4 of an output whose
  largest weight is 1, so nothing a sharp row shows; only a row where the sink is the maximum and every key is 17 nats
  below it is off by a factor, with an output of 1e-8.
- The existing `eklow-attn-test` gates for Gemma give the same results as on `inkling/port`'s build (1637c72, built beside):
  sliding, global, sliding8, global8, each plain and +img, identical to the printed digits (sliding 1.03e-4, global 3.64e-4,
  the int8 kinds 9.0e-3). The speed of Gemma's kernels is within run-to-run noise (decode 71-96 us, 1,024-token chunk
  1.72-2.6 ms for sliding in both builds, the card's clock moving between runs; global and global8 4096 ctx: 147 / 169 us
  decode and 4.4 / 4.1 ms prefill against 151 / 170 and 4.5 / 4.2).

**Speed** (per layer, 24 heads, one slot, best of 3 runs of 100 decodes or 5 chunks; the table prepared):

| layer, depth | decode 1 token, biased / plain | prefill 2,048-token chunk, biased / plain |
|---|---|---|
| sliding, 8k | 104 / 90 us | 4.13 / 2.84 ms (6.2 / 9.1 TFLOPS) |
| sliding, 32k | 103 / 90 us | 4.14 / 2.84 ms |
| full, 8k | 169 / 149 us | 22.6 / 17.4 ms (8.0 / 10.4 TFLOPS) |
| full, 32k | 538 / 506 us | 97.1 / 76.7 ms (8.2 / 10.4 TFLOPS) |

Two tokens a slot cost the same as one (104-105 us sliding). The biased prefill costs +45% on the sliding layers and +25-27%
on the full ones, where most blocks skip the dpas: that remainder is the kernel's extra state (512 B of spill against 192),
not the bias arithmetic. The plain head-128 group-3 kernel itself runs at 9-10 TFLOPS, below the Gemma shapes (a tile of 8 rows holds 2.67
tokens of 3 rows; not investigated). A 2,048-token chunk through
the 20 sliding layers costs 83 ms of attention and through the 4 full ones 90-390 ms at 8-32k of depth, per pass (the
looped layers' slots run three passes).

**For the engine.** `attend(q, Q, tok, list, packed, cache, n_head=24, scale, bias, out, scratch)` with `Bias{R, table, 16,
extent, sink, table_tiles}`: Q fp32 [n_tok][24][128] (the kernel scales it by `scale` and rounds to fp16), R fp32
[n_tok][24][16] and sink fp32 [n_tok][24] in the step's token order, after the clips and the full layers' scale. Tile lists
as for any layer: `TileList(128)` (12 tiles a group), `add_chunk(base, n_tok, last_pos, group = 3, n_head_kv = 8, window)`
per chunk, chunks one slot's consecutive positions; Cache as for Gemma (`window` 1,024 or 0 with a page table, ring pages
for the window plus the largest chunk). Scratch grows on first use; `reserve(q, s, max_tiles, max_chunk_rows, 8, 128, 3,
max_keys, 1024)` allocates it up front: Q tiles `max_tiles * 8 * 128` halves, R tiles `max_tiles * 128` halves, the table
`(extent + 64) * 16` halves, decode's split partials as for any head-128 layer. A prepared table is `attn::bias_table_halves(extent)`
halves from `attn::bias_table(q, table_fp32, extent, out)`: do it once per layer. n_rel must be 16, extent a multiple of 8
(1,024 both kinds), no int8 caches (the plain dispatch has none for group 3 either).

## 2026-11-24 — Inkling M2: the experts on the card (`src/kernels/moe.*`, `eklow-moe-test`)

One layer's MoE FFN on the A770M: NVFP4 (layers 0-19) kept at ggml's 4.5 bits and run on the matrix units with fp16
activations; Q5_K gate_up and Q8_0 down (layers 20-23); the per-expert scales and SITU fused into the kernels' epilogues.
Checked on the card against the reference ops (`ref::matmul_experts`, `situ`, `moe_combine`, fp32) on the real GGUF's layers
0, 6, 17, 19, 20, 23 (inputs: random rows, RMS-normed and times `ffn_norm`, routed by the layer's own router). The experts'
formats and the kernels live in `moe.cpp`, not in `xmx.*` (the interface in `moe.hpp` had to change: see below).

**Layouts.** A matrix is records of 8 output columns x 64 K, `[column unit][K step][column group of the unit]`, a record
meta bytes then four K16 pieces (each the 8 x 16 dpas B operand), loaded contiguously. Gate_up's two halves are interleaved by
8-column group (unit = a gate group and its up group, so one thread holds both for SITU); down's unit is 2 groups (1 for Q8_0).
- NVFP4, 288 B per 512 weights (4.5 bits): the 4 ue4m3 scale bytes per column, then per piece 16 dwords `[K octet][column]`
  of 8 codes, a K pair's two codes in nibbles q and 4+q so that they sit in the two fp16 lanes of one dword. Decoding
  needs no table: a code's three magnitude bits at fp16 bits 9..11 and the sign at 15 read as fp16 are the e2m1 value /
  2^14 (0.5 is a denormal, which the dpas takes: checked), then two exact multiplies (2^7, and the scale * 2^7, at most
  57,344) give the value in fp16 (e2m1 x ue4m3 is exact), or, in the GEMVs, the bits go to the dpas as they are and each
  K16 result is multiplied by its scale * 2^14 in fp32 ("scale-after": the vector units spend about 0.3 instruction per
  weight less and the decode GEMV, ALU-bound on the dequantization, gains 20% at 3-4 tokens).
- Q5_K, 384 B per 512 (6 bits; ggml's 5.5): fp16 `d*sc` and `dmin*m` per 32-K sub-block (rounded to fp16 as the Qwen path
  did), the nibbles and the 5th bits apart. Q8_0, 544 B per 512 (8.5 bits): the fp16 scales and the int8 in the B operand's
  order. Both dequantize with their scales before the dpas.
- One layer is one device allocation (`Layer::base`, `bytes`: both matrices and the scales, 546.8 MiB for NVFP4 layers,
  830.2 MiB for Q5_K/Q8_0), expert e at `offset + e * expert_bytes` (no pointer tables), so `moe::rebase(L, new_base)` is
  host-side only and the engine can keep layers in pinned host memory and copy them back. The check copies a layer through
  host memory, rebases and runs: the output is bit-identical at 1, 8 and 2,048 tokens on all six layers.

**Kernels.**
- `group`: the (token, slot) pairs counted per expert and placed stably (deterministic, no atomics) into segments padded
  to 8 rows, cut into tiles; then `Gather` writes x as fp16 into the sorted rows (xmx's act16 layout).
- Decode, up to ~450 tokens: grouped GEMVs over tiles of at most 4 rows of one expert (dpas repeat count 1, 2 or 4 by the
  tile's rows; tokens sharing an expert read its weights once). A work-group is a tile and a column unit, 4 threads split K
  (down: 3) and reduce through shared local memory; each thread streams its slice double-buffered in registers. gate_up
  ends in SITU into fp16 rows, down in fp32 rows x the expert's scale, `Combine` sums a token's 8 rows in the reference's order.
- Prefill: a grouped GEMM, a work-group of 8 x 4 threads = 128 rows of one expert x 128 columns, each thread dequantizing
  2 pieces of a K step into shared local memory (two buffers; the next step's loads go out before the dpas), 2 x 4
  accumulators of 8 x 8 a thread; row tiles past an expert's rows skip their dpas.
- Slabs: `ffn` runs more than `scratch_slab()` = 1,024 tokens (8,192 pairs) in slabs; the scratch is then 159.5 MiB
  (2,048-token slabs: 285.6 MiB, +25% prefill speed, below). The switch to the GEMM is above 448 tokens (NVFP4), 256 (Q5_K).

**Gates** (relative L2 per token against the fp32 reference; gate: median <= 2e-3, max <= 1e-2): NVFP4 layers 3.4e-4 to
3.8e-4 median and <= 4.1e-4 max at 1, 2, 3, 8, 32, 64, 512 and 2,048 tokens (fp16 activations and fp16 B operands are all
of it); Q5_K / Q8_0 layers 1.1e-3 to 1.2e-3 median, 1.4e-3 max (the fp16 `d*sc` and `dmin*m` of Q5_K's sub-blocks, and
fp16 activations). There are no int8 paths. Rebased copies identical.

**Speed** (layer 6, an NVFP4 layer; the A770M with `eklow-bolt` stopped; `eklow-moe-test`, ffn only, back to back):

| tokens | ms | experts read | GB/s | tokens/s |
|---|---|---|---|---|
| 1 | 0.193 | 8 (35.8 MB) | 186 | 5,184 |
| 2 | 0.294 | 16 (71.7 MB) | 244 | 6,802 |
| 3 | 0.389 | 23 | 265 | 7,702 |
| 8 | 0.758 | 50 | 295 | 10,547 |
| 64 | 2.08 | 112 | 241 | 30,771 |
| 512 | 9.7 | 125 | 58 | 52,651 |
| 2,048 | 22.0 (17.4 with 2,048-token slabs) | 125 | 25 | 93,260 (118,000) |

Layers 0, 17, 19 within 5% of these; the Q5_K / Q8_0 layers (54 MB an expert pair): 0.27 ms at 1 token, 0.40 at 2, 10.7 at
512, 23.4 at 2,048 (18.9 with 2,048-token slabs). The 1-token step is 8 experts x 4.5 MB: the GEMVs run at 250-260 GB/s of
the card's 399, with about 0.04 ms of group, gather and combine around them. A decode step of the looped core costs
its layer three times.

**What was tried and what did not help.**
- K splits of the GEMVs (gate_up 3, 4, 6, 9, 12 threads; down 2, 3, 6, 9): within 3% of each other at 1-2 tokens, 4 / 3 kept.
- The scale-before GEMV: as fast at 1-2 tokens, 20% slower at 3-4 (ALU-bound).
- The GEMM: whole records dequantized by half the threads (16 of 32): 20.8 ms at 2,048 tokens in 2,048-token slabs; pieces
  spread over all threads (the kept form): 17.4 ms; a second accumulator set (8 chains -> 16) and loads three steps ahead both spilled (3-5 KB) and ran
  1.5-2x slower. The dpas chain is still the limit: 15-16 TFLOPS of 98 at 2,048 tokens (the old Qwen Q4_0 GEMM reached 48-52). The GEMM is also latency-bound per K step at few rows (5 ms at 16 tokens
  however few rows), which is why the GEMVs serve up to ~450 tokens.
- Tiles of 8 rows in the GEMV (repeat count 8): spills (the A tiles and 16 accumulator registers beside the double buffer);
  4 rows are enough up to the 3-4 tokens decode runs and cost nothing at 8 (an expert with more than 4 rows is read twice).

**Interface change** (`moe.hpp`): `Layer` no longer holds `xmx::ExpertTable`s (the grouped kernels of the Qwen path are not
in `xmx.*` any more and these do not need pointer tables): it holds `Table` (format, k, n, cg, offset, expert_bytes) for
gate_up and down, `base` / `bytes`, the scale offsets and pointers; `rebase` and `scratch_bytes` / `scratch_slab` /
`profile_print` are new. Environment knobs for tuning: `EKLOW_MOE_SLAB`, `EKLOW_MOE_GEMM_MIN`, `EKLOW_MOE_PROFILE`.

**For the engine.** `reserve(q, max_tokens, n_used, n_embd, n_ff)` allocates for min(max_tokens, 1,024) tokens: 10.8 MiB at 1
token, 41 MiB at 128, 159.5 MiB at 1,024 and more (the tile list, the sorted fp16 inputs, the SITU output, and 4.6 bytes
x 2,304 of fp32 output a padded row). `ffn` only enqueues, takes x, ids and w on the device, and handles any `n_tok`; one
Scratch serves one layer at a time on an in-order queue. NVFP4's ggml 0x7f scale byte (NaN in e4m3) is stored as 0, as the
reference decodes it.

## 2026-11-24 — Inkling M2: the forward on the A770M

`src/engine/engine_inkling.*` (with `src/kernels/inkling_fast.*`) runs the reference forward's computation on the card,
over steps of chunks from several sequences as Bolt's engine does: prefill chunks and decode tokens, K/V and convolution
state per sequence slot. `eklow-engine-run-inkling` drives it over a prompt (chunked prefill, dumps of the last chunk, an
oracle's greedy tokens decoded one a step, `--teacher`), and `tools/ref/inkling/m2_card.sh` runs the checks below on
fiona.
- Every one of the 48 layer applications keeps its own K/V and its own convolution state (the last three inputs of its
  four short convolutions, [slot][application][3][6,656] fp32). The 40 sliding applications have a ring of window +
  max_chunk positions each, the 8 full ones pages from a pool.
- The dense matrices on the matrix units in their Q8_0 bits (int8 activations up to 32 rows, fp16 above), Q, R and the
  gate stacked. The router, the full layers' conv taps and the controllers' down projections stay fp32 (routing is
  sensitive): a sub-group an output for steps of up to 16 tokens, the shared tiled kernel above. The controllers' gain and
  forget (rank 64) take the fp16 GEMM in prefill. The depth mixes (attention residuals) run a 256-lane group a row for
  few rows and a sub-group a row for many.
- The experts through `moe::ffn` and the attention through the biased `attn::attend` (the two entries above), each layer's
  bias table prepared once at load.
- Experts that do not fit stay in pinned host memory, whole layers, copied onto the card before their layer runs. That is
  M2's stopgap: with layers 20-23 staged (3.24 GiB) the 33k prompt's K/V fits; M3 places experts properly.

**Checks** (M0's prompts, layers 20-23 staged; the reference is M1's fp32 forward, the band llama.cpp's own CPU against
CUDA):
- Each layer continued from the reference's stream (`--teacher`, the short prompt): Q, K, V, R, attention output, router
  logits and FFN output within 1e-4..6e-4 of the reference on every slot (fp16 activations); the same 8 experts on every
  slot but two tokens (single near-tie flips, layers 20 and 23); the output path at 6e-7, logits KL 8.7e-5. On the tools
  prompt, chunked across 1,024, the same experts at 99.4-100% of positions on every slot and logits 512/512 at KL 5.6e-5.
- Free-running (top-1 and mean KL over the dumped positions):

| prompt | against the reference | against llama.cpp CUDA | llama.cpp CPU against CUDA |
|---|---|---|---|
| short (67) | 65/67, 4.8e-3 | 61/67, 4.7e-2 | 60/67, 5.1e-2 |
| tools (1,339) | 468/512, 0.23 | 439/512, 0.43 | 433/512, 0.46 |
| long (11,996) | 244/256, 2.2e-2 | 239/256, 9.1e-2 | 242/256, 7.0e-2 |
| deep (32,950) | 119/128, 4.3e-2 | 115/128, 0.13 | (the reference against CUDA: 115/128, 9.9e-2) |

- Decode, llama.cpp CUDA's greedy tokens fed one a step: the engine's top-1 is CUDA's at 64/64, 63/64, 32/32 and 32/32
  steps (KL 1.3e-3 to 3.1e-3), and the reference's at 64/64, 62/64, 32/32, 32/32.
- The deep prompt's reference (fp32, the host's 32 threads: 89 minutes) and the engine agree as closely there as at 12k,
  so the log-position scale past 8,192 holds in both.

**Speed** (fiona, one sequence):
- Prefill, layers 20-23 staged: 456 / 637 / 616 tok/s for 1.3k / 12k / 33k (2.9 / 18.8 / 53.5 s). Staging costs ~3.9 s of
  the 12k prompt's 18.8.
- Decode with every expert on the card (it fits beside a short context: 15.16 GiB of weights and 0.21 GiB of caches, chunks
  of 128): 12.0 tok/s. With four layers staged, 2.6: each token copies 3.2 GB over PCIe.
- Where a decode token's 83 ms go: the per-layer small kernels (depth mixes, norms, controllers, router and routing: 41 ms,
  launch-bound over 48 applications), the dense projections 13, the experts 12 (their GEMVs run at 250-295 GB/s), attention
  7. Fusing the small kernels is the first speed work (M6), before the draft.

The card session: eklow-bolt was stopped from 14:39 to 16:23 CST for the two kernel workers and these runs, and restarted
(healthy).

## 2026-11-24 — Inkling M3: the cold experts' FFN on the host CPU (`src/cpu/`, `eklow-cpu-expert-test`)

Experts that do not stay on the card are computed on fiona's i7-12700H (6 P + 8 E cores, AVX2 + AVX-VNNI, two DDR4
channels), as the Gemma 4 26B's and Qwen3.6's were. The pool and the int8 activations came back from 32152a6
(`pool.*`: `Pool` with its spin-before-sleep, `Q8Blocks`; `qgemv.*`: only Q8_0 and Q5_K, the formats of layers 20-23;
the Q4_0, Q4_K, Q6_K and IQ4_XS GEMVs stayed in history), with two new files: `nvfp4.*` and `expert.*`.

**NVFP4 GEMV** (`gemv_nvfp4_multi`, `gemv_nvfp4`), from the GGUF's bytes as stored (36 bytes for 64 weights).
- Weights: the 32 code bytes' nibbles go through one `pshufb` each (a table of doubled E2M1 value + 12: unsigned bytes
  0..24, so `_mm256_dpbusd_avx_epi32`'s unsigned x signed operands take them as they are, no abs/sign). The low nibbles
  of the 32 bytes are the 4 sub-blocks' weights 0..7 and the high nibbles their weights 8..15, so two dpbusd (low half,
  high half) against activations stored in that order give 8 int32 lanes, lane pair 2s, 2s+1 being sub-block s. The
  offset 12 comes off through the accumulator's start value (-12 x the lane's activation sum, precomputed with the
  activations), and each lane is scaled by (UE4M3 scale / 2, a 256-entry table, 0 and 0x7f read as 0) x the activation
  scale in fp32 before the fma: no shuffle of the weights, no per-weight float work.
- Activations (`NvBlocks`, not `Q8Blocks`): int8 with one scale per 16 (the weights' sub-block), laid out in that lane
  order, lane scales and lane sums beside them. Finer than the 32-blocks of the Q8_0 / Q5_K path.
- The multi-input form takes inputs in groups of four (then 3, 2, 1) so a weight row is decoded once per group; a group of
  eight spilled and ran 10% slower at 64-256 inputs (not kept). Rows are software-prefetched three ahead as before.

**One expert's FFN** (`expert_ffn`; `experts_ffn` for several experts of a layer on the same inputs): y = dn_scale *
down(situ(gu_scale * gate_up(x))) with situ and the scales as `ref::inkling::situ` and `ref::matmul_experts`. A task is 16
gate rows with their 16 up rows against all inputs, situ applied in the task (libm tanh/exp: the same function as the
reference, no approximation), so there is one barrier after gate_up (plus a short one for quantizing situ's output when
there are 16 or more rows to do) and one after down. `experts_ffn` runs all the experts' tasks in the same two passes.
Every combination of NVFP4, Q5_K and Q8_0 for gate_up and down works; sizes need n_embd a multiple of 256 and n_ff of 64.

**Gates** (`eklow-cpu-expert-test`; experts 3, 77, 100 of layers 0, 6, 19 (NVFP4 / NVFP4) and 20, 23 (Q5_K / Q8_0); inputs
random rows, RMS-normed, times the layer's `ffn_norm.weight`; the reference is written in the test: the reference's
dequantization, double accumulation, fp32 situ). Relative L2 of the output row, 1 and 8 inputs:
- against the fp32 reference: NVFP4 layers 9.3e-3 to 1.07e-2 (max over rows), Q5_K / Q8_0 layers 1.12e-2 to 1.37e-2. That is the
  floor the int8 activations set (x and situ's output, each rounded to 127 levels per 16 or 32 values); the card's fp16
  activations give 3.4e-4 to 4.1e-4 (NVFP4) and 1.1e-3 (Q5_K / Q8_0) on the same experts' layers. A cold expert is about 30x
  less exact than a hot one; at 8 experts per token and weights summing in the layer's output it is lower, not measured here.
- against the same reference with activations rounded to int8 the way the kernels round them: 1.7e-7 to 2.7e-7 (NVFP4),
  4.8e-7 to 6.2e-7 (Q5_K / Q8_0): what is left is the order of the float sums.
- NVFP4 on random bytes (every code, every scale byte, outlier activations; nx 1, 3, 4, 5): 1.6e-7.
- `experts_ffn` of 3 experts is bit-identical to three `expert_ffn` calls.

**Speed** (fiona, `eklow-bolt` idle, 14 pool threads, medians of 100 reps; the experts rotate over the layer's 128 so their
bytes come from RAM, not cache; the CPU's read bandwidth is ~41 GB/s):

| layer, format | what | time | weights read |
|---|---|---|---|
| 6, NVFP4 (4.48 MB an expert) | 1 expert, 1 token | 113 us | 39.7 GB/s |
| | 8 experts one after another | 903 us | 39.7 GB/s |
| | 8 experts in one `experts_ffn` pass | 837-850 us | 42.2-42.8 GB/s |
| | 1 expert, 16 / 64 / 256 tokens | 0.40 / 1.43 / 5.47 ms | 25 / 22 / 21.4 us a token |
| 20, 23 (Q5_K + Q8_0, 6.47 MB) | 1 expert, 1 token | 164-169 us | 38-39.5 GB/s |
| | 8 experts one after another / one pass | 1.31-1.35 ms / 1.24-1.25 ms | 38.4-39.5 / 41.4-41.8 GB/s |
| | 1 expert, 16 / 64 / 256 tokens | 0.68-0.69 / 2.49 / 9.8 ms | 43 / 39 / 38.4 us a token |

Layers 0, 6 and 19 are within 2% of each other. Decode is at the DRAM floor; one pass over 8 experts saves 6-8% of the one-by-one
time (the barriers and the quantize between the two matrices). Threads, layer 6, 1 token / 8 experts in one pass: 1: 273 us
(one thread is 16 GB/s), 2: 208, 3: 173, 4: 126, 6: 122 / 865, 8: 114 / 855, 12: 112 / 834, 14: 116 / 854, 20: 114 / 858: four
threads reach the floor, so a decode pool of 6-8 leaves the host thread that drives the card its core. The multi-input
GEMV is compute-bound (21 us a token; one token costs 113 us because the read dominates): ~14 MAC per cycle per thread, 5 vector
uops on ports 0 and 1 per input and 64 weights (two dpbusd, a conversion, the lane-scale product, an fma) against 2 ports; 6
threads take 7.0 ms for 256 tokens, 20 threads 5.4 (the E cores and the power limit do not add much). So a cold expert is
worth its read (112 us) only for up to ~5 tokens in decode, and in prefill a layer's cold experts cost ~21 us a token per
NVFP4 expert (38 for Q5_K / Q8_0): at 1,024 tokens x 8 slots over 128 experts (64 tokens each), 1.4 ms per NVFP4 expert, so
a layer with 40 cold experts costs ~55 ms of CPU against the card's layer time of ~13 ms at 1,024 tokens (M2: 9.7 ms at 512, 22 ms at 2,048): prefill should not use
the CPU path for more than a handful of experts a layer (stage the layer, as M2 does, or keep prefill's experts on the card).

**Not done / open.**
- An int8 x int8 floor of 1e-2 against the card's fp16: at decode the GEMVs have ~2x ALU headroom over the DRAM floor (4
  threads reach it, 14 are used), so a two-term activation (int8 q1 plus a residual q2 at 1/256 of the scale, two dpbusd chains,
  `(dp1 << 8) + dp2`) would be expected to give ~1e-4 at no cost at one token (an estimate, not built or measured); not built: a decision for the lead, and the Q5_K / Q8_0 kernels
  would need the same.
- The pool must be built once and the calls come from one thread (`Pool::for_each` is one call at a time); the scratch is
  `thread_local` to that caller, so a second calling thread gets its own.

## 2026-11-24 — Inkling M3: residency in the experts' kernels (`moe::upload(..., hot)`, `ffn(..., cold_rows)`)

A layer can keep only some experts on the card. `upload(..., const std::vector<bool>* hot)` repacks the hot experts (and
their per-expert scales) compacted into slots in id order; `Layer::slot_of` ([n_expert] int32, -1 = cold, inside `base`
so `rebase` moves it; null with every expert hot) and `n_hot` say where they are, `bytes` is the hot experts' only (546.8
MiB x n_hot / 128 for NVFP4 layers). The group kernel maps ids through `slot_of`, leaves cold pairs out of the tile lists
and gives them row -1 (gather and combine skip them), so cold pairs cost no GEMV or GEMM work. `ffn(..., cold_rows)` adds
`cold_rows[t]` (device fp32 [n_tok][n_embd]) to each token's sum after the hot experts'. With every expert hot and no
cold_rows the path is unchanged (same kernels, same times: 0.19 ms at 1 token, 9.7 at 512, 22 at 2,048 on layer 6).

Checked on layers 0, 6 (NVFP4) and 20 (Q5_K/Q8_0) with the busiest 100, 75, 50 and 25% of experts by the router over the
synthetic inputs (the cold rows from the reference ops with the hot pairs' weights zeroed), at 1, 2, 3, 8, 32, 512 and
2,048 tokens: card + cold rows against the all-reference result 2e-4 to 4e-4 (NVFP4) and 7e-4 to 1.4e-3 (Q5_K/Q8_0), the
same as all-hot. Time of the card's part (layer 6; pairs on the card: share of (token, slot) pairs whose expert is hot):

| hot | 1 tok | 2 tok | 512 | 2,048 | pairs on card at 2,048 |
|---|---|---|---|---|---|
| 100% | 0.191 ms | 0.295 | 9.7 | 22.5 | 100% |
| 75% | 0.170 | 0.279 | 7.6 | 18.3 | 93% |
| 50% | 0.122 | 0.219 | 5.3 | 13.4 | 74% |
| 25% | 0.071 | 0.175 | 2.8 | 7.7 | 42% |

The time follows the pairs left on the card (and the experts they touch), not the share of experts. These numbers are
random inputs, whose routing is flatter than real text's.

## 2026-11-24 — Inkling M3: memory, experts between the card and the CPU, two slots of 64k, checkpoints

The weights are 15.16 GiB (13.8 of them experts). In production's shape, two slots of 65,536 with fp16 K/V (4.63 GiB of
caches: 8 full applications' pages, 40 sliding rings, the convolution states) and 2.53 GiB kept for the side models that
share the card, about 6 GiB is left for experts, so most of them run elsewhere. The design is the one eklow measured for
Gemma 4 26B (2026-10-27): the busiest experts on the card, the rest computed by the CPU in decode and copied onto the card
for long prefill steps.
- **The routing profile** (`data/inkling-2-mini-experts.json`, counts only): per layer application and expert, how often
  the router picked it over the model's own answers (6,883 decode positions) and the prompt positions before them, on 21 real
  chat requests answered by the model on llama.cpp. A layer's busiest 64 experts carry 76-96% of its decode picks (median
  87%), the busiest 96 93-100%.
- **Placement** (`Config::expert_profile`): every (layer, expert) pair ranked by its decode count (a looped layer's three
  passes add), the busiest first while the card's free memory less a 1 GiB margin, the reserve and the staging region (the
  largest cold set) holds them. A cold expert costs the CPU about its bytes in time and would take about its bytes on the card,
  so the count alone ranks. At production's shape: 9.3 GiB free before the experts, ~1,920 of 3,072 experts cold (8.8 GiB).
- **Decode** (steps of up to 128 tokens): one kernel writes the step's routing and expert inputs into pinned host memory
  ahead of the hot experts' kernels; the host waits for it alone, computes the cold pairs (`cpu::experts_ffn` in one pass for
  a single token, `expert_ffn` per expert otherwise) while the card runs the hot ones, and the rows are added after. Their
  activations are int8, so a cold expert is ~1e-2 off against the card's 3e-4 (llama.cpp quantizes every expert's input to
  8 bits too).
- **Prefill** (longer steps): each layer's cold set, repacked once at load into pinned host memory, is copied into the
  staging region and run on the card, its rows going into the hot experts' combine. On a 12k prompt: 355 tok/s staging every
  step, 367 with steps up to 256 tokens on the CPU, 180 all on the CPU; the switch sits at 128 tokens.
- **Checkpoints** (`checkpoint`, `rewind`): a slot's sliding rings and convolution states cannot be rewound by returning
  pages. A checkpoint copies them (324 MiB a slot at 1,024-token chunks) to pinned host memory; rewind restores one and
  returns the later pages. Decoding again after a rewind to the prompt's end gives the same logits to the bit.

**Checks** (fiona, production's shape; top-1 and mean KL over the dumped positions):

| prompt | against llama.cpp CUDA | against the reference | decode steps against CUDA |
|---|---|---|---|
| short | 63/67, 3.1e-2 | 64/67, 3.3e-2 | 64/64, 1.4e-3 |
| long (12k) | 234/256, 9.2e-2 | 242/256, 4.0e-2 | 32/32, 1.7e-3 |
| deep (33k) | 117/128, 8.5e-2 | 120/128, 7.7e-2 | 32/32, 9.9e-4 |

The CPU's int8 experts move the engine further from the fp32 reference than M2's all-on-card run (short 4.8e-3, long
2.2e-2), and it stays inside llama.cpp's own spread (CPU against CUDA: 5.1e-2, 7.0e-2). Two slots: the tools prompt in slot 0
beside another prompt in slot 1, in the same steps, against slot 0 alone: 63/64 decode steps, KL 1.8e-3 (the batch shapes'
rounding, prefill chunked differently).

**Speed** in production's shape: decode 11.4 / 11.2 / 11.0 / 10.7 tok/s at 67 / 1.3k / 12k / 33k positions (12.0 with every
expert on the card); prefill 363 tok/s at 12k and 369 at 33k (637 nearly all on the card). Prefill now spends about half its
time copying cold sets, once for each pass of a looped layer. What would buy it back, in the order of what it costs:
- a smaller margin (0.5 GiB ran clean for the 26B);
- the side models on the Iris Xe (the owner's suggestion; 2.5 GiB, about 600 more experts hot, roughly half the cold pairs,
  but their kernels use the A770M's matrix units, which the Iris Xe does not have, so they need new kernel paths);
- layer-major prefill (each cold set copied once a prompt instead of once a chunk);
- copying the next cold set on the copy engine during the current layer (the DMA tax measured for the 26B: 1.3-1.9x on the
  kernels it overlaps).

The card sessions for M3: eklow-bolt stopped 16:46-17:08 CST (with the experts worker's runs), restarted healthy.

## 2026-11-24 — Inkling M4: the tool-call grammar (`src/serve/tool_grammar_inkling.*`, `eklow-grammar-test-inkling`)

With tools in a request llama-server samples all of Inkling's output under the grammar `common/parsers/inkling.cpp` builds
(`grammar_lazy` false, from the first token). `InklingToolGrammar` is that grammar's sampler as a token-level state machine
(`Choice::Auto` or `Required`, parallel or not, the request's tool names; `allowed()`, `unconstrained()`, `accept()`, plus
`can_end()` and `ended()`), built from llama.cpp's source, not from a description of it:
- **Auto**: any token until `<|content_invoke_tool_json|>` (200049), then `{"name": STRING, "args": VALUE}` (`space` between
  the tokens, no space before the `{`, any JSON value; the `space` rule is `| " " | "\n"{1,2} [ \t]{0,20}`), then 200010; with
  parallel calls 200001, any tokens, 200049 and another call. **Required**: blocks, then 200001 and a call of a tool: its name
  as optional text, 200049, the call with that name.
- The end-of-generation tokens (200006, 199999) are allowed only where the grammar may end (auto before a call and after a
  complete one; required after a complete one).
- **What llama.cpp does that the grammar text does not say**, all reproduced and checked: a token the grammar names by id
  (opaque: 200001 only if the grammar has a rule for it, which auto without parallel calls does not; 200004 and 200008 only in
  required; 200010; 200049) matches only a rule that names it, every other token is matched by its text, special tokens as
  their `<|...|>` text, so 200004 or 200008 may sit inside a JSON string in auto mode. A token's text is read as a C string
  (cut at a NUL; empty or NUL-first is never allowed). The sampler carries a partial UTF-8 character across every token, even
  where tokens are matched by id, so after a token that ends inside a character only a token that continues it is allowed, and
  a token that begins with a stray continuation byte, or an invalid lead, is never allowed (332 of the 200,058 tokens, from
  a clean state: `InklingToolVocab::never`). The escape class holds a space (`\ ` is a valid escape).
- **Unconstrained**: auto before a call with no character pending allows everything but `never`; the sampler may skip the
  mask if it bans `never`.
- **Speed**: an allowed set is cached by state (mode, position in the call, nesting, the names still possible, the pending
  character), shared across requests with the same grammar; a set is computed once with a first-character prefilter. See the
  numbers below.

**The gate** (`tools/ref/inkling/grammar_gate.sh`): `eklow-grammar-oracle` (new, beside the chat oracle in `nix/oracle-inkling.nix`)
builds `llama_sampler_init_grammar` from the grammar string `eklow-chat-oracle` gives for a request, replays a token sequence
and writes the allowed ids at every step. 412 grammars: M0's 12 tool requests and 400 fuzzed ones (1 to 30 tools; names with
Unicode, quotes, backslashes, newlines, control bytes, special-token text, names that start with another; auto and required,
parallel on and off). Sequences: model-like outputs tokenized by eklow (blocks, calls with every spacing, escapes, number
forms, nesting to 40, invalid values, some with multi-byte characters split into byte tokens), mutations (token replaced,
inserted, deleted, swapped, cut), random walks through eklow's allowed sets, M0's 48 model outputs, and single tokens.
The vocabulary's every token text and end flag also equal llama.cpp's (`check-vocab`, 200,058 of 200,058).

**Result.** The full run (76,256 sequences) was stopped at about 44% to spare the owner's desktop; every sequence the 28
oracle shards finished was compared: **39,619 sequences over 232 grammars, 1,047,690 steps, 1.02 M tokens accepted, 81 G
(id, step) pairs compared: 0 allowed-set differences, 0 accept() disagreements, 0 end-of-generation or unconstrained()
errors** (15,635 sequences stop at a token llama.cpp refuses, 11,435 at an accepted end token; by kind: 16,400 single tokens,
10,940 walks, 6,688 valid outputs, 4,405 mutated, 1,186 M0 outputs). Two bugs the gate found early, both in what llama.cpp
treats as a named token (above). **Speed** (replaying all 1.97 M steps, one thread): `allowed()` on a cached state 0.06 us
(p50) and `accept()` 0.05 us; a state's first set costs up to 13 ms (p99.9 2.6 ms; string interiors, whose sets hold
~200k ids), so a request pays a few ms once per distinct state it reaches, and a tool set already seen pays nothing. The
bench's own mean (73 us) is its 412 grammars thrashing the cache (cleared past 64 M ids); one production grammar fits.
`eklow-grammar-test-inkling check` compares a stopped run's finished sequences only.

## 2026-11-24 — Inkling M4: eklow-server for Inkling, and Inkling in Bolt's place

**What.** `eklow-server` serves a GGUF of architecture `inkling2_loop` beside Bolt's `gemma4`
(`src/serve/{openai,scheduler}_inkling.*`, `tools/server/main.cpp`):
- **Requests**: rendered by the ported template with llama-server's request handling (`render_inkling_request`), the body
  read as llama.cpp reads JSON, request text never tokenized as special tokens; sampling, `max_tokens` (0: prefill-only),
  `stop`, `stream` and usage as for Bolt. The response is Bolt's `ChatResponse`, which now writes a tool call's arguments as
  the model wrote them when the parser kept that text (llama-server passes them on; Bolt's parser keeps none).
- **Scheduler**: continuous batching over the engine's slots (two of 64k): each step decodes a token for every generating
  sequence, then fills the batch (1,024) with prefill chunks (1,024 a sequence). A request takes the free slot whose
  sequence shares the longest prefix with its prompt (the least recently used among equals); when the prompt continues the
  slot, it goes on from its end, else the slot rewinds to its latest checkpoint at or before the shared prefix, else starts
  over. The checkpoint goes **before each prompt's last token**: the last token then goes in a step of its own (a
  decode-sized step, ~90 ms a request), so that the same prompt again (a retry) resumes there and feeds that token for its
  logits; a next turn resumes there too. Prefill-only requests checkpoint at their end and run only while nothing else does.
- **Tools**: llama.cpp's grammar (the entry before this one) from the first sampled token when a request has tools and
  `tool_choice` is not none. Where it allows everything (auto mode before a call), the sampler skips the mask and bans the
  332 tokens llama.cpp's grammar can never accept.
- **Stop strings** end the content, as for Bolt (llama-server matches them over the whole output, reasoning included).
- **Refused for Inkling**: `--draft`, `--mmproj`, `--prefix-cache`, `--kv-int8`, `--preserve-thinking` (its MTP draft and
  vision are later milestones; its sliding rings and convolution states are rewound from checkpoints in host memory, not
  from a disk cache). New flags: `--expert-profile` (required), `--card-margin-mib`, `--cpu-threads`, `--cpu-max-tokens`,
  `--checkpoints`, `--loopcd` (below).
- **The side models stay on the A770M** (the owner left it to me; their suggestion was the Iris Xe): they load before
  the engine, so the experts' placement sees what they leave (2,067 of 3,072 experts cold, 9.4 GiB on the CPU, with
  EmbeddingGemma 2 and its projector, the checker and the reranker on the card). On the Iris Xe they would free ~2.5 GiB
  (~600 experts, about half the cold pairs), but the Xe shares the DDR4 the cold experts are bound by (their FFN reads
  ~113 us an expert at DRAM speed), has no matrix units (four models' kernels to port), and already runs the title
  model; the gain (~3% decode, ~30% prefill at the measured split) is less than the cheaper levers below.
- **Stopping**: when the engine thread stops, what still runs or waits ends with an error ("the server is stopping"), so
  the HTTP server's stop does not wait on requests the engine will never finish (Bolt's scheduler had the same gap: a
  SIGTERM with a request in flight hung until systemd's kill).

**Checks** (fiona, the test server with production's side models; `tools/ref/inkling/m4_smoke.py`): a plain answer, a tool
call whole and streamed, `tool_choice` required, the turn after the tool's result (304 of 312 prompt tokens from the slot),
the same prompt again (193 of 194), two requests at once, a stop string, prefill-only, a prompt past the context (400). The
private replay through eklow-server, the same sampling as the 4090's llama-server (the GGUF's: temperature 1, top-p 1, top-k
0): **40 of 41 episodes pass on the 7 moments it covered, where the 4090 passed 41 of 42** (40.0 expected at its rates),
no errors. The owner stopped it there (its noise at 132 episodes is ±4, so the remaining repeats could only catch a
breakage, and speed makes every later check cheaper): the full gate was not run.

Over the 212 requests of that replay (one at a time, prompts up to 28.6k): decode 10.5 tok/s median (8.8-11.0); a new
prompt of 8-16k prefills at 367 tok/s (first token after 36 s), 16-28k at 365 (63 s); 80% of prompt tokens came from the
slot, and a next turn's first token came after 2.4 s (median, 286 new tokens).

**LoopCD** (arXiv 2610.02185, a training-free contrastive decoding for looped models; reported on Inkling 2 Mini with gains
across benchmarks): its hidden-state form, the coda reading h + w (h - h_1) for both of the core's block outputs, h_1 their
values after the first pass, at w = 0.25, in llama.cpp c74c71a6 (a ten-line patch to the loop graph) on the 4090 with the
private replay: **108 of 132 against 111 of 132 without**, inside the noise, and 6% fewer tokens. No gain on fiona's
moments. The logits form (pass 1's prediction against pass 3's) needs the coda run twice with its own caches (~12% decode,
~0.5 GiB) and was not tried. The engine keeps the hidden form behind `--loopcd W` (off: nothing changes; on: two buffers and
two kernels a token).

**Bolt leaves** (the owner, 2026-11-24): eklow-bolt was stopped after a bad run of its replies in fiona's chats; maitred's "fiona"
route falls back to son-of-anton's models until Inkling is deployed in its place (`nix/models.nix` pins Unsloth's
UD-Q4_K_M at 8078d149, `services.eklow.instances.<name>.expertProfile` passes the profile, which the package installs in
share/eklow).

**Where the time goes next** (fiona, production's shape, `eklow-engine-run-inkling --profile`): decode at 12k context, 98
ms a token: the 48 layer applications' inputs (depth mixes, controllers, norms) 21 ms, the router 19, waiting on the CPU's
cold experts 15, projections 13, hot experts 10, sliding attention 7, the rest 13. The weights a token reads would take
3-4 ms at the card's bandwidth: decode is bound by kernel launches and host round trips. Prefill of 12k: 34 s, of which
21.5 s copy cold sets onto the card (each layer application's, every chunk).

## 2026-11-24 — Inkling speed, first round: decode 10.2 -> ~16.5 tok/s, prefill 363 -> ~600 tok/s

The owner chose speed before vision (M5), so that every later check is cheaper. Measured on fiona in production's shape
(two slots of 64k, 2.5 GiB kept for the side models), `eklow-engine-run-inkling` on M0's 12k and 33k prompts.

**Where decode went.** Launches are cheap on the A770M: ~4 us a small kernel back to back, 2.3 us to submit (a
microbenchmark; a recorded graph: 2.7 us), so 2,000 kernels a token would cost ~10 ms. Device timestamps per kernel
group (`EKLOW_PROFILE_DEVICE` with `--profile` and `EKLOW_PROFILE_FINE`: empty marker kernels read after the step; host
marks had paid a wake-up each) showed a few kernels at 10-30x their work instead, and `EKLOW_STEP_TIMING` split a step's
host time into waiting for the routing (the card's work before each router) and the CPU's cold experts.
- `matmul_f32` with few outputs over long rows (the controllers' 4,608-wide down projection, the router, the sinks, the
  dynamic taps) gave each output one sub-group walking its row: a work-group an output now (80-180 us -> a few us).
- `depth_mix` at a decode step was one work-group on the card running up to 40 group reductions in a row: rows of up to 16
  split across work-groups, two kernels through a small scratch.
- `route` was one work-item a token with an insertion sort in global memory, then a sub-group whose per-lane array spilled:
  a sub-group a token with its experts in registers (a template count), the same picks in the same order (tied logits
  included).
- A loop controller at up to 16 tokens is two kernels instead of five, its up projection a sub-group an element so its
  rows are read in 64-byte runs.
- Attention splits of at least 2 blocks for 128-wide heads (Bolt's keep 4): a one-token sliding step ran 256 threads (105
  -> 77 us in `eklow-attn-test`).
`eklow-inkling-fast-test` checks the new kernels against the reference ones (52 checks to 1e-6). Decode at 12k: 10.2 ->
16.3-17.0 tok/s; at 33k: 9.9 -> ~15.8.

What decode spends now (~60 ms a token at 12k): ~35 ms of the card's work before the routers (sliding attention 6.5, the
fused Q/R/gate GEMV 5.5, the K, V and O GEMVs 5, the controllers 3, the mixes 3.3, many small kernels), ~13-19 ms of CPU
cold experts, during which the card idles ~10 ms a token after its own hot experts. The cold path runs at DRAM speed:
more threads, P-cores only or E-cores only did not help (`EKLOW_CPU_PIN`). It shrinks only with fewer cold pairs (23% of
decode's routed pairs today; ~13% with ~450 more experts on the card), which takes card memory: int8 K/V for the full
layers, a pool shared by the two slots, or the side models on the Iris Xe. The int8 GEMVs run at ~145 GB/s whatever their
thread target (1,024 to 65,536).

**Prefill.** A 1,024-token chunk copied every layer application's cold set onto the card, ~20 GiB, and host to card
measures 11.7 GB/s on fiona (one queue or four; the copy engine settings that split it crash the runtime): copies were 21.5
of a 12k prompt's 33 s.
- The copies now run on a queue of their own into a second staging region, beside the compute (33.0 -> 30.4 s); the
  region costs ~170 experts on the card.
- A step may carry several sub-batches of 1,024 (`Config::max_step`, eklow-server `--step-tokens`, 4,096 by default), run
  layer by layer: each layer application over every sub-batch before the next, so a cold set is copied once a step. The
  sequences' block buffers hold the whole step (8 x 4,096 x 2,304 floats); everything else stays a sub-batch's. The
  scheduler gives a prefilling slot consecutive chunks in a step, stopping at the chunk that ends before the prompt's last
  token (its checkpoint). A second slot's decode waits for such a step (~6 s).

| step | 12k prefill | 33k prefill | cold experts |
|---|---|---|---|
| 1,024, copies in line | 33.0 s (363 tok/s) | 94 s (349) | 2,090 |
| 1,024, copies beside | 30.4 s (395) | | 2,263 |
| 4,096 | 20.3 s (592) | 56.0 s (588) | 2,312 |
| 8,192 | 19.2 s (625) | 50.9 s (648) | 2,387 |

That is M2's all-on-card prefill (637 tok/s): prefill is the card's compute again. Through eklow-server: a new 15.4k prompt
to its first token in 23.9 s (644 tok/s; ~42 s at M4), the same prompt again in 0.09 s, the next turn in 0.49 s; the M4
smoke checks all pass.

**Checks.** Decode against llama.cpp CUDA's continuations after a layer-major prefill: top-1 32/32 at 12k and at 33k,
mean KL 1.6e-3 and 2.3e-4 (M3: 1.7e-3 and 9.9e-4; llama.cpp's own CPU against CUDA ~7e-2).

## 2026-11-24 — Inkling speed: one K/V pool for the two slots

The owner's choice (B of three ways to free card memory for experts, with C, the side models on the Iris Xe): the eight full
layers' K/V is one pool of 65,536 positions the two slots share, instead of 65,536 each (`Config::pool_positions`;
eklow-server `--kv-pool`, for Inkling by default `--ctx`). It frees 2.0 GiB: 2,312 -> 1,833 cold experts (the 12k prompt's
decode steps: 120 -> 67 cold pairs, the CPU's part 19.6 -> 11.4 ms), decode at 12k 16.1-16.5 -> 17.8-17.9 tok/s.

When the slots' sequences need more pages than are free, the scheduler gives up idle slots' cached sequences first (the
least recently used first). A prompt starts or goes on only when its rest fits beside the generating sequences with 4 pages
(1,024 positions) each for them to grow (a prefill that half fit would be restarted whenever they needed a page). A
generating sequence that still finds no page restarts a request still reading its prompt (it has sent nothing), or else ends
the most recently admitted other request with "the K/V pool is full". One request alone always fits. Checked through
eklow-server on fiona: two 37k-token conversations at once, the second waits for the first (its first token after 116 s),
then takes its idle cache, so the first prefills again when it returns; the smoke checks pass.

## 2026-11-24 — Inkling speed, second round: prefill ~600 -> ~890 tok/s, no checker

**The checker leaves** (the owner: unused in production for a while): its 1.19 GiB on the card hold ~300 more experts.
Measured with the side models' reserve at 1.33 GiB instead of 2.5: 1,833 -> 1,535 cold experts, cold pairs per decode step
67 -> 46, decode at 12k 17.9 -> 18.4 tok/s, prefill 627 -> 653. Moving the embeddings and the reranker to the Iris Xe as well
(the rest of that option) was not done: ~1-2% more, for porting their kernels off the matrix units, and the reranker runs
before every turn (~100 ms on the A770M, ~1 s on the Iris Xe when it ran there).

**Prefill**, the owner's measure being the Gemma 4 26B's (1,578 tok/s at 8k in production on this card, 3,130 all on the
card): Inkling's work a token is about the 26B's, the loop included (48 layer applications of ~68M active parameters
against 30 of ~125M). Per 1,000 tokens of a 12k prompt, from 1.53 s:
- depth_mix splits rows across work-groups at every row count (the sub-group-a-row path walked 6 states twice: the mixes
  245 -> 60 ms);
- the sink projection (24 outputs) and the loop controllers' down projection (64 outputs, 4,608 wide) run on the fp16 GEMM
  when the activations are fp16, padded to its 128-column tile (they were fp32 GEMMs at 0.3-1 TFLOPS);
- the experts run once over a whole step: each sub-batch runs a layer application up to its routing, the experts (hot,
  then the cold set from staging) over all of the step's rows, then each sub-batch's FFN convolution and residual in order.
  The grouped GEMMs get ~256 rows an expert instead of ~64 (half of a 128-row tile was padding): 43.8 -> 30.2 ms for 4,096
  tokens of layer 6. moe's down rows became fp16 over the fp16 inputs' memory (dead once gate_up has read them), so the
  4,096-token scratch is 231 MiB, not 538 (eklow-moe-test: rel L2 ~4e-4 against the reference, as before).

Prefill at 12k / 33k: 13.5 s / 37.9 s (887 / 869 tok/s), from 18.4 s / 56 s; through eklow-server a new 15.4k prompt to its
first token in 16.7 s (924 tok/s; the checker still loaded there). Decode against llama.cpp CUDA's continuations: top-1
32/32 at both, mean KL 1.5e-3 and 6.8e-4.

What a 1,000-token prefill spends now (~1.15 s): the hot experts' GEMMs 395 ms (~9-12 TFLOPS), the cold sets 138 (their
GEMMs; skipping the copies altogether gained 5%), attention 178 (sliding 96 at ~5.5 TFLOPS with the bias, full 82), the
controllers 77, Q/R/gate 58, the mixes 60, O 32. The expert GEMM is the gap to the 26B's 21-26 TFLOPS: per K step its
threads read shared memory 24 times for 32 dpas (shared-memory bound at about a third of the matrix units), and a larger
tile than 128 x 128 does not fit the 64 KB of shared memory a work-group may have with double buffering (128 x 256 and 256
x 128 failed to build). The next step there is a different kernel: activation tiles loaded into registers with the
card's 2D block loads instead of through shared memory.

## 2026-11-25 — Inkling cold experts: the host pass is at fiona's memory bandwidth; Q5_K compute cut

The brief assumed ~3 MB an NVFP4 expert (26.5 GB/s at 113 us); the GGUF's layers 0-19 have n_ff 1152, not 768: an expert is
2 x 1152 x 2304 + 2304 x 1152 weights at 36 B per 64 = 4.48 MB (Q5_K/Q8_0 layers 20-23: 6.47 MB), so 113 us an expert is
already ~39.6 GB/s, at the 38 GB/s that 8 threads read (43 GB/s from 12). eklow-cpu-expert-test on fiona, 8 threads, experts
rotated through the layer so the weights come from RAM, median us (GB/s of weights), before:

  layer 6 NVFP4:   1 expert 116 (38.4)   2 experts 219 (40.9)   8 in one pass 828 (43.3)   8 one by one 908 (39.5)
                   2 tokens: 1 expert 126 (35.6)   2 experts 236 (37.9)   8 experts 858 (41.8)
  layer 23 Q5_K/Q8_0: 1 expert 168 (38.5)   2 experts 323 (40.0)   8 in one pass 1247 (41.5)
                   2 tokens: 1 expert 198 (32.7)   2 experts 384 (33.7)   8 experts 1462 (35.4)

Where the time goes, from the same runs with one expert repeated (weights in cache, so compute and pool barriers only): NVFP4
1 token 66 us, 2 tokens 100 us (so memory is 60% / 90% of the time: the decode and the dot products hide behind the loads at
one token, but two tokens are close to compute-bound); Q5_K/Q8_0 1 token 108 us, 2 tokens 207 us (compute-bound at two tokens:
198 us measured). Thread counts 6, 10, 12 gave 35, 37, 37 GB/s (1 expert) against 38.4 at 8; pinning to the P-cores (EKLOW_CPU_PIN
with or without the hyperthread siblings) was no better than the scheduler's own placement (36, 35 GB/s). The 8-in-one-pass
saves 9% over eight single-expert calls (one barrier pair, not eight). Nothing further to find on the memory side from the
host code: the one-token numbers are within 5-10% of the streaming-read ceiling.

Changed: the Q5_K row loop (qgemv.cpp) did its scales per sub-block in scalar code: eight scalar scale and minimum products and
the minimum correction per input per superblock. Now the eight scales and minimums are vectors (times d, dmin), each input's
d x s products one vector multiply, the correction one vector fma over the superblock's eight sums accumulated across the row
and reduced once, and each sub-block's scale is a lane broadcast. Cached-weight compute of the Q5_K/Q8_0 layer at two tokens
207 -> 144 us. Cold, layer 23: 1 token 171 us (37.8 GB/s; 1 expert), 313 (2 experts), 1212 (8 in one pass, 42.7); 2 tokens 182
(35.5; was 198), 343 (was 384), 1292 (was 1462, 40.1 GB/s). The check (all layers 0, 6, 19, 20, 23) passes: vs the int8-rounded
reference 2e-7 (NVFP4), 4-6e-7 (Q5_K); the multi-expert pass is bit-identical to one call each.

Tried and dropped: decoding NVFP4's UE4M3 scales with vector integer arithmetic instead of the 256-entry table (bit-identical
to it for all 256 codes): the cached-weight 1-token time went 66 -> 78 us (the blends cost more than four L1 loads).

The test gained two-token rows (1, 2, 8 experts, one pass) and EKLOW_TEST_HOT=1 (the same experts every repetition: compute
without the memory). For the engine: nothing to change in how it calls experts_ffn (one call per layer application, all cold
experts and all decoding slots in it); the only host-side lever left is the thread count (12 reads 43 GB/s against 38, but the
experts' kernels did not get faster with it, and the engine's own thread submits GPU work), and huge pages for the pinned cold
memory were not tested (the pool's per-row software prefetch already covers 4 KB page starts).

## 2026-11-25 — Inkling's decode GEMVs: one launch for quantize + the projections (`xmx::matmul_fused`)

The decode GEMVs of Q|R|gate (6,528 x 2,304, 16 MB), K and V (1,024 x 2,304), O (2,304 x 3,072) and the head (200,064 x
2,304) were read at 140 GB/s in the engine's profile. Measured alone on the card (`eklow-qfmt-test --formats Q8_0 --bench
--inkling`, weights in a pool of copies so each call reads cold; 1 row, the kernels' own run times from their profiling
events, not the host's wall clock):

| matrix | matmul | quantize + matmul | GB/s of weights (matmul) |
|---|---|---|---|
| Q\|R\|gate | 50.6 us | 55.6 | 316 |
| K, V | 11.4 | 17.0 | 219 |
| O | 29.6 | 34.8 | 255 |
| head | 1.33 ms | 1.34 | 368 |

So the kernels are at the card's rate for their size: a matrix of 2-16 MB runs about 7 us of launch and ramp plus its bytes at
~370 GB/s (K: 2.4 MB = 6.4 + 5; Q|R|gate: 43.5 + 7). 2 rows cost the same within 0-4 us (Q|R|gate 53.9, O 31.8). The thread
target (1,024 to 65,536), as the first round found, changes nothing (+-10%).

**Why the engine sees 2x that.** The card is slow to start a kernel after it has idled. Calls timed after a pause on the host:
no pause up to ~50 us of gap between submissions: unchanged; a 100 us gap: K 11 -> 51 us, Q|R|gate 50 -> 62; 2 ms: Q|R|gate 87,
K 51, O 69 us; 10 ms: Q|R|gate 98, K 62, O 75. A first kernel after a gap of >= ~100 us takes ~40-50 us longer whatever it is
(the clock or power state of the matrix units, the same effect as the ramp noted at 2026-10-26). The engine's decode step
leaves the card waiting for the host between kernel groups (the CPU experts, ~13-19 ms of submissions a token), so many of its
GEMVs are first kernels after a gap: the profile's 115 us for Q|R|gate is ~60 us of kernel and ~50 of start. The kernel cannot
fix that; fewer separate launches (each of which may be a first one) and a card kept busy through the gaps can.

**`xmx::matmul_fused(q, jobs, njobs, m)`** (`src/kernels/xmx_fused.hpp`, `xmx_fused_q8.cpp`; Q8_0I, 1 or 2 rows, up to 4
matrices of one K, each job with its own fp32 activations and output): a thread quantizes the fp32 activations of its slice of
K to int8 per 32-block (the same scale and rounding as `quantize`: a half-away-from-zero round on 32 lanes), feeds the dpas from
registers and merges the K slices through shared memory as the other GEMVs do. No quantize launch, no int8 round trip, and
the matrices of a layer's projections go out in one launch (a job per matrix; the group index picks the job). A thread covers
2 adjacent 8-column groups (one quantization for both, two chunks of weights in flight) and the chunk after the one being
multiplied is loaded first. Outputs equal quantize + matmul's to 1e-5 of the largest (the K split differs; K and V bit for bit):
0 of 6,528 / 13,056 / 1,024 / 2,304 / 200,064 off.

| 1 row, device time | quantize + matmul | matmul_fused |
|---|---|---|
| Q\|R\|gate | 56.8 us | 51.5 (311 GB/s) |
| K, V | 17.0 | 12.9 |
| O | 34.7 | 29.2 (258 GB/s) |
| Q\|R\|gate + K + V (sliding layers' one input), 3 x (quantize + matmul) vs one launch | 92.7 (wall 126) | 72.9 (wall 75) |

2 rows: Q|R|gate 55.0, K 16.6, O 30.7, the three in one launch 73.3 us (3 x (quantize + matmul): 101.6, wall 138). After a
100 us gap or more it also saves what a first kernel costs once instead of three times.

Kept and rejected, from the sweeps (1 row, Q|R|gate / K / O, wall ms):
- Threads: about 512 a row in all (a work-group per two column groups and 1-16 threads splitting K by that), since 1, 2, 4, 8,
  16, 32 threads a group gave Q|R|gate 54 / 58 / 61 / 66 / 68 / 82 us (NG = 2): more threads were slower in every shape, and a
  small matrix (K: 64 groups' worth) wants 8-16 to fill the card (T = 1: 35 us, 8: 15).
- 4 column groups a thread: 68-140 us (registers spill); 1 group: 3-10% slower than 2 on the big matrix.
- Interleaving the K chunks of a work-group's threads (thread t takes chunks t, t + T, ...) instead of a contiguous slice each:
  the same times (+-1%): the loads are not limited by DRAM page locality.
- Loading the next chunk before the current one's dpas (double buffering): the same times as loading each chunk in turn; kept.
- The quantization's arithmetic is not what the fused kernel pays for: with it replaced by a bare convert (wrong results) the
  times were the same within 2 us.
- 3 to 8 rows in the fused kernel: 4 rows 64 GB/s, 8 rows 26 GB/s (the activation registers spill); not offered, more than 2 rows
  stay on quantize + matmul. The head stays unfused (the 8,000 thread groups: fused 1.49-1.59 ms against 1.33 for matmul).
- Changing the existing GEMV (`gemv_t`): at 50.6 us for 16 MB there is nothing left in it.

`eklow-qfmt-test --inkling` adds Inkling's five matrices to `--check` and `--bench` (also the fused path and Q|R|gate + K + V),
`EKLOW_IDLE_US` / `EKLOW_SPIN_US` time calls after a gap on the host, `EKLOW_POOL_MB` sets the pool of weight copies and
`EKLOW_NO_HEAD` skips the head. `xmx::g_event_log`, when set, collects the events of the int8 decode path's kernels
(quantize, `gemv_t`, `matmul_fused`) for device times. EKLOW_FUSED_NG, _T set the fused kernel's groups per thread and K
split for measuring.

## 2026-11-25 — Inkling speed, third round: decode ~18.4 -> ~21.8 tok/s

The owner: "whatever it takes to get it running fast". Three workers took the expert decode kernel, the int8 decode GEMVs
and the CPU's cold experts (their entries above and below); the lead took the small kernels, attention and the prefill
expert GEMM.

**Kept** (decode at 12k / 33k, production's shape without the checker; each step checked against llama.cpp CUDA's
continuations, top-1 32/32 or a near tie, mean KL 0.5-1.6e-3):
- short convolutions of up to 16 tokens in one launch: a work-item a (chunk, channel) walks its tokens with the last three
  inputs in registers and writes the new state itself (the two-kernel form waited for every token to read the old state):
  18.3 -> 20.0 / 17.4 -> 19.1 tok/s;
- the residual adds folded into the attention's and the FFN's output convolutions, and K and V convolved in one launch:
  20.8 / 19.2;
- Q|R|gate, K and V quantized and multiplied in one launch, and O, through the worker's `xmx::matmul_fused`: 21.8 / 21.0.

**Tried and dropped:**
- `attn::attend_few`, a plain-SYCL decode attention (a work-group per token, K/V head and block of keys, then a merge):
  correct (rel L2 ~6e-6 against the reference, against the matrix-unit kernel's ~2e-4) but slower: 71 us a sliding call
  warm against 79, 419 us a full one at 12k against 228; with splits of 16 keys, four work-items a key, 145 and 751.
- Prefetching the next layer application's sliding window of K/V into L2 while the card waits for the CPU's cold rows:
  the projections between that wait and the attention stream ~20 MB of weights through the 16 MB L2 and evict it again
  (sliding attention 6.5 -> 7.3 ms a token).
- A keep-alive kernel through those waits: a kernel polling a host-memory flag never sees the host's write (no USM atomics
  on host allocations on the A770M; the test hung until killed), and no wake-up cost after the card idles showed in a
  test (a 16 MB read: 44.6 us after 50 to 400 us of idle and after a spin alike), against the worker's measurement.
- The DSpark block drafter Inkling ships (mtp.safetensors: 3 layers, blocks of 8, a rank-256 recurrent "Markov" head over
  the target's head, reading the target at layer applications 5, 23, 41, 48): others report 1.06-1.41x at greedy decoding
  and ~1.0-1.24x at temperature 1 (fiona samples at 1) on cards that hold every expert; on fiona a verify step's union of
  experts goes to the CPU's cold path, so not now.
- The prefill expert GEMM: with n_ff 1,152 (not 768, as earlier entries assumed) it runs at ~18.5 TFLOPS at 4,096 tokens,
  near the 26B's grouped GEMMs (21-26), where eklow's dense fp16 GEMM reaches 47-56 on Q4_0 and 40-51 on Q5_K. A
  single shared buffer (four work-groups an Xe-core instead of two: 10% slower), K steps of 32 instead of 64 (8% slower),
  activations loaded from global memory at use instead of shared memory (4% slower), tiles of 128 x 256 or 256 x 128 (more
  than the 64 KB of shared memory a work-group may have) did not help. Without the per-step dequantize-and-store the GEMM
  takes 80% of the time, without the dpas and the activations' shared-memory loads 47%.

Where decode's ~46 ms a token goes now (device time, with marker overhead): the hot experts 11.4, attention 10.1 (sliding
7.4: its K/V from DRAM), Q|R|gate+K+V 6.4 (at the card's rate for their bytes), the card idle on the CPU's cold rows 4.8,
the controllers 3.3, the mixes 3.6, O 1.9, the head 1.5, the router 1.8, the norms 1.8.

## 2026-11-25 — Inkling decode: the experts' few-token path (`moe::ffn` up to 16 tokens), 0.193 -> 0.158 ms a layer

The lead asked for the hot experts' kernels at decode to reach >= 330 GB/s at one token (all 8 experts hot: layer 6 NVFP4,
layer 20 Q5_K gate_up + Q8_0 down). Measured on fiona (`eklow-moe-test`, 300 reps back to back, the card to ourselves).

**Where a one-token call went** (layer 6, 0.193 ms, 35.8 MB): `group` ~35 us (one work-group of 128 items zeroing and
filling a 128 x 128 histogram, then item 0 laying out the tiles serially), gate_up ~85 (24 MB), down ~48 (12 MB), gather and
combine ~3 and ~7. Ablations on the GEMVs (kernel run 3 times in the step, marginal cost of the extra runs; so each number is
that kernel alone): none of the decode ALU work matters, since removing the e2m1 unpack, the scale conversion, the dpas or the
A loads (separately and together) changes no time, and neither do the epilogue, the shared-memory reduction and barrier, or
the dependent `tl` loads; K splits of 2 to 12 threads and loads 1 to 3 steps ahead are flat too (4 steps spills on Q5_K).
The GEMVs are memory-pattern bound: a fit over 1 and 2 tokens gives ~3.0 us per MB (333 GB/s) plus ~12 us a kernel.

**The ceiling.** A bare streaming kernel (`block_load` of 256 B, contiguous per thread, 9,216 to 18,432 threads, back to back
on distinct data) reads 24 MB in 72 us and 36 MB in 108 us: 333 to 350 GB/s, not the 400+ of the first estimate (the 2-token
step's marginal rate reaches 400 only because its fixed costs are spread). 4,096 threads exactly is the worst shape (82-93 us
for 24 MB), 4,608 (ours) 78-80. So one token's 35.8 MB cannot go below ~105 us (>= 330 GB/s) even with no other work; the
three-kernel chain (group, gate_up, down, plus gather and combine) costs ~12 us of ramp and drain a dependent kernel on top
of its bytes, and an empty kernel ~2.5 us (device time, 1.6 us to submit).

**Kept** (`moe.cpp`):
- `group_few`: for up to 128 pairs (1 to 16 tokens) one work-group of P items; item p counts the pairs of its expert and
  those before it (its rank in the segment, in shared memory) and sums the padded segment and tile counts of the experts
  below its own; the same segments, tiles and rows as `group`, whose 128 x 128 histogram stays for longer steps. ~35 -> ~6 us.
- `Combine`: a token's rows and weights come in with one gather each and the rows' loads go out four at a time before the
  sums (the chain of scalar load, branch and block load per expert is gone); the sums keep the reference's order.

| layer, tokens | before ms (GB/s) | after ms (GB/s) |
|---|---|---|
| 6, 1 | 0.193 (185) | 0.158 (227) |
| 6, 2 | 0.297 (241) | 0.263 (272) |
| 6, 16 | 1.051 (302) | 1.028 (309) |
| 20, 1 | 0.271 (201) | 0.235 (232) |
| 20, 2 | 0.413 (247) | 0.377 (271) |
| 20, 16 | 1.894 (291) | 1.774 (311) |

At 75% of the experts hot the times are the same as all hot (the test's routing puts every pair on the card at 1 to 16 tokens
there; 50% and 25% fall as before, with the pairs left). The checks are unchanged (rel L2 3.9e-4 and 1.2e-3 medians, 4.1e-4
and 1.34e-3 max), rebased copies identical, layers 0, 6, 17, 19, 20, 23 at 1, 2, 3, 8, 16, 17 and 32 tokens, all hot and at
75, 50 and 25% hot. In the engine a decode step applies the experts 48 times: ~35 us a call is ~1.7 ms of a 54 ms token.

**Rejected** (measured, then dropped):
- Fusing three kernels into two (`group_dec` writing 8-int tiles with each row's pair; gate_up reading the fp32 activations
  itself, so no gather; down summing a token's experts in shared memory, so no combine): correct (same checks, identical
  rebased copies) but slower: 168 us at one token (layer 6) against 158, and 1.76 ms against 1.03 at 16 tokens, because
  gate_up's activation loads (64 B a row and piece, converted in the loop) cost ~15 us more than the gather saved, and a
  work-group per column unit (144) walking the tiles in rounds of 8 with a barrier each hides far less latency than a
  work-group per tile and unit. Layer 20's down (Q8_0, 288 units) gained from it alone (0.271 -> 0.243) but lost at 16.
- Activation pieces loaded with the weights a step ahead (+7%), deeper weight loads with 64-byte cache-line chunks and
  streaming L1 hints (no change), more K-split threads (flat).
- **A single kernel for the whole call** (group, gate_up, down and combine as roles of one launch, the later roles'
  work-groups waiting on counters the earlier ones increment, so the ramp and drain of each kernel overlap the next one's weight
  loads) is the one change left that could reach ~120 us at one token (290 GB/s): not built. A feasibility test of the
  mechanism (atomic counter, fence at GPU scope, polling with a bound) on this card gave correct results at 64 to 1,024
  producers but ~1 launch in 200 timed out at 4,096 producers (work-groups waiting while producers were still undispatched),
  atomics on one address cost 50-100 ns each (the counters must be spread), the fence's cost could not be separated from the
  other users of the card, and a kernel that spins is a hang risk on the production card. It needs the owner's say.

## 2026-11-25 — The expert GEMM at half occupancy (EU fusion), and the cold copies

**EU fusion.** DG2 runs EUs in fused pairs. When a kernel has a dpas under control flow the compiler cannot prove the
same for both threads of a pair, the compiler marks it `require_disable_eufusion` (in the zeinfo of an
`IGC_ShaderDumpEnable=1` build) and the card runs one EU of each pair: half the threads. Small kernels on fiona's
compiler (IGC 2.42) pin the rule: a dpas inside a loop whose trip count is loaded from memory, after an early return on
a loaded value, under a branch on a loaded value, or under a branch on the thread's id, each turns fusion off; a trip
count from a kernel argument keeps it on. Barriers, loads and stores under such branches do not matter by themselves.
- The expert GEMM had all of these (a work-group past the tile list returned, the step count was `live ? kst : 0`, each
  dpas sat under a check of the thread's rows): with them gone (work-groups past the list repeat the last tile, every
  thread multiplies its padding rows too, the grid is the tile count read back once a call) and steps of 32 K (two
  work-groups an Xe-core), gate_up / down at 4,096 tokens went 19.3 / 9.6 -> 7.7 / 4.0 ms on layer 6 (~45 TFLOPS) and
  20.0 / 9.5 -> 8.2 / 4.2 ms on layer 20. The dense fp16 GEMM, run on the same buffers for comparison, does 55 TFLOPS.
  Prefill 888 -> 1,035 tok/s at 12k, 872 -> 1,006 at 33k, the logits unchanged.
- How it was found: the GEMM's dpas-and-shared-memory loop alone took longer than the whole dense GEMM on the same
  shapes, though the two loops compile to the same instructions; padding the dense GEMM's shared memory to 64 KB (one
  work-group an Xe-core) slowed it 1.46x while the expert GEMM did not change, so the expert GEMM already ran at half.
  Tried before and dropped on the way: 256-row tiles, single buffers, activations from global memory, the larger
  register file (the property did not apply), flushing fp16 subnormals, random activations, the clock (1,600-1,800 MHz
  in both).
- The decode GEMV (`Gemv`) keeps fusion off: with it on (rows a tile from the host, the last tile repeated), the
  NVFP4 scale-after path, which feeds the e2m1 codes to the dpas as fp16 subnormals, gives wrong results (rel L2 ~0.7)
  though the floating-point control register is set alike; Q5_K / Q8_0 were right and 6% faster at one token.
- Still off: every attention kernel (`Flash`, `FlashGroup`: the block loop runs between loaded bounds) and the int8
  GEMVs of `xmx` (`gemv_t`, `gemv1`, near the card's bandwidth already).

**The cold copies.** With the GEMMs 2.5x faster, staging the cold sets is a fifth of prefill: skipping the copies
(timing only) takes 12k from ~1,030 to 1,268 tok/s. A step copies ~13 GB (the non-looped layers keep 32-52 of 128
experts on the card, cold sets of 340-612 MB; the looped ones 69-95, 148-264 MB, copied once a pass). Host-to-card
copies slow the kernels beside them whatever runs them: on the copy engine (now used, `rt::CopyEngine`, ~+1.5%) the
expert GEMM runs 3.5x slower at full rate, and the loss is a fixed ~61 ms of the card's time a GB copied at any rate
from 1 to 11.7 GB/s (so pacing the copies cannot help), with the copy into uncached memory, from huge-page host memory,
the clock unchanged; card-to-card copies cost nothing. What helps is copying less a token: steps of 8,192 tokens give
1,087 tok/s at 12k (decode 22.2 -> 21.9: the larger step's buffers take 92 experts off the card).

## 2026-11-25 — Where Inkling's decode goes (the tracer), and what did not help

**Measuring.** The fine profile (EKLOW_PROFILE_FINE's marker kernels) slows decode 22.2 -> 18.2 tok/s and spreads the
markers' cost over the kernels around them; it had put attention at ~10 ms a token. The tracer (eklow-engine-run-inkling
with EKLOW_TRACE=1: a timestamp written after every kernel and copy through the Level Zero tracing layer) gives a step
of ~44 ms at 12k as ~1,500 commands:
- the experts ~10.6 ms (gate_up GEMV ~130 us a layer in place, down ~46, grouping, gather and combine ~13 each);
- the int8 projections ~7.7 ms (Q|R|gate+K+V ~125 us in place against 73 us alone, O ~37);
- attention ~6.8 ms (the flash kernel ~95 us a call on average, its fold and merge ~17 us each, the K/V write 12);
- the card waiting for the CPU's cold rows ~4.7-6 ms (the copy after each layer's cold pairs);
- ~1,200 small kernels at 11-20 us each, ~16 ms: the depth mixes (119 calls), the RMS norms (154), the controllers
  (192), small fp32 matmuls (112), short convolutions, routing, packing, the heads' norms, the gates.
With the CPU's cold experts left out (EKLOW_SKIP_COLD=1, timing only) the host has the whole step submitted after 4.7
ms and the card takes 40.5: decode is bound by the card's own timeline, not by the host.

**Tried and dropped:**
- The cold pairs on a worker thread, the card waiting for them on a host-signaled Level Zero event so that the host
  submits the next layer meanwhile: correct, no faster (22.2 tok/s): the host was not on the critical path.
- Polling the routing's event instead of waiting on it: no difference.
- Attention's query and R tiles made inside the split kernel instead of by two kernels before it: correct, no faster
  (76 us a sliding call either way: the kernel grew by the two it replaced). Merging the splits in the kernel, the last
  work-group of a tile merging after a counter: wrong rows (stale partials) and 207 us a call (the merge is serial).
- The depth mix of a decode row in one launch (every work-group summing the whole row, then writing its slice): 37 us,
  then 32 us with its loads unrolled, against two launches of ~16 us: the same.
What is left is the count of dependent small kernels each costing ~11-20 us on the card; merging two dependent ones
does not shorten the chain. Next for decode: launching independent ones together (the controllers and norms of a full
layer's three inputs), or fewer stages per layer.

## 2026-11-25 — Inkling's prefill attention with EU fusion on: slower, dropped

FlashGroup runs with EU fusion off (its loader threads, its loop between loaded bounds and its `active` tiles put dpas
under control flow the compiler cannot prove uniform). FlashGroupU, its fusion-safe form for Inkling (every thread
loading and computing, a block loop of a count from the host, padding tiles computing a duplicate and storing nothing,
the bias helpers without their early exits), compiled with fusion on and ran correct, but slower, per 2,048-token
chunk: sliding 5.4 ms against 4.2, full at 12k 54 against 34 (it computed the bias of every block, where FlashGroup
skips the blocks past the extent). Aligning the loop to each group's last block, so that the bias's blocks are the last
of every group's loop (two loops, without and with it), and storing the next block at the end behind a third barrier:
3.5 KB of spills, 7.3 and 62 ms, and wrong sliding rows near the start (keys before position 0 inside the window).
FlashGroup's dedicated loaders cover the loads' latency that the compute threads cannot; the fusion it lacks does not
make up for them in a loop of two barriers a 16-key block. For long prompts the better way is the segmented attention of
the 26B's global layers (two GEMM-shaped kernels a segment, ~31 TFLOPS against ~10), the bias taken for the last
`extent` keys of each row apart.

## 2026-11-25 — Inkling M5: vision, its tower off the card between images

**Ground truth.** llama.cpp c74c71a6's mtmd (the M0 build, `eklow-oracle --mmproj --image`, `--clip-tensors` for each
stage) on Unsloth's `mmproj-F16.gguf` (the model's revision, 635 MB), five synthetic pictures: 60 x 44 (4 tokens),
800 x 480 gray text (240), 640 x 640 shapes (256), 517 x 333 (117, padded), and a 3,200 x 2,400 JPEG resized to 972
tokens under a 1,024-token budget. Each case keeps the tower's stages, the image's rows and the prompt's last logits.

**The tower** (`image/inkling_image`, `model/vision_inkling2v`): mtmd's inkling2v. The picture at its own size, each side
padded to a multiple of 40 with -1 before the normalization ((x - 127.5) / 127.5), or past max_tokens x 1,600 pixels
resized (bicubic) to calc_size_preserved_ratio's size first; 20 x 20 patches, a CLS token, the 32 x 32 learned position
grid resized bilinearly (ggml's half-pixel centers), 23 ViT layers (LayerNorm with biases, Q|K|V stacked with biases, 2D
RoPE: a head's first 32 dims by the patch's column, the last 32 by its row, theta 10,000, CLS at 0 and patches from 1;
layer scales; GELU-erf), the CLS dropped, 2 x 2 patches merged (top left, top right, bottom left, bottom right) and two
linears to 2,304. The linears on the fp16 GEMM, attention on `vision_attn`. Against llama.cpp: the embeddings before the
first layer within 1e-6, the image's rows ~1e-3 median relative L2 (2e-2 at most, in the 972-token picture).

**The text side.** llama-server with Inkling's projector makes an image_url part a media part, its own block in any role
(`common/parsers/inkling.cpp`'s `inkling_split_media` takes the marker out of its text block), and mtmd opens it with
`<|content_image|>`: `<header><|content_image|>`, the rows, `<|end_message|>`. The rows are not normalized (llama.cpp
norms only token batches), so the engine puts them in after the token norm; they decode causally, so a chunk may hold
part of an image. The template port renders a placeholder that the parser expands; five image requests render
byte for byte as llama-server's, the 41 M0 cases still do. Through the engine the last logits match llama.cpp's on the
five pictures (KL at most 4e-10, top-5 equal), and the greedy answers read them (the invoice's total, the shapes and
colors, the JPEG's text).

**Card memory.** Resident, the tower took 999 MiB beside the engine at a 1,024-token budget (635 MB of weights, the rest
activations): 248 more experts went to the CPU and decode fell from 21.6 to 20.1 tok/s. Images are encoded with the
scheduler held, when the engine's eight step buffers (75.5 MB each at 8,192-token steps) hold nothing, so the encoder
borrows them for its activations, and its weights live in pinned host memory, copied in a layer at a time on a queue of
their own (two slots, layer l + 2 copied when layer l is done; the projector after the last layer). The tower then holds
1 MiB of the card: 1,663 cold experts with `--mmproj` and 1,661 without, decode 21.9 and 21.7 tok/s. The copies (~600 MB)
add 45-50 ms an encode: 66 ms at 4 tokens, 102 ms at 256, 267 ms at 972 (resident: 15, 58, 222). The server caches the
last six images' rows, so a conversation's images are encoded once.

**The budget.** `--image-max-tokens` (llama.cpp's name; `--image-tokens` stays the Gemma towers'), 1,024 by default
(~1,280 x 1,280 pixels), where llama.cpp's default is 4,096: the borrowed buffers hold an encode of up to ~1,100 tokens
(its widest activation, the FFN's 4,096 columns, is 72 MB at 1,024). A larger budget would need the MLP in row blocks.

## 2026-11-26 — Inkling on Level Zero's v2 adapter, and uploads by kernel

**Why.** llama.cpp's PR 33060 fuses Inkling's short convolution, depth mix, loop controller, L2 clip and situ chains on
CUDA (decode +28-31%, 5,745 -> 2,584 launches a token), and Betelgeuse (a native CUDA Inkling engine on an RTX 3060, 45
tok/s decode) has, by its CUPTI profile, ~2 ms of a 19 ms token in those small ops, where eklow's tracer puts ~16 ms
(DECISIONS 2026-11-25, "Where Inkling's decode goes"). So first: what does a small dependent kernel cost on the A770M?

**The floor.** A chain of 2,000 dependent tiny kernels (a row of 2,304 floats each), host-timed: 4.3-5 us a kernel on
the default adapter (9 us for a one-work-group norm); ~2 us (~4 for the norm) with driver in-order lists
(UR_L0_USE_DRIVER_INORDER_LISTS=1) or the v2 adapter (SYCL_UR_USE_LEVEL_ZERO_V2=1); a SYCL graph's replay 1.9-2.9 us,
no better than v2; batched regular lists (UR_L0_USE_IMMEDIATE_COMMANDLISTS=0) worse. On the step at 12k in production's
shape: decode 21.7 -> 23.9 tok/s on v2 (+10%), 23.1 on in-order lists; prefill 1,088 -> 1,170 (+7.5%).

**What in-order lists broke.** Decode under them ran each step on the previous token's embedding, bit for bit, even
with a q.wait() after the upload: a memcpy into device memory the card had read before left its kernels reading the old
contents. Rewind (logits off by 48) and the vision tower were wrong too. eklow now copies by kernel where the card reads
after (`kernels/kcopy`: a kernel's writes go through the card's caches): the embedding rows read from pinned host
memory by the dequantizing kernel; the step's arrays (tokens, slots, positions, bases, logit rows, tiles, page table)
staged in pinned memory and copied by one launch instead of eight memcpys; image rows; checkpoints and slot resets; the
device-to-device copies; the vision tower's uploads and host weights; and the CPU's cold rows added from host memory
with no copy. In-order lists still break decode and the tower after that (not traced further); eklow does not use them.

**v2.** It was correct before these changes too: its logits differ from the default adapter's bit for bit, first
because it leaves more memory free (5 more experts on the card, 1,653 cold against 1,658), and with the same placement
(EKLOW_PLACEMENT_FREE_MB, for checks) still by rounding (likely the work-group sizes the runtime picks), but they are as
close to llama.cpp (decode KL 3e-4 to 1.3e-3 on M0's three prompts, both adapters), deterministic run to run, with the
twin and rewind checks exact; EmbeddingGemma's text and image embeddings and the reranker come out bit for bit the
default adapter's, and the vision tower is as accurate. eklow-server (for Inkling) and eklow-engine-run-inkling set
SYCL_UR_USE_LEVEL_ZERO_V2=1 unless it is set. Through the server in production's shape: a 12k prompt prefills at
1,347-1,400 tok/s against 1,303-1,318 and decodes at 24.1-24.2 against 22.7; a short prompt decodes at 23.0 against 22.3.

**The twin check had been wrong since M3**: with the same prompt in both slots, slot 1 decoded the prompt's own tokens
as filler instead of the continuation, so the two slots were compared on different sequences (top-1 4/64). Not the
engine: fixed, 64/64 and KL 0.

**Next.** The fusions, as PR 33060's: a work-group a row doing a chain's norm, dot products, softmax and sum with one
barrier (eklow's fused depth mix of 2026-11-25 split the row over work-groups that each repeated the reductions: 32 us
against two kernels of 16). Then attention (6.8 ms a token at 12k, against Betelgeuse's 1.5-2.6 ms at short context and
16K), and decode's use of the prefill workspace for more experts (Betelgeuse's dual phase).

## 2026-11-26 — Inkling decode on the v2 adapter: fusions, batching and int8 K/V measured, none kept on

**How measured.** One 31-step decode at 12k varies by about 3% run to run on fiona (two identical runs: 22.9 and 21.8
tok/s). The comparisons below are interleaved A/B runs of one binary switched by the environment: 160 greedy tokens after
the 12k prompt, the same experts placed (EKLOW_PLACEMENT_FREE_MB), three rounds, where the two sides agree within ~0.5%
when nothing differs. eklow-engine-run-inkling now prints --generate's speed.

**llama.cpp PR 33060's fusions, made for DG2.**
- The depth mix of decode rows in one launch (a work-group of 1,024 a row, its elements of every state held in
  registers and loaded at once, one barrier for the sums and one for the weights): correct, 10.4-16.8 us alone against the
  two launches' 11.9-17.9 (slower at two rows), and in the step 24.1 -> 22.7 tok/s.
- The routing kernel writing the cold path's host copies (ids, weights, the 2,304 inputs) instead of pack_host: 23.0.
- The attention gate applied in the output projection's loads (matmul_fused): 23.5.
- Merging up to 40 splits without the fold: 23.7.
- All four: 21.7.
Each traded parallel width for a launch. On the A770M a narrow kernel's own latency (a reduction, a barrier and a write
cost ~3-4 us inside a kernel; a launch ~1.7 on v2) is more than the launch it saves. Making the attention's query and R
tiles in one launch was neutral; not kept either.

**Independent kernels in one launch.** Alone they win: three one-row norms cost 15.8 us as three launches against 5.3
as one, three controllers 22.4 against 11.1, three 32 x 2,304 products 10.6 against 3.7. Their multi-job forms pay for
picking the job: from a struct or an array indexed at run time it sits in private memory (the controllers' three jobs
took 198 us); with each pointer a separate scalar picked by comparisons, 6.4, 17.0 and 4.4 us. In the step (the three
attention inputs' controllers and norms on the layers with the loop's messages, the full layers' three norms, the sinks
with the dynamic taps) decode went 23.5-23.7 -> 23.1-23.3, and with the norms and the products alone 23.6-24.0 -> 23.3-23.5.
In the step each controller streams 2.4 MB of fp32 weights (bandwidth-bound already), and after each wait for the CPU's
cold rows the card waits for the host to submit what follows, where a launch of ~25 arguments costs more. Not kept.

**int8 K/V on the full layers** (`Config::kv_int8`, eklow-engine-run-inkling --kv-int8; attention's biased kernels now
instantiated for int8 caches, a scale a 16 values). The caches go 2.63 -> 1.76 GiB, which puts 212 more experts on the
card (1,678 -> 1,466 cold): decode 23.9 -> 24.2 tok/s (+1.3%), prefill +3-5%. Its attention output is ~1.5e-2 off the
fp32 reference a row, against fp16's 2e-4 (Inkling's scores reach 40, so K's rounding comes through the softmax
sharpened), and against llama.cpp the decode logits' KL goes 1.3e-3 -> 3.2e-3 at 12k and 2.8e-4 -> 4.1e-4 at 33k, top-1 32
-> 31 of 32 at both. Off; eklow-server still refuses --kv-int8 for Inkling. It also shows that more experts on the card
no longer buy much decode: the cold path's remaining time is spread over many rarely-used experts.

**What is left for decode** (~41.5 ms a token at 12k on v2): ~1,500 dependent kernels whose cost is now mostly their own
latency rather than the launches; the sliding attention's flash kernel, which reads its 4.2 MB at ~127 GB/s (33 us a
call; a plain-SYCL kernel lost, 2026-11-25, so it needs a new ESIMD one); the CPU's cold rows; and the MTP drafter, which
waits on the cold path (2026-11-25).

## 2026-11-26 — Inkling M6: speculative decoding with incoai's DFlash 2 draft, the reference

**The draft.** incoai/Inkling-2-Mini-DFlash2 (4f9088ea, Apache-2.0): DFlash 2 as eklow ran it for Qwen3.6 in October
(z-lab's design: `fc` over the target's features, five Qwen3 layers with two-tap dynamic convolutions around attention
and MLP, all sliding over 2,048 positions and non-causal in the block, blocks of 8, the candidate selector of rank 256 over
the top 16), 32 query heads over 8, RoPE base 10,000, and three Inkling things: the features are the stream at the input
of layer visits 5, 23 and 41 and the final norm's output (visit 48), as llama.cpp's DSpark capture (#32218) takes them;
the target's embedding rows go through Inkling's token norm; the final softcap (30) applies to the selector's scores after
its correction, not to the logits. llama.cpp supports the pair since #33073 (55d48281, 2026-11-26), whose converter
writes the draft's GGUF (82 tensors with the borrowed token norm, the selector's codebooks cut to the 200,058 real tokens).
The one target tensor the converter reads, `model.llm.embed_norm.weight`, was fetched from the checkpoint's shard by its
safetensors offsets: bit for bit the GGUF's `token_embd_norm`.

**What a verify costs on fiona** (eklow-engine-run-inkling --block-time: 64 greedy tokens, then from the prompt's end the
same tokens in steps of K, one slot, v2 adapter): at 12k a step of 1 token 40.3 ms, 2 tokens 52.1 (1.27 x), 4 71.4 (1.74
x), 8 98.7 (2.41 x), 16 151 (3.68 x); the 67-token prompt the same within 2%. The step's union of experts and the CPU's cold
pairs grow far less than the tokens: decode is latency-bound.

**The reference acceptance** (llama.cpp 55d48281 CUDA on the 4090, llama-server --spec-type draft-dflash2
--spec-draft-n-max 7, the UD-Q4_K_M target and the BF16 draft; z-lab's protocol, tools dflash2_accept.py, 16 requests
a dataset, up to 2,048 tokens; tokens per verify step):

| sampling | GSM8K | HumanEval | MT-Bench |
|---|---|---|---|
| temperature 1, top-p 1 (Inkling's) | 4.32 | 3.93 | 3.79 |
| greedy | 5.07 | 4.89 | 4.59 |

Inco's card (SGLang, the original weights, temperature 1): 4.96 / 4.80 / 3.90.

**What it should give on fiona.** At ~4 tokens a verify of 8, a step of 98.7 ms plus ~6-8 ms of draft (5.6 ms a block for
Qwen's six-layer draft on the A770M in October) is ~37 tok/s against 24.8; with the per-position acceptance this implies
(~0.81), blocks of 5 or 6 (verify 77-84 ms, ~3.4-3.6 tokens) give ~40 tok/s, ~1.6 x.

**Work on branch `inkling/dflash2`.** DFlash 2's convolutions and selector restored from before 9548266 (the removal
with Qwen3.6), with Inkling's additions: the raw visit ids, the post-correction softcap, the token norm, target tables
taken by their first 200,058 rows, the head's logits at the head's own stride (the selector's top 16 assumed rows of the
vocabulary's width). Compiles; not yet checked against a reference.

## 2026-11-26 — Inkling M6 through the engine and the server: speculative decoding works, ~1.4-1.8x

**The engine's part.** `Config::capture_ids` names the draft's features by layer visit (the stream at a visit's input; the
last id, the final norm's output, which needs the depth mix of the output computed for the captured rows only); a chunk
asks for its last `capture_rows` rows, and `capture()` hands the step's rows (fp32 on the card, each with its slot and
position) to the draft. A verify chunk (`Chunk::verify`, at most `kVerifyRows` = 16 rows a step) keeps the short
convolutions' state after each of its rows (their only per-token recurrence; 48 applications x 16 rows x 3 x 6,656 fp32,
61 MB), and `truncate(slot, length)` restores the state of the kept row and drops the rest; K/V past the kept length is
overwritten by later tokens. The draft reads the engine's head and token table.

**Rollback is exact.** eklow-engine-run-inkling --draft compares speculative greedy decoding with plain greedy decoding
from a checkpoint at the prompt's end, row by row; with oracle drafts (EKLOW_SPEC_ORACLE: the plain run's own tokens; cuts
at random places; garbage after the cut) every token is plain greedy's and the rows' KL is ~1e-3 (the batch shape's
rounding), so a rejected token leaves nothing behind.

**The draft is right.** Greedy GSM8K acceptance through the engine 5.39 / 4.83 / 4.70 / 4.65 tokens a verify on four
requests, llama.cpp 55d48281's on the same four 5.13 / 5.09 / 5.61 / 4.88. Its block takes 4.7 ms, injecting a step's rows
0.4, truncating 0.2.

**The scheduler** drafts in steps that read no prompt: per generating slot a block of its request's size (2 to 8; two
slots' blocks fill the 16 rows), the walk at the request's temperature (`serve::walk`, its own generator seeded from the
request's), verified by the lossless acceptance (`serve::verify`) with the tool grammar cloned row by row, so a drafted
token the grammar forbids has probability zero. Committed rows (prefill's last `window`, decode tokens, a verify's kept
ones) go into the draft's context; a request that never speculates (`"speculative": 0` or a sampler without a stated
distribution) captures nothing. eklow-server takes `--draft` and `--draft-block` (6 by default) for Inkling, and reserves
the draft's file size plus 256 MiB of card before the experts are placed.

**Through the server on fiona** (production's flags and side models, blocks of 6, GSM8K chat requests; decode tok/s):

| | request 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| temperature 1, speculative | 35.0 (4.31 a verify) | 26.4 (3.65) | 23.8 (3.41) | 28.4 (4.04) |
| the same server, `"speculative": 0` | 19.0 | 18.4 | 17.4 | 18.9 |
| greedy, speculative (first round) | 36.5 (4.26) | 32.8 (3.80) | 35.4 (4.29) | 31.9 (3.65) |
| greedy, a server without the draft | 22.1 | 22.2 | 20.8 | 22.2 |

Tool calls, an image request and two requests at once (both slots verifying in one step: 20.7 and 22.2 tok/s each) come out
right. A second round of the greedy runs gave the draft's server 10-13% less on every request, plain and speculative,
while the plain server's second round matched its first: the card's clock under a longer hot run, most likely.

**What the draft costs plain decoding** (eklow-engine-run-inkling, 12k, 160 greedy tokens, interleaved, fixed placement):
24.0 tok/s without it, 23.1 with 0.77 GiB less for experts (-3.9%), 22.6 with the draft loaded and every token captured and
injected (-1.9% more, ~0.8 ms a token). In the server the draft's reservation put 231 more experts on the CPU (1,884 cold
against 1,653): plain decode ~5% slower. The reservation is ~250 MB more than the draft uses (it leaves 1.02 GiB free
where the engine's margin is 1 GiB); trimming it, and the draft's own 714 MiB, is open.

**Open for M6:** the block size at temperature 1 (6 against 4, 5, 8), depth (12k, 33k), `eklow-spec-test`'s chi-square
through the server, the draft's pin in nix/models.nix and the module's `draft` for Inkling, then /etc/nixos.

## 2026-11-26 — Inkling's full layers' prefill attention in segments: 1.9-2.25x at depth

Profiled at 33k (eklow-engine-run-inkling --profile, 32,950 tokens in 8,192-token steps of 1,024-token chunks), prefill was
28.0 s, of which attention 9.5 s: the 8 full applications 6.65 s (~8 TFLOPS) and the 40 sliding ones 2.8 s (~6). The 26B's
two-GEMM segment path (2026-10-27, ~31 TFLOPS at head 512) now runs Inkling's full layers' chunks of 64 tokens or more,
with the bias and the sink (llama.cpp's PR 33063 does the bias in its CUDA flash kernels; eklow's FlashGroup has had it in
its kernel since M2, the question here was speed).

**What head 128 needed** (`eklow-attn-test --inkling`, 1,024-token chunks at 33k; per 4,096-key segment of 7-8 heads):
- **Every K/V head in one launch.** One head's P.V is 12 work-groups at 1,024-token chunks. The probabilities and
  statistics of all 8 heads (~240 MB) live in the MoE scratch, idle while attention runs on the same in-order queue
  (`moe::lendable`, `attn::Scratch::lent`): no card memory taken from the experts. Heads one at a time: 6.4 TFLOPS.
- **Q.K^T as its own kernel** (`SegQK128`). The general kernel at head 128 is 4 K blocks of staged pipeline, four barriers
  and one work-group a core: 3.15 ms. Knocking parts out showed the epilogue was 1.5 ms of it, and an IGC shader dump
  (`IGC_ShaderDumpEnable=1`) why: the bias's dpas under branches on loaded values turned EU fusion off (half the threads),
  and the epilogue's 64-lane temporaries beside 64 accumulator registers spilled 1.9 KB (9.4 KB without the bias, which
  ran 5x slower still). The kernel now stages the work-group's 128 keys once (32 KB, one barrier, two work-groups a core),
  loads Q from L1, keeps each thread's maximum and sum over its 32 keys (no exchange), and works on 8-lane slices a row:
  no spill, fusion on, 0.70-0.84 ms.
- **The bias apart.** Key tiles before every row's extent need neither bias nor mask; the host launches the band (at most
  17 of 256 key tiles at 33k) as the `BAND` form, which adds the bias on the matrix units straight into the scores: a dpas
  for each distinct position among a tile's 8 rows (at most 4) with R's other rows zeroed, against the table at that
  position's alignment (`bias_table8`: the table at all 8 alignments, 278 KB, built each call). That form still spills
  9.6 KB (its 16 table loads), which matters for the first chunks, whose keys are all in the band.
- **P.V computes the tiles' factors** (exp(m_tile - m_new)) from the maxima as it stages them, so that the combining step
  writes no betas and all 8 heads' statistics fit the lent memory (7 did, which left the eighth a mostly idle launch).

| depth | FlashGroup | segments | |
|---|---|---|---|
| 12k | 18.4 ms (8.1 TFLOPS) | 14.2 ms (10.4) | 1.29x |
| 33k | 49.5 ms (8.2) | 26.0 ms (15.6) | 1.90x |
| 65k | 98.9 ms (8.2) | 43.8 ms (18.5) | 2.26x |

A segment's kernels at 33k: Q.K^T 0.79-0.84 ms, combining 0.20, P.V 1.27-1.41 (~20 TFLOPS). Rows against the reference as
before (rel L2 median 2.45e-4, max 2.37e-3; the gate is 2e-3 / 1e-2); the Gemma shapes' gates unchanged.

**In the engine** (33k, the same placement): full-layer attention 6.66 -> 4.21 s, prefill 1,184 -> 1,261 tok/s; at 12k
unchanged (1.0 s; its chunks are mostly band). Logits against llama.cpp: 12k top-1 237/256 and median KL 5.6e-3
(FlashGroup 235, 6.7e-3), 33k 114/128 and 2.6e-3 (115, 2.5e-3). Decode does not use the path. EKLOW_ATTN_NO_SEGMENTS=1
puts the full layers back on FlashGroup.

**Next:** the band form without spills; P.V with V alone in shared memory (two or more work-groups a core); the
combining folded into P.V. The same shader dump shows every Flash and FlashGroup kernel with EU fusion off: decode's
attention (0.57 ms a full layer at 33k, ~236 GB/s) and the sliding layers' prefill (2.8 s at 33k) are the next ones.

## 2026-11-27 — Inkling decode: the sampler, the cold path's round trips

Through the server at temperature 1 with top-p 0.95 (the README's run, 2026-11-26) decode was 16.4 / 15.0 / 14.3 tok/s at
8k / 32k / 60k against ~24 greedy, and the draft gained nothing. Then a step's profile at 12k (eklow-engine-run-inkling
--profile --block-time; EKLOW_STEP_TIMING; ms a step):

| | the CPU's cold pairs | hot experts | projections | inputs | router | attention | O | head |
|---|---|---|---|---|---|---|---|---|
| decode, 1 token (44 ms) | 9.95 (wait) | 9.86 | 5.86 | 3.75 | 3.06 | 4.21 | 1.94 | 1.47 |
| verify, 6 rows (95.5 ms) | 41.3 (wait) | 20.9 | 7.96 | 4.53 | 3.80 | 7.45 | 2.55 | 1.54 |

and with the cold experts left out (EKLOW_SKIP_COLD) a token takes 30.5 ms and a verify of 6 51.7: the cold path added 12
and 40 ms, about all of the CPU's time, as if it did not run beside the card's hot experts at all.

**The sampler.** Its top-p sorted every candidate when no top-k ran first: 200,058 for Inkling, 14.2 ms a token on
e-workstation (~18 on fiona), and once more for each drafted row of a verify. Now nth_element finds the largest k (512,
then x8 until their probabilities reach top-p) and sorts those: by_logit breaks ties by id, so they are the full sort's
first k with the same running sum, the same nucleus bit for bit. 1.33 ms at top-p 0.95 (~87 kept), 1.49 at 0.99 (~450).
`tools/sampler_test` gained `--bench` (real logits) and Inkling's settings; all 18 chains match llama.cpp's candidates bit
for bit over 262,144 and 4,096 tokens, and their draws by chi-square. A verify's rows' distributions (~1 ms each at a full
vocabulary, mostly the 200,058 exps) now run in parallel on forks of the sampler, the rows' constraints asked for in order
up front as far as each drafted token is allowed (`eklow-spec-test`: all 63 checks).

**The cold path's round trips** (at 12k; decode tok/s, verify of 6 in ms):
- The pool's workers spun 400 us after a job and then slept; layer applications come every ~0.6-0.9 ms, so each one paid a
  futex wake for all of them. 3 ms (Engine's pool; EKLOW_POOL_SPIN_US): the CPU's part 11.4 -> 9.4 ms a token, decode 23.2
  -> 24.4, verify 96.7 -> 91.5.
- A step of several tokens ran each cold expert as its own pool call; `cpu::experts_ffn_pairs` takes them all, each with
  its tokens, in one pass: verify 4 / 6 / 8 rows 75.0 / 91.5 / 106.1 -> 73.4 / 89.0 / 103.1, results bit for bit the same.
- The host sees the pack's event ~200 us after the pack (the device profile: the stage from the routing to the cold rows'
  add is ~412 us a layer application, the hot experts' 205 plus the CPU's 196 in series). Waiting on the event, polling it
  through SYCL, polling Level Zero's zeEventQueryStatus on its native handle, waiting before the hot experts are submitted,
  and `ext_oneapi_prod()` after them all gave the same or worse. A flag written by a kernel after the pack came before the
  pack's data (other tokens: the host read stale routing). A kernel of bounded busy work through the wait added its whole
  length: kept out. What works: the host marks every word the pack writes with a NaN no activation, weight or id is, submits
  the queue (`ext_oneapi_prod`: a spinning host makes no runtime call that would) and spins until no mark is left, each word
  checked on its own (after 0.2 s, the event). For 4 rows or more: verify 4 / 6 / 8 / 12 / 16 rows 73.5 / 88.9 / 102.6 /
  129 / 160 -> 70.2 / 80.0 / 91.9 / 113 / 138 ms, the same tokens and logits. For 1-3 rows the words arrive no sooner than
  the event, and watching them made a token ~3x slower (a system-scope fence in the pack and padding its last line changed
  nothing): those steps wait on the event.

Together (eklow-engine-run-inkling, 12k, fixed placement): plain greedy decode 23.2 -> 24.4 tok/s, speculative greedy in
blocks of 6 34.0 -> 37.3 tok/s (3.84 tokens a verify, the same tokens). A verify of 6 is now ~80 ms where the card's own
part is ~52: its hot experts' union (20.9 ms) and the CPU's cold union are what remain, both at their memory's rate.

## 2026-11-27 — Inkling: blocks by acceptance, the kept checkpoint, and where decode stands against the 26B

**Blocks by acceptance.** On a document's questions with thinking on, the draft keeps ~2.2 tokens a verify (GSM8K: 4.3-4.8),
so blocks of 6 barely beat plain decoding (8k: 24.7 against 22.4 tok/s; 32k: 20.6 against 21.2). With no block asked for,
each request now takes the block that gives the most tokens a unit of time at its own acceptance so far (`adaptive_block`:
(1 - a^B) / (1 - a) over the verify's cost, 1 / 1.28 / 1.58 / 1.71 / 1.85 / 1.95 / 2.10 / 2.24 decode steps for 1-8 rows
at 12k, plus 0.11 for the draft's block; a decayed estimate of a with a prior of 0.8). Through the server: 8k 25.2, 32k
22.2 (plain 22.5 / 21.3); GSM8K chat requests at Inkling's sampling 32.9-37.1 tok/s (4.3-4.8 tokens a verify).

**The kept checkpoint.** Each slot keeps one checkpoint where the prompt's system messages end (the first `<|message_user|>`,
2,048 tokens in or more), replaced only by another such: a new conversation with the same system prompt and tools resumes
there. 8k system prompt: a second conversation's first token 1.96 s against 8.58 s cold. A next turn resumes from its last
prompt's end as before (or from the kept one when another conversation took the slot in between).

**The decode MoE GEMV with EU fusion on: wrong, and no faster.** Like the prefill GEMM before 2026-11-25, all decode GEMV
variants ran with fusion off (the early return past the tile list, the tile's row count picked under a branch, the K
split's return). With work-groups past the list computing the last tile and the row count chosen by the host, fusion was
on, but the outputs were wrong (rel L2 0.6-0.8 against the reference; each change alone with fusion still off was right;
storing nothing past the list, or an even K split for down, did not help) and the call took 136 against 139 us: this
kernel is not held by its thread count. Kept as it was.

**Against the Gemma 4 26B A4B on this card** (2026-10-27, through the server): prefill 1,631 / 1,529 tok/s at 8k / 32k,
decode 37.6 / 34.9 plain. Inkling now (2026-11-27, the same method, the draft loaded): prefill 1,531 / 1,415, decode plain
22.5 / 21.3, with the draft 25.2 / 22.2 on thinking over a document and ~33-37 on GSM8K-like text. Its decode step is 48
layer applications against 30: the card's own part is 30.5 ms a token (hot experts 10.6, the Q|R|gate/K/V projections
4.9, attention 4.0, mixes, controllers and norms ~5.5, O 1.5, head 1.5), and the CPU's cold experts add ~10 ms that a
single token's step cannot overlap (verify steps of 4 rows or more now do). The hot experts' decode call runs at ~260 GB/s
in isolation (group 11 us, gather 9, gate_up 88, down 50, combine 12) and ~220 us a visit in the step.

## 2026-11-27 — The end of a turn under the tool grammar, with the draft: two failures in production

**What happened.** fiona ran eklow b0f7351 with the draft from ~21:30. At 21:39 and 21:41 eklow-server died ("terminate
called after throwing ... sampler: no token allowed"; house chat saw EOF). After 09ddb12 (deployed 22:29) it stopped dying,
but tool-using requests failed with the same message.

**Why.** The draft proposes the end of a turn like any token. Inkling's tool grammar accepts an end-of-generation token
(199999, 200006) where the turn may end and then allows nothing (`M_Done`). A verify asks for the row after each drafted
token: past a *rejected* end token the row is never needed, but since bd4b61e the rows are computed up front on threads,
and the empty set's exception left a thread (std::terminate); past an *accepted* one the row was needed, and its
exception failed every request of the step (from 1ea66e4 on). Every house chat request carries tools, so nearly every
turn that ended on a drafted end token failed.

**Why the testing missed it.** Every check of the draft through the server ran without tools (GSM8K, document questions,
the benchmarks, the kept checkpoint) but one request; without tools there is no grammar and no row that allows nothing.
`eklow-spec-test`'s grammar is synthetic and has no ended state.

**The fixes.** 09ddb12: a row's failure is kept and raised only if the row is needed. bb5b174: a row past an ended grammar
is unconstrained (nothing there is kept: on_token ends the request at the end token, as plain decoding does), and a request
whose sampling or verify fails ends with that error alone, the step's other requests going on.

**The check that was missing**, now done: the sandboxed replay (real moments with son-of-anton's tools, played to their end)
through eklow-server with production's own arguments. The deployed 09ddb12: 0 of 8 episodes (16 failed requests). bb5b174:
47 of 48 pass (M4, without the draft: 40 of 41), 0 failed requests of 213, 3.91 tokens a verify.

## 2026-12-03 — Swift Inkling 2 Mini: a GGUF eklow runs as it is, and how it compares

The owner asked whether ukisai/Swift-Inkling-2-Mini (rev `b4c962b2`, Apache-2.0), UkisAI's fine-tune of Inkling 2 Mini
that thinks less, needs changes in eklow or its GGUF drops in.

**What Swift changes.** Its config, tokenizer, chat template, generation config and MTP head are the base's bytes.
UkisAI's notes list 97 of 1,244 changed tensors: attention Q, K, V and output in all 24 blocks, and the output head. The
two safetensors' headers are identical, and range-sampled bytes of every other tensor (all experts and their scales,
routers, the vision tower) are identical too; every sample of the 96 attention tensors differs, and part of the head.

**UkisAI's GGUFs do not load.** They dequantize the NVFP4 experts and quantize them again (their Q4_K_M: gate/up
Q4_K/Q5_K/Q6_K, down Q5_0/Q8_0; other tiers Q5_1 and IQ types); `moe::format_for` and the CPU cold path take gate/up
NVFP4 or Q5_K and down NVFP4 or Q8_0. No kernels were added for them: they are a second rounding of experts that Swift
did not change and that eklow runs from their released bits.

**The splice** (`tools/ref/inkling/swift_splice.py`): unsloth's UD-Q4_K_M (the production file) with the 97 changed
tensors taken from UkisAI's Q4_K_M, where they are Q8_0 with the same shapes; nothing quantized, metadata renamed. Checked
first: the 531 tensors both files store alike are byte-identical outside the 97 (so UkisAI's conversion lays tensors out as
unsloth's), the 97 all differ, the 32 BF16 tensors equal UkisAI's F32 copies; read back, 744 of 744 tensors match their
source. 16,610,544,928 bytes, sha256 `7e3617a4...811d0e`. Under llama.cpp it is a different model from the base (mean KL
0.69 and 0.64 on M0's short and tools prompts, top-1 44/67 and 415/512). No code changed: the same expert profile,
projector and DFlash 2 draft serve it.

**Against llama.cpp CUDA on the same file** (M0's four prompts, c74c71a6 on the 4090; eklow f82a9ec on fiona, the
production profile; prompt positions top-1 and mean KL, then the greedy continuation fed one a step):

| prompt | base | Swift |
|---|---|---|
| short (67) | 61/67, 4.0e-2; 64/64 | 61/67, 2.4e-2; 64/64 |
| tools (1,339) | 436/512, 0.40; 63/64 | 414/512, 0.62; 60/64 |
| long (11,996) | 240/256, 7.1e-2; 32/32 | 237/256, 4.8e-2; 31/32 |
| deep (32,950) | 116/128, 8.0e-2; 32/32 | 113/128, 0.11; 31/32 |

The base's column reproduces M2's. llama.cpp's own CPU backend against CUDA on Swift: 66/67, 2.0e-2 (short) and 430/512,
0.47 (tools); eklow against that CPU run: 62/67, 1.8e-2 and 425/512, 0.67. So eklow sits in Swift's band on the short
prompt and at ~1.3x its mean KL on the tools prompt (medians alike, 8-10e-3); the code path is the base's.

**The draft**, trained on the base: four GSM8K requests through production's server and arguments, greedy 4.77 -> 3.90
tokens a verify; the sandboxed replay below (8 moments x 6, production's arguments) 3.91 -> 3.13 (191 requests, 29.5
tok/s decode). Swift's shorter answers more than make up for it.

**The private sandboxed replay** (moments not named here):
- Through eklow-server with production's arguments, the model swapped, effort high (maitred's default), 8 moments x 6:
  45 of 48 (the base, 2026-11-27: 47 of 48), 0 failed requests of 191; 39% fewer tokens and 32% less time than the base's
  run.
- On the 4090 (llama.cpp c74c71a6, 22 moments x 6): the base 111/132; Swift at high 109/132 with 49% fewer tokens, at max
  (its card's setting) 114/132 with 35% fewer. The totals hide a trade: Swift does better on three moments and worse on
  one, where it answers from the conversation without reading the file the answer depends on (high 6 of 6, max 2 of 6;
  the base read it every time).

The card session: eklow-inkling was stopped from 09:39:28 to 10:17:35 CST and restarted healthy.

**At max through eklow** (the same 8 moments x 6 and production's arguments, `reasoning_effort` "max" in each request as
maitred would send it; second card session 15:59:18 to 16:34:19 CST): 43 of 48 (high 45, the base 47), 0 failed requests
of 202, 3.10 tokens a verify; 26% fewer tokens and 23% less time than the base. The losses gather on one moment that needs
a time-zone conversion: through eklow Swift got it 7 times of 12 (both efforts), through llama.cpp on the 4090 12 of 12;
the base gets it 5 of 6 through eklow. That fits eklow sitting ~1.3x outside llama.cpp's own band on Swift (above), but
at p ~ 0.04 before correcting for 8 moments it may be noise.

**Not switched** (the bar set beforehand was 45 of 48 through eklow at max). **Decision (owner, 2026-12-03):** the gap
is likely eklow's, and not worth chasing for Swift; nothing is uploaded. The next candidate for fiona is Qwen 4 35B-A3B
(with Engram), if it keeps Qwen3.6 35B-A3B's footprint at Qwen3.8 27B's quality.

## 2026-12-03 — Qwen 4 35B-A3B's sparse attention: the K/V can live in host memory

Qwen/Qwen4-35B-A3B (rev `c06f0c19`, Apache-2.0) came out on 2026-12-03 with llama.cpp support (`qwen4exp`, Flash-Next's
architecture; "model: qwen4", #33626). Its 10 full-attention layers ("Qwen Sparse Attention") store as much K/V a token
as Qwen3.6's (2 KV heads x 256 dims, ~10 KiB a token at int8) but attend only to what an indexer picks: the top 512
blocks of 4 cells, plus the incomplete tail, one pick per token and layer for all heads. So a decode step reads ~20 MiB
of K/V whatever the depth. The question tested: can the K/V stay in host memory, with only a cache of blocks on the card
and the missing picks fetched over PCIe each step, freeing the card's memory for experts?

**How much the picks change.** llama.cpp 59b71652 (CUDA, the 4090) over six real house and play conversations rendered
with Qwen 4's template (25-42k tokens), unsloth's UD-Q4_K_M, dumping `indexer_top_k` per full layer: the last 512 prompt
positions, then 511 decode steps sampled as Qwen's thinking mode (temperature 1, top-k 20, top-p 0.95). From one token
to the next 140-260 of a layer's 512 picks change. An LRU cache per layer (blocks the card writes count as cached):

| cache a layer (all 10 layers) | blocks missing a layer: mean | copied a token, decode: mean / p95 |
|---|---|---|
| 1024 blocks (40 MiB) | 60-150 | 2.6-4.9 MiB / 6.3-9.5 MiB |
| 2048 blocks (80 MiB) | 18-62 | 0.9-2.4 MiB / 2.5-5.2 MiB |

Prompt positions churn about as much as decode (0.8-4.9 MiB a token at 2048 blocks).

**What fetching costs on fiona** (`eklow-kvgather-test`, `docs/bench/kvgather-fiona-2026-12-03.txt`: 64k cells of host
K/V a layer, cache 2048 blocks, per layer from submit to done, 200 steps x 10 layers): one work-group a block reading
pinned host memory over PCIe takes 11.6 us for one block, 25.6 us for 48, 55 us for 128, 193 us for all 512 (10.9 GB/s).
One queue memcpy a block, or packing on the host and one copy, is 2.5-5x slower. So with 80 MiB of cache the K/V costs a
decode token ~0.26 ms on average and ~0.55 ms at the 95th percentile, ~1-2% of a ~30 ms token; with no cache 1.9 ms.
In exchange every byte of K/V leaves the card (1.25 GiB for two slots of 64k, ~2.9 GiB for a 300k pool), which goes to
experts, and the context is bounded by host memory instead.

Not measured yet: the indexer itself on the card (its pooled keys stay there, 1/32 of the K/V), prefill (a chunk's
picks cover most of the context, so a layer's K/V would be staged whole: ~64 MiB a layer at 64k, ~2% of a 4,096-token
chunk), and two slots at once. Tools: `nix/oracle-qwen4.nix`; eklow-oracle `--fast` (flash attention, f16 K/V, as a
server runs) and `--gen-tensors` / `--gen-sample` (per decode step dumps); `tools/kvgather_test`.

## 2026-12-03 — Correction: two of the sandboxed replay's checks failed correct episodes

The private replay's grader had two bugs, both fixed in the harness (its self-test now covers them) and every recorded
run regraded:
- A model that checked a notes file with a search over the whole notes folder, whose result showed the file's lines,
  was graded "answered without looking": the check read only the call's arguments.
- A reminder set at the wrong time and then corrected (changed, or cancelled and set again) was graded by its first time:
  the check read only the "set" calls. It now reads the reminders the calls leave behind.

Changes: Qwen3.8-27B 119 -> 122 of 126 on the 4090 (2026-11-24, the excluded group-membership moment aside), Qwen3.6-35B
87 -> 88, Inkling through eklow 40 -> 41 of 41 (M4) and 47 -> 48 of 48 (2026-11-27). **Swift Inkling 2 Mini through
eklow (entries above): high 45 -> 47 of 48, max 43 -> 46 of 48**, over the bar of 45 it was held to. Its "7 of 12 through
eklow against 12 of 12 through llama.cpp" on the time-zone moment was the second bug: through eklow it set 19:00 and then
corrected itself to 18:00 Central in five of those episodes. The engine-against-llama.cpp gap on Swift's tool prompt
(~1.3x llama.cpp's own CPU-against-CUDA mean KL) stands but does not show in the replay. Swift stays dropped (the owner's
choice, made on the wrong numbers; Qwen 4 is the next model).

## 2026-12-03 — Qwen 4 35B-A3B in the sandboxed replay

The private replay on the 4090 (llama.cpp 59b71652, unsloth UD-Q4_K_M, Qwen's thinking-mode sampling, one slot of 64k;
the fixed grader above; 21 moments x 6, the excluded membership moment aside):

| model | pass | output tokens |
|---|---|---|
| Qwen3.8-27B (UD-IQ3_S) | 122/126 | 302k |
| Inkling 2 Mini (production) | 110/126 | 257k |
| Qwen 4 35B-A3B, effort high (its default) | 109/126 | 102k |
| Qwen 4 35B-A3B, effort xhigh | 102/126 | 167k |
| Qwen3.6-35B-A3B | 88/126 | 107k |

At high Qwen 4 ties Inkling with 60% fewer tokens; xhigh thinks more and does worse (more tool calls, more polling).
Read by hand, its failures are real and differ from Inkling's: a 7pm-Eastern reminder set at 7pm Central, a workout
logged anywhere but the shared workout log, a PDF not handed to a worker, a worker polled after it had reported. It does
not reach the owner's bar (Qwen3.8-27B's quality). No request failed in either run.

## 2026-12-03 — Qwen 4 35B-A3B replaces Inkling 2 Mini: the plan and the owner's choices

**Decision (owner, 2026-12-03).** "for sure i want the speedup": eklow ports Qwen 4 35B-A3B (Qwen/Qwen4-35B-A3B
`c06f0c19`, llama.cpp `qwen4exp`) for fiona, and Inkling leaves once it is deployed. The owner's choices:
- **Context**: two slots sharing one pool of 300k positions, the K/V in host memory with a cache of picked blocks on the
  card (the entry above on sparse attention), int8 K/V with a scale per 64, nothing under 8 bits (2026-11-06).
- **Weights**: unsloth's `Qwen4-35B-A3B-UD-Q4_K_M` (`742bc191`) as it is, the file the replay scored. Experts: gate/up Q4_K
  (24 layers), IQ4_XS (8), Q5_K (9 with the MTP layer); down Q5_K (33), Q6_K (8). Dense Q8_0, the indexer's and the n-gram
  embedding's projections BF16, the first and MTP layers' attention Q5_K, `token_embd` Q5_K. The n-gram table
  (`per_layer_token_embd`, 20B weights) IQ4_NL, 11.5 GB, its own shard, read from NVMe through the page cache.
- **Vision before speed**, as for Inkling.

**Milestones**, each checked against the one before: Q0 llama.cpp's ground truth (59b71652, the 4090); Q1 the host
reference (the `qwen/flash-next` branch's `qwen4exp` forward, brought to Qwen 4) and the text layer (the Qwen tokenizer,
template and parser from 9548266^, Qwen 4's template with its efforts xhigh/high/low/off); Q2 the forward on the A770M
(the Qwen3.6 engine from 9548266^, hyper-connections, the n-gram rows, QSA over host K/V); Q3 placement, cold experts, the
slots and pool; Q4 the server, whose replay must reproduce the 4090's 109/126; Q5 vision; Q6 speed (the MTP head against
RadixArk's DFlash 2 draft); then Nix and /etc/nixos (maitred's efforts mapped to Qwen 4's four), the owner deploys,
Inkling's code leaves.

## 2026-12-03 — Qwen 4 Q2: the engine on the A770M (branch qwen4/engine)

`src/engine/engine_qwen4.{hpp,cpp}` and `eklow-engine-run-qwen4` run Qwen 4 35B-A3B's forward on the card from unsloth's UD-Q4_K_M as it is
(the two shards, `model::GgufSet`), in steps of chunks (prefill) and decode tokens. It is the Qwen3.6 engine's shape (9548266^) on today's
main: the dense matrices on the matrix units in their formats (Q8_0 as Q8_0I, int8 activations up to 32 rows, fp16 above), `gdn::step`
for the 30 DeltaNet layers (the removed kernels, back, with the output gate a sigmoid), the 10 attention layers' projections, norms and
rope (`qwenk::attn_heads`, IMRoPE), the router (`qwen4::route`: softmax, top 8, renormalised), `moe::ffn` for the hot experts, the cold ones on the
CPU, the shared expert (`matmul_geglu` SwiGLU, under its one-row sigmoid gate), the head. What Qwen 4 adds comes in through `Extras`:
hyper-connections and the n-gram embedding from `qwen4/kernels` (`kernels/hc.*`, `ple.*`, cherry-picked with history), the QSA attention
not yet (the engine's default and `KernelExtras::attention` fail loudly, naming the missing piece).

**The experts' formats** (`kernels/moe.*`, `cpu/qgemv.*`, `cpu/expert.*`): gate and up as tensors of their own (`moe::upload_split`),
Q4_K (320 B a record of 8 columns x 64 K), IQ4_XS (288 B; the byte-pair table in shared local memory as the dense GEMV's), Q5_K and Q6_K
(448 B: nibbles, then two high bits a K, an fp16 scale a K16) beside the Inkling ones; SwiGLU when `situ_beta <= 0`; the grouping over
256 experts (ranges of 128); down's K split in 4 (8 steps). On the CPU Q4_K, Q6_K and IQ4_XS are the removed GEMVs, merged with main's Q5_K form;
`ExpertRef::up` for a separate up tensor. `eklow-moe-qwen4-test` against fp32 arithmetic on ggml's own dequantization (`model::dequantize_row`),
on real layers of the file, 256 experts, hot 100%, 50% (card + CPU summed, against the reference over all experts) and 0% (CPU alone):

| path | relative L2 (median, max over tokens) | gate |
|---|---|---|
| card, IQ4_XS gate/up + Q5_K down (layers 0-7) | 7.5e-4 .. 1.0e-3, max 1.9e-3 | 3e-3 / 1e-2 |
| card, Q4_K + Q5_K (layers 8-31) | 1.3e-3 .. 1.5e-3, max 1.9e-3 | |
| card, Q5_K + Q6_K (layers 32-39) | 1.2e-3 .. 1.3e-3, max 2.3e-3 | |
| card + CPU (50% cold) | 7.8e-3 .. 1.0e-2, max 1.2e-2 | 2e-2 / 3e-2 |
| CPU alone | 1.1e-2 .. 1.2e-2, max 1.3e-2 | |

The CPU's error is its int8 activations (both stages), the same for every format. A layer of 256 hot experts takes 108-128 us at one token,
1.7-2.1 ms at 64, 4.2-5.8 ms at 512 (the GEMM above 256 tokens); the CPU, 20 us a (token, expert) pair at 64+ tokens with the experts in cache.
The IQ4_XS GEMM first read its byte-pair table before the barrier that follows the fill (one token in 512 wrong by 0.2): fixed.

**Per module on llama.cpp's own inputs** (`--teacher`: hc_mixed, hc_inject, hc_combine, attn_output and l_last replaced by Q0's, 59b71652 on the
4090, case `short`, 75 tokens, all 40 layers, 100 experts a layer on the card): with steps of at most 32 tokens (int8 activations, as llama.cpp's
Q8_0 matmuls) the dense matmuls agree with Q0 to rounding: z 1e-7, Q/K/V 1e-7 (K compared as Q0's `Kcur-L#1`, the rotated one), the shared expert
2.5e-7, router logits 2e-5, expert weights 6e-5, the router's top-8 sets equal to llama.cpp's in 2,997 of 3,000 (token, layer) pairs; the DeltaNet scan output 3.8e-4 (worst layer 6.5e-4) and its layer's output (`linear_attn_out`)
2.5e-3; the experts 6.8e-3 (worst 2.3e-2), the FFN 6.4e-3. With chunks above 32 tokens (fp16 activations, closer to exact arithmetic than
llama.cpp's int8) z, alpha and beta differ from Q0 by 2e-3, llama.cpp's own activation rounding. llama.cpp's CPU run against its CUDA run
(Q0 against Q0/cpu, free-running): layer 0 `linear_attn_out` 1.8e-3, `ffn_moe_out` 2.0e-2, layer 1 3.8e-2: eklow's modules sit inside that band.
The tools prompt (1,644 tokens, Q0 dumps its last 512 positions): the same numbers for the position-wise modules at 512-token chunks (the DeltaNet
layers cannot be checked there: their state needs the earlier positions).

**Free-running with llama.cpp's attention blocks** (`--teacher-attn`: hyper-connections, n-gram embedding, DeltaNet, experts, head all eklow's;
only the 10 attention layers' o-projection outputs are Q0's, since the QSA kernel is not in this tree): `short`, all 75 positions, logits top-1 agrees
at 62-63 of 75 with a mean KL 1.00-1.06e-1 (it moves a little between runs: the CPU experts' threads sum in different orders); llama.cpp's CPU against CUDA on the same prompt: 63 of 75, KL 1.19e-1. The per-layer drift of every tensor is the
same size as llama.cpp's CPU/CUDA drift (l_last median 7.9e-2 against 8.3e-2, hc_mixed 1.21e-1 against 1.22e-1, the same worst layer). The router's top-8 sets agree in 60.2% of the pairs there, llama.cpp's CPU against CUDA in 59.9%. The last 4
positions: 4 of 4. The full free-running check (attention included) waits for QSA.

**Speed**, fiona, 6,064 of 10,240 routed experts on the card (the routing profile of Q0's dumped positions, `data` not committed: `--profile-from`),
the rest on the CPU (16 threads), 14.2 GiB of weights on the card, real hyper-connections, n-gram embedding and head, **attention layers' blocks
replaced by Q0's rows (their cost is not in these numbers)**: decode 31.4 ms a token (median of 100; 32 tokens/s); prefill at 512-token chunks
0.642 s a chunk, 797 tokens/s (cold experts on the CPU 329 ms, hot 127 ms, hyper-connections 68 ms, DeltaNet 59 ms of it). Decode's time by stage
(with a host wait at each, 36 ms): DeltaNet 8.3, hot experts 8.5, shared expert 5.0, hyper-connection mixes 4.9, cold experts 4.1, router 1.5.
Unoptimised so far: the shared expert, the grouping and the DeltaNet's input matmuls at one token, the hyper-connections' fused `pre` combine.

**Open.** (1) QSA: `kernels/qsa.*` (qwen4/kernels a8ba4cb) is cherry-picked and builds, but not wired: its `prep` norms and rotates q and k itself from the raw projections
(`[q | gate]` a head, k, v as separate arrays), where the engine's `Extras::attention` is handed the heads `attn_heads` made; the wiring is the
host pool a layer, a cache a (layer, slot), the indexer's BF16 projections as F16 matrices, the prefill stage and the page tables, with the hook
`Extras::attention` (or its signature changed to take `qkv_` and skip `attn_heads`). Until then the attention layers' blocks, hence the full
free-running check, speed with attention, and K/V in host memory, are open. (2) Cold sets copied to the
card for prefill (layer-major steps, the copy engine) as the Inkling engine does: here the CPU runs every cold pair at any step size. (3) Two slots with
the pooled K/V, snapshots/rewind, verify blocks (the DeltaNet kernels have them), the MTP layer, images. (4) The routing profile is Q0's 971 rows:
the owner's traffic should make the real one.
## 2026-12-03 — Qwen 4 35B-A3B: Q0 (llama.cpp's ground truth) and Q1 (the host reference)

**Q0**, llama.cpp 59b71652 (CUDA, the 4090) on unsloth's UD-Q4_K_M, in `~/Software/eklow-data/qwen4/q0/`
(`tools/ref/qwen4/q0.py`, `q0.sh`, after Inkling's m0): `cases.json` (68 chat/parser cases on Qwen 4's template: efforts
off/low/high/xhigh and the ones it refuses, `enable_thinking` conflicts, tool calls in `<function=...>` form, parallel
and reordered tool results, history reasoning), `strings.json` (71) with `tokens.json` (plain, special, pieces and their
bytes), `chat.json` (templates, generation prompts, grammars and parsed outputs). Forward prompts rendered by
eklow-chat-oracle (llama-server's path), documents from eklow's own files at `cc9e886`: short 75 tokens, tools 1,644
(tool loop), long 11,991, deep 32,999. For each, every layer's residual (`hc_combine-L` after attention, `l_last-L` after
the FFN), the hyper-connection mixes and gates, the n-gram (PLE) tensors, DeltaNet and QSA outputs, router picks and
weights, MoE and shared-expert outputs, `indexer_top_k`, `result_norm`, logits; on ten layers the inner DeltaNet/QSA
tensors (indexer q/k/scores, Q/K/V, conv, beta/alpha); a greedy continuation (64/64/32/32 tokens) with each step's
indexer and router picks. short and tools in reference mode (fp32 K/V, no flash attention, all 42 layers on the card,
`--ngl 99`; only the n-gram table's rows are looked up on the CPU); long and deep `--fast` (flash attention, f16 K/V),
the last 256 / 128 positions dumped. 11 GB, and 6 GB more of the CPU backend's short and tools in `cpu/` (the band). Two changes to the oracle: names a graph gives twice (the hc tensors of
attention and FFN) are `NAME` and `NAME#1`, and strided views are read row by row; `--tokenize` also writes the pieces'
bytes (a byte-level BPE piece can end inside a character, which crashed the json dump).

**Q1**, the `qwen/flash-next` branch's reference brought over (`src/model/qwen4.*`, `tools/ref_host/`; the branch is
untouched), unchanged but for names: llama.cpp's qwen4exp moved ~120 lines since 186eab1, none of them numeric for this
file (the n-gram scale applies to FP8 tables only; the n-gram conv is the same sum as an im2col matmul; the dense-FFN
branch is unused). It reads the split GGUF and dequantizes every type in the file (Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL,
Q8_0, BF16, F16; Q2_0 kept), bit-equal to gguf-py. Checks, all measured:
- **Tiny model** (4 layers, F32), against llama.cpp 59b71652's CPU run over 1,280 tokens: 182 tensors, every one under
  5.2e-7 relative L2; logits top-1 1280/1280, KL mean 4e-15; router ids identical, indexer selection identical cell for
  cell. (The tiny GGUF was regenerated from the real file's vocabulary; the old one was gone.)
- **Real model**, short (75 tokens) and tools (1,644; last 512 positions dumped), against Q0 and against llama.cpp's own
  CPU backend (the band). The exact fp32 host forward and llama.cpp differ from each other as llama.cpp's CPU and CUDA
  backends differ from each other, and for the same reason: llama.cpp quantizes the activations of every matmul with a
  quantized weight (Q8_0 for Q8_0, Q8_K for the K-quants and IQ4_XS, BF16 for BF16) on both backends, to the same levels,
  so they agree on that noise and an exact forward does not; the noise flips routing at near-ties and grows through 40
  layers:

| free-running, last N positions | result_norm rel L2 | logits KL mean / median / max | top-1 |
|---|---|---|---|
| short: CPU backend vs CUDA (the band) | 0.295 | 0.119 / 0.053 / 0.84 | 63/75 |
| short: host exact vs CUDA | 0.297 | 0.142 / 0.031 / 1.28 | 61/75 |
| tools: CPU backend vs CUDA (the band) | 0.411 | 0.311 / 0.041 / 9.9 | 456/512 |
| tools: host exact vs CUDA | 0.409 | 0.313 / 0.037 / 13.5 | 451/512 |
| tools: host exact vs CPU backend | 0.391 | 0.302 / 0.037 / 16.2 | 448/512 |
| tools: host emulating the CPU quantization vs CPU backend | 0.388 | 0.296 / 0.033 / 16.1 | 451/512 |

  Per layer the host's errors against CUDA track the CPU backend's (layer 20 of short: l_last 8.1e-2 against 8.3e-2;
  router set agreement falling from 0.9 at layer 0 to 0.3 at layer 39 in both). The host is inside the band.
- **Layer by layer** (short, `--teacher`: each layer starts from the oracle's residual, so no drift): exact host vs CUDA,
  l_last 4e-3 to 2e-2 a layer, result_norm 2.1e-2, **logits top-1 75/75, KL mean 8.6e-4 (max 5.9e-3)**. With
  `--emulate-cpu-quant` (llama.cpp's CPU activation quantization, round-tripped in fp32) from the CPU backend's residual:
  layer 0's hc mix 4.8e-8 and DeltaNet output 2.7e-7 against the CPU backend, DeltaNet/QSA outputs 1e-7 to 3e-3, router
  sets 0.97-1.0, result_norm 6.3e-3, **KL mean 1.5e-4, top-1 74/75**. The remainder is rounding flips in the next
  quantization, which no fp32 forward can reproduce bit for bit.
- **QSA's selection** is exercised only past 2,048 positions (512 blocks of 4): short and tools see fewer blocks than
  the budget, where every visible block is picked. On long (11,991 tokens, 2,997 blocks) the first four layers on the host
  (0-2 DeltaNet, 3 the first QSA layer): layer 3's picked blocks overlap the oracle's by 98.6% (exact forward), 98.8%
  (emulating); no CPU band exists for long (with `--fast` llama.cpp offloads matmuls to the card even at `--ngl 0`).
  Layer 3's attention output differs from CUDA by 3.7e-2 (2.8e-2 emulating), of the size of the other layers' noise.

Not done: the full forward on long (about 40 minutes on 8 threads at nice 19, estimated from the 4-layer run: 3m43s) and on
deep (33k, hours, estimated); the greedy continuation on the host (the oracle's is in `gen.json`). The host takes 60 s
for short and ~10 min for tools (exact) on 8 threads. Scripts: `tools/ref_host/check_tiny.sh`, `check_real.sh`,
`check_long.sh`, `tools/ref/qwen4/compare.py`.

## 2026-12-03 — Qwen 4's new kernels: hyper-connections, QSA, the n-gram embedding (branch qwen4/kernels)

Written and run on fiona's A770M (production stopped, card jobs under `~/eklow-perf/gpu.lock`); each against a CPU reference in double on
random data and on the file's own tensors. Tests: `eklow-hc-test`, `eklow-qsa-test`, `eklow-ple-test` (`tools/qwen4_test/`); the log of this
run is `docs/bench/qwen4-kernels-fiona-2026-12-03.txt`. Interfaces are documented in the headers; they only enqueue on an in-order queue.

**Hyper-connections** (`src/kernels/hc.*`). The mixer's weights stay the file's Q8_0 values in the engine's own Q8_0I tile layout
(`xmx::repack_format`; down|inject padded 260 to 384 rows), one copy for both paths. `hc::mix` is the whole mix and, with `Pre`, the previous
block's combine folded into its first kernel (so a layer's combines cost no launch). Decode (up to 16 rows, passes of 2): 2 kernels, 43-48 us
a call at 1 row (12 + 28 us of kernel time; the first reads the Q8_0I tiles with the activations staged in local memory, the second sums the
split partials, silu, up, the sigmoid gate and the mean over the streams in registers), 275 us at 8 rows. Prefill: 5 launches around two
fp16 GEMMs, 3.3 ms for 4,096 rows (pack 1.1 + GEMMs 1.2 + gate/mean 0.8: about the fp32 residual's bytes, 134 MB a read), 0.53 ms at 100 rows.
Against the double reference on blk.0/blk.3/blk.39 and the output mixer's real Q8_0 tensors: decode rms error 1e-7 of rms (fp32 rounding),
prefill 1.2e-4 (fp16 activations; llama.cpp's own int8 activations are an order of magnitude coarser). Not covered: the MTP layer's mixers are Q5_K.
Per token the 81 mixes cost ~3.6 ms at 1 row: the number to beat (the kernels are about 3x off the bytes they read; K2 is bound by the int8
unpack, not memory).

**N-gram embedding** (`src/model/ple.*` host, `src/kernels/ple.*` card). `PleParams`/`ple_rows`: the hash exactly as llama.cpp's set_input (EOS
cuts the window, a missing predecessor reads as EOS, image positions pass the image token); 0 of 32,000 row ids differ from an independent
restatement and chunked calls agree. `PleTable`: the second shard mapped read-only, 16 rows (72 B, four IQ4_NL blocks) a token paged in by a
thread pool (madvise WILLNEED for every row's page at submit, so one flash latency, not 16), decoded to fp32; bit-exact against ggml's
dequantize_row_iq4_nl on 4,096 random rows. Measured: 16 rows from the page cache 35-50 us; cold (cache dropped) 1.4 ms for one token (submit
returns in 77 us: start it the moment the token is known), a 2,048-token chunk 17 ms warm and 75 ms cold (36 us a token); the table is never
resident. Card: key/value (BF16 file weights as xmx F16 tiles; a GEMV below 8 rows, 144 us at 1 row = 42 MB at 290 GB/s, the fp16 GEMM above,
0.46 ms), norms, gate, the dilated conv with its 9-row history (288 KiB a sequence, two buffers `State`), residual: rms error 3e-7 (GEMV) / 2e-4
(fp16 GEMM) of the contribution, on random weights and blk.1's real tensors, and a sequence split in any chunking (1,1,1..., 3+7+2, 10+30) gives
the single-shot result. 160-260 us a token at decode (once, at layer 1).

**QSA** (`src/kernels/qsa.*`; the design of the 12-03 entry). Per (layer, sequence): the host pool (pages of 4,224 B: `[kv head][K|V][cell][256]`
int8, then fp16 scales per 64), a page table per sequence, the indexer ring (4 raw keys), a cache of pages with `map/owner/stamp`; the pooled keys
(fp32 [pages][128]) are the layer's, by page, so sequences share the pool. Kernels: `prep` (q/k RMS norm + IMRoPE by the float recurrence of
llama.cpp, int8 K/V into the host page and the cache or stage), `idx_pool` (ring, mean, norm, rope, one launch at a token), `idx_scores`
(norm+rope of the 4 query heads inside, relu sum), `select` (top 512: a radix select in one work-group; above 8,192 blocks a sampled threshold and
a select over ~1,300 candidates, falling back to the full select when the sample misjudges), `resolve` (lookup of the 512 picks and the tail,
least-recently-used victims by a radix select on the age), `gather` (one work-group a page from host memory), `attend` + `merge` (a lane
a dim-group, split-K over 32 x 16 blocks and the tail, log-sum-exp merge, sigmoid gate), `stage_from_host` (prefill). Checked: K/V stores equal
the reference quantization (3 of 210,000 bytes differ by one, 1 fp16 scale of 3,200 by an ulp), pooled keys 1e-7, scores 4e-5..1.7e-4 relative,
selection exact up to boundary ties, attention against double over the same dequantized pages 2e-7..3e-7 (int8 K/V itself costs 6e-3 rms),
the cache's slots hold their blocks' pages byte for byte and no two entries share a slot, over prefill chunks (2,000 at 0; 2,999 at 3,001; 4,096
at 1,000 with layer 3's real norm weights) and 30-40 decode steps each. Decode step of one layer, kernels in us (drifting queries, so the picks persist
as they do; 1-2 blocks missed a step in this synthetic drift, 12-21 with the unstructured test data; the real churn is 18-62 at 2,048 slots):

| depth | prep | pool | scores | select | resolve | gather | attend | merge | step |
|---|---|---|---|---|---|---|---|---|---|
| 16k | 8 | 4 | 24-39 | 27-49 | 27-31 | 4-5 | 77-127 | 9-15 | 205-320 us |
| 64k | 11 | 5 | 65 | 50 | 22-32 | 4 | 92-95 | 11 | 290 us |
| 300k | 13 | 6 | 215 | 117 | 21-32 | 5 | 84-85 | 15 | 500 us |

(10 layers: 2-5 ms a token, against the ~0.5 ms the plan hoped; scores read the pooled keys at ~180 GB/s, 38 MB at 300k.) A cold cache (513
misses) costs 195 us of gather (the 193 us of the kvgather test); `stage_from_host` moves 11.8 GB/s (6 ms for a layer at 64k, 27 ms at 300k).
Prefill, first design (stage the layer's K/V, per-query picks through the same kernels): a 256-query batch attends in ~7 ms (27 us a query,
~1.2 TFLOPS of fp32 FMA with int8 unpacking), so ~110 ms a layer per 4,096-token chunk and ~1.1 s for the ten layers: that is the number a
dpas design (int8 Q.K, DECISIONS 2026-11-06's plan) has to beat; the indexer's scores and the select add ~2 ms + 1 ms per 256 queries at 1,500 blocks.

**Open.** (1) attend (80-230 us) and hc's second kernel are compute-bound by the int8 unpack in fp32; a dpas form (ESIMD) is the next step.
(2) Prefill attention above. (3) `select` at 300k is 120 us; a coarse histogram from the scores kernel would drop its first pass. (4) The pooled
keys are fp32 (a selection flip changes the attention input; fp16 halves 384 MB and the scores' bytes: untested). (5) hc's MTP-layer mixers
(Q5_K) and the BF16 projections of the indexer are the engine's matmuls. (6) The cache policy is true LRU; the real traces (eklow-data/qwen4/picks)
should be replayed through it for the miss counts a given slot count really gives.

## 2026-12-04 — Qwen 4 35B-A3B's text layer: tokenizer, template, parser and grammar, each equal to llama.cpp 59b71652

Branch `qwen4/text`. The Qwen3.6 text layer of 9548266^ was not brought back as it was: it followed vLLM's reading of the XML dialect,
and llama-server's is what the replay (109/126) ran through, so every piece here is a port of llama.cpp's own and is gated against its
chat path (`eklow-chat-oracle`, `eklow-grammar-oracle` on the GGUF) and Hugging Face. Tools: `tools/ref/qwen4/text_gates.sh`.

**What exists.** `QwenTokenizer` reads pre `qwen4`; `chat_qwen4.*` (the template and llama-server's request path), `peg.*` (llama.cpp's
PEG combinators), `output_parser_qwen4.*` (common/parsers/qwen3-coder.cpp, the message mapper, the session's diffs),
`tool_schema_qwen4.*` (common/json-schema.cpp), `grammar_text_qwen4.*` (the GBNF llama.cpp builds), `serve/tool_grammar_qwen4.*` (its grammar
sampler); the tools `eklow-chat-qwen4`, `eklow-parse-qwen4`, `eklow-grammar-test-qwen4`.

**Findings.**
- The GGUF's template is llama.cpp's `models/templates/Qwen4-35B-A3B.jinja` (11,373 bytes, sha256 50383841...), not Qwen's
  `tokenizer-compat/chat_template.jinja` (11,897 bytes): an assistant turn is always `<think>REASONING</think>CONTENT` there, where Qwen's writes
  `<think></think>` for a turn without reasoning at effort off. The port is the GGUF's and refuses other templates by size and FNV-1a.
- Efforts: llama-server finds the levels low, high, xhigh by rendering; `reasoning_effort` none or off sets `enable_thinking` false and
  drops the kwarg; minimal, medium and max are refused by the server; any other string reaches the template, which raises. A
  `chat_template_kwargs` value overrides what the server computed, so `reasoning_effort: off` with kwarg `enable_thinking: true` is effort high.
  `preserve_thinking` defaults to true (reasoning kept in all turns); false drops it before the last user message.
- Tokenizer: the qwen35 regex, no NFC (tokenizer-compat has no normalizer), `ignore_merges` (a pre-token that is a token is that token),
  33 added tokens (all HF-special but the fim, repo and file ones). Vocabulary 248,320 with ids from 248,077 empty (never allowed by the grammar).
- Reasoning ends at `</think>` and at the `<tool_call>` token (tokens, not text); the parser reads all tools, whatever `tool_choice` names
  (llama.cpp's foreach_function ignores the allowed names); a parameter's value is the raw text for a string type and JSON for the rest, with
  Python spellings and single quotes fixed; required parameters may come in any order.
- llama.cpp quirks that eklow follows, because the gates compare with it: (1) a continued assistant message that is empty leaves the generation
  prompt out of the prompt; (2) its partial parse of a prefix can read reasoning as content for a token, when the reasoning's closing newline is
  followed by half a UTF-8 character (the final message is right; llama-server streams that content too; eklow's own deltas never take text back, so
  the client would see it once: `parse_compare.py` counts those outputs); (3) its grammar sampler is fed the generation prompt's tokens first
  (`accept_forced`); (4) a tool property name with a backslash makes it write an invalid character class: its sampler refuses the grammar,
  and the gate checks that eklow's parser refuses the same ones; (5) `tool_choice` named or allowed tools do not narrow the parser or the grammar.
- Tool schemas: llama.cpp refuses requests whose schema its converter cannot take (not an object, a false schema, an integer bound
  that overflows, an unknown type, ...); the renderer raises the same, after the template, as the server does.

**Gates (all 0 differences unless said).**
- Tokenizer: llama.cpp's 71 strings in both modes, its 51 rendered prompts, 19,686 tokenizations of the corpus; Hugging Face's
  tokenizer-compat on 9,843 strings (524 repository files, slices, edge cases, 5,000 random) and 592 decode sequences x 2; the pre-tokenizer on every
  code point (1,112,063 x 39 contexts = 43.4 million strings).
- Template and request path: Q0's 68 cases, 10,988 fuzzed requests (efforts, kwargs, tools, continuation, tool-result order) against the oracle:
  prompt, generation prompt, grammar text, ids, error presence and the template's error text; 1 difference (below). 300 requests with special-token text:
  eklow's ids are the prompt around llama.cpp's plain tokens. HF's Python Jinja2 renders 6,162 of 7,233 identical; the rest are explained
  (integers past 64 bits, kwargs that are objects, float spelling). 972 real fiona requests (the replay's conversations, tools, 4 efforts, up to 195,905 prompt tokens): equal.
- Parser: Q0's outputs and 1,000 random outputs under each of 19 requests, 19,042 outputs: final message and the per-token diffs equal,
  llama.cpp's own exceptions (4,439 outputs) reproduced; 600 real assistant turns (530 calls) written as the model writes them: equal.
- Grammar: text equal on 11,000+ requests; the engine against the grammar sampler over 233 requests (1,130 grammars, 16,950 sequences: valid, mutated, random walks),
  789,252 steps, 156 billion ids compared, 0 set, accept or end differences; check-vocab 248,320 tokens.

**Open.** (1) A float constant (enum, const) in a tool schema where nlohmann's Grisu2 writes 17 digits for a double whose shortest is 16
(1 in 11,000 fuzzed requests; real schemas use short decimals): the grammar text then differs in that constant. (2) The grammar engine is generic
(llama.cpp's stacks, interned and memoized): the first allowed set of a state costs a pass over the vocabulary; nothing serves it yet. (3) The parser reparses the whole
output after each token as llama.cpp does (linear per token); fine for turns of thousands of tokens, to be made incremental if the server shows it. (4) Images:
the media marker becomes `<|vision_start|><|image_pad|><|vision_end|>` (mtmd's chunk), untested without an mmproj; the vision worker confirms. (5) Wiring into the server
(Nix, the scheduler) is not done.

## 2026-12-03 — Qwen 4 Q2: QSA wired into the engine, free-running against Q0

`kernels/qsa.*` (qwen4/kernels a8ba4cb, 2e8530f cherry-picked) is the whole attention block of the ten full layers: `Extras::attention` now gets the stacked
projection `qkv_` ([q | gate] x 16, k, v as the matmul wrote them) and the layer's input, and `qsa::prep` norms and rotates (the engine's `attn_heads`
is out of that path; the output gate is applied inside `attend`, so the engine goes straight to the output projection). `src/engine/qsa_extras.*`: one
host pool of pages (a page a block of 4 cells, int8 with a scale per 64, 4,224 B) a layer, one page table a slot shared by all layers (pages from one
free list, `--kv-pool` positions: 70,000 in these runs; the owner's 300k is 316 MB a layer pinned), a card cache of 2,048 pages per (layer, slot)
for decode (`prep`, `idx_pool`, `idx_scores`, `select`, `resolve`, `gather`, `attend`), and for a chunk of several rows the layer's stage
(`stage_from_host` of the blocks before it, `prep` into the stage and the host, `idx_pool`, then the queries 256 at a time: `idx_scores`, `select`,
`attend`). The indexer's BF16 projections run as F16 matrices on the matrix units (fp16 activations); the picks agree as below, so fp32 was not needed.

**Free-running, no teacher** (`--qsa`, the whole prompt run, Q0's dumps compared where it has them; 5,226-5,734 experts on the card; logits over the last 64
positions, `short` over all 75; llama.cpp's CPU against CUDA where Q0/cpu has the case):

| case (tokens) | top-1 | mean KL | llama.cpp CPU vs CUDA | QSA picks vs indexer_top_k (mean overlap) | router top-8 sets |
|---|---|---|---|---|---|
| short (75) | 64 of 75 | 0.134 | 63 of 75, 0.119 | trivial (< 512 blocks) | 59.5% (CPU/CUDA 59.9%) |
| tools (1,644) | 52 of 64 | 0.335 | 55 of 64, 0.100 | trivial (411 blocks) | 49.7% (51.5%) |
| long (11,991) | 57-58 of 64 | 0.102-0.109 | not dumped | 0.947 of Q0's blocks | 52.4% |
| deep (32,999) | 58-60 of 64 | 0.064-0.264 (chunk 2,048 / 4,096) | not dumped | 0.928 | 53.7% |

The hidden states drift as llama.cpp's own CPU does against its CUDA (tools, l_last at the layers sampled: 0.017 at layer 2, 0.045 at 11, 0.28 at 23, 0.32 at 39; CPU/CUDA over all layers: median 0.13, worst 0.32 at layer 39; hc_mixed at 39 0.37 against a worst of 0.41); the KL on tools (0.335 against 0.10) is above the band on those 64 positions and moves a factor of 4 between chunk sizes on deep, so it is
one prompt's noise or the int8 K/V (not separated: no fp16 K/V switch exists). The picks: where selection matters (long, deep) 93-95% of Q0's blocks, never
the identical set (int8 K/V, fp16 projections, drift, ties). **Decode fed llama.cpp's greedy tokens** (`--gen`, logits_gen.f32): short 58 of 63, KL 3.1e-2;
tools 37 of 40, 3.3e-2; long 29 of 31, 2.6e-2; deep 30 of 31, 3.3e-3.

**Speed with attention** (fiona; 5,226 of 10,240 experts on the card, the rest on 16 CPU threads; real everything; 4,096-token chunks, no dumps but the last 512 positions'):
decode **39.1 ms a token at 12k** and **40.6 ms at 33k** (about 25 tokens/s; 31.4 ms was the same engine with the attention blocks left out); prefill
**748 tokens/s at 12k and 778 at 33k** (5.3-5.5 s a 4,096 chunk, the whole run 16.0 s and 42.4 s; the cold experts are on the CPU for every step size). Not measured:
contexts beyond 33k (the pool here was 70,000 positions), two slots at once, 8k.

**Misses of the cache** (`eklow-qsa-replay`: the 4090's decode picks, six sessions of 25-42k positions, 511 steps each, ten layers, LRU as `resolve` keeps it,
the picks and the tail block): misses a (layer, step) at 512 / 1,024 / 2,048 / 4,096 slots: 270-312 / 67-127 / 21-59 / 8-24; a token over ten layers at 2,048 slots
mean 209-588 blocks (0.84-2.4 MiB), p95 615-1,254, max 1,669-2,547; at 4,096 slots mean 78-238 (0.3-1.0 MiB). The live decode in the runs above, on llama.cpp's own
tokens, missed 10.5 a (layer, step) at 1.6k depth.

**Open.** Two slots and the shared pool at 300k are built but only slot 0 was run; snapshots/rewind of the QSA state (the pages are a sequence's, the pooled keys and
ring follow them); the cold-expert copy for prefill (this prefill is CPU-bound: 329 of 642 ms a 512 chunk); K/V in fp16 to separate the int8's share of the KL; the
indexer in fp32 to see whether any pick flips (the overlap says it is small). The MTP layer, vision, the server.

## 2026-12-04 — Qwen 4 Q2: where tools' free-running KL comes from (ablations)

tools (1,644 tokens, every block picked), last 64 positions, free-running, same placement, against llama.cpp 59b71652 (CPU against CUDA: top-1 55 of 64,
KL 0.100). One thing at a time (`eklow-engine-run-qwen4`, logits for every chunk's rows inside the last 64):

| run | top-1 | mean KL | l_last median / worst over layers | router top-8 sets |
|---|---|---|---|---|
| as it was: QSA, int8 K/V scale per 64, 512-token chunks | 52 | 0.335 | 0.144 / 0.321 | 49.7% |
| single-token steps (decode paths of hyper-connections, DeltaNet, matmuls: fp32, int8 activations; 280 s) | 56 | 0.276 | 0.151 / 0.323 | 48.7% |
| 32-token chunks (int8 activations) | 55 | 0.292 | 0.150 / 0.325 | 49.0% |
| llama.cpp's own attention blocks for the last 512 positions (`--teacher-attn`, QSA elsewhere) | 58 | 0.047 | 0.102 / 0.206 | 54.0% |
| **fp32 dense causal attention over fp32 K/V** (`EKLOW_QWEN4_DENSE_ATTN=1`, `ref::attention` over `attn_heads`' Q/K/V; the same set of cells as QSA here) | 56 | 0.142 | - | - |
| QSA with the K/V scale per 16 (page 4,608 B; patch in `docs/bench/qsa-scale16-ablation.patch`, not the default) | 53 | 0.302 | 0.147 / 0.320 | 49.5% |

So the prefill paths (fp16 against fp32, int8 or fp16 activations) and the chunk size cost little (0.28-0.34); the attention block is where the KL is: the same prompt with
fp32 attention is 0.142 (llama.cpp's band 0.100), with QSA 0.335, with QSA's scale per 16 0.302. The int8 K/V's scale granularity is a small part of it, not the cause.
Teacher-forced attention blocks (llama.cpp's hc_mixed in, `--teacher-noattn`, `short`, every position): attn_output against Q0 is 1.0e-2 (layer 3), 1.3e-2 (7), 1.7e-2 (11),
2.0e-2 (23), 1.7e-2 (39) with the fp32 dense attention and 1.2e-2, 1.7e-2, 3.1e-2, 2.7e-2, 1.8e-2 with QSA: fp32 attention itself is ~1-2e-2 off llama.cpp's (its f16 K/V, its
int8 matmuls), QSA adds up to ~2.5e-2 in quadrature at layer 11 on this 75-token prompt where picks are trivial. Not found: which stage of QSA's path (prep's rope by the
float recurrence against powf, the q/k norm, the quantization, attend, the gate) holds the rest; the kernels' own test (2e-7 against double over the same dequantized
pages) says attend is right, so the suspects are prep's rope/norm and the quantization; they need a per-stage dump (Qcur/Kcur_normed against Q0, which `prep` does not expose).
Found and fixed on the way: stage/gather copy lanes were a constant 272 (264 uint4 a page); they now follow kPageBytes.

## 2026-12-04 — Qwen 4 Q4: eklow-server serves Qwen 4 35B-A3B (branch qwen4/server)

**What serves.** `eklow-server --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --expert-profile P.json --kv-pool 300000 ...` (architecture `qwen4exp`;
`src/serve/{openai,scheduler}_qwen4.*`, `tools/server/main.cpp`, `tools/server/serve_test_qwen4.py`). Per slot 262,144 positions by default, two slots on one pool
of 300,000, batch and chunk 2,048, the side models (EmbeddingGemma 2 with its projector, the reranker) loaded before the QSA extras and the engine so placement
sees what they leave (with them: 10.0 GiB of weights on the card, 6,236 of 10,240 experts on the CPU; alone 12.1 GiB, 5,216). Requests: llama-server's
handling through `render_qwen4_request` (efforts xhigh/high/low/off, `reasoning_effort` "none" = off, others and conflicting thinking settings a 400, `enable_thinking`
and `preserve_thinking` through `chat_template_kwargs`), request text never read as special tokens; tools and response formats under the grammar llama-server builds
(`Qwen4ToolGrammar`, from the first token, the generation prompt fed first); `reasoning_content`, usage, the per-request log line, `/health`, `/v1/models`, `/metrics`
as Inkling's. Sampling: the GGUF's (temperature 1, top-k 20, top-p 0.95) and min-p 0 (llama.cpp's own default would be 0.05; the 4090 run used `--min-p 0`).
`--draft`, `--mmproj`, `--prefix-cache`, `--kv-int8`, `--preserve-thinking` are refused for now. The end-of-generation token is not part of the parsed text
(llama-server's generated text has none): the parser gets `finish()` on it, `finish_with(token)` only on a token-limit stop. A request's sampling or grammar failure
ends that request alone; a failed engine step ends the requests in the engine (it cannot say which was at fault).

**Prefix reuse is the open problem.** The engine has no snapshots or rewind yet (qwen4/q3), and DeltaNet state cannot be cut back, so the scheduler reuses a slot
only when the prompt continues its sequence exactly; anything else (a prompt that parts earlier, or the same prompt again) is prefilled again from position 0. In the
replay's tool loops that is every turn: the template drops a previous turn's reasoning (no `preserve_thinking`), so the new prompt parts from the slot's sequence
exactly where the previous generation began (the previous prompt's end, `</think>` against the sampled text) and the whole 10-30k conversation is prefilled again
(prefill through the server 300-340 tok/s at 10-20k, 52 s for 15.8k). The Inkling scheduler checkpoints every prompt's end for this; that is what q3's snapshots
are for. Until they land, a replay episode costs minutes a turn.

**Checks** (fiona, test server with the side models, `serve_test_qwen4.py`): health, models, metrics; whole and streamed chat (reasoning apart from content, usage,
stream equals whole at temperature 0); all four efforts, minimal/medium/max/bogus a 400, enable_thinking and kwargs, conflicting settings a 400; a tool call whole
and streamed with typed arguments, `tool_choice` required and none; the answer after a tool result (321 of 347 prompt tokens from the slot); stop strings; a seed's
repeat; two at once; a cancelled stream; prefill-only; the end of a turn under the tool grammar x6: all ok. Speed through the server: decode 24-25 tok/s (22 with a
tool call's grammar), prefill 340 tok/s at 20k depth (the engine measured 797 at short depth), short prompt ttft 0.17-0.2 s.

**The replay through the server, first session (partial).** One 45-minute session with production's side models, profile-q0 placement, no snapshots, and
before qwen4/qsa-acc's fix of QSA's accuracy (tools' free-running KL is above llama.cpp's band until it lands): `sandbox.py --set 1 -n 6`
got through 23 episodes of set 1: **23 of 23 pass, no failed request**; episodes took 70-170 s each (a first turn of 10-20k prompt tokens is prefilled in
35-60 s, and so is every later turn that parts from the slot's sequence). The session's timeout then stopped the server (the harness recorded errors for the
episodes it was in; resuming with the same `--out` redoes them). The full gate (set 1 x 6, then all moments x 6, target 109/126) waits for q3's snapshots
(without them ~6 sessions of 45 minutes) and qsa-acc.

## 2026-12-04 — Qwen 4 packaging (nix/, data/)

- `data/qwen4-35b-a3b-experts.json`: the real-traffic routing profile (llama.cpp 59b71652 top-8 over 31 real conversations: 28,672 prompt rows and 7,905 sampled decode steps; its
  `source` line says so), installed to `share/eklow/` with the profile of Inkling.
- `nix/models.nix`: `qwen4-35b-a3b` (one directory of symlinks to both UD-Q4_K_M shards, which is how a split GGUF's first shard finds the second in the store; the module is given
  `${qwen4-35b-a3b}/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`), `qwen4-35b-a3b-shard1/2` and `qwen4-35b-a3b-mmproj`, pinned to unsloth/Qwen4-35B-A3B-GGUF at `85a51187` (history
  squashed 2026-12-04; the old `742bc191` bytes are the same), the hashes the lead gave, which match the copies on fiona. Seed the store with `nix-store --add-fixed sha256 FILE` (curl crawls).
- `nix/module.nix`: `kvPool` (`--kv-pool`), the model and profile descriptions name Qwen 4. `CMakeLists.txt` installs the profile and `eklow-chat-qwen4`, `eklow-parse-qwen4`,
  `eklow-grammar-test-qwen4`, `eklow-engine-run-qwen4` (`eklow-server` was installed already).
- Checked on fiona: `nix build path:.#default path:.#qwen4-35b-a3b path:.#qwen4-35b-a3b-mmproj` builds; a NixOS evaluation of an instance with `kvPool = 300000`, the profile and the
  first shard gives `eklow-server --model .../Qwen4-...-00001-of-00002.gguf --alias qwen4-35b-a3b --host 127.0.0.1 --port 8081 --slots 2 --kv-pool 300000 --expert-profile .../qwen4-35b-a3b-experts.json --embed-model ...`.
  Not run: the packaged server on the card (the test server ran from the build tree).
## 2026-12-04 — Qwen 4 Q3: two slots on one pool, snapshots, rewind, verify rows (branch qwen4/q3)

**Interface (engine_qwen4.hpp).** `Chunk::verify` (a verify block: row 0 the anchor, DeltaNet rows left pending, at most `max_pending`
16 rows; logits for every row with `logits_rows = n`), `Engine::accept(slot, a)` (keeps the first a rows: length = p + a, the rejected
rows' K/V, indexer ring, n-gram state go at once, DeltaNet's pending rows are applied by the slot's next step or by a snapshot; a slot
with an unresolved block may not step), `snapshot(slot) -> id`, `restore(slot, id)` (any slot; releases what the slot held), `rewind`
(= restore into the same slot), `drop(id)`, `snapshot_length/_host_bytes`, `free_positions()`, and `set_layer_tap(fn)` (called after
every layer with the streams and the step's rows: the draft's taps; written, not exercised here). `PoolFull` (a `runtime_error`) is
thrown by `step` before it changes anything, and by `restore` (slot then empty): the request ends with `length`. `Extras` gained
`reserve / free_positions / snapshot / restore / truncate` (defaults do nothing).

**QSA (qsa_extras.cpp, the part to merge with qwen4/qsa-acc).** K/V pages are shared by reference count: a snapshot holds a reference to
each full block (no copy) and a private copy of its partial tail block, so a snapshot costs 67.7 MB of host memory (DeltaNet state and
conv 66 MB, the rest small) however long the context is, and 13 ms to take, 6 ms to restore. A page a snapshot also holds is copied
(copy-on-write) only when a rollback makes it the tail again. The page allocation moved out of `attention` into `reserve` (all or
nothing; `attention` keeps an `ensure_pages`). New: per (layer, slot) the last 32 raw indexer keys (`hist`), from which `truncate`
restores the 4-key ring; `invalidate_blocks` (a tiny kernel) drops decode-cache entries for blocks a prefill-path chunk rewrote or a
truncate forgot (before, a decode after a chunk on the same slot could read stale cached cells); a verify block's rows run through the
decode path one row after the other (the cache and picks as plain decodes have them, no whole-layer stage for 8 rows). Merge risk: the
`attention` body (decode loop factored over rows) and the constructor/release.
n-gram state (extras_qwen4.cpp): per slot token history, the conv history is snapshotted; a verify block keeps the history before it and
its normed rows, so a rollback to any row of the last block is the last 9 of the two. Fixed on the way: with two chunks in a step the n-gram
rows' staging buffers were shared (host gather of chunk 2 overwrote chunk 1's before its upload ran).

**Checks** (tools/engine_q3_qwen4, one engine, pool 20,000 or 4,096, real profile, fiona; each also bit-for-bit repeatable):
- Two slots: slot 1 vs slot 0 on the same tokens, A beside B vs A beside A, B beside A vs B beside B (prefill chunks together, then
  decodes together): 96 rows each, exact. B decoding beside A's 128-row prefill chunks vs beside B's: exact. A slot reused after release:
  exact vs its straight run. Releases return every page.
- Snapshots at 1001, 1000, 999, 998, 64, 4, 0 (all residues mod 4): restore into the other slot and rewind into the own, then a 200-row
  chunk and 24 decodes: exact (25 rows each) against the run that was not interrupted. Five snapshots of a growing slot keep their pages
  after the slot is released; dropping them returns the pool.
- Verify: 8-row blocks on slot 0, oracle drafts (perfect: 8.0 tokens a round; random cut: 4.2; cut at 0-1: 1.5; garbage after the cut),
  slot 1 holding the same sequence processes only the accepted tokens as a plain chunk in the same step: 136/117/83 verify rows exact
  vs those, every decode after each accept exact (17/28/57), and snapshot-decode-rewind-decode exact (3/5/11 times).
- Pool: slot 0 grows in 128-row steps until the pool is short: `PoolFull` at 3,712 of 4,096, state unchanged, the other slot's decodes
  exact, 80 single tokens still fit in the last pages.

**Finding that is not Q3's (open, for the lead).** A step of ONE row (the decode kernels) and any step of 2+ rows (verify rows, a chunk
of 8, two slots decoding) disagree by far more than rounding: against the 1-row straight decode of the same tokens the worst row's
logits differ by rel L2 0.17-0.96 (first decode row after the prefill ~1e-2), argmax differs in ~12-15% of rows (e.g. 133/153); the
2+-row shapes agree with each other bit for bit and so do repeated 1-row runs. The 1-row/2-row split is in the engine already (the
Q2 prefill is chunked, decode was only checked free-running). Candidates: the cold experts' 1-token CPU path vs the pair path, the
1-row MoE/GEMV kernels, router ties. It matters for speculative decoding: verify rows are 2+-row numerics, the plain decode the
draft's acceptance is judged against is 1-row. Not chased here.
**Not done:** the draft's taps are only the callback; DeltaNet snapshot memory is pinned (malloc_host) per snapshot (67.7 MB each, 19
at 16k spacing to 300k is 1.3 GB); the 300k pool itself was not allocated in these runs (20k and 4k pools; 300k = 3.2 GB pinned).

## 2026-12-04 — Qwen 4 Q3 continued: one-row steps against chunks against llama.cpp, and the images merged in

**One row against many, each against Q0** (`eklow-engine-run-qwen4 --qsa --gen 40 --gen-both 8`: the prompt prefilled in 512-row chunks or one row a step, then
the gen steps from llama.cpp's greedy tokens run twice from one snapshot, one row a step and in chunks of 8; real profile, 5.6-5.8k experts on the card; the
placement differs a little between runs, which moves the numbers as below):

| case | llama.cpp CPU vs CUDA | prefill 512-row chunks | prefill one row a step | gen, one row | gen, 8-row chunks |
|---|---|---|---|---|---|
| short, last 75 | 63/75, KL 0.119 | 63/75, 0.127 | 62/75, 0.128 (65/75, 0.137 another placement) | 36/40, 0.027 (37/40, 0.030) | 38/40, 0.028 (37/40, 0.037) |
| tools, last 64 | 55/64, KL 0.100 | 53/64, 0.171 | 55/64, 0.376 (56/64, 0.283 another placement) | 38/40, 0.028 (37/40, 0.026) | 38/40, 0.027 (37/40, 0.030) |

Neither path is clearly further from llama.cpp: on short both sit at its CPU-against-CUDA distance; on tools both are above it, and the spread between two
placements of the same path (0.28-0.38 one-row, 0.17-0.34 chunked) is as large as the gap between the paths; the decode steps on llama.cpp's own tokens agree
to 0.026-0.037 KL whichever shape. So the 0.2-0.9 relative logits difference between one-row and 2+-row runs of the same tokens (entry above) is the model's
sensitivity to rounding (near-tied routing, the sparse picks), not a bug in either path; the extra KL of tools over the band is QSA attention's (the fp32
dense-attention ablation gets 0.142), which qwen4/qsa-acc works on. For speculative decoding the consequence is that verify rows (2+ rows) and plain decode
(one row) are two draws of that noise, equally close to the model.

**Images.** `qwen4/vision-engine` (bbb35b0, e0297e6) merged into qwen4/q3 (conflicts only in `Chunk` and the decode/prefill branches of `Qsa::attention`, both
resolved by keeping the verify loop and passing `RPos{rows.rpos_dev + row, rows.n}` to prep/idx_pool/idx_scores). Additions on top: `Chunk::rope_delta` defaults to -1 =
the slot's own, which the engine tracks (`Engine::rope_delta(slot)`; the vision driver's explicit values still work), snapshots carry it and restore sets it;
a verify block may not hold image rows. The indexer's `ring_pos` (the M-RoPE position of the block in progress's first member) is part of QSA's snapshot,
and a rollback restores it from a per-(layer, slot) history of the last 32 rows' positions (`hist_rp`), as it does the ring's raw keys. Checks through the merge
(`eklow-engine-run-qwen4-image`, case one and two, oracle's rows and eklow's rows, 16 logits rows, 12 greedy tokens): bit for bit the numbers and ids of the
vision branch's own build run in the same session (one: 15/16, KL 0.0496 and 14/16, 0.0514; two: 11/16, 0.619 and 14/16, 0.535; the same greedy ids), and a
snapshot after the prefill, rewind and the same greedy steps with the engine's own rope_delta: ids identical, logits bit for bit, 4 of 4. The Q3 checks run
again on the merged build: all pass as above. Not covered: a snapshot or rollback with an image block in progress at a position that is not a multiple of 4
(both prompts end on a block boundary, 280 and 204), so `ring_pos`'s restore and rollback paths are written but unexercised.
## 2026-12-04 — Qwen 4 35B-A3B's vision (Q5): the Qwen3-VL tower back, checked against llama.cpp's mtmd; the engine's side as a patch

Branch `qwen4/vision` (the tower) and `qwen4/vision-engine` (a patch on `qwen4/engine`'s tip `829de56`, also kept as
`tools/vision/qwen4-engine-images.patch`).

**The tower is Qwen3.6's.** unsloth's `mmproj-F16.gguf` (rev `85a51187`) is projector `qwen3vl_merger` with the same
shapes as Ornith's (27 layers of 1,152, 16 heads of 72, FFN 4,304, 48 x 48 position table, merge 2, out 2,048, mean and
std 0.5, no deepstack layers): `src/model/vision_qwen3vl{,_fast}.*`, `src/image/qwen3vl_image.*` and `eklow-vision-qwen`
came back from `9548266^` byte for byte, only `CMakeLists.txt` and `tools/vision/prep_main.cpp` (its `qwen` mode) rewired.
Nothing in them was adapted.

**Ground truth.** The pinned oracle (llama.cpp `59b71652`, CUDA build) with `--mmproj mmproj-F16.gguf --image ...
--encode-only`: mtmd's clip encoder runs on the CPU in the oracle (`use_gpu = false`), on the F16 projector; the 4090 was
used only for the language model's logits below. Images: Inkling M5's synthetic set (60 x 44, 517 x 333, 640 x 640 shapes,
800 x 480 gray invoice, 1,280 x 640, 240 x 488 JPEG, a 3,200 x 2,400 JPEG) and eight generated edge cases (1 x 1, 17 x 9,
2,400 x 60, 20 x 3,000, grayscale, RGBA PNG, palette GIF, 1,600 x 1,200); no photographs.
- **Preparation** (stb decode, mtmd's `dyn_size` resize with align 32 and the pixel limits, Pillow bicubic, normalize): the
  token grid equals mtmd's on all 15 images at budgets 64 / 256 / 1,024 (1 x 1 -> 3 x 3 under the 8-token minimum, 2,400 x
  60 -> 75 x 2, 20 x 3,000 -> 1 x 94, ...), and the rows below agree, so the pixels are the same.
- **Rows** (relative L2 over all rows of an image / worst row, mean cosine >= 0.99999 throughout): fast path at 64 tokens
  1.2e-3..4.2e-3; at 256 0.9e-3..5.5e-3 (worst row 3.2e-2); at 1,024 (the largest 972 rows, 800 rows, 400 rows) 1.7e-3..5.2e-3,
  worst row 0.10 (cosine 0.9946, 1,280 x 640); reference path (fp32) at 64 tokens 0.7e-3..4.7e-3. The encoder is chaotic in
  single rows (a pixel level moves them 0.5-1.0, Qwen3.6 entry of 2026-11-02), so the band is the one set then: mean cosine
  >= 0.9993, total <= 4e-2. Time on fiona (fast, streamed weights): 96-100 ms at 12-64 rows, 130 ms at 240, 160 ms at 400, 300 at
  800, 365 ms at 972.
- **Card memory.** Now two modes. Own buffers (as before): 3.2 MiB at rest, reserve(64 / 256 / 1,024 / 2,048 tokens) holds
  144 / 210 / 283 / 348 MiB (activations, the two 30.6 MiB weight slots, the rows). **In a workspace the engine owns**
  (`VisionQwen3VL::use_workspace(regions, drain)`, as Inkling's tower, 2026-11-25): the activations, the two weight slots
  and the rows go into idle device regions; the tower then holds 3.2 MiB (the patch kernel and small vectors), and rows
  are bit for bit those of the own-buffer run (7 images at a 1,024 budget, same speed). It needs 151 / 220 / 301 / 378 MiB
  of regions at 64 / 256 / 1,024 / 2,048 tokens (`workspace_bytes`, `fits`): the Qwen 4 engine at 2,048 rows a step has
  larger buffers than that (`qkvz_` 100 MB, `qkv_` 75, `x_` 67, `att_` 33, ...; each buffer needs a region of its own, the largest
  item is the 64 MB attention scratch). Not wired to the engine: the engine worker passes its idle buffers and a drain.

**What llama.cpp does with an image** (mtmd.cpp and mtmd-helper.cpp at the oracle's revision; checked on `tokens.json` of
three prompts): the media marker is `<|vision_start|>` (248053), the rows, `<|vision_end|>` (248054), no newlines; row i of an
nx x ny image has rotary positions (t, y, x) = (p, p + i / nx, p + i % nx) (`mtmd_image_tokens_get_decoder_pos`), the image
takes max(nx, ny) positions (`get_n_pos`), the text after continues at p + max(nx, ny). Qwen 4 sets `mrope_interleaved`,
sections [11, 11, 10]: rotary pair ic of the 32 turns by component ic % 3 of the position. Its decode is causal. Two
Qwen 4 specifics beyond Qwen3.6: (1) the n-gram embedding hashes an image row as token `qwen4exp.ple.image_token_id` =
248056 (the image pad; the KV cell's `ext.tok` for an embedding input is `ple_embd_token`), so the caller's token ids for
a span are the pad; (2) the QSA indexer ropes by the same M-RoPE positions: its query, and a pooled key at the position
(t, y, x) of the block's first member (`new_pool_pos`), while block membership and visibility go by sequence order
(`indexer_kpool_by_order = true`), as eklow's K/V cells do. llama-server renders an image part as the text marker
(`<__media_RANDOM__>` per process, text parts joined with newlines but none around a marker; the chat oracle printed it for
three requests) and mtmd expands it: the text worker's `<|vision_start|><|image_pad|><|vision_end|>` placeholder, expanded
to the rows' pads, gives the same ids (`model::expand_image_pads`).

**Interface for the engine** (`src/model/image_rows.hpp`, on `qwen4/vision`): `model::ImageRows {offset, n, rows (host fp32
[n][2048]), nx, ny}`; `mrope_positions(start_pos, n, rope_delta, spans, out[3][n])` returns the rope_delta after the chunk
(`rope_delta_after` without the positions); `expand_image_pads(ids, pad, grids, &spans)`; `check_image_spans`. A slot's
`rope_delta` (sequence index minus rotary position) is the scheduler's, starting at 0; a prefix reuse cuts at an image's start
and restores it. Tower side: `enc.encode_host(bytes, spec)` -> `{rows, grid_w, grid_h}` (or `encode`, rows on the card);
the grid is known before encoding from `image::qwen3vl_size`. `eklow-qwen4-image-pos-test` checks the positions on
constructed cases (chunks cut at spans carry rope_delta; decode continues at n - delta) and on the oracle's `tokens.json`
(each image's sequence index, rotary start and grid equal llama.cpp's `pos`/`npos` for 1- and 2-image prompts).

**The patch** (`qwen4/vision-engine`, two commits on `qwen4/engine`): `Chunk::images` and `Chunk::rope_delta`; the engine puts a
span's rows in place of the embedding lookups and builds the rotary positions per chunk (`Rows::rpos`, `rpos_dev`, the
engine's `pos3_`); `qsa::RPos` (`kernels/qsa.*`): q/k rope in `prep`, the indexer's query in `idx_scores`, and the pooled key's
rope in `idx_pool`, whose ring now remembers the first member's position across chunks. With RPos equal to the sequence
position everything is bit for bit the old path's (`eklow-qsa-mrope-test`: q 1.4e-7, pooled keys 1.2e-7, scores 1.7e-7 against a
CPU reference with image positions over a 40-token prompt cut in 11 chunks, text RPos identical to null, image positions differ;
`eklow-qsa-test --no-real` unchanged). A sequence that uses RPos once must use it every call (the engine always does).

**The language model with an image in the prompt** (`eklow-engine-run-qwen4-image`: the oracle's prompt, its rows or
eklow's, chunks cut at image boundaries; fiona, 4,560 of 10,240 experts on the CPU, QSA on, Q4_K_M as it is). llama.cpp's CPU
and CUDA runs of the same prompt differ by the band below; the last 40 positions are compared (image and text after it):

| prompt (rows) | llama.cpp CPU vs CUDA | eklow, oracle's rows vs CUDA | eklow, eklow's rows vs CUDA |
|---|---|---|---|
| one: shapes 16 x 16 (256), 280 tokens | 34/40, KL 0.175 | 35/40, 0.205 | 34/40, 0.203 |
| two: 4 x 3 and 16 x 10 in a chat, 204 tokens | 32/40, KL 0.408 | 31/40, 0.466 | 35/40, 0.374 |

Prompt two cut at its images (chunks of 19, 170 and 15 tokens, rope_delta 0 -> 8 -> 152 carried; positions 189-203 only, the last chunk's): 14/15 against CUDA, KL 0.345.

(CPU vs CUDA for prompt two is the chaotic kind the 26B had, 2026-10-27; the text worker's replay is the check that
matters.) The engine reads the pictures: for the invoice (800 x 480, 240 rows) the greedy answer to "What is the invoice
number, the total and the due date?" is `Invoice number: 4721 / Total: 38.50 / Due date: December 3` with the oracle's rows
and with eklow's; a 972-row JPEG in one 1,024-row chunk (989 tokens, 10.8 s the first time) is described correctly (an
abstract gradient from warm upper-left to cool lower-right), 37/40 against llama.cpp's CPU run, KL 0.25. **Not a sharp check
of the positions:** swapping row and column, or giving every image one row (nx = n), changes the logits within the same
noise (KL 0.43-0.45 against 0.44, and the invoice is still read), so the positions rest on the equality of the rotary
starts with llama.cpp's `npos` (above), the formulas from mtmd's source, and the kernel test; a shapes prompt shows the
one-row grid worse (KL 0.35 against 0.155 and 36/40 to 33/40 top-1). A llama.cpp dump of Qcur/Kcur on an image prompt would
settle it (the oracle's image path does not dump the language model's tensors; a rebuild of the oracle is a nix-build of
llama.cpp).

**Open.** (1) Wire the tower to the engine's buffers and the server (scheduler: rope_delta per slot, pad tokens in the
history, prefix reuse cutting at an image's start, snapshots not inside an image, rows cached by hash). (2) The oracle's
language-model dumps on an image prompt. (3) The chat template: the text worker's placeholder matches; a test of a request
with images through `render_qwen4_request(allow_image)` against the chat oracle's prompt (marker replaced) is theirs.

## 2026-12-04 — Qwen 4 Q4: snapshots in the scheduler, the replay through the server with them, images

**Snapshots** (`scheduler_qwen4.*`, on qwen4/q3's engine). Every prompt is snapshotted one token before its end (the last token goes in a step of its own for its
logits, so that the same prompt again, or the next turn whose prompt parts from the sampled text exactly there, resumes at P - 1) and every 16,384 positions of a long
prompt (`--snapshot-positions`); prompts under 512 positions take none. Up to `--snapshots` (8; 67.7 MB of pinned host memory each, the K/V pages shared by reference)
are kept, the least recently used going first, and they give their pages up before an idle slot does when a step needs room. A new request takes the longest of:
a free slot whose whole sequence prefixes the prompt, or a snapshot that does (restored into the least recently used free slot). `PoolFull` from a step: snapshots
and idle slots give up their pages and the step goes again. Snapshots are dropped when the engine thread stops (a test server whose stop found a request in flight
once hung for 12 minutes holding fiona's lock, with the snapshots held; killed by hand; it has not recurred since the drop, but the supervisor kills a server that
stops answering for 90 s).

**The replay through the server** (fiona, production's side models, `profile-q0.json` placement for the first 23 episodes of the earlier run and `profile-real.json` for this one,
engine and QSA as of qwen4/q3 d5ff276, before qwen4/qsa-acc; effort high by default; llama.cpp's 4090 run is 109/126 excluding the membership moment). After 3 server sessions
(two stopped by the 45-minute limit, the third stopped by me at the lead's request): **132 episodes recorded (22 moments x 6): 106 pass, 18 fail, 8 not finished (the server stopped
under them: errors, to be redone); excluding the membership moment (6 of 6 pass): 100 pass, 18 fail of 118 finished (84.7%; llama.cpp 109/126 = 86.5%)**, so 107/126 if the 8
unfinished pass at the same rate. No request failed except those the stops cut. Failures read only as totals here; they have not been read by hand yet (the rest of the run and the
hand reading wait for the full resume with qwen4/qsa-acc). Speed through the server over the 423 requests of the three sessions: **93.3% of prompt tokens came from the slot
or a snapshot**; an episode takes 11-70 s (the no-snapshot server: 70-170 s); a request whose prompt is a snapshot's plus the new turn answers in 0.05-0.7 s;
cold prompts prefill at 300-340 tok/s at 10-20k depth (466-629 tok/s for the 1-3k tails); decode 24-26 tok/s.

**Images.** `--mmproj` for Qwen 4 (unsloth's mmproj-F16, `qwen3vl_merger`): the tower (`VisionQwen3VL`) loads before the engine with its activations reserved for
`--image-max-tokens` (1,024 by default: 283 MiB on the card; the engine has no idle workspace to lend yet, so it does not use `use_workspace`) and weights streamed from
host memory; an image is decoded, encoded with the scheduler held, its rows copied to the host and kept by the hash of its bytes (6 images). The text layer's placeholder
is expanded to the image's pads (`nx * ny`, the grid known after encoding); the request's prompt ids at an image's rows are `image_row_id(hash, row)` (negative: they
tell images apart in prefix reuse), the engine's tokens there the pad (n-gram hash as llama.cpp), `Chunk::images` the spans. An image goes in one chunk whole (a chunk
that would end inside one ends before it; `--chunk` must hold `--image-max-tokens` and the slots' decode tokens), snapshots are not taken inside one, and rope_delta is
the engine's. Checked on fiona (short session, no side models): a 3-shape picture (red circle, blue square, green triangle named), a follow-up question in the same
chat (3 shapes), an invoice's text read, a 1,003-token gradient picture with white text described and its text read in a second turn, the same turn again: 1,002 of 1,003
prompt tokens, then 1,002 of 1,065, then 1,064 of 1,065 from snapshots/the slot (the first prompt of 435 tokens takes no snapshot, under 512). Not run: the vision branch's
own cases' logits through the server (the engine's `eklow-engine-run-qwen4-image` covers those), more than one image in a prompt, an image larger than the chunk (refused at start).

**Speculative loop: not started.** qwen4/mtp's engine API is visible (`Config::mtp`, `Engine::mtp_draft(feeds, pick)` with `MtpFeed{slot, n, next, k}` and `MtpDraft`
candidates, `accept`, provisional cells) but its checks and decisions entry are not final (the driver was not built, first numbers only); the loop waits for it.
## 2026-12-04 — Qwen 4 QSA accuracy: the K/V format (branch qwen4/qsa-acc)

**Question.** tools' free-running KL (0.335 against llama.cpp CPU-vs-CUDA 0.100): is it QSA's K/V int8? **Answer: mostly not; the free-running KL on one prompt is chaotic noise.**
Q0's reference runs f32 K/V with no rotation (oracle.log: `n_rot_k = 0`, K/V f32), so llama.cpp's Hadamard only matters to reduce int8's own rounding, never to match Q0.

**Free-running, tools, last 64 positions, one run each** (kv0 int8 per 64; kv1 int8 + Hadamard; kv2 fp16; kv4 K int8 / V fp16): chunk 512: 0.335 / 0.364 / 0.151 / 0.242;
chunk 256: 0.134 / 0.369 / 0.266 / 0.110; chunk 128: kv0 0.100. The same format moves 0.10-0.34 with the chunk size alone: no ranking of formats is possible from it
(kv1 stayed 0.36-0.37 in both runs; unexplained, 2 samples). Four prompts, chunk 512/2048 (short, tools, long, deep) KL; decode fed llama.cpp's tokens KL:
kv0 0.130, 0.335, 0.117, 0.061; 2.7e-2, 3.3e-2, 1.2e-2, 4.3e-3. kv2 0.165, 0.151, 0.132, 0.072; 1.1e-2, 1.6e-2, 1.4e-2, 2.2e-3. kv4 0.142, 0.242, 0.100, 0.058; 1.5e-2, 4.0e-2, 1.1e-2, 2.2e-3.
(kv1: full set not finished.) Decode-fed KL is lower with fp16/V-fp16 on short and deep, mixed on tools/long: within noise.

**Teacher-forced (deterministic; `--teacher-noattn --verbose`, llama.cpp's inputs to every layer; relative L2 of attn_output against Q0; `short`, 75 tokens, all positions)**, layers 3 / 11 / 23 / 39 and the mean of the ten:

| format | bytes / cell-layer | 3 | 11 | 23 | 39 | mean (attn_output) | mean (attn_gated, pre-o-proj) |
|---|---|---|---|---|---|---|---|
| fp32 dense attention (`EKLOW_QWEN4_DENSE_ATTN=1`) | - | 1.02e-2 | 1.67e-2 | 1.96e-2 | 1.69e-2 | 1.66e-2 | - |
| kv0 int8 per 64 (as it was) | 1056 | 1.21e-2 | 3.07e-2 | 2.68e-2 | 1.84e-2 | 2.25e-2 | 1.20e-2 |
| kv1 int8 + Hadamard (K 256-pt, V 64-blocks) | 1056 | 1.13e-2 | 1.96e-2 | 2.12e-2 | 1.84e-2 | 1.82e-2 | 7.4e-3 |
| kv2 fp16 K and V | 2048 | 1.02e-2 | 1.67e-2 | 1.96e-2 | 1.69e-2 | 1.66e-2 (= dense) | 5.4e-3 |
| kv3 K fp16, V int8 | 1568 | 1.16e-2 | 3.06e-2 | 2.62e-2 | 1.81e-2 | 2.19e-2 | 1.15e-2 |
| kv4 K int8, V fp16 | 1568 | 1.07e-2 | 1.69e-2 | 2.03e-2 | 1.73e-2 | 1.74e-2 | 6.1e-3 |

So the stage is **V's int8 rounding** (K int8 costs almost nothing; kv3 = kv0): int8 adds ~1.5e-2 in quadrature to the attention block's error against dense; the rotation halves it
(0.75e-2) at no bytes; V in fp16 leaves 0.5e-2; fp16 pages sit exactly at the fp32 dense level. Not at fault: prep's rope/norm (fp16 pages reproduce dense to 3 digits), attend (2e-7 against double).
On `tools` (last 512 positions, three layers' gated dumps) all five formats are the same, 5.4-5.7e-2 mean attn_output, because the error is dominated by the input projections (q/k/v relL2 4e-3 even teacher-forced), so the format cannot move tools' KL.

**Landed: kv4 (K int8, V fp16)** as the default build (`-DEKLOW_QSA_KV=4`, CMake cache var; header `kernels/qsa.hpp`). Cheapest format within 5% of dense in the teacher-forced error; +49% K/V bytes (1568 B a cell-layer; 10 layers: 15.7 KB a position, 4.7 GB host at 300k instead of 3.2 GB; the card cache 2,048 pages a (layer, slot) 12.9 MB instead of 8.6; the prefill stage sized to max_ctx 262k: 430 MB instead of 277 MB; the miss gather's bytes x1.49, `stage_from_host` x1.49).
Other formats stay a build switch: 0 (old), 1 (Hadamard int8, same bytes, free, but 18% above dense; decode +4 us prep +6 us merge a layer), 2 (fp16, +94% bytes: step at 300k 594 us against 506, cold gather 372 us against 195). If the owner prefers memory, kv1 is the zero-cost choice. `eklow-qsa-test` passes in all five builds (the test follows the format); `eklow-qsa-replay` is format-independent (picks only).
Decode cost of kv4 (test, layer 3 real norms, 40 steps): attend 250 us against 226, step 510 against 486.
**Interface:** `Extras` unchanged. `QsaConfig` gained an optional test hook `on_stage(name, layer, slot, pos0, n, data)` ("Qcur", "attn_gated"); `qsa.hpp` gained kKvMode/kKb/kVb/kPageBytes as format constants (kPageBytes is 6,272 now: anything sizing pages must use it). The driver's `--teacher-noattn --verbose` prints the stage errors.
**Open:** kv1's tools KL 0.36 twice (cause unknown); free-running means over chunks 128/256/512 x four prompts per format were not completed (the card lock took ~20 min a job); a Hadamard-K + fp16-V hybrid is untested.
## 2026-12-04 — Qwen 4 35B-A3B's draft: the MTP head, measured against RadixArk's DFlash 2; the DFlash 2 forward

**Measured** (llama.cpp 59b71652 CUDA on the 4090, UD-Q4_K_M target, `tools/bench/spec-accept-qwen4.sh`, `spec_accept.py`; 16 requests a
set, thinking on, **1,024 new tokens at most** (the draft card's numbers are untruncated, so they are higher), 8 at a time; temperature 1 =
top-p 0.95, top-k 20; house = the 16 first single-moment prompts of `~/Software/eklow-data/qwen4/prompts`, 10-30k tokens, raw `/completion`,
one at a time; tokens per verify step, pooled over the requests, k = drafted tokens a verify, so k + 1 rows):

| draft | verify rows | GSM8K greedy / T1 | HumanEval | MT-Bench | house greedy / T1 |
|---|---|---|---|---|---|
| MTP (in-file Q5_K layer), k=3 | 4 | 2.82 / 2.71 | 2.68 / 2.58 | 2.38 / 2.25 | 2.46 / 2.27 |
| MTP (unsloth's Q8_0 file), k=1 | 2 | 1.96 / 1.92 | 1.93 / 1.88 | 1.85 / 1.79 | 1.91 / 1.80 |
| MTP Q8_0, k=2 | 3 | 2.57 / 2.52 | 2.48 / 2.35 | 2.27 / 2.21 | 2.38 / 2.11 |
| MTP Q8_0, k=3 | 4 | 2.81 / 2.72 | 2.68 / 2.54 | 2.38 / 2.27 | 2.51 / 2.33 |
| DFlash 2, k=3 | 4 | 3.18 / 3.08 | 2.78 / 2.68 | 2.29 / 2.14 | 1.89 / 1.83 |
| DFlash 2, k=5 | 6 | 3.81 / 3.59 | 3.31 / 3.01 | 2.53 / 2.42 | 2.00 / 1.86 |
| DFlash 2, k=7 (its block of 8) | 8 | 4.24 / 4.08 | 3.42 / 3.20 | 2.58 / 2.42 | 1.98 / 1.85 |

(The draft card, SGLang, untruncated: DFlash 2 GSM8K 5.8 / 5.5, HumanEval 4.9 / 4.5, MT-Bench 3.0 / 2.8; ours are 70-85% of those.) The in-file
Q5_K MTP layer scores the same as the Q8_0 file (house 2.46 vs 2.51). Runs of MTP k=5 and DFlash 2 k=1, 2 were queued and not run.

**Reading.** At equal verify rows DFlash 2 is ahead on reasoning and code (+13% GSM8K, +4% HumanEval at 4 rows), equal on MT-Bench, and **25-30%
behind on the house prompts (1.89 against 2.46 greedy)**: short thinking and tool-call JSON, ~160 tokens a turn, which is fiona's traffic. More rows
buy DFlash 2 nothing there (1.89 / 2.00 / 1.98 at 4 / 6 / 8 rows). On house prompts only the MTP head can pay for a verify of 3-4 rows.

**Cost on fiona.** DFlash 2: 487 MiB on the card (Q8_0 weights 401 MiB, two slots' rings 10 MiB each, scratch), block of 8: 4.5 ms (layers 2.3, head 1.65,
selector 0.5), inject 0.3 ms a step. The MTP layer is `blk.40` of the main GGUF (already in the 34.9 GB file: 566 MiB at Q5_K, of which experts 528 MiB,
which can be cold like any layer's); the 2 GB of unsloth's MTP file is 1,030 MiB of duplicate `token_embd` and `output` plus 873 MiB of layer. So the
card cost is a wash (~0.5 GiB either way); MTP adds one more QSA layer's K/V (+10% of the host pool and of the block cache) and drafts sequentially
(k passes of a layer + the 540 MiB head GEMV, my estimate ~2.5 ms each, 7-8 ms for k=3, against 3-4.5 ms for DFlash 2).

**Recommendation: the MTP head, k=1 to 3 by the engine's measured verify cost.** Estimate with Inkling's verify curve (1.27 / 1.74 / 2.41 x a
single step for 2 / 4 / 8 rows; Qwen 4's is not measured, its cold-expert path grows with the rows' union and may be steeper), a 36 ms step: MTP k=1
~1.4x, k=3 ~1.3x on house prompts; DFlash 2 k=3 ~1.0x, k=7 below 1.0x. DFlash 2 wins only if the traffic turns to long reasoning/code and an 8-row
verify costs under ~2x a step (GSM8K k=7 ~1.7x). Caveats: the engine's rows curve decides k; DFlash 2's taps are llama.cpp's reading of the draft
(below), not SGLang's, and the 15-30% gap to the card could be that or truncation.

**The DFlash 2 forward (done, `src/model/dflash2*`, generalised from Inkling's).** The converter of 59b71652 fails on this target (a `super()` in
Qwen4Exp's `set_vocab`, fixed in a copy; the tokenizer dir had to be the compat one); GGUFs in `~/Software/eklow-data/qwen4/draft/gguf/` (BF16 sha256
67b67f50..., Q8_0 8f614984..., llama-quantize). Config from the GGUF: 5 layers, 16 query heads over 2 (group 8: a new `attend` kernel instance,
head 128, fp16 ring), rope 1e7, window 2048, **causal inside the block** (`dflash.attention.causal` true, model.py's `is_causal`: `block_causal` now
set from the key for DFlash 2 too), `logit_scale` 1 accepted, selector rank 256 top 16, vocabulary 248,320 (the target's table and head: Q5_K rows,
Q8_0 head, both usable as they are). Checks on fiona's card (`eklow-dflash-test`, `ref_torch_qwen4.py` = z-lab's model.py in fp32 on real target
features from Q0's dumps, 75 / 128 / 256 rows, blocks of 8 and 5, window 2048 and 48): reference vs model.py hidden rel 2.5-5e-6, lattice 0.6-1.4e-6,
12 of 12 greedy paths equal, no candidate differs; serving (Q8_0, int8 activations) vs exact is chaotic as in October (logits 3-4%), so judged by
teacher-forced agreement with the text (`accept`): exact 0.324 / 0.354 / 0.217 tokens, serving 0.315 / 0.354 / 0.217 (those texts are prompts,
hard to predict; this checks the arithmetic, not acceptance). The tap kernel (`dflash::mean_streams`) equals numpy's mean exactly.

**What the draft needs of the engine (DFlash 2).**
- Features: for every row the target runs, **the mean over the 4 hyper-connection streams of the residual after layers 19, 23, 27, 31, 35 (0-based,
  after the layer's FFN combine: Q0's `l_last-L`, not `hc_combine-L`, which is mid-layer)**, fp32, `[row][5 x 2048]` in that order
  (`dflash::mean_streams(src [rows][4][2048], ..., out, ld = 10240, col = tap * 2048)`). This is llama.cpp's `hc_stream_mean` of `t_layer_inp`
  (ids 20..36 stored); the teacher-forced test on my texts could not tell it from single streams, the llama.cpp acceptance is the evidence.
- Rows: prefill rows only for the last `reach()` = 2,048 positions of a prompt (earlier ones are never read); every decode and verify row. After a
  verify with a accepted, `inject_rows` the first a + 1 rows (anchor and accepted drafts) at their positions; nothing to roll back in the draft
  (its context never holds a rejected token). After a prefix-cache restore the ring is empty: either restart it there (a run may start past the
  context end; acceptance dips for 2k tokens) or snapshot the ring (10 MiB a slot).
- A verify of anchor + k drafts (k <= 7; the block is causal, so a shorter block gives the same earlier positions); the anchor's id and position per
  slot; `Dflash2Target` = the target's `token_embd` (host table option) and its Q8_0 head on the card; mask token 248077 (from the GGUF).
- Output: a `serve::Lattice` per block, walked with the engine's sampler (`serve::walk`), as for Inkling.

## 2026-12-04 — Qwen 4's MTP head in the engine (branch qwen4/mtp = qwen4/q3 + qwen4/draft)

**What it is.** llama.cpp's `graph_mtp` (qwen4exp.cpp at 59b71652) on the main GGUF's `blk.40`, as the draft of engine_qwen4. A *pair* is the target's
final residual after row j (all four streams, `x_` at the end of `Engine::step`) and the token that follows it; stream s of the block's input is
`eh_proj([enorm(e); hnorm_s(h_s)])`, then one trunk-style layer (hc_mix, QSA attention on the block's own K/V cell j, hc_combine, hc_mix, MoE + shared
expert, hc_combine); `h'` = its streams, logits = target head(`hc_head`(h')) with the block's own head mixer. A drafted token is the next pair's token
with h' as its h, at the next cell. Cell j is the pair of position j (llama.cpp's MTP cache holds the pairs in order from position 1; the rotary
position is j + 1, which only matters relatively), so a slot's committed cells equal its target length, and a draft chain's cells are provisional.
Code: `src/engine/mtp_qwen4.cpp` (new), a reference `model::qwen4_mtp_forward` (host fp32, qwen4.cpp), the driver `tools/engine_mtp_qwen4`.

**API (engine_qwen4.hpp).** `Config::mtp`; `Engine::mtp_draft(feeds, pick)` with `MtpFeed{slot, n, next, k}`: feed the first n rows of the slot's chunk in
the *last* `step()` (a prefill chunk's rows, or a verify block's accepted rows), `next` = the token after row n - 1 (the sampled one; -1 for a
non-final prefill chunk: its last pair waits as a carry), k drafted tokens; returns per feed `MtpDraft{tokens[k], cand[k][16], logit[k][16]}` (each
step's top 16 by logit; `pick(slot, step, cand, logit)` returns the index taken: 0 = argmax). One call batches all feeds (all slots) in one pass of pairs
plus k - 1 chain passes of one row a slot. `mtp_active(slot)`, `mtp_cells(slot)`; tests: `set_mtp_dump`, `final_streams`.

**Engine edits, exactly (for the integrator).**
- `engine_qwen4.hpp`: `Config::mtp`; `Extras::hc_head_mtp` and `Extras::truncate_layer` (virtual, defaults throw / do nothing); the public MTP API above;
  private members (`mtp_*`, `mx_ mh_ min_`, top-16 scratch) and `mtp_pass`, `mtp_top16`.
- `engine_qwen4.cpp`: (1) the constructor loads layer `n_layer` like a trunk layer when `Config::mtp` (loops over `NLt`; `recurrent` false there) and the
  block's `eh_proj`/`enorm`/`hnorm`; (2) `place_experts` counts the block as layer 40 of the placement (a 41st row of the profile if present, else the
  average count of the trunk's experts); (3) `step()` stores the step's tokens and spans (`last_tokens_`, `last_spans_`) after `extras_->reserve` and
  marks the slot's step unfed (a second step on an unfed slot turns its draft off); (4) `release`, `snapshot`, `restore` carry the MTP state
  (cells, ok, carry row: 32 KB a snapshot; snapshot first rolls the block's provisional cells back).
- `qsa_extras.cpp/.hpp`: `QsaConfig::mtp` adds layer 40 as one more QSA layer (own host K/V pool of the same pages, own pooled keys, caches, indexer rings);
  `truncate`/the ring restore loop over the trunk's layers only (`n_trunk_`); `mtp_written_` apart from `written_`; new `truncate_layer(40, slot, cells)`
  (the indexer ring and decode cache back to `cells`); `restore` sets `mtp_written_`. Merge risk with qwen4/qsa-acc: `truncate`, the constructor loop,
  `attention`'s `written_` line.
- `extras_qwen4.cpp/.hpp`: `with_mtp` ctor argument: the block's hc mixers and head mixer (Q5_K in the file, re-quantized to Q8_0 on the host for
  `hc::make_mixer`: the added error is a fourth of the Q5_K grid's), `hc_head_mtp`, `hc_mix(layer = n_layer)`, `truncate_layer`.
- `CMakeLists.txt`: `mtp_qwen4.cpp` in `eklow_qwen4_engine`, `eklow-engine-mtp-qwen4`.

**Checks (fiona, the real profile, UD-Q4_K_M).**
- The block against the host fp32 reference on the engine's own final residuals, Q0's 75-token prompt (74 pairs, all rows): logits rel L2 mean 2.3e-2,
  typical 1-2e-2, worst 0.21 on 7 of 74 pairs (int8 activations and cold-expert rounding; the output streams the same: 1e-2); argmax equal 71/74.
- The same on llama.cpp's residuals (Q0's `l_last-39`): argmax equal 61/74; but reference-on-engine-residuals against reference-on-llama.cpp's is 60/74,
  i.e. the trunk's drift in the final residual (rel ~1e-2) moves the MTP's argmax as much as the block does. No llama.cpp MTP logits were dumped (the
  oracle has no MTP context; `common/speculative.cpp` logs no drafts): the end-to-end check is acceptance, below.
- **Acceptance in eklow against llama.cpp's, same prompts, greedy** (tokens a verify; llama.cpp = its in-file Q5_K MTP run, 59b71652, k=3, per request):
  GSM8K 0/1/2: eklow 2.80 / 2.84 / 2.82, llama.cpp 2.80 / 2.89 / 2.81; house 01-04 (256 tokens; llama.cpp to the end of the turn): 2.45 / 2.56 / 2.64 / 2.60
  against 2.29 / 2.50 / 2.61 / 2.56. Over 8 prompts a set, 256 tokens, k = 1 / 2 / 3: GSM8K 1.96 / 2.55 / 2.81 (llama.cpp k=1,2,3 16 requests: 1.96 / 2.57 / 2.82),
  HumanEval 1.95 / 2.57 / 2.82 (1.93 / 2.48 / 2.68), MT-Bench 1.84 / 2.28 / 2.39 (1.85 / 2.27 / 2.38), house 1.93 / 2.38 / 2.58 (1.91 / 2.38 / 2.46-2.51).
- Snapshot/restore with the draft (each prompt's prefill snapshotted once, restored for every k: the carry row, the cells and the ring come back): the runs
  above, outputs consistent. Two slots in one verify step and one `mtp_draft` call: GSM8K pair identical to the solo runs (152 and 200 tokens, same steps);
  a house pair diverges from its solo runs after 21-26 tokens with the same number of steps +-2 (the engine's 1-row / 2-slot numerics, not the draft's).

**Verify cost by rows** (fiona, context 4,096, 10 reps, median ms; `rows`): plain decode (1 row) 39.6; a verify block of 1 / 2 / 3 / 4 / 5 / 6 / 7 / 8 rows
41.9 / 55.5 / 64.3 / 69.1 / 80.7 / 89.8 / 106.0 / 107.3 (1.06 / 1.40 / 1.62 / 1.74 / 2.04 / 2.27 / 2.68 / 2.71 x a decode: close to Inkling's 1.27 / 1.74 / 2.41
at 2 / 4 / 8 rows for the cheap rows, steeper after). The draft: feed 1 row + 1 / 2 / 3 drafts 3.8 / 7.7 / 11.4 ms (3.8 ms a pass).

**k and the speed** (the same loop, `accept`, 8 prompts a set, 256 tokens, greedy; tokens a second including the draft and the feed; the plain decode of the
same loop is 22-23 tok/s with the feed's 3.8 ms, ~25 tok/s without):

| set | k=0 | k=1 | k=2 | k=3 | tokens a verify at k = 1 / 2 / 3 |
|---|---|---|---|---|---|
| GSM8K | 22.6 | 35.4 | 36.0 | 34.3 | 1.96 / 2.55 / 2.81 |
| HumanEval | 23.5 | 37.2 | 38.3 | 36.2 | 1.95 / 2.57 / 2.82 |
| MT-Bench | 21.7 | 31.8 | 31.0 | 28.2 | 1.84 / 2.28 / 2.39 |
| house (8-22k prompts) | 22.4 | 33.8 | 32.6 | 30.4 | 1.93 / 2.38 / 2.58 |

**Pick: k = 1 as the default (k = 2 within 1-4% on reasoning and code, 4% under it on house prompts, and its verifies are cheaper when two slots verify at
once and the cold experts' union grows), over a plain decode of ~25 tok/s: house traffic ~33.8 tok/s = 1.35x, GSM8K / HumanEval 1.4-1.5x.** Expect less
through the server: temperature 1 lowers the acceptance (llama.cpp: 1.80 against 1.91 at k=1, 2.27 against 2.46 at k=3 on house prompts), the grammar and
sampler work between the verify and the draft call is on the critical path, and two slots decoding at once make a verify cost more than one slot's. The
sampling needs the draft's q: `MtpDraft::cand/logit` are the top 16 (a lattice of one chain: p = softmax(logit / T) over them), enough for
`serve::DraftBlock{top_k = 16, cand, q}`; picks by argmax make q a point mass (always accepted with probability p(d)).

**What the scheduler (qwen4/server) calls, in order** (the shape of scheduler_gemma4's spec loop, with `Engine::mtp_draft` where it calls
`draft->lattices` and no capture rows):
1. Prefill chunk `c` of slot s (`Chunk`, no `verify`): `step`; then for a non-final chunk `mtp_draft({{s, n_rows, -1, 0}})`; for the final chunk, sample the first
   token x from its logits (the sampler, grammar), then `mtp_draft({{s, n_rows, x, k}}, pick)` -> the first draft d_1..d_k. Every step of the slot must be
   followed by its feed before the slot's next step, else `mtp_active(s)` turns false (no drafts until `release`/`restore`); a plain decode step is fed
   as `{s, 1, next, k}` too.
2. A round: `Chunk{s, pos, {anchor, d_1..d_k}, logits_rows = k + 1, verify = true}` (anchor = the last committed token, not yet run); `step`; `serve::verify`
   with the rows' constraints (parser, tool grammar clones, as for Inkling) -> `accepted` m (drafts kept) and `next`; `Engine::accept(s, m + 1)` (the anchor's row
   always stays); then `mtp_draft({{s, m + 1, next, k}}, pick)`. All slots of a step go in one `step` and one `mtp_draft` call (batched). Skip the call
   (k = 0 still feeds) only when the request ends.
3. Restore/rewind (prefix cache, `Engine::restore`): the MTP state returns with the snapshot (cells, carry); take snapshots only between a feed and the
   next step (a snapshot of an unfed slot turns its draft off). A snapshot after the final prefill chunk's step must come after the feed.
4. End of turn under the tool grammar (DECISIONS 2026-11-27): the draft proposes the end-of-turn token like any other; rows past an ended grammar are
   unconstrained and only needed if the end token was accepted; nothing after the end token is kept; the request ends at the end token and its slot is released
   (the draft's state goes with the slot). The first draft after a turn's end token needs no special case: the grammar's allowed set only constrains verify rows.
5. Images (M-RoPE): the draft's rotary positions are text-like (`cell + 1 - rope_delta`); a slot whose context has images drafts a little worse (rows inside
   an image span use the wrong rotary position); drafts never change the output.

**Not done / open.** (1) k = 5+ and a sampled (T = 1) run through the engine: only llama.cpp's T = 1 acceptance exists. (2) The block's experts are placed as an
average layer; with a measured routing profile of MTP steps they could be put by use (a 41st row in the profile: supported). (3) The 1-row against 2+-row
numerics gap of Q3 (house pair above) is unchanged: verify rows are not bit-equal to plain decode, so a greedy sequence may differ from plain decoding.
(4) The first cell after a restore of an unfed snapshot is not in the draft's context (the draft is off for that slot until release).
(5) llama.cpp's MTP logits were not dumped (the oracle has no MTP context): the host reference follows `graph_mtp` line by line, and acceptance equals llama.cpp's.

## 2026-12-04 — Qwen 4 Q6: MTP speculative decoding in the server

`--mtp` (the head is `blk.40` of the main GGUF: no extra file) and `--mtp-k K` (1 to 7, default 1) turn on `Config::mtp`, `QsaConfig::mtp`, the extras' MTP head and the
scheduler's loop (`scheduler_qwen4.cpp`), in the calls' order of the MTP entry: every step of a slot is followed by its feed (a non-final prefill chunk `{s, n, -1, 0}`, the final
one and a plain decode `{s, n, sampled, k}`, a request that ended `{s, n, -1, 0}` so that the slot's sequence stays usable for the next turn), one `mtp_draft` call a step for
all slots; a verify round is `Chunk{anchor + k drafts, logits_rows = k + 1, verify}` -> `serve::verify` (lossless rejection sampling, the tool grammar cloned per row
and the end-of-turn rule of 2026-11-27: rows past an ended grammar unconstrained, an empty allowed set unconstrained) -> `Engine::accept(slot, kept rows)` -> the feed with the
sampled next token. The draft's picks are argmax when greedy and a draw from softmax(logit / T) over the step's 16 candidates otherwise, that distribution being q.
Snapshots are taken after the feeds of a step. A request's `"speculative": false` (or 0) decodes it plain (for checks); the usage reports `speculation`, the log line the tokens a
verify. A failed draft call turns drafts off for the step, not the requests.

**Checks** (fiona, production's side models, `profile-real.json`, `--mtp --mtp-k 1`): `serve_test_qwen4.py` (tools on, streaming, end-of-turn under the grammar, efforts, tool results,
two at once, cancel) all ok. Lossless (`mtp_check_qwen4.py lossless`, 300 requests each with and without, temperature 1, the first five tokens of "a random two-digit number and a color"):
21 distinct strings, the same top four with 104/58/35/24 against 112/53/31/22, chi-square 11.2 on 10 degrees of freedom (5% critical ~17). Speed (`speed`: an 8.7k-token prompt,
500 tokens of JSON out, temperature 1, cached prompt): plain decode 23.1-23.2 tok/s, MTP k=1 35.0 tok/s (1.5x; the output was fully predictable: 2.00 tokens a verify, 250 of 250
accepted, which a house reply is not: the engine's loop measured 1.93 tokens a verify on house prompts); the "159.5 ms a step with two requests decoding" first reported here is NOT a decode cost (see the correction below). The replay with MTP on has not been run (card sessions of at most 10 minutes until qwen4/qsa-acc lands).

**Correction: the 159.5 ms a step with two slots.** It came from the log's per-step line during the lossless check, where two clients sent 45-token prompts with 5-token
answers: every request is one prefill step (the log's own prefill rate there is 135-190 tok/s, ttft 0.27-0.28 s for 45 tokens: the engine's fixed cost of a small step, the
cold experts' CPU pass and the 40 layers' launches, not the prompt) and two verify steps, and the line averages engine time over all the steps of the interval, prefill steps
included (~270-330 ms against ~60-80 ms). The scheduler side holds up: both slots' verify rounds are chunks of the same `Engine::step` (one call, `eng_.step(chunks)`) and the
feeds of both slots one `mtp_draft` call; the only per-slot serial work on the engine thread is the sampler/verify (0.6-0.8 ms a step) and the grammar. Nothing in the server
serializes the two slots. The measured pure decode steps: one slot 43-55 ms at k=1 (verify of 2 rows plus the draft 2.6-4.5 ms); two slots in a step with no prefill in it were not measured
(the one `running 2` interval without short requests, 04:03:05, is the two-at-once test with mixed phases: 57.3 ms). To measure it, send two long cached requests together and read the
per-step line (engine step of 4 rows in two chunks; the expected cost is the engine's rows curve, 55.5 ms for 2 rows, 69.1 ms for 4).
## 2026-12-04 — Qwen 4: qwen4/q3 holds Q3, the images, qsa-acc's K int8 / V fp16 pages and the MTP head

Merged in this order: qwen4/qsa-acc (2791bd7; one conflict, in the decode loop of `Qsa::attention`: the verify-row loop kept, `stage_hook` added after its `attend`),
then qwen4/mtp (bf9ce68; no code conflict, it was built on the image-merged q3). Every page-size use follows `kPageBytes` (now 6,272), so the snapshots'
tail copies and the copy-on-write follow the format. Checks on the merged tree (fiona, real profile): `eklow-qsa-test` all within tolerance (q 1.3e-7, pooled keys
1.2e-7, attention 3e-7 against the dequantized pages); the Q3 checks (two slots, snapshots at every residue mod 4, rewind, verify rows and rollback with
oracle drafts, full pool) all pass bit for bit as before (the 1-row against 2+-row noise vs the T=1 straight runs is 0.55-0.61 worst row, as before); image cases
one and two through the engine's own rope_delta and snapshot: KL 0.048 / 0.040 (one, oracle / eklow rows; 15/16 both) and 0.440 / 0.485 (two, 14/16 both),
the snapshot-rewind-regenerate check bit for bit (the numbers moved a little from the pre-merge 0.050 / 0.051 / 0.619 / 0.535 with the V fp16 format); MTP: `check` 69/74
argmax against the host reference (worst rel 0.15, mean 0.021), `accept` on gsm8k-00..02 and house-01 at k = 1 / 2 / 3: 1.92 / 2.50 / 2.70 tokens a verify
(gsm8k k=3 2.85 / 2.84 / 2.82 against MTP's own 2.80 / 2.84 / 2.82; house-01 2.42 against 2.45), 36.1 / 37.4 / 34.7 tokens a second.

## 2026-12-04 — Qwen 4 Q4: the functional sign-off through the server (qwen4/q3 with qsa-acc and MTP merged, head 435aafd)

`eklow-server` with production's arguments (two slots, pool 300,000, `profile-real.json`, EmbeddingGemma 2 with its projector and the reranker beside it) plus `--mtp --mtp-k 1` and
`--mmproj` (images up to 1,024 tokens): 9.12 GiB of weights on the card, 6,937 experts on the CPU. Checks first: `serve_test_qwen4.py` all ok, `mtp_check_qwen4.py lossless`
(150 requests each, temperature 1) chi-square 6.5 on 5 degrees of freedom, a picture and a second turn about it (1,002 of 1,062 prompt tokens from the slot, speculation in the usage).

**The private sandboxed replay, set 1 x 6 (8 moments, effort high by default, one 45-minute session): 44 of 48 pass, no failed request** (503 requests; none ended by an error
or a sampling, grammar or draft failure; the first attempt lost its first three episodes to my SSH tunnel, not to the server). Read by hand, the four failures are the model's, of the
kinds the llama.cpp run showed: a reminder asked for in Eastern time set at the same hour Central (1), a workout logged in a new file of the model's own instead of the shared workout log (2),
a recommendation edit that put a watched title first (1). Qwen 4 on llama.cpp (4090, no draft) scored 109/126 over all moments (86.5%); set 1 here is 91.7%, a sample of 48.
Through the server: **93.4% of prompt tokens from the slot or a snapshot** (352 requests logging decode, 2.80M prompt tokens, 2.62M cached); an episode took 8-62 s by moment (median of
medians ~22 s); **MTP at k=1: 89.3% of drafted tokens accepted = 1.89 tokens a verify** (per-request median 1.96; the engine's loop measured 1.93 on house prompts at greedy, 1.80 at
temperature 1 on llama.cpp); decode median 27 tok/s over requests that include the tool-call grammar's turns and 10-60-token tool calls (a 500-token reply decoded at 35 tok/s);
prefill of a cold 10-16k tail 350-380 tok/s. The rest of the replay (all 21 moments x 6, the optimized build) is later.

## 2026-12-04 — Qwen 4: QSA on the matrix units, verify rows together, the card bytes QSA holds (branch qwen4/opt-qsa)

From qwen4/server 435aafd, on fiona (A770M, the card shared under `~/eklow-perf/gpu.lock`, other workers' CPU load beside: step times of the whole engine were 3-4x their quiet values
during these runs, so only GPU-side numbers are quoted; kernel numbers are medians or means of 6-40 calls, +-15% between runs of the same binary). Baseline build: 435aafd with only the
bench switch of `eklow-engine-run-qwen4` below. All the checks pass (list at the end).

**What changed.**
- `attend` (K int8 / V fp16 pages, `EKLOW_QSA_KV` 4; the other formats keep the scalar kernels) is `AttnX` in `kernels/qsa.cpp`: a work-group of 8 ESIMD threads a (query, KV head,
  split), thread j owning dims 32 j .. 32 j + 31. A chunk is 16 cells (4 entries: picks, then the tail block's valid cells at entry n_full); scores are `S^T[key][head] = K Q^T` with the
  pages' int8 rows converted to fp16 as the A operand (8 keys x 16 dims) and `prep`'s q tile (`qb_out`: q / 16 as fp16 B tiles) as B, a scale per key and 64 dims applied to the group's
  accumulator, the 8 threads' partial tiles summed through shared local memory (one barrier a chunk); every thread then does the softmax (maximum and sums over keys are element-wise over
  the tile's rows), moves P^T to the A layout of P.V with an identity dpas, and multiplies by V (fp16 rows paired into the B operand in registers) for its 32 dims. One split: the kernel
  finishes the head (O / l times sigmoid(gate), the gate read where the projections left it); several: (m, l, O) partials and `merge_x` (weights once a head, four lane groups, 16-byte loads).
  The split count depends only on the call's rows (`512 / rows`, at most 65), never on the picks' count or the batch-mates, so a row's bits are what they were in any grouping.
- `prep` takes the projections where they lie (`q_stride` / `kv_stride` 9216: no packed copies of q, k, v and the gate: -3 copies a layer) and writes the fp16 q tiles; the fp32 q only for the
  test hook. The indexer's pooled keys are fp16 (`Indexer::pooled`): the scores kernel reads half the bytes.
- **Verify rows together.** `Qsa::attention` passes a verify block (up to `kResolveRows` = 3 rows at a time) through one `prep`, `idx_pool`, `idx_scores`, `select`, one `resolve_rows` (one
  step for all the rows: a block several rows pick is claimed once by the first lane that finds it missing, victims are the least recently used slots the step does not use, every row's
  slots are read from the map after the victims are in), one `gather` and one `attend`; the picks of each row are the picks a decode run gives it.
- **Windows.** The prefill stage holds `QsaConfig::stage_blocks` = 16,384 blocks (65k positions, 103 MiB); a chunk reaching past it goes through it a window at a time: scores and picks of all
  its rows first, then per window `stage_from_host` and an `attend` with `AttnWindow` (entries outside the window are skipped; the running maximum, sum and the unnormalized O stay in
  `cm`/`cl` and the output rows). `EKLOW_QSA_STAGE_BLOCKS` overrides it (a test of the windows at a depth the stage would hold).
- The prefill batch sizes its scores buffer by the context (16 MiB of scores, rows as long as the context: 256 rows to 16k blocks, 64 at 65k blocks).
- Tools: `eklow-qsa-test` gained groups of 1-3 decode rows, the windowed attention, `--bench-attend DEPTH` (ablation switches `g_attx_dbg`, split counts) and the verify-block timing in the
  depth bench; `eklow-engine-run-qwen4`: `EKLOW_BENCH_ATTN=1` runs QSA in the benches (they otherwise take llama.cpp's `attn_output`: the earlier "decode bench" and "bench-prefill" numbers
  contain no attention at all, and with `--chunk 4096` the long case's dumps hold only 256 rows, so they are 256-row chunks), and `--profile` also reports the stages of the whole prompt
  prefill (what the real prompt costs, QSA in it).

**Prefill.** `eklow-qsa-test` (layer 3's real norms, a chunk of 4,096 at position 1,000, 16 batches of 256 rows, all kernels of the chunk): 117.6 ms before, 25.6 ms after;
attend + merge of a 256-row batch 7.4 ms -> 1.28 ms (5.8x; 512 picks each). Chunks of 2,000 at 0: 39.1 -> 11.5 ms; of 2,999 at 3,001: 92.4 -> 17.9 ms. Through the engine
(`--chunk 4096 --profile`, the whole prompt, the `attn` stage = projections + QSA + o-projection; the GPU-bound stage, the rest of the prompt's time was CPU experts under load):
12k prompt 5.23 s -> 1.63 s (3.2x), 33k prompt 14.95 s -> 6.29 s (2.4x). Per 4,096-token chunk that is ~0.54 s at 12k (was 1.74 s) and ~0.79 s at 33k (was 1.87 s): the 2,000+ tok/s target
(2.05 s a chunk for everything) is not reached by QSA alone at depth: what is left in it is the indexer's scores (~8 ms a layer and chunk at 12k, ~20 at 33k, fp32 on the vector units) and the
O(n) `stage_from_host` (1.6 ms a layer at 12k, 4.4 at 33k).

**Decode** (`eklow-qsa-test --depth`, one query, 2,048 cache slots, a layer's kernels in us; before / after): at 12k prep 10.6 -> 8.4, scores 30.9 -> 21.3, select 24.5 -> 26.9, resolve 25.9 -> 28.8,
attend 85.1 -> 44.7, merge 10.0 -> 22.3: sum 195 -> 160; at 33k sum 275 -> 206 (scores 59 -> 31, attend 97 -> 47, merge 11 -> 24); at 300k 564 -> 409 (scores 289 -> 122, select 117 -> 131,
attend 86 -> 63). A decode token has ten of them: ~0.4-1.5 ms of ~42 ms. The new attend does not help a single row as it does a batch: with R = 1 and no K/V work at all it still takes ~50 us
(attend + merge; 129 / 65 / 33 / 16 splits 57 / 47 / 53 / 84 us at 12k), so a decode row is bound by the chain a thread runs for one chunk (its ~1,500 instructions at a few threads an EU),
not by bytes; the merge costs more than the old one (a loop over 65 splits against 33).
**Verify block** (12k, 2,048 slots, the layer's kernels summed, wall in brackets): 1 row 168 (207) us, 2 rows 194 (232), 3 rows 236 (280) against 2 x 207 and 3 x 207 one after the other: the
second row costs +25 us a layer instead of +207, i.e. ~0.25 ms a verify block over ten layers instead of ~2 ms (33k: 197 -> 225 wall; 300k: 405 -> 493). The 55.5 against 39.6 ms of a 2-row against
a 1-row block (DECISIONS Q3) is therefore almost all the experts and the rest of the layers, not QSA: `eklow-engine-mtp-qwen4 rows` ran under 4x CPU load here (1 row 191 ms, 2 rows 262 ms,
plain decode 184 ms; unusable as absolute numbers) and has to be repeated on a quiet machine.

**Card memory QSA holds** (`qwen4 qsa extras: ...` at construction; production's shape = 2 slots, MTP layer, pool 300,000, max_ctx 262,144, `--batch` 2,048; the same formula, MiB):
pooled keys 403 -> 201 (fp16), decode caches 276 (2,048 slots a (layer, slot): unchanged), prefill stage 392 -> 102 (16,384 blocks + the windows' buffers), attention partials 133 -> 8,
scores 64 -> 16, per-row buffers (q, k, v, gate packed, fp32 q) 140 -> 29 (what remains: raw indexer keys and queries, q tiles, the indexer's activations), indexer weights 28:
**~1,445 MiB -> ~662 MiB at rest, and the same at peak** (every buffer is allocated at construction; nothing is allocated in a step). The decode caches are the rest worth looking at: 1,024 slots
would give back 138 MiB for 3x the decode misses (DECISIONS qsa-acc: 67-127 a (layer, step) against 21-59). The pinned host pool is unchanged (4.38 GiB for 300k positions).

**Did not help / dropped.** (1) First `AttnX` (a thread a (query, KV head, dim quarter), 64 GRF of output a thread): 10.5 ms a 256-row batch against the old 7 ms; ablations (K work 5.4 ms, V 3.2,
the P transposition 2.1 of 6.5) and 7 KB of spills said the thread's registers were the cost; converting the pages' int8 a 16-byte region at a time (the `A` tiles) was ~2x slower than the
group at once but the group's 1 KB of fp16 spilled too (8.5 ms). The work-group of 8 threads (32 dims each, the scores' partials through shared local memory, no spills) took 1.2 ms.
(2) A fixed 129 splits for one row (the first version of `merge_x` looped over all of them: 98 us; the four-lane-group version ~22). (3) Not done: batching the two slots' decode rows
into one set of launches (rows of different slots have their own caches, rings and page tables: the kernels would need per-row descriptors; a launch is ~5-10 us and an in-order queue runs
them one after the other, so the gain is the merge/attend latency of one of the two, ~0.1 ms a layer); the indexer's scores on dpas (the pooled keys are indexed by page, so a B tile of 8 blocks is
a gather); select over several work-groups (a decode row's 131 us at 300k, 27 us at 12k); union-sharing of picks across a prefill batch (neighbours share ~55% of picks pairwise but a 16-query union is
3.4-4x one query's 512 blocks on the 4090's decode picks: the attend is now near the L2's bandwidth, ~650 GB/s of K/V reads).

**Rows and exactness.** A row's bits no longer depend on its batch-mates (same split count for 1-64 rows, picks' count irrelevant), but the prefill batch (256 rows, 2 splits) differs from a decode row (65 splits). The Q3
`verify` test (verify rows against a plain chunk of the accepted tokens, bit for bit) failed 2 of 3 modes with the first version for that reason; chunks of up to 8 rows (`kDecodePathRows`) now take the decode path
(cache, `resolve_rows`), and it passes exactly (136/136, 117/117, 83/83 exact). Verify blocks never use the stage (the 1.67 ms `stage_kernel` a layer the decode worker traced in a 2-row step is the stage path of a 2-row chunk
that is not marked verify, or an older tree: in this tree a verify block costs the scores/select/attend of its rows and one lookup). There is no host readback per layer in `Qsa::attention` (readbacks only with the test hooks); the
host's per-layer work is ~9 launches, `resolve`'s misses are decided and gathered on the card. A launch-free decode (one kernel for resolve+gather+attend) was not tried.

**Checks.** `eklow-qsa-test`, `eklow-qsa-mrope-test`: all within tolerance (attention 5.7e-5 .. 3.6e-4 rms against the dequantized pages, pooled keys 2.1e-4 (fp16), 0 wrong picks of 15-31k, windowed against whole 1.2-1.8e-4,
decode in groups of 1-3 rows through the page-by-page cache check). Q3 (`eklow-engine-q3-qwen4`, real profile): straight, two, snapshot, verify: all passed. Engine against Q0, `--qsa`: short top-1 51/64, KL 0.151, decode KL 0.035;
tools chunks 128 / 256 / 512: top-1 58 / 56 / 55, KL 0.106 / 0.124 / 0.116, decode steps fed llama.cpp's tokens KL 0.034 / 0.040 / 0.048, picks overlap 1.0000; MTP `check` 71/74 (worst rel 0.14); MTP `accept` k = 1 / 2 / 3 on gsm8k-00 +
house-01: 1.84 / 2.35 / 2.67 tokens a verify (machine under load: 54 / 67 / 76 ms a step). **Not run through the engine:** the windowed prefill (`EKLOW_QSA_STAGE_BLOCKS=2048` on the deep case; queued, the card was busy; only the kernel-level
windowed-against-whole test ran), and the 2,000 tok/s / 50 tok/s server-level protocol.

**Round 2 (same entry): host time, and the measurements finished so far.** `EKLOW_QSA_HOSTTIME=1` (`Qsa::attention`'s host time per layer call and the kernels it submitted, printed at exit, by row count;
`eklow-engine-mtp-qwen4 rows`, ctx 8,000, machine under other workers' load): 1 row 114 us and 8.0 kernels a layer, 2 rows 150 us and 8.5, 3 rows 159 us and 8.8 (4-8 rows: 205-300 us, 16-26 kernels, the groups of 3), i.e.
**1.1 ms a step at one row, 1.5 ms at a 2-row verify, over ten layers: ~14 us a launch, no readback, no wait.** QSA is not where ~32 ms of host time a step goes; fusing prep+pool, scores+select, resolve+gather
would save at most ~0.3 ms a step. (The verify step times in that run, 51 / 63 / 77 ms for 1 / 2 / 3 rows against 52 plain, are under load and mostly experts.) Long case through the engine, final binary, whole 12k prompt:
`attn` 1.84 s (5.23 s before), decode steps fed llama.cpp's tokens KL 0.0114, top-1 30/31. Base-build tools run, chunk 128: logits KL 0.149 (new 0.106), decode KL 0.0340 (new 0.0343): no shift.
Still queued when this was written: deep (with and without `EKLOW_QSA_STAGE_BLOCKS=2048`), base tools 256 / 512. Not started: the indexer's scores on XMX, select over several work-groups, overlapping `stage_from_host`.

**Round 2 results (qwen4/opt-qsa): scores on XMX, select over several work-groups, overlapped staging, the windows through the engine.**
- **Windowed prefill through the engine**: deep (33k) with `EKLOW_QSA_STAGE_BLOCKS=2048` (4 windows): runs, QSA picks overlap with llama.cpp's `indexer_top_k` 0.9278 (the default stage: 0.9278; the earlier tree 0.9276), `attn` 7.6 s against 5.2-5.7 s whole-stage (the attend runs once a window over all 129 chunks).
- **Indexer scores on XMX** (`score_xmx`: `qtile_kernel` makes the queries' rmsnorm+rope fp16 B tiles in two parts, high and q - high, so that scores keep fp32's accuracy; `ScoreX` a thread a (16 queries, 8 blocks): the pooled keys of the tile are the A operand, loaded once and reused over 8 query pairs, 16 dpas a pair). Chunk of 4,096 at 1,000: scores 4.63 ms -> 0.39 ms a layer (12x), worst relative error 3.4e-4, 0 wrong picks of 29k (`eklow-qsa-test`, mrope test pass). **Decode rows (R < 16) get no gain** (33k: 49 us against 30; 300k: 124 against 123: each thread's chain is latency-bound), so R < 16 keeps the vector kernel.
- **Select over several work-groups** (`select_multi`: pass A a work-group a (row, 4,096-score slice) takes the sample threshold and appends the candidates; pass B a radix over them, the whole row when they are too few or too many): n = 75,000 105 -> 43 us; used for R <= 4 rows past 16,384 blocks (a 300k decode layer saves ~80 us; at 12k-33k the single group is as fast).
- **Overlapped staging** (`EKLOW_QSA_OVERLAP=1` / `QsaConfig::overlap_stage`: a second stage buffer and queue, the next QSA layer's earlier K/V come in while this layer's other work runs; +100 MiB): `attn` of the 12k prompt 1.75 s with, 1.75 / 1.72 s without; deep 5.14 with, 5.18 without. No gain, off by default.
- **Engine level, `--chunk 4096 --profile`, final binary**: long (12k) `attn` 2.09 s (1.72-1.84 s before this round, 5.23 s on 435aafd), deep (33k) 5.27 s (5.14-5.69 before, 14.95 s on 435aafd). The 12x faster scores do not show in the stage time: the stage's ~0.65 s a 4,096-chunk at 33k is more than the kernels sum to (~0.3 s: attend 20 ms, scores ~2, select ~3-6, prep 2.3, stage copy 4.4 ms a layer), so something outside these kernels (the projections, `copy`/sync points, host submission under the other workers' CPU load) is the rest, and the next step is a per-kernel timeline of one 4,096-chunk layer in the engine, not more QSA kernels. Run-to-run spread of the stage time is +-0.3 s here.
## 2026-12-04 — Qwen 4 decode, first round (branch qwen4/opt-decode): where a token goes, and what moved it

**Method.** Engine level: `eklow-engine-run-qwen4 --gen 31` (llama.cpp's greedy tokens fed one row a step after the 12k prompt, production's placement:
`profile-real.json`, `EKLOW_PLACEMENT_FREE_MB=8870` standing in for the side models, 3,829 of 10,240 trunk experts hot, 8 CPU threads), and
`--ab OPTS --rounds N`: one process, the snapshot after the prompt, then per round the options off and on, restored between (so the two sides share the
placement, the clocks and the CPU's noise; `tools/bench/qwen4-decode-ab.sh`). Tools added: `EKLOW_TRACE=1` (Level Zero tracing layer; v1 adapter only, the
v2 adapter shows nothing but copies), `EKLOW_STEP_TIMING`, `EKLOW_HOST_PROFILE` (the host's time per stage with no waits), `eklow-decode-bench`
(`gemv` with cold weights cycled past the 16 MB L2, `hc`, `sample`, `grammar`), memory logs under `EKLOW_PLACEMENT_LOG`.

**Where a 42 ms token goes** (v1 trace of 1,162 commands, 46.6 ms with the tracer; each command's time includes the gap before it):
host waits on the card's routing 15.8 ms and spends 6.0 ms on the CPU experts (EKLOW_STEP_TIMING), the rest is host submission and QSA; the cold-row add
alone absorbs 4.5 ms (36 x 126 us: the card waiting for the CPU's rows), `(copy)` 63 x 72 us = 4.5 ms (QSA's host K/V traffic), the big Q8_0 GEMVs 6.6 +
1.9 ms (qkvz and attention qkv at 166 us: 160 GB/s), the hyper-connection mixes 5.2 ms (81 x 64 us in the step, 33 us alone), the hot experts ~6 ms, the head
1.5 ms (350 GB/s, the card's real bandwidth), about 100 small kernels of 10-20 us (quantize 101, matmul_f32 110, route 40, add_gated 40, geglu 40...). Host
side, with the CPU experts skipped: submitting the layers takes ~32 ms, of which QSA's `attn` stage (10 layers) is most: its per-layer host work and waits
stall the pipeline. **Two-row (verify) steps**: the tracer shows QSA's `stage_kernel` at 1,668 us x 10 = 16.7 ms of a 67 ms step (verify rows pay a stage of the
K/V blocks every attention layer) and the hc second kernel at R = 2 66 us x 81 = 5.3 ms: the second row of a verify block costs 12-16 ms, which is why
k = 1 gives 1.4x, not 1.9x. The stage is opt-qsa's.

**Measured** (interleaved A/B, 12k, medians of 4-5 rounds x 31 steps; same placement; top-1 and KL unchanged within noise):

| change | step time | note |
|---|---|---|
| one-row Q8_0 GEMVs at 16,384 threads, not 4,096 (`xmx::g_q8_threads1`) | 42.26 -> 41.22 ms (+2.5%) | qkvz 119 -> 77 us, attention qkv 80 -> 59 us alone; 2-4 rows already fine (default 8,192) |
| the combine folded into the next mix (`hc_fuse`, 2 launches in place of 3, x ping-pong) | 44.35 -> 44.19 (+0.4%) | 81 launches fewer, no visible gain |
| the shared expert queued before the host waits for the cold rows (`shared_early`) | 40.72 -> 41.36 (-1.6%), earlier run +0.1% | no gain: the CPU path, not the shared expert, is on the critical path |
| hc second kernel with a sub-group a stream (`up4`) | 33.2 -> 32.5 us alone (1 row), 53.2 -> 54.1 (2 rows) | not worth it; kept switchable (`hc::g_up4`), outputs agree to 6e-8 |
| route + pack_host in one launch, route unrolled (`route_pack`) | with up4: +1.0% | within noise alone |
| all five | 42.01 -> 41.00 ms (+2.5%) | q8_threads is the whole gain |
| 1 GiB more card memory for experts (`EKLOW_PLACEMENT_FREE_MB` 8870 -> 9894: 3,829 -> 4,324 hot) | 42.47 -> 40.68 ms (-4.2%) | **~1.8 ms a GiB, ~470 experts a GiB** |
| `--cpu-threads` 12 and 16 (fiona shared with other workers' CPU jobs) | 72 and 238 ms | oversubscription; not usable as measured, 8 stays |

**Placement memory** (production's shape, EKLOW_PLACEMENT_LOG): 12,052 MB free when the engine starts (side models and the QSA/hyper-connection/n-gram Extras
took ~4.2 GB), dense weights 2,885 MB (9,167 free), step workspace for max_batch 2,048 437 MB (8,730 free), experts 7,706 MB (3,563 hot), 1,024 MB margin left
(1,086 MB free after). The MTP block's 256 experts are all cold (its profile row is the trunk's average, which sorts last): its draft pass runs 8 experts a
token on the CPU. The 1 GiB margin is the one soft lump; the step-by-step minimum of free memory under traffic is logged ("a new low") to size it.

**Draft head.** The MTP pass's enorm/hnorm kernel ran one work-item a (pair, stream) walking 2,048 elements three times; now a work-group of 256. The draft's
head (540 MB Q8_0, 1.5 ms of a 3.8 ms pass) can run over the first N token ids only (`EKLOW_MTP_VOCAB`, `Config::mtp_vocab`; off by default until its
acceptance is measured: `eklow-engine-mtp-qwen4 accept`).

**Server side of decode (sampler, grammar).** The lead's log shows `sample 6.3 ms` a step with tool grammars. `Sampler::distribution` over a row costs 0.26 ms
(no grammar) and 0.8 ms with a grammar allowing 96% of the vocabulary (eklow-decode-bench sample): it is not that. The cost is the grammar's first pass over the
248k vocabulary in a state not met before, 18-23 ms each for a free-text state (cold `allowed()`; cached by state afterwards), run on the engine thread. The pass
now skips the token-element checks when no stack has one and uses a table of next set per (set, ASCII code point): 22.9 -> 18.4 ms, same sets (hash equal);
`EKLOW_GRAMMAR_LOG=1` logs each cold pass. The sampler's heap pass now also serves grammar-allowed sets (top-k over the allowed ids instead of sorting 240k), and
the verify's refusal test uses binary search. A cold pass every few steps explains the 6 ms mean; the next step is a per-vocabulary token trie or a bit mask
per (state, first code point) so a free-text state costs a fraction of a pass, or computing the next states' sets on a spare thread while the card works.

**Left.** QSA's stage on verify rows (16 ms) and per-layer host stalls (opt-qsa); the CPU path of the cold experts (150 us a layer, DRAM-bound) and its sync
(4.5 ms of card idle); placement margin and workspace (1.8 ms a GiB); a fused shared expert (2 kernels in place of 7) would not show while the CPU path leads.

## 2026-12-04 — Inkling 2 Mini leaves eklow (branch rm-inkling)

The owner moved fiona to Qwen 4 35B-A3B ("get this inkling shit out of here"). 75b697e is the last commit with Inkling (and what
/etc/nixos still pins, so that a rollback stays possible); this branch is main's tree without it: 56 files deleted, ~16,000 lines out.

**What went.** The model (`src/model/inkling2.*`, `vision_inkling2v.*`), the engine (`engine_inkling.*`), the text layer
(`tokenizer_inkling`, `chat_inkling`, `output_parser_inkling`, `inkling_mode.hpp`, `unicode_case_tables.hpp` with its generator), the server
path (`openai_inkling`, `scheduler_inkling`, `tool_grammar_inkling`, the `inkling2_loop` branch of `tools/server/main.cpp` with
`--step-tokens`, `--loopcd`, `--checkpoints`, `--cpu-max-tokens`, and the v2 adapter switch), the vision preparation (`image/inkling_image.*`), the
kernels only it used (`kernels/inkling_fast.*`: depth mix, short convolutions, heads, control, route; `kernels/ref_inkling.*`;
`xmx_fused.hpp`/`xmx_fused_q8.cpp`, whose `xmx::matmul_fused` only Inkling's engine called; the attention's Bias overload with the sink and
the head-128 segment kernels, `bias_table*`, the scratch's lent memory, and the group-3 head-128 case of `attend`), the tools
(`eklow-engine-run-inkling`, `-chat-inkling`, `-parse-inkling`, `-grammar-test-inkling`, `-inkling-fast-test`, `-inkling-vision-test`, the
`--inkling` cases of `eklow-attn-test` and `eklow-qfmt-test`, Inkling's half of `eklow-ref-run` and `eklow-tok`), `tools/ref/inkling/`,
`nix/oracle-inkling.nix`, the Nix packages `inkling-2-mini`, `-mmproj` and `-dflash2`, the module's examples and descriptions,
`data/inkling-2-mini-experts.json` and `docs/bench/inkling-readme-2026-11-26`.

**What stayed, because Qwen 4 or Bolt runs it.** Moved out of Inkling's files: the four small kernels Qwen 4's engine and MTP head called
(`gate`, `matmul_f32`, `gather_rows`, `pack_host`) are `kernels/step_ops.*` (namespace `eklow::step`; `engine_qwen4.cpp` and `mtp_qwen4.cpp`
change one `#include` and the `namespace ik = ...` line each, nothing else), and llama.cpp's JSON reader and `jinja_tojson`, which Qwen 4's
template and server use, are `text/llama_json.*` (out of `chat_inkling`). Kept as they are: `kcopy`, `moe.*`, `src/cpu/*`, the DFlash infrastructure,
the Qwen3-VL tower, `xmx_fmt`, and the attention kernels Bolt, EmbeddingGemma 2, the reranker and the DFlash drafts run (the check below).

**Gates that used Inkling's file.**
- `eklow-moe-test` (Inkling's experts against `ref::inkling` ops, its router): dropped; `eklow-moe-qwen4-test --gguf Qwen4...-00001-of-00002.gguf` is the
  MoE gate on Qwen 4's file (the card's formats, and with `--hot` the CPU's int8 path and their sum). `moe::rebase` has no test of its own any more.
- `eklow-cpu-expert-test` (one Inkling expert on the CPU against fp32, NVFP4/Q5_K/Q8_0, layers 0-23): dropped; `eklow-moe-qwen4-test --hot 0,...` runs the
  CPU path on Qwen 4's real layers (Q4_K, IQ4_XS, Q5_K, Q6_K). The NVFP4 GEMV (`src/cpu/nvfp4.*`) now has no test.
- `eklow-attn-test --inkling` and `eklow-inkling-fast-test`: dropped with the kernels they tested.
- `eklow-qfmt-test --inkling` (Inkling's shapes, the fused quantize + GEMV): dropped; its `--check`, `--bench` and `--gemm` on Bolt's shapes stay.
- `eklow-dflash-test`: untouched (it takes the draft and target the caller names; it never read Inkling's file).

**Left in files three branches edit** (qwen4/opt-prefill, opt-qsa, opt-decode: `moe.*`, `src/cpu/*`, `dflash2*`), to go once they merge: NVFP4 (the card's
GEMM/GEMV format and `cpu/nvfp4.*`, `QType::NVFP4`), SITU (`situ_beta > 0`) and `moe::rebase` in `kernels/moe.*` / `cpu/expert.*`, and the non-plain DFlash 2
draft's Inkling forms (`tok_norm`, `softcap_post`, `target_ids`) in `model/dflash2*`. Comments that name Inkling as history stay.

**Docs.** README.md, STATUS.md and DESIGN.md now say what eklow serves (Qwen 4 35B-A3B, Bolt's path, the side models); the numbers in the README are the
sign-off's of 2026-12-04, before the optimization branches.

**Checks** (fiona, the tree built there with a fresh build dir, every target; card jobs one at a time under `gpu.lock`, each at most 9 minutes):
- `nix build path:.#default` builds (the package installs no Inkling binary and only `qwen4-35b-a3b-experts.json` under `share/eklow`), and a NixOS evaluation of
  an instance with `qwen4-35b-a3b` (first shard, mmproj, profile, `kvPool = 300000`, `mtp = 1`) beside a Bolt instance gives the expected `eklow-server` command lines (Qwen 4: `--mtp --mtp-k 1 --mmproj ... --kv-pool 300000 --expert-profile ...`).
- Kernels on the card: `eklow-moe-qwen4-test` on Qwen 4's file (layers 0 and 20 at 1-512 tokens, and layer 3 with `--hot 100,0` and CPU alone) all ok, CPU rel L2
  median 1.1-1.2e-2 as before; `eklow-qsa-test` (random, and with the real file) and `eklow-qsa-mrope-test` all within tolerance; `eklow-hc-test`, `eklow-ple-test` within
  tolerance; `eklow-qfmt-test --check` no failure. `eklow-attn-test` after dropping Bias, the sink and the head-128 segments: the Qwen 3.x / 26B kinds (sliding, global, int8,
  with images) rel L2 1e-4 to 9e-3 as before, and Bolt's kinds with `--heads 8` (bolt-sliding, bolt-global, bolt-global8) pass; the default run ends with "no kernel for head_dim 256,
  group 8" at its first Bolt kind, which needs `--heads 8` and did so before this change (the attn-test comment says it).
- Host: `eklow-spec-test`, `eklow-keepalive-test`, `eklow-prefix-store-test`, `eklow-qwen4-image-pos-test` pass.
- Servers from the build: `tools/server/serve_test_qwen4.py` against `eklow-server` on Qwen 4 (two slots, pool 300,000, `profile-real.json`, `--mtp --mtp-k 1`, port 18091): all ok
  (including the efforts, tool calls, stop strings, two at once, cancel, prefill-only, end of turn under the grammar x8; speculation in the usage 71 of 95 drafts accepted). Bolt
  with its DFlash draft: a whole chat plain and with the draft answers the same text, and a streamed tool-using request streams reasoning.
- Not run: the Q0 dumps through `eklow-engine-run-qwen4` and the DFlash gates (neither's code changed beyond two `#include`/namespace lines and the 
  attention's removed path), the replay, and the packaged server on the card.

## 2026-12-04 — Qwen 4 prefill: the cold sets staged onto the card (branch qwen4/opt-prefill)

**What.** A prefill step of more than 1,024 tokens (`EKLOW_COLD_CARD_MIN`; `EKLOW_COLD_STAGE=0` turns it off) no longer runs the cold expert pairs on the CPU: each
layer's cold set is copied from the GGUF's mapping and repacked on the card into one of two staging regions a layer ahead (`moe::ColdStager`, a worker thread; the
raw bytes go through a pinned ring on the copy engine, 4 host threads memcpy from the mapping, repack kernels on a second queue), and `moe::ffn` runs it into a
buffer the hot experts' `ffn` adds (`cold_rows`). Steps of 1,024 or fewer keep the CPU path (it reads each cold expert once whatever the rows: ~0.2-0.3 s a step at
DRAM speed, where the whole cold set is ~12 GB of DMA, ~1 s). No pinned copy of repacked cold sets (Inkling's way): fiona has 32 GB and the server's RSS is 16 GB,
so the cold bytes are read from the page cache each step. `moe::plan_split` lays out a set without data; `EKLOW_COLD_VERIFY=1` checks all 40 staged sets
byte for byte against `upload_split` (0 differ), `EKLOW_COLD_BENCH=1` times the stager on an idle card.

**The stager.** 13.04 GB of cold sets a step. Repack by one work-item a record: 2.63 -> 1.36 s (4.96 -> 9.6 GB/s; the old kernel's byte read-modify-writes, now a work-item
a column over a cleared destination, `EKLOW_STAGER_BYN=0` for the old); without the repack 1.25 s, without repack and host copy 1.02 s (12.7 GB/s: the DMA is the floor).

**Engine, 12k prompt, chunks of 4,096 (loaded fiona, load 8-12; CPU path 35 s here against 16.0 s on a quiet machine, so only the staged numbers and the
differences below mean much):** staged 14.2-14.5 s (~840 tok/s) with 4,180 experts on the card (4,611 without staging: two regions and the ring take ~430);
chunks of 8,192: 13.4 s (3,111 experts). With the host-to-card copy skipped (timing only) 11.5 s: the DMA costs ~0.9 s a step, not hidden (it is the copy tax of
DECISIONS 2026-11-25: the other kernels slow while it runs; gdn/hc/attn stage times rise 20-50% in a profiled run), so fewer, bigger steps pay.
Profile at 4,096 (s over 12k): attn 5.35 (before opt-qsa's attend), gdn 1.5, hc_mix 1.15, hc_combine 0.8, moe cold 3.1, moe hot 0.75, router 0.5, shared 0.4.

**Through the server** (tools/bench/qwen4-server.sh, 48 KB doc = 12,250 tokens cold, production's shape, qwen4/opt-int merged), prefill / decode:
| --batch/--chunk | staging | prefill tok/s | decode tok/s | experts on the card |
|---|---|---|---|---|
| 2,048 (default) | off | 284-318 | 33.5-39.7 | (CPU: spent 35.8 s of ~40 s a prompt on the CPU experts) |
| 2,048 | on | 527-596 | 33.0-37.9 | 3,213 |
| 4,096 | on | 880-890 | 36.0-37.7 | 2,617 |
| 8,192 | on | 788-848 | 25.3-28.5 | ~2,300 |
(Not interleaved: decode differences of ~3% are noise.) The server-vs-engine gap was the CPU experts: the server's chunks of 2,048 and the side models' memory leave 3k
experts on the card, so most pairs ran on the CPU; with staging 2,048 gives ~1.9x, 4,096 ~2.9x. 8,192 costs decode 25-30% (1.5 GB more workspace, ~260 KB a token:
x_, xalt_, qkvz_, qkv_, Q_, G_, att_ ...). **Recommended: --batch 4096 --chunk 4096.** Not done: lending the regions to decode as hot experts, and shrinking the
per-token workspace so that bigger steps are free.

**Checks.** `EKLOW_COLD_VERIFY`: 40/40 sets identical to upload_split's. Q0 with the card path forced (`EKLOW_COLD_CARD_MIN=16`), top-1/KL of the last 64: short (chunk 128)
51/0.1425 against 53/0.139 on the CPU path; tools 55/0.276, 53/0.277, 52/0.301 (chunks 128/256/512) against 54/0.184, 55/0.196, 53/0.149: higher, within the 0.28-0.335 this
case showed before opt-qsa, and the sets are byte-identical, so it is the card's fp16 activations against the CPU's int8 in the cold experts (a different rounding,
not a wrong expert); tools is noisy (DECISIONS 2026-12-04 Q2). Not rerun after the opt-int merge: Q3, MTP checks, serve_test_qwen4.py, the other kernel tests.

**Tried / did not help.** Stage-0 profile marks distort pipelined runs (every mark waits); use whole-run times. The 12,000-token chunk run produced nothing (the job was
queued out; not retried). The 45-token fixed cost: the CPU path's ~200 MB a layer at DRAM speed, plus ~400 host marks when profiled; staging cannot beat it (1 s of DMA).
**Left:** decode-neutral placement (regions as hot experts between prefills), per-token workspace diet, hc/gdn at many rows (hc_mix ~4.8 ms a call at 4,096 rows
against ~2.3 ms for its traffic; profile times unreliable), half-sets to halve the regions, a CPU/card split of the cold set to hide the DMA.
## 2026-12-04 — Qwen 4 decode, round 2: checks, a step's stages by rows, the grammar's cold pass, the MTP block's experts, the margin

**Checks** (fiona, real profile; merged head with qwen4/opt-int's opt-qsa round 1; all options on): Q0 `short` (64 last positions) top-1 52/64, mean KL 0.144 (the
same with every option off: 52, 0.144), decode fed llama.cpp's tokens 59/63 KL 2.4e-2 (off: 60/63, 1.9e-2); `tools` at chunks 128/256/512: top-1 54/55/53, KL
0.184/0.196/0.149 (mean 0.176; round 1's head 0.122/0.165/0.142), decode 38/37/37 of 40, KL 2.8e-2/3.3e-2/4.0e-2 (the TASK's ~0.03); `eklow-hc-test` all within
tolerance; `eklow-moe-qwen4-test` (layers 0, 10, 35; 1/8/64 tokens; 100/50/0% hot) all ok; `eklow-engine-mtp-qwen4 check` top-1 71/74 (as before), `accept` over gsm8k-00,
-01, house-01, -02: k = 1 / 2 / 3: 1.91 / 2.35 / 2.58 tokens a verify, 52.5 / 66.0 / 78.2 ms a step (the card shared with other workers' runs), 36.3 / 35.6 / 33.0 tok/s;
`eklow-engine-q3-qwen4` passed on round 1's head (straight, two, snapshot, verify, pool: all passed); on the merged head it was queued behind other workers' holds and
not read; `serve_test_qwen4.py` not run. The KL of `tools` sits a little above round 1's: the options are not the cause (short is identical on and off), the run-to-run noise
of the CPU experts' thread order is (DECISIONS 2026-12-03).

**A step's stages by the rows of the step** (`--gen 31 --gen-chunk R`, `--profile`: the host waits at each mark; ms a step; 12k; production placement; the card shared):

| rows | step | hc mixes | cold experts (wait + CPU) | hot experts | QSA | DeltaNet | router |
|---|---|---|---|---|---|---|---|
| 1 | 46.5 | 5.2 | 11.4 | 7.4 | 10.6 | 6.8 | 2.1 |
| 2 | 54.2 | 7.2 | 12.7 | 8.4 | 9.6 | 7.3 | 2.8 |
| 3 | 62.9 | 11.3 | 12.9 | 9.2 | 12.0 | 7.2 | 2.4 |
| 4 | 70.9 | 13.0 | 15.8 | 10.2 | 16.8 | 7.2 | 2.6 |

A row costs 8 ms: the hyper-connection mixes (+2.4 ms a row after the first: their 2-row kernel is 53 us against 33 us for one row, and rows 3-4 are a second pass),
the experts (+1 ms hot, +1-2 ms cold: the union of the rows' experts), QSA (+0.4 per row up to 3). DeltaNet and the shared expert are flat. At k = 2 and 3 a round is
~12 ms (k = 2) and ~12 ms more (k = 3) dearer, which is what the acceptance gains (1.91 -> 2.35 -> 2.58 tokens a verify) do not pay back: k = 1 stays the best, 36 tok/s in
the engine loop. A 4-row hc pass measured 111 us against 106 for two of 2 (3 rows: 98 against 86): not better, reverted.

**Host time per stage** (EKLOW_HOST_PROFILE: wall time between submissions, no waits; 12k decode, merged head): QSA's `attention` 11.0 ms a step (1.1 ms a layer, 10 layers),
hc mixes 1.5, DeltaNet (qkvz, ba, scan, ssm_out submissions) 1.3, hot experts 1.2, router 0.5, shared expert 0.3, n-gram embedding 0.3, qkv projection 0.1. The cold
experts' stage is 23 ms of host wall time: 17.3 of it waiting for the card's routing (the card's backlog) and 5.8 on the CPU experts (EKLOW_STEP_TIMING). Submitting the layers
takes 37.7 ms of the 41.9 ms step: the host is as slow as the card, so any wait or slow submission costs card time. The QSA worker measures `Qsa::attention`'s host time at 114 us a layer;
here the same call is 1.1 ms between two marks. The difference is not a wait inside it that I could find without editing qsa_extras.cpp (not mine): the next step is
per-submission host timers inside it under the same conditions (the host far ahead of the card, v2 adapter).

**The grammar's cold pass.** A state whose every step on a vocabulary code point stays in it or dies (free text inside a string) now takes the tokens that hold a dying code
point out of the vocabulary (a code point index built once per vocabulary; code points the grammar's character elements cannot tell apart are stepped once a class):
22 ms -> 1.5 ms for `root ::= [^"\\]*`, same set (hash equal), and 720 allowed sets on random walks through three grammars compared against the old pass: 0 differ
(`eklow-decode-bench grammar-eq`). Structured states (few allowed tokens) take the old path, 3 ms. Not counted on replay traffic: `EKLOW_GRAMMAR_LOG=1` logs each cold pass.

**The MTP block's experts on the card.** `eklow-engine-mtp-qwen4 accept` counts the block's routing (`EKLOW_MTP_ROUTING_OUT`); `tools/bench/merge_mtp_profile.py` makes the 41st row.
At the placement of 3,810 trunk experts the block gets 180 hot (the average row ranks them evenly) or 109 (its own counts), and the rounds are the same within noise
(61 against 61 ms a step at k = 1, 79 against 77 at k = 2; the card shared). In production's placement (3,563 hot) the average row places none; with its own counts the busiest
experts (up to 5,086 of 292,615) would be hot: not measured at that placement.

**Placement margin.** Under replay-shaped traffic through the server (12k prompts with tools, MTP, 2-row verify, 2,048-row prefill chunks) the lowest free memory was 1,005
MB after 1,087 MB at the experts' placement: 82 MB used after it. `--card-margin-mib` now defaults to 384 for Qwen 4 (the vision tower's buffers and the side models' are
allocated before; images were not in that traffic): ~640 MiB more for experts, ~300 experts, ~1.2 ms a step by the 1.8 ms a GiB measured. The server run's prefill and decode rates in that run
(130-177 tok/s prefill, 6-31 tok/s decode) were taken while other jobs held the CPU and the card's queue: not usable as speed numbers.

**Round 3 (qwen4/opt-qsa, merged with qwen4/opt-int 35c540e): the "host time" and the unexplained 0.3 s a chunk were `eklow-engine-run-qwen4`'s own QSA stage hook.**
`qc.on_stage` was set unconditionally by the tool, and `Qsa::stage_hook` then reads q and the attention back with two synchronous `memcpy(...).wait()` a layer, a batch and a row: 16 KB a row each way. In the
engine's decode loop that is ~0.9 ms of host wait a layer (`EKLOW_QSA_HOSTTIME`, per section: 880 us of 969 us a layer call were between the attend's submission and the next one: the hook), 9 ms a step; in a prefill chunk
the two "(copy)" commands that grew with the batch (0.7 + 1.0 ms at 256 rows, 2.6 + 3.2 ms at 1,024, in the Level Zero trace) were the same readbacks, ~0.3 s a 4,096-chunk. **The server never sets `on_stage`: its QSA host cost is the
~70-110 us a layer (8 launches, ~9 us each) measured before, and nothing in `Qsa::attention` waits or copies from pageable memory.** (The decode worker's 11 ms a step of `Qsa::attention` in `eklow-engine-run-qwen4 --gen` was this hook; their other host-time
findings stand.) The tool now sets the hook only with `--verbose` or `EKLOW_STAGE_CHECK=1`.
Without the hook (engine-run, final binary, same prompts; before = with the hook): decode steps fed llama.cpp's tokens at 12k: median 41.5 -> **36.7 ms** a step (QSA's host call 969 -> 71 us a layer, 8 kernels); QSA stage
(`attn_qsa`, one row) 5.3 ms a step. Prompt prefill, whole prompt, `--chunk 4096 --profile` (attn = projections + QSA + o): 12k `attn_qkv` 0.10 s, `attn_qsa` 1.59 -> **0.66 s**, o 0.08 s (0.83 s in all; 5.23 s on 435aafd); 33k `attn_qsa` 4.06 -> **2.28 s**,
qkv 0.28 s, o 0.18 s (2.74 s in all; 14.95 s on 435aafd). The per-batch phases of the 12k prompt (`EKLOW_QSA_PROF`, with hook): attend 0.50 s, scores 0.51 (the hook's copies landed there), select 0.05, prep 0.05, stage 0.04.
Also: prefill batches are 1,024 rows now (`kBatch`, `kAttnBatch`; fewer launches, the merge only below 512 rows). Tools: `EKLOW_TRACE=1` on the prompt's second chunk (the decode worker's Level Zero tracer; use `SYCL_UR_USE_LEVEL_ZERO_V2=0`: its "(copy)" stamps
come from several command lists, so the delta before a copy is not that copy's time), profile marks `attn_qkv` / `attn_qsa` in the engine, `EKLOW_QSA_PROF`, `EKLOW_QSA_HOSTTIME` sections. Checks on this build: qsa test, mrope test, Q3 straight / two / verify all pass; QSA picks overlap
0.9271 (deep) / 0.9485 (long) of Q0's.

## 2026-12-04: Qwen 4 server: a snapshot at the start of the prompt's final message (qwen4/snap)

The problem: Qwen 4's DeltaNet state cannot be cut back, so a prompt is reused only from a slot whose whole sequence prefixes it or from a snapshot, and snapshots were taken only at a
prompt's end and every 16,384 positions: two requests with the same long system prompt (+ tools) and different user messages shared nothing (measured through the server: all 12,250 tokens
re-prefilled, ttft ~40 s). The change: `render_qwen4_request` also renders the conversation before the final message (no generation prompt; `Qwen4Chat::prefix_parts`, media markers expanded
alike), and `parse_chat` tokenizes it and sets `ChatRequest::snap_at` only when those tokens are a prefix of the full prompt's tokens (a continuation, a single message, a failed render or any
mismatch, e.g. a template that renders earlier turns differently once the last message is gone: no snapshot, never a guess); with images, the position is mapped through the pad expansion. The
scheduler ends a chunk at `snap_at` (not inside an image) and takes the snapshot there (from 512 tokens, below the prompt's end; the same sequence is not snapshotted twice). The budget stays
`--snapshots` (8); the victim is now the snapshot with the fewest restores (`hits`), the oldest among equals, so a system prompt that keeps being reused outlives the one-off prompt-end snapshots.
Cost: one more template render and tokenization of the earlier conversation a request (milliseconds against a prefill), 68 MB of pinned host memory a snapshot as before.

Checks (fiona, production's arguments plus `--mtp --mtp-k 1 --mmproj`, port 18091, under the lock): `serve_test_qwen4.py` all ok with the new case (a 10,528-token system prompt + tools, two
requests with different user messages: the second 10,508 cached of 10,528; its answer "Rome" equals a fresh server's, `--snap-cold`, which sends only that request cold at temperature 0);
`mtp_check_qwen4.py lossless --n 150`: chi-square 7.1 on 5 degrees of freedom (critical ~10); `qwen4_decode.py --kb 48` (12,253-token prompt): request 0 48.3 s cold, requests 1-5 cached 12,225
tokens each (1.6-4.6 s). Not tested: images in the final message (the position mapping is by construction), a run of many conversations against the eviction order.

**Round 4 (qwen4/opt-qsa): DeltaNet at decode and verify rows is already one kernel a layer, and it is not the cost.** Decode trace (Level Zero, `EKLOW_TRACE=1`, 12k context, after the stage hook was off, one row and 2-row verify blocks):
`gdn::Fused` (conv, silu, l2 norm, gates, the scan of the 128 x 128 state over the rows, the gated norm and the quantization: the whole layer after the projections) takes **39.5 us a layer at 1 row, 40.4 us at 2 rows
(1.2 ms for 30 layers a step; the second row is free)**. The engine's `gdn` stage, 7.5 ms a step at one row, is that plus the projections, which are Q8_0 GEMVs near the card's bandwidth: qkv + z (26.7 MB) ~70 us, ssm_out
(8.9 MB) ~42 us, the a/b f32 matmuls ~16 us each, quantize ~19 us; a layer's 34 MB of weights alone are ~70 us at 500 GB/s, so ~5-6 ms of the stage is weight traffic and the fused kernel's state traffic (2 MB read + 2 MB written a layer) has a floor of ~8 us. The kernel
could save at most ~0.9 ms a step (2% of 41 ms). Tried: one column of the state a thread (128 threads a head instead of 64): 38.3 us; the state's loads moved ahead of the convolutions: 39.6 us. Neither moves it (what remains is the chain
conv loads -> barrier -> scan -> barrier -> norm, a few global round trips at ~10 us each), so both were reverted; the Q3 bit-identity of verify rows against plain chunks and the snapshot/rollback of the pending buffers stay as they were. Not measured: the
server protocol's step (`qwen4-server.sh`, not in this tree). The lever for DeltaNet's 7.5 ms is the projections' bytes (e.g. fp8/int4 weights for qkv/z/out, a different format), not launches.

**Re-baseline on qwen4/opt-int ff15697 (attention hook fixed; same loaded fiona), engine, 12k, staging on:** chunks of 4,096 11.8-11.9 s (~1,010 tok/s; 4,555 experts on the
card), 8,192 9.76 s (~1,230 tok/s; 3,609). Stage seconds over the prompt at 4,096 / 8,192: moe cold (cold ffn plus the copy's tax) 4.25 / 3.30, gdn 1.46 / 1.32, hc_mix 1.23 /
1.15, moe hot 0.93 / 0.84, hc_combine 0.82 / 0.70, router 0.63 / 0.57, attn (qkv + qsa + o) 1.0 / 0.95, shared 0.37 / 0.33. `eklow-moe-qwen4-test` (layers 0,3,20; 8/512/2048
tokens): all ok. Server, --batch 4096 --chunk 4096, first cold 12,253-token prompt after start: 608 tok/s (includes the first-use kernel compile; the later requests were
prefix hits on this build), decode 31.5-34 tok/s; the earlier build's repeated cold prompts: 880-890.
## 2026-12-04 — Qwen 4 decode, round 3: tools KL attributed, the CPU is the last in every layer, checks on the merged head, the margin with an image

Head: qwen4/opt-decode with main (80e10ea) and qwen4/opt-int (ff15697: opt-qsa 0edf251, whose fix removes the engine tool's per-layer QSA stage readbacks) merged.

**Tools KL by option** (`tools/bench/qwen4-kl.sh`; Q0 `tools`, chunks 128/256/512, the real profile, 8 CPU threads, whole-card placement; prefill = the last 64 positions, top-1 / KL;
decode = 40 steps fed llama.cpp's tokens, top-1 / KL):

| configuration | prefill 128 | 256 | 512 | decode 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| qwen4/opt-qsa's own build | 53 / 0.184 | 55 / 0.194 | 54 / 0.158 | 38 / 0.0282 | 38 / 0.0327 | 38 / 0.0424 |
| every option off | 54 / 0.184 | 55 / 0.196 | 53 / 0.149 | 38 / 0.0283 | 38 / 0.0300 | 37 / 0.0390 |
| defaults (all on) | 54 / 0.184 | 55 / 0.196 | 53 / 0.149 | 38 / 0.0280 | 37 / 0.0328 | 37 / 0.0396 |
| hc_fuse alone, shared_early alone, route_pack alone | identical to off | | | identical to off | | |
| q8_threads alone | identical to off | | | 38 / 0.0274 | 38 / 0.0296 | 37 / 0.0387 |
| up4 alone | identical to off | | | 38 / 0.0271 | 38 / 0.0300 | 37 / 0.0438 |

Prefill KL is bit-identical across every configuration (the options act on steps of up to 16 rows). Decode KL moves by +-0.003 between q8_threads, up4 and the rest, in both
directions (rounding), and three options are bit-identical to off: no option moves it systematically. The 0.184/0.196/0.149 is what qwen4/opt-qsa's own build gives in this
harness (0.184/0.194/0.158); it is not the options. The 0.106/0.124/0.116 the QSA worker quotes I could not reproduce with their binary and the same arguments, with the
profile derived from Q0's own tokens (`profile-q0.json`) and 16 threads either (0.315/0.261/0.125): the harness, not the merge, differs.

**Overlap of the CPU experts and the card.** With `EKLOW_STEP_TIMING` a barrier after the hot and shared experts tells, when the CPU's rows are ready, whether the card is done:
in every layer with cold experts (36-38 of 40 a step) the CPU finished last, with the shared expert queued early and late, and the rows never waited for the card.
Hot (7.4 ms) and shared experts already run under the CPU's 5.9-7.9 ms; the card is idle for the rest of a layer's CPU path, and the host waits 14-23 ms a step for the routing
(the chain before it). There is nothing further to move behind the CPU on the card; the CPU path (the pack -> host -> CPU -> add round trip, 160-200 us a layer) is the critical one.
Next-layer work cannot start before this layer's cold rows are added (its first input).

**Stage times on the merged head** (`--gen-chunk R`, `--profile`; ms a step, the QSA hook gone):

| rows | step | hc | cold | hot | QSA | DeltaNet | router |
|---|---|---|---|---|---|---|---|
| 1 | 37.5 | 4.6 | 7.0 | 7.4 | 5.4 | 6.6 | 1.9 |
| 2 | 45.2 | 6.8 | 10.1 | 7.9 | 5.8 | 6.9 | 2.6 |
| 3 | 55.0 | 10.5 | 13.2 | 9.0 | 6.3 | 7.2 | 2.5 |
| 4 | 60.0 | 11.6 | 14.8 | 9.9 | 8.1 | 6.9 | 2.5 |

The options' A/B (all five on against off, 4 rounds x 31 steps): 37.06 -> 36.22 ms (+2.3%).

**Checks on the merged head:** `eklow-engine-q3-qwen4` all modes passed (27 PASS, 0 failed; the rerun, two-slot and snapshot comparisons exact bit for bit; the pool test passed);
`serve_test_qwen4.py` all ok (tools, efforts, streaming, cached prefix 10,508 of 10,528, two at once, cancel, end of turn under the grammar x8: 0 bad).

**Margin with an image.** Production's shape with the 384 MiB default: 419 MB free after the experts; through serve_test, a 1,344 x 1,008 image (1,003 rows) and 10k-token tool prompts the
lowest free memory was 332 MB (87 MB used after placement; the 2,048-row chunk is where it fell): the vision tower's buffers fit. Decode through the server on house-shaped
requests: 35.9, 35.9 and 39.6 tok/s (1.82-1.97 tokens a verify).

**Round 5 (qwen4/opt-qsa): weight streaming at 1-8 rows, measured; the dense Q8_0 GEMVs are already at the card's rate, the hot experts' GEMVs are not and a K split does not fix it.**
`eklow-decode-bench gemv` (cold weights, ROWS 1 / 2 / 4, the decode worker's best thread target per shape; GB/s = bytes of the weights / the launch time):
qkvz (26.7 MB) 345 / 332 / 330 (16,384 threads: 77 / 81 / 81 us); attention qkv (20.1 MB) 339 / 326 / 324; ssm_out and attention o (8.9 MB) 296-308 / 251-288 / 249-289 (30 / 31-36 us); LM head (540 MB) 364 / 340-357 / 338-352 (1.48 / 1.52-1.59 / 1.52-1.60 ms);
shared expert gate|up (2.2 MB) 205-250 / 151-231 / 147-229 (9-11 / 10-15 us), down (1.1 MB) 185-195 (6 us). The second row costs 5-15% and rows 3-4 nothing more: the weights are read once for all rows; with ~365 GB/s the streaming floor of the LM head and
a 12k-context 1-row step (~1.1 GB of DeltaNet + attention weights, 0.54 GB head) is where it is; the "230 GB/s" in the first estimate was the small matrices' mean. Remaining headroom in this family: ~15% on the 8.9 MB projections (30 -> ~25 us x 70 launches = 0.35 ms a step), nothing else.
**Hot experts** (`moe::Gemv`, decode trace, 36.6-37.0 ms median step on `short`, one row): a layer's gate_up 88-120 us (Q4_K 97 us, 24 layers; IQ4_XS 120; Q5_K 100) and down 45-56 us, i.e. ~80 GB/s for ~6 hot experts whatever the format: 2.3 + 1.4 + 1.0 + 0.8 + 0.45 = 6.0 ms of the step in the two GEMVs.
`EKLOW_MOE_GU_S` / `EKLOW_MOE_DOWN_S` (K splits a work-group: more threads on each unit, a shorter chain of record steps each; default 4 and 4): gate_up 4 / 8 / 16 -> 96.8 / 88.2 / 92.4 us (Q4_K), down 4 -> 8: no change; steps 36.98 / 36.57 / 36.78 / 36.77 / 36.66 / 36.64 ms
(the run to run spread is as large). So the kernel is not bound by the length of its chain of K steps; at 1,000 weights a step and ~1.6 vector instructions a weight (dequantization into the dpas operand) at 4 threads an EU it is an instruction-throughput / occupancy problem of the dequantizing loop (the Q8_0 GEMVs, whose decode is
a conversion, reach 350 GB/s), which a different decode of the K-quants (e.g. one table lookup a byte pair, scales hoisted per 256) would attack; not attempted here. Left at the old default (4, 4). The cold experts' CPU pass runs concurrently (the engine's `ref::add` wait is the
cold experts, 150-170 ms a layer in prefill, ~0.1 ms at decode), and a hot layer's MoE is ~8 launches (route_pack, group_few, gate_up, down, combine, gather, geglu quant).

**Round 6 (qwen4/opt-qsa): the cold experts' round trip.** Production placement (`EKLOW_PLACEMENT_FREE_MB=8870`: 3,829 experts on the card, 6,411 on the CPU, 29 of the 40 layers with cold experts on the `short` case), v2 adapter, `--gen 30-31`, one row:
step 36.3 ms with the cold path, 27.8 ms with it skipped (`EKLOW_SKIP_COLD`, wrong output): the cold path costs ~8.5 ms a step, ~290 us a cold layer. `EKLOW_STEP_TIMING`: the host waits ~17.8 ms a step (0.6 ms a layer) for the routing, which is the card running everything before it
(the host is far ahead), and then spends 3.1 ms a step (107 us a layer) from the routing's arrival to the add's submission, the CPU finishing last in 29 of 29 layers: a layer's critical path after the route kernel is that ~107 us handoff + CPU section (the hot experts and the shared expert, ~200 us, run underneath it), and the card is idle from the end
of the shared expert until the add. The code already has what the plan asks for: routing, weights and rows are written by `route_pack` into pinned host memory (`hids_`, `hw_`, `hx_`), the CPU's rows are in pinned memory the add kernel reads (`ref::add(fm_, hrows_)`: no H2D copy), the pool's workers spin 400 us before they sleep.
Tried (A/B interleaved, 3-4 pairs, same session, 1 and 2 rows): polling the routing event instead of sleeping on it (`EKLOW_COLD_SPIN=1`), and also the step-end and logits waits (`=2`), and the pool's spin at 1,500 / 3,000 / 20,000 us (`EKLOW_POOL_SPIN_US`). One session showed 35.6 -> 31.0 ms a step for the polling (4 of 4 pairs; the pool spin
added nothing), the next, with the same binary, 36.3 / 36.1 / 35.4 ms for sleep / poll / poll-all (one row) and 43.3 / 42.6 / 43.3 (2 rows): **no gain I can reproduce**, so the polling stays opt-in (default 0 = the old sleep). Long pool spins under the other workers' CPU load are harmful (steps of 220 ms: the spinning workers starve whoever else is running; do not raise it without a quiet machine).
What would shorten the path is on the card, not the host: a card-side wait for the CPU (a kernel polling a flag in pinned memory that the CPU sets, queued before the host has the rows, so that the card's next kernels start at once and the host need not submit the add after the CPU), not tried: a spinning kernel
on an in-order queue holds the card's EUs and risks a hang if the flag is never set (an abandoned step); it needs its own design. The measured upper bound of any handoff work is ~3 ms of the 36 (the 107 us a layer), and the 5 ms of the cold path beyond it is the hot experts and the card's other work that the CPU's time covers only partly.

**Round 7 (qwen4/opt-qsa): the CPU cold experts are at the DRAM floor; pool size and pinning do not matter.** `EKLOW_STEP_TIMING` (production placement, `short`, one row): the host's time from the routing's arrival to the add's submission (the CPU experts' pass: 2-3 experts a layer, ~1.9 MB each, three `Pool::for_each` joins) is
**2.5-2.8 ms a step for 29 cold layers, ~90 us a layer, ~3.8 MB a layer: ~42 GB/s, the fiona's dual-channel DDR4's rate (the 85 us floor)**; the 107 us of round 6 included the event's wake and the add's submission. Threads and pinning, interleaved, step (ms) / CPU ms a step:
8 threads 34.9 / 2.6, 8 pinned to cores 2,4,..,14 35.0 / 2.7-3.5, 6 pinned to P-cores 34.7 / 2.8, 12 34.5 / 2.5-4.7, 16 36.2 / 2.6-3.6, 4 pinned 35.0 / 3.1: all inside the run-to-run spread (the Pool already prefetches ahead of each row, spins 400 us between jobs, and splits dynamically in 16-row tasks). The CPU's own pass has
nothing left to give; the cold path's remaining cost is the card idling between the shared expert and the add (round 6), a card-side design.

**Round 8 (qwen4/opt-qsa), analysis only: the router at prefill rows.** From the Level Zero trace of a 4,096-row prefill chunk of the 12k case (40 layers): the router is two kernels, `fast::matmul_f32` (256 x 2048 fp32 against 4,096 rows: 4.3 GFLOP in 1.95 ms a layer = 2.2 TFLOPS on the vector units, 78 ms a chunk, ~0.23 s over 12k)
and `route_pack` (top-8 of 256 a row plus the copy of the layer's 4,096 x 2,048 fp32 input rows into pinned host memory for the CPU's cold experts: 32 MB over PCIe, ~11 GB/s = ~3.0 ms a layer, 120 ms a chunk, ~0.35 s over 12k). Together the lead's 0.63 s. The pack's copy is the cold path's input (`hx_`) and
goes away when the cold experts of a prefill chunk are staged to the card instead of computed on the CPU (the prefill worker's stager: not in this tree); the router GEMM could run on the matrix units with fp16 high/low parts of both operands (3 dpas a tile, accuracy ~1e-6: top-8 ties may still flip against fp32), ~10x faster (~0.2 s of the 0.23 s), at the price of either
2 MB a layer of VNNI hi/lo weights (80 MB of card memory) or a 16-32 MB transposed hi/lo copy of the activations as scratch. Not built: ~2% of a prefill chunk (3.5 s at 1,200 tok/s) for a numerics change in the routing and card memory; the chunk's bulk is `moe_cold` (16-21 s of 23 s at 12k in the engine tool with the CPU path) and the hot experts' and shared expert's GEMMs
(`Gemm16Kernel` Q8_0I at ~12 TFLOPS for the shared expert's gate/up against 26-55 for the dense fp16 GEMM), which belong to the prefill worker's GEMM work. Not checked: the `.zeinfo` of those kernels for EU fusion.

## 2026-12-04 — Qwen 4 prefill, the expert GEMMs at prefill rows (qwen4/opt-qsa round 9)

Head: qwen4/opt-qsa with qwen4/opt-prefill (8ff046b) merged in, to measure the staged cold path. fiona's card shared with two other workers (CPU load 5-10 throughout).
Kernel numbers are `eklow-moe-qwen4-test --tokens 4096 --hot 100 --no-check` with `EKLOW_MOE_PROFILE=1` on a queue with profiling (new: the stages' times by the card's own
timestamps of barriers either side, `g_dev`; and TFLOPS over the useful rows and over the tiles' padded rows); `--uniform` (new) routes every expert exactly 128 rows (full tiles).

**The premise is mostly wrong: the K-quant GEMM is not at 12 TFLOPS.** On full tiles (`--uniform`, 256 tiles of 128 rows) `moe::Gemm` runs at **Q4_K gate_up 51.8, Q5_K gate_up 47.3, Q5_K/Q6_K down 43, IQ4_XS gate_up
31.6 TFLOPS** (the dense fp16 GEMM's 26-55). `.zeinfo` (`IGC_ShaderDumpEnable=1` while linking): all six `Gemm` instances are fused (no `require_disable_eufusion`), 128 GRF, no spills, 32 KB of shared local
memory (the Gemv ones carry `require_disable_eufusion`: the decode worker's). Where 12 goes: the real routing at 4,096 tokens (random rows through the layer's own router, 256 experts, ~128 rows each) needs
373-418 tiles for 256 tiles' worth of pairs, so the useful rate is 62-65% of the padded one: gate_up 36 / down 31 TFLOPS useful (Q4_K / Q5_K layer 10) against 53 / 46 padded; the rest of a layer call is
the gather (1.5-2.5 ms, a third of the GEMM's time), the group kernel and combine (launch-gap dominated in this harness), and the host's tile-count readback. A layer at 4,096 tokens, all 256 experts hot, wall:
layer 3 (IQ4_XS/Q5_K) 9.69 ms, layer 10 (Q4_K/Q5_K) 8.41, layer 39 (Q5_K/Q6_K) 9.57 before; 8.49 / 7.22 / 8.35 after (-12 / -14 / -13%).
Shared expert (`Gemm16Kernel` Q8_0I): the engine's `shared` stage is 0.12 s over the 12k prompt with the CPU cold path (1.0 ms a call for 25.8 GFLOP plus the add, i.e. ~26 TFLOPS), 0.33-0.37 s only
while the cold sets are staged: the 12 TFLOPS in the lead's trace is the DMA's tax (and the stage mark may count a wait), not the kernel. Left alone.
The prefill worker's cold stage inflates every stage by 20-50% while the DMA runs; the cold set's GEMMs are ~0.6-0.9 s of its 3.3 s `moe_cold` (a 66%-hot layer: gate_up 2.5 + down 1.5 ms a call, 245 tiles), the
rest is the copy's wait and tax.

**What changed (`moe::Gemm`, all numerically identical: the same fp16 values, same tile order within a tile).**
- **Fused gather.** `Gather` wrote every pair's act16 row (134 MB a call at 4,096 tokens, 1.8-2.5 ms) for gate_up to read back. Now `group` also writes `src[sorted row] = token`, a `CastRows` kernel turns the slab's fp32
  rows into fp16 once (16 MB), and each gate_up thread gathers its A piece (8 rows x 16 K) straight from them with one 32-lane 64-bit gather (lane 4 j + c is row j's bytes 8 c .. 8 c + 7; eight 32-byte block loads cost the
  kernel +0.3-0.5 ms, the 64-bit gather nothing: gate_up 3.92 -> 3.80 ms Q4_K, 4.59 -> 4.59 Q5_K). `EKLOW_MOE_FUSE=0` is the old path. Down keeps reading `h` (already in act16 order).
- **IQ4_XS table in global memory.** The 512-byte byte-pair table made a work-group 33,280 B of shared local memory: 4 x 33,280 > 128 KB, so an Xe-core held 3 work-groups of 4. The table is a 512-byte device buffer
  in the scratch now, gathered from L1 (`Dec<IQ4_XS>::dequant_g`): gate_up 31.6 -> 34.8 TFLOPS on full tiles (4.35 -> 3.95 ms). Q4_K gate_up is 51.8 with the same dequant cost class, so IQ4_XS is still 33% short: its lookup
  (64 byte-pair gathers a piece) is the cost, not the shared memory any more. Layers 0-7 only: ~25 ms over 12k.
- `EKLOW_MOE_TAILS=1` (off): tiles of up to 64 rows as WM 4 tiles (two runs in the tile list, `tl[2]`, `tl[3]`). Measured: the padded rate falls 45 -> 37 and the layer's time does not move (gate_up 3.79 / 3.77 ms,
  down 2.22 / 2.27 ms layer 10; 4.59 / 4.56 and 2.45 / 2.37 layer 39; group 0.7 -> 0.8 ms): a WM 4 tile costs as much as a WM 8 one for a shorter K chain. Kept only as a switch. `EKLOW_MOE_WM=1,2,4,8` (test hook): full
  64-row tiles run at 26 TFLOPS, 32-row 12, 16-row 3.4: a tile costs ~3.6 us of dequantization (all column groups) plus ~0.1 us a row.
- Found on the way: the down GEMM's fp16 output overwrites the same memory as the fused gather's source rows (`y` = `a`), so two launches of (gate_up, down) in a row corrupt the second; all gate_ups run before any down (a test at
  1,000 tokens caught it, max rel L2 1.3).
- Why 50 and not 100: the thread's 16 x 32 register tile needs 6 shared-local-memory loads of 256 B for 8 dpas (192 B per dpas, ~380 B/clk at the XMX rate against ~128 B/clk of local memory): the GEMM is local-memory-bandwidth bound
  at ~40-50% of the matrix units' peak, which the dense fp16 kernel shares. A taller tile does not fit 128 GRF (acc 16 x 32 = 64 GRF already); the way up is feeding A from registers/L1 instead of shared memory, not built.

**Results.** `eklow-moe-qwen4-test` (layers 3, 10, 39; 300 and 1,000 tokens; 100% and 50% hot, CPU the rest): all ok, rel L2 median 1.0-1.4e-3 (card), 7.4-7.9e-3 (card + CPU), max <= 1.65e-3 / 1.27e-2 as before; part 1 of the checks
(layers 0, 10, 35; 1/8/64 tokens): all ok. Engine, staged cold path (`EKLOW_COLD_STAGE=1`), 12k prompt, `--chunk 4096 --profile`, three alternating pairs: `moe_hot` 0.952 / 0.971 / 0.976 s with `EKLOW_MOE_FUSE=0` against
0.904 / 0.901 s fused (-6%); `moe_cold` 4.51 / 3.39 / 3.36 against 3.43 / 3.32 s (-2%); `shared` 0.37 / 0.34 / 0.32 against 0.35 / 0.35; prefill 11.57 / 9.87 / 9.85 s against 10.10 / 9.71 s (~1,200 tok/s; the gain is ~0.1-0.15 s,
inside the machine's noise). Q0 (`qwen4-checks.sh 1`): short top-1 51/64, KL 0.141, decode 59/63 KL 0.0215 (options off: 51/64, 0.141, 0.0186); tools 128 / 256 / 512 top-1 52 / 55 / 56, KL 0.315 / 0.151 / 0.111, decode 37 / 38 / 37,
KL 0.0363 / 0.0317 / 0.0456. These are the harness's numbers (the opt-decode round 3 got 0.315 / 0.261 / 0.125 with `profile-q0.json`): chunk 128 never reaches the GEMM and chunk 512 gives the same top-1 and KL to the digit with
`EKLOW_MOE_FUSE=0` and with `EKLOW_MOE_TAILS=1`. Q3 (`qwen4-checks.sh 3`): straight, two, snapshot, verify and the pool test all passed (0 failed). **Server** (`tools/bench/qwen4-server.sh OUT 48 --batch 4096 --chunk 4096`, production's shape: 7,280 cold
experts on the CPU, 8.44 GiB on the card): the cold 12,253-token prompt gave 513 (first start after the build: the cold experts come in from disk), 1,024 (page cache warm), and in four alternated starts FUSE=0 764 / 529, FUSE=1 502 / 580 tok/s
(ttft 12-24 s): the server numbers swing 2x with the other workers' CPU and page-cache load, far more than a 0.1 s change; decode 28-35 tok/s. **The server's 1,200-1,500 tok/s is not reached by the expert GEMMs**: they are ~1.5 s of a
~10 s prompt, the rest being the DMA tax and wait (moe_cold 3.3 s), gdn 1.4, hc 2.1, attn 1.0, router 0.7.

## 2026-12-04 — Qwen 4 decode, round 4: the router in one kernel, the draft's head over a prefix, the step itemized

**The router in one launch** (`qwen4::router_pack`, `Opt::router_fused`): a work-group a logit (the fp32 row against up to 16 tokens' inputs), a device counter that the last group to
finish reads to route every token (release/acquire fences, atomic loads of the logits) and copy groups for the cold path's host rows: the matmul, the routing and the pack are
one launch instead of two. Interleaved A/B, 12k, 5 rounds x 31 steps: 36.85 -> 36.91 ms (-0.2%), top-1 and KL unchanged. No gain, so it is **off by default** (the code stays, switchable;
it also touches the cold path's plumbing, which the QSA worker now owns). The launch it saves is hidden: the router's time is the weight read plus the dependent chain, not the launch.

**The draft's head over a prefix of the vocabulary** (`EKLOW_MTP_VOCAB`; `eklow-engine-mtp-qwen4 accept`, k = 1, four prompts, 200 tokens, twice each, the card shared):

| head over | tokens a verify | ms a step | tok/s |
|---|---|---|---|
| all 248k ids | 1.922 / 1.951 | 52.2 / 50.5 | 36.9 / 38.6 |
| first 65,536 | 1.871 / 1.884 | 49.2 / 49.3 | 38.0 / 38.2 |
| first 32,768 | 1.862 / 1.850 | 51.6 / 49.2 | 36.1 / 37.6 |

Acceptance drops by 0.05-0.10 tokens a verify, over the 0.02 allowed, and the faster steps give it back: tok/s is the same. Off.

**The step itemized** (`--profile`, the card waits at each mark, 12k, 1 row; ms a step, the profiled step 41.8 against 37 unprofiled): hc mixes 4.9, hot experts 7.4, cold experts 9.1
(the host's wait for the routing included), DeltaNet 6.8, QSA 5.5, attention qkv projection 1.3 and o projection 0.7, router 2.0, shared expert 0.7, the n-gram embedding 1.2 (0.3 at
2 rows), the head 1.6 (the GEMV) + 0.1 (its mix) + 0.65 (the 1 MB logits copy to the host), the first 0.25 ms (rows, uploads, plan, embeddings). The "other" 4.6 ms is the head
2.3, the n-gram embedding 1.2, the shared expert 0.7 and the o projection 0.7: no launch overhead left in it that I could cut without touching the weight-streaming kernels (the QSA worker's now).
The logits copy is 0.65 ms a step: the sampler reads all 248k (penalties, grammar masks); a device-side top-k with the sampler's rules would need the penalties and the
grammar's allowed set on the card.

**The hyper-connection mixes** (4.6 ms a step at 1 row, 33 us a mix alone): not changed this round. A single kernel per mix would need a grid-wide barrier between the down and up products
(the K = 8192 reduction), i.e. a persistent kernel spinning on a counter; it would save one launch and its gap (~4 us) a mix, ~0.4 ms a step, at the risk of a hang if the
groups are not all resident. The router's result above (a saved launch, no step gain) is the evidence to expect the same here.

## 2026-12-05 — Qwen 4 decode, round 5: the card's memory census, the vision tower off the card, the logits' trip

**Census** (production's shape, the server's log under `EKLOW_PLACEMENT_LOG`; 16,225 MB on the card at the process start):

| piece | MB | needed by |
|---|---|---|
| EmbeddingGemma 2: weights + activations for 8,192 tokens | 244 | its requests |
| EmbeddingGemma 2's image projector (1,120-row images) | 310 | its image requests |
| the reranker (Qwen3-Reranker 0.6B, pairs of 4,096 tokens, with the driver's) | 828 | its requests |
| QSA (pooled keys 201, decode caches 275, prefill stage 102, per-row buffers 29, scores 16, indexer weights 28, partials 8) | 700 | decode: pooled keys, caches, indexer; prefill: the stage, per-row buffers |
| the 80 trunk hyper-connection mixers + the head's (Q8_0, 5.5 MB a mix) | 454 | decode and prefill |
| the MTP block's mixers | 17 | the draft |
| the hyper-connection prefill scratch (2,048 rows: fp16 tiles, gate) | 105 | prefill only |
| the n-gram embedding's weights, state, scratch | 223 | decode and prefill |
| dense weights: LM head 540, the trunk's DeltaNet/attention projections, shared experts, routers, the MTP block | 2,885 | decode and prefill |
| step workspace (max_batch 2,048: streams, activations, DeltaNet scratch, MoE scratch) | 437 | prefill sizes it; decode needs a few MB |
| the vision tower (before this round) | 283 MiB | image requests only |
| experts | the rest: 10,023 free at placement, 420 after | |

Side models total 1,382 MB (the owner keeps them on the card). What each would free, for the record: the reranker 828 MB (~390 experts, ~1.8% of a step by 4.2% a GiB), EmbeddingGemma 554 MB (~260 experts).

**The vision tower off the card** (`VisionQwen3VL::use_workspace`, `Engine::idle_workspace()`): the tower's weights already streamed from pinned host memory; its activations and two staging slots (301 MiB for images of
up to 1,024 tokens) now live in the engine's idle step buffers (the buffers of 8 MiB and more, and the DeltaNet scratch; the scheduler is held while an image encodes, as it was), checked at startup
(`fits`). 3.2 MiB stay on the card; placement sees 10,023 MB free instead of 9,559 (the QSA's and the mixers' changes included). With a 1,344 x 1,008 image (1,003 rows) and the serve tests the lowest free
memory was 185 MB after 420 MB at placement (235 MB used, the tower's warm-up of the driver's scratch included): the 384 MiB margin holds. `serve_test_qwen4.py` all ok, the image answered.

**The logits' trip to the host** (`eklow-decode-bench logits`): 1 row of 248,320 floats copies to a pageable vector in 197 us (pinned memory: 101), 2 rows in 279 us (191); the top-16 kernels take 55 us.
Device-side candidates (top-64 and the sampler's rules on them, the full row on demand under grammars with few allowed tokens, penalties or a banned set) would save at most the copy and
the sampler's 0.26 ms scan a row, 0.5-0.8 ms a step, and cost a top-64 kernel (about 4x the top-16's) and an exactness argument in three places (sampler, verify, grammar): parked, not
implemented. Copying through pinned memory into the vector adds a copy that eats what it saves (~0.05 ms): not done.

**Checks on this head:** Q0 short 52/64 KL 0.144, tools 54/55/56 of 64 with KL 0.184/0.190/0.124, decode KL 2.8e-2/3.2e-2/4.0e-2; hc-test, moe-test all ok; `mtp check` 71/74; `accept` k = 1 / 2 / 3: 1.89 / 2.45 / 2.65
tokens a verify, 48.9 / 60.9 / 72.0 ms a step, 38.7 / 40.1 / 36.8 tok/s (the decode step is 32 ms now with opt-qsa's work in; k = 2 pays since the engine step is cheaper); Q3 all passed (both runs).

## 2026-12-05 — Qwen 4 prefill rows: where hc and DeltaNet's time goes (kernel timestamps), and the small cuts

One 4,096-row chunk of the 12k prompt (v1 adapter, the Level Zero tracer's stamps: each line is a kernel's time since the previous command; production's placement; `EKLOW_TRACE=1`, `tools/bench/qwen4-trace.sh long 1 --chunk 4096`),
1,621 commands:

| kernel | calls | us each | ms a chunk |
|---|---|---|---|
| fp16 GEMMs (Gemm16, 16x4 tiles: the projections) | 202 | 1,463 | 295 |
| QSA attention (opt-qsa's) | 40 | 4,901 | 196 |
| DeltaNet scan (`gdn::scan`, one thread a pair of columns walking the 4,096 tokens: 1.2 us a token) | 30 | 4,738 | 142 |
| fp32 matmul for the router (N 256) and ba (N 64), `fast::matmul_f32` | 70 | 2,013 | 141 |
| the cold path's pack of the input rows into pinned host memory (33 MB a layer over PCIe) | 40 | 3,017 | 121 |
| hc: the two GEMMs (Gemm16, 8x4 tiles) | 140 | 579 | 81 |
| hc: gate_mean / pack_x / combine / pack_lo | 80 each | 830 / 807 / 731 / 87 | 66 / 65 / 59 / 7 |
| DeltaNet prepare / gated_norm | 30 | 790 / 760 | 24 / 23 |

hc at prefill rows is already at the card's bandwidth: pack_x moves 368 MB in 1.1 ms (with the combine folded), gate_mean 300 MB in 0.83 ms, combine alone 302 MB in 0.70 ms (`eklow-decode-bench hc-prefill`, device
timestamps; 430 GB/s). What is left in hc is traffic, not the GEMM shape or EU fusion: the streams are fp32 (32 KB a row) and the gate is written and read back in fp32 (2 x 134 MB a call); ideal ~1 ms a mix against 2.7
now would need the up-GEMM's epilogue (sigmoid, product with the normed stream, mean over the four streams; the up matrix's columns interleaved stream-minor) in `xmx::Gemm16Kernel`, a change in a shared ESIMD kernel not made here.
The router's fp32 matmul ran at 2 TFLOPS: its token loops unrolled (the accumulators were in private memory) take it to 1.11 ms (-62 ms a chunk). The scan is a tuned sequential recurrence (DECISIONS 2026-11): a faster prefill
scan is the chunkwise (WY) form on matrix units, a rewrite not started. The 3 ms pack is the cold experts' CPU path at prefill, the layer-major worker's (cold sets to the card).

**Changes** (all in step-level opts; decode paths (R <= 16) unchanged):
- the combine folded into the mix's first kernel at prefill rows (`hc_prefill_fuse`; the second stream buffer is the MTP draft's idle `mh_`, or its own `xalt_` without the draft): 80 combines (59 ms) become 2, pack_x +29 ms: -29 ms a chunk;
- `fast::matmul_f32` 16 tokens a work-group and the token loops unrolled: -62 ms a chunk;
- `hc::combine` as a flat nd_range (704 us at 4,096 rows; same time as before: it was at bandwidth).
About 90 ms of a ~4.5 s chunk (2%); 0.27 s of the 12k prompt. Checks: Q0 short 50/64 KL 0.147, tools 57/57/55 KL 0.102/0.157/0.176 (the prefill's KL moves by +-0.04 between runs of the same code through the CPU experts' order; decode KL 3.8e-2/4.1e-2/3.8e-2 as before),
hc-test, moe-test, Q3 (all modes, the pool) pass. Through the server with --batch 4096 --chunk 4096 a cold 12k prompt took 45 s (270 tok/s) with the card and CPU shared with other jobs: not a speed number.

## 2026-12-05 — Qwen 4: MTP k = 1 against k = 2 through the server (house-shaped requests)

Production's shape, `--mtp --mtp-k K`, 12k-token document prompt with two tools, reasoning high, temperature 1, tool-call replies; per server start a cold request and five cached ones, three starts of
each K interleaved (`tools/bench/qwen4-server.sh OUT 48 --mtp-k K`), decode tok/s as the server's per-request line gives it (the card shared with other workers' jobs):

| K | decode tok/s, 15 requests (mean; range) | tokens a verify |
|---|---|---|
| 1 | 39.0 (35.8-41.5) | 1.82-2.00 (mean 1.92) |
| 2 | 37.2 (32.6-40.3) | 2.18-2.56 (mean 2.35) |

k = 1 is ahead by 1.8 tok/s through the server, although k = 2 won in the engine loop (40.1 against 38.7, greedy, no sampler, no grammar): the server's rows past the first go through the verify
and the tool grammar (a clone of the grammar per row, a sampler row each) and temperature 1 lowers acceptance. Keep `mtp = 1`.

Not done this round: the chunkwise scan on the matrix units and the up-GEMM's hc epilogue. The scan needs a new kernel pair (a per-chunk precompute parallel over heads and chunks: the cumulative decays, the lower-triangular
solve (I + tril(beta K K^T .* decay))^-1, W and U; then the state carried chunk to chunk, parallel over the 128 value columns of each head), validated against the sequential scan's outputs and final state; the epilogue needs
a copy of `Gemm16Kernel` with the output stage replaced (the up matrix's rows interleaved stream-minor so that a tile holds a feature's four streams). Both are sizeable and unverified here; recorded as the next steps.

## 2026-12-04 — Qwen 4 prefill rows, round 10: the hc mix's epilogue in Gemm16Kernel, the router on the matrix units (qwen4/opt-qsa)

Merged qwen4/opt-decode (437b906) and qwen4/hc-epilogue; conflicts in engine_qwen4.cpp (layer-major groups and the fused router; `gdn::Scratch` is now `alloc_scratch`'s) resolved by hand.

**hc mix, the up GEMM's epilogue.** `xmx::Gemm16Kernel` takes `HcMixArgs` (x, inv, gamma, mixed): the up matrix needs no row interleave: a work-group's column tiles are remapped so that a thread's four tiles
are one 8-feature group of the four streams (tile `wj*4 + c` -> column group `c * 256 + tn WN + wj`), and the epilogue is `mixed[row][f..f+7] = 0.25 sum_s x[row][s][f..] inv[row][s] gamma[s][f..] sigmoid(acc_s)`
with 32-byte loads of x and gamma, no gate buffer (the 134 MB of gate written and read back are gone) and no `gate_mean`. `hc::mix` calls `xmx::matmul_hcmix` (`EKLOW_HC_EPI=1`, default;
2 = the scan worker's copy of the GEMM in hc_gemm.cpp, which is merged and works; 0 is no longer a separate path). `eklow-hc-test` at 4,096 rows + combine, device-timed a call back to back: 3,247 us before,
**2,699 us** with this epilogue, 2,840 us with hc_gemm.cpp's (same errors as before, max/rms ref 3.5e-3; the same numerics: sigmoid and sums in the same order). A mix is still ~2.7 ms: pack_x 1.1 ms (reads 134 MB of x, writes the fp16
tiles and the combined stream), the down GEMM ~0.6, the up GEMM with the epilogue ~0.9 (x 134 MB read); the rest of the traffic floor (~1 ms) would need pack_x's x read and the epilogue's to be one (the epilogue
reads x again): keeping xn as fp16 tiles for the epilogue instead would save a 134 MB read but add 67 MB of fp16: not built. 80 mixes a chunk: -0.044 s a chunk (-0.13 s over 12k).

**Router on the matrix units** (`xmx::matmul_f32_split`, `EKLOW_ROUTER_XMX=1`, off by default): fp16 hi/lo of both operands as one GEMM over K' = 3 K, [xh | xl | xh] against [wh | wh | wl], fp32 accumulation (the weight's
tiles are rebuilt each call, 3 MB; the activations 50 MB, allocated only when on). Against the fp32 path on the same inputs (`EKLOW_ROUTER_XMX_CHECK=1`, every layer, every chunk row): worst logit difference 1.3e-4;
top-8 sets differ in **35 of 479,640 rows (0.007%) on long, 5 of 65,760 on tools, 0 of 3,000 on short**. Time: the engine's `router` stage (matmul + route_pack, 12k, chunks of 4,096) 0.382 s with the split against
0.367 s without: no gain (the stage is route_pack's 3 ms and the host copies; the fp32 matmul at 1.1 ms is ~0.13 s of it, and the split's prep kernels plus a GEMM of K 6,144 cost about the same). Not worth 35 routing flips: left off.

Checks: eklow-hc-test all within tolerance; Q0 part 1 (qwen4-checks.sh 1): short top-1 53/64 KL 0.149, decode 60/63 0.023; tools 128/256/512 top-1 53/55/55, KL 0.171/0.195/0.160, decode 38/36/38, KL 0.034/0.043/0.035
(the harness's usual spread, cf. opt-decode round 3: 0.184/0.196/0.149); eklow-moe-qwen4-test all ok. Engine 12k, `--chunk 4096 --profile`, staged cold: hc_mix 1.30 -> 1.23 s, prefill 10.11 -> 9.69 s (noise-level; the machine is shared).

**Round 11 (qwen4/opt-qsa): the epilogue reads pack_x's fp16 xn instead of x, inv and gamma** (`HcMixArgs::xn`, `EKLOW_HC_XN=0` for the old read). The up GEMM's epilogue loads 16-byte pieces of the normed streams from act_x's tiles
(67 MB at 4,096 rows instead of 134 MB of x plus inv and gamma): `eklow-hc-test` 4,096 rows + combine 2,928 -> 2,837 us back to back (same session; the machine was ~8% slower than round 10's 2,699), -0.09 ms a mix, ~-0.03 s a 12k prompt;
the error rises from rms d/rms ref 2.1e-4 to 2.6e-4 (xn in fp16), within the test's tolerance. A mix at ~1.5 ms is not reachable by traffic: pack_x must read x (134 MB), write the combined stream (134 MB) and the tiles (67 MB), the epilogue
reads the tiles (67 MB): ~400 MB, ~0.95 ms at 430 GB/s, plus the down GEMM (K 8192 x N 384: 25.8 GFLOP, 0.6 ms = 43 TFLOPS, at the kernel's SLM-bound rate) and the up GEMM (17 GFLOP): a floor of ~2.4 ms, so the mix is within ~12% of it. What would change
that is not storing the combined stream twice (the next mix's pack_x reads it again) or fp16 streams: a numerics change. Engine 12k `--chunk 4096 --profile`: hc_mix 1.42 -> 1.28 s, prefill 10.21 -> 9.70 s (noisy). Checks: hc-test ok; Q0 short top-1 50/64 KL 0.147, decode KL 0.033;
tools 128/256/512 top-1 59/55/56, KL 0.142/0.117/0.180, decode KL 0.023/0.039/0.029 (harness spread); moe-test all ok.

## 2026-12-04 — Qwen 4 prefill, layer-major groups; decode placement: the decode-only profile and a dynamic expert cache (branch qwen4/opt-prefill, continued)

**Layer-major groups (ce9953f, db6c458) made correct.** Two bugs: a step of one sub-batch had lost `rows.slot_dev/pos_dev/rpos_dev` (the segfault in QSA's `keep_raw_keys`); and the n-gram
embedding's lookups copy from one pinned buffer (`emb_host_`) on the queue, so the next sub-batch's gather at the same layer overwrote it before the card had read it (a host
wait before each later sub-batch's `ple`). Before the second fix tools' KL was 0.56/0.61 (chunks 128/256) and the decode steps after it 0.28.
**Checks** (fiona, production placement, `--qsa`, EKLOW_COLD_CARD_MIN=16 so that the card path runs, group = 4 x chunk): Q0 short chunk 128: top-1 50, KL 0.1459, decode KL 0.0203 (no group
52, 0.1410, 0.0187); tools chunks 128/256/512: KL 0.268/0.285/0.257 (top-1 54/55/55), decode KL 0.047/0.040/0.046 (no group: 0.320/0.270/0.267, 52/55/53, decode 0.042/0.047/0.031): no
shift. `eklow-engine-q3-qwen4` all modes: 27 PASS, pool passed, 0 failed (bit for bit as before; also with the cache on, below). `eklow-engine-mtp-qwen4 check` top-1 70/74 (71/74
before: worst rel 0.179 against 0.14, noise), `accept` k=1/2/3 1.95/2.42/2.65 tokens a verify. `serve_test_qwen4.py` (production arguments, groups on, cache off): all ok (tools, efforts, streaming, cached prefix 10,508 of 10,528, two at once, cancel, end of turn x8: 0 bad); the large image request answered.

**Server prefill by group** (`tools/bench/qwen4-server.sh OUT 48 --batch 4096 --chunk 4096 --group N`, the cold 12,253-token prompt, production's arguments, prefill tok/s as the server logs it).
fiona is shared: other workers' builds and tests (load 4-10) cut the numbers by up to half (decode with them 3.8-30), so read the best of several runs as the quiet figure:
| --group | runs (tok/s) |
|---|---|
| 4,096 (off) | 871, 754, 515, 438 |
| 8,192 | 729, 714, 567 |
| 16,384 (whole prompt) | 1,381, 1,344, 1,321, 1,293, 1,238, 1,169, 1,058, 1,048, 1,006, 889, 791, 757, 717, 683, 661, 613, 590, 557 |
The runs with the whole prompt in one group reach 1,000-1,380 tok/s whenever the machine is quiet (the 12,253 tokens in 8.9-12.2 s) where the ungrouped ones peak at 870; 8,192 was
worse in the (noisy) pair I have. **Default stays `--group 16384`** (the server's default since ce9953f). Not measured at the engine level (the Q0 harness dumps the ungrouped steps).
**Step 2, route_pack's host copy:** already absent on the staged path: `route_pack` runs only for `cold_cpu` (steps of 1,024 rows or fewer); a staged step calls the plain `route`
(`cold_cpu = !cold_ref.empty() && !cold_card`), so nothing was left to skip. (If the 3 ms a layer was seen it was a small step.)

**Decode-only profile (3a)**, interleaved with `profile-real.json`, 3 rounds of 16 warm requests each (12k prefix cached, temperature 1, tok/s as logged), mean of each round's mean:
real 36.99 / 36.21 / 36.86 (36.69), decode 38.10 / 38.11 / 37.75 (37.99): **+1.3 tok/s, +3.5%**, every round. (Hot experts placed: 2,617 either way.)

**Dynamic expert cache (3b)**, `EKLOW_EXPERT_CACHE=1` / `--expert-cache 1` (off by default). The two staging regions (idle in decode) hold each layer's extra slots: 11 a layer, 440 in all at production's
placement (`moe::set_cache`: the hot tables get a second base for slots from `n_hot` on; Gemv/Gemm take `e < ncut ? data + e*bytes : cdata + (e-ncut)*bytes`, one uniform select, prefill speed
unchanged). `slot_of` stays the one source of truth on the card, mirrored on the host (`slot_host`, `owner`, `cold_slot`: the CPU path skips every expert on the card, whichever slot).
Policy as simulated: pick counts of decode-sized steps (<= 16 rows; prompt rows do not count) decayed by 0.999 a step (a growing weight, no pass over the table) plus the profile as a prior
(256 x its share of the layer); every 4 such steps, if no swap is in flight, per layer up to 2 swaps: the likeliest non-resident in place of the least likely resident (an empty cache slot
first) while it scores higher. The victim is unmapped at once (its slot is then unread, the CPU takes it over); a worker thread copies the newcomer's raw bytes through the stager's pinned ring on
the copy engine and repacks it into the slot on the stager's queue (`ColdStager::stage_one`); a later step's start publishes it (maps it) once the repack's event is complete: an expert is used only
after its copy. A prefill step that stages cold sets empties the cache first (cache residents unmapped, cold sets laid out again from what the layers' own slots hold: `cache_flush`), and it
refills after the prefill. Q0 tools (chunk 2048, 40 decode steps, production placement): decode KL 0.0472 against 0.0500 without, top-1 38 against 37; q3 passes with it on.
Server, interleaved with the cache off (profile-real, 3 rounds x 16 warm requests, mean of the round means): off 36.77 / 36.93 / 35.62 and 36.99 / 36.21 / 36.86 (36.57), on 37.34 / 36.29 / 38.60 and
39.18 / 38.67 / 38.29 (38.06): **+1.5 tok/s, +4.1%** (-1.1 ms a token), the best requests 41-42 tok/s against 37-39. With the decode-only profile as well: off 37.99, on 37.90 (the
cache's prior and the decode profile do the same job; the gains do not add). Prefill unchanged (cold 12k: on 1,321 / 1,058 / 1,307 and 1,238 / 752 / 825 / 1,169 against off 1,381 / 756 / 717).
**It is not deterministic:** `serve_test_qwen4.py` fails 'stream equals whole at temperature 0' and 'same seed, same output' with it on (an expert that moves between the card (fp16 activations) and
the CPU (int8) between two requests changes the rounding of a layer and flips a sampled token), so it stays off by default; the lead decides whether +4% is worth it.

## 2026-12-04 — Qwen 4 prefill rows: the chunkwise DeltaNet scan on the matrix units (correct, slower than the sequential scan), and the hc epilogue (moved to the GEMM worker)

**Chunkwise scan** (`src/kernels/gdn_chunk.cpp`, `eklow-gdn-test`; opt-in: `EKLOW_GDN_SCAN=chunk`, a plain prefill step of 128+ tokens a slot; decode and verify rows, and every other step, are the old kernels bit for bit).
Chunks of 64 tokens, the WY / UT form (fla's chunk_gated_delta_rule): `(I + A) [W|U] = [beta exp(cg) k | beta v]`, `Vn = U - W S^T`, `o = (q exp(cg)) S^T + (QK^T . decay) Vn`, `S = exp(cg_63) S + Vn^T k exp(cg_63 - cg)`. Two kernels per round of 16 chunks: prep (a group of 32 threads a chunk and head: A by dpas, the forward substitution blockwise with dpas for the blocks below and 28 FMAs inside, the operands written as fp16 dpas tiles) and scan (a thread 8 value rows of a head, the fp32 state in shared local memory, everything on it a dpas, fp16 operands, fp32 accumulation).
Check against the sequential scan (random q, k, v, gates, nonzero initial state; 1-3 slots, 128..4,096 tokens, ragged tails): o rms error 5e-6 on a 0.011 rms signal (4.6e-4 relative), state rms 4.3e-5 on 0.13 (3.3e-4), no non-finite values.
**Speed: slower**, 4,096 tokens, one layer: sequential 3.99 ms; chunkwise 6.9 ms (prep 2.4-2.7, scan 4.4-5.8). So it is off by default (and its 38 MB of operands is not allocated unless asked for).
What was learned: (1) the register file of a DG2 thread is 4 KB (128 x 32 B) and large-GRF mode does not exist on it (the grf_size property is ignored): a fully unrolled version spilled and its 200-700 KB of code thrashed the instruction cache (11-19 ms); rolled loops, the state in shared local memory and 8 value rows a thread brought it to 6.9 ms with no spills. (2) The scan kernel's time does not change when 7/8 of its threads are removed (512 threads, one an EU): it is a per-thread dependent chain of 64 chunk steps, ~90 us a step (~170k cycles for ~210 dpas), not throughput. Removing the operand loads (constant tiles) takes it from 4.5 to 2.7 ms, removing the fp32->fp16 conversion of the state changes nothing, prefetching the next chunk's tiles into L1/L2 changes nothing, two value tiles a thread (half the operand traffic) and unrolling the k-step loops (loads in flight) changed nothing or made it slower. What is left in it is a latency chain whose cause I could not isolate without a profiler (global load latency on Arc is ~1 us under load; dependent dpas chains; narrow region moves in the A-operand repack). An untried design: a work-group stages the next phase's operand tiles into shared local memory (all threads loading, a barrier a phase) so that the chain only sees shared-memory latency, ~1.5 ms estimated for the scan, with prep still ~2.4 ms: the gain over the sequential scan would be small (~0.5-1 ms a layer, 15-30 ms of a 4.5 s chunk, under 1%), so it was not built. The sequential scan is 3% of a prefill chunk; even a free scan is worth 3%.
**hc epilogue**: done and checked, then moved by the lead to the GEMM worker (branch qwen4/opt-qsa owns xmx::Gemm16Kernel); kept on branch `qwen4/hc-epilogue` (commit on top of this branch's state, `src/kernels/hc_gemm.cpp`): a copy of Gemm16Kernel for Q8_0I whose thread's four column tiles are the four streams of one 8-element block (the weight tile of slot c, block ib is column group c * 256 + ib of the stream-major `up`: no repack, decode untouched), with the gate, the product with xn = x inv gamma and the mean over streams as its epilogue; the gate buffer (134 MB at 4,096 rows) and `gate_mean` go. `eklow-hc-test` passes (rows 17/100/4,096 mixed rms d / rms ref 2.1-2.4e-4, as before; decode rows unchanged). 4,096 rows, a mix with its combine, back to back: 3,255 us -> 2,845 us (-410 us; x80 mixes = -33 ms a chunk, plus 134 MB of card memory, ~63 experts). Not in this branch's tree.

## 2026-12-04 — Qwen 4 round 3: the cold set lives in RAM once; the regions as static extra hot experts (branch qwen4/opt-prefill, merged with qwen4/opt-int 94b584a)

**The cold set is not duplicated.** `cold_ref` points into the GGUF's MAP_PRIVATE mapping and the CPU path reads those pages; the stager reads the same pages. The server's RSS (19.7-21.9 GB)
is file-backed: `smaps_rollup` of a session with 3 cold prompts: Rss 19.7 -> 21.9 GB, **Anonymous 0.4-0.55 GB**, Pss_File 19.3-21.4 GB, i.e. the page cache mapped into the process, not a copy.
fincore of shard 1 during sessions: 18.4-21.2 of 23.7 GB cached throughout (Cached 21-23 GB, MemFree 0.4-3 GB), and `pgpgin` rose only 0.35-0.45 GB per cold prompt after the first (2.1 GB), against
the 13 GB the stager reads: it reads from RAM. `tools/bench/qwen4-cold.sh OUT N` (N different 48 KB slices of doc-524288, then warm requests; records pgpgin, fincore, smaps) on a quiet fiona,
production's arguments, the decode-only profile, 12-17k-token prompts: five cold prompts in one session 1,071 / 1,728 / 1,999 / 1,404 / 1,813 tok/s (no decline); three more sessions' first prompts
1,640 / 1,177 and (cold 1-3) 788-1,967; the 12,253-token doc of the protocol: 1,640 / 1,177. The lead's 707 / 604 / 425 (right after Q0 and test jobs) were not reproduced; what I saw varying is the *first*
prompt after a start (788-1,640), when 2 GB are still paged in. The margin is thin (MemFree under 1 GB with 21 GB of cache), so another job reading large files can evict cold-set pages: not changed (an mlock
of the 13 GB would need LimitMEMLOCK on the service; an owner's call).

**The regions as static extra hot experts** (`EKLOW_EXPERT_CACHE=2`, `--expert-cache 2`, the server's default now; 0 off, 1 the dynamic cache of the entry above). The same second-table-base slots, but the
carve is by the profile: the next candidates across the layers (ranked as the placement ranks, as many as the two regions hold: 437 slots, 8.98 GiB placement unchanged), a layer's slot count its share, and
the fill is always the same set (the layer's best non-resident by profile count, ties by id), never swapped in decode. A prefill that stages cold sets empties the slots first (as before); the next step that
is not a staged prefill restores them all at once (`ColdStager::stage_one` per expert on a worker thread) and **waits for it, whatever its size** (so a request's numerics do not depend on whether a restore was in
flight: 'stream equals whole' failed when only decode-sized steps waited). **Restore time: 194-199 ms warm, 374-600 ms the first time** (437 experts, ~0.6 GB). The one remaining exception is a decode that
shares a step with another slot's staged prefill chunk (the cache is emptied for that step).
**Checks (quiet fiona, final head):** `serve_test_qwen4.py` all ok (incl. 'stream equals whole at temperature 0', 'same seed, same output') with the static cache on; Q0 short top-1 50, KL 0.154, decode KL 0.0244; tools
(128/256/512) KL 0.117 / 0.138 / 0.113, decode KL 0.031 / 0.039 / 0.019; hc test, moe test all ok; Q3 27 PASS + pool with EKLOW_EXPERT_CACHE=2; MTP check 71/74, accept k=1/2/3 1.89 / 2.38 / 2.60 tokens a verify.
**Decode, through the server** (qwen4-cold.sh, 3 cold prompts then 12 warm requests, decode profile, 3 interleaved rounds, warm mean tok/s): off 36.81 / 36.59 / 33.97, static 37.50 / 36.87 / 37.67:
**+0.7 / +0.3 / +3.7, mean 37.35 against 35.79 (+4.4%; +1.6% without the 33.97 round)**. Cold prefill with it on, same sessions: 1,558 / 1,660 / 1,917, 1,411 / 1,657 / 1,945, 1,220 / 1,644 / 1,902 against off
788 / 1,725 / 1,967, 1,300 / 1,585 / 1,933, 1,421 / 1,604 / 1,901: unchanged. (The gain is smaller than the dynamic cache's +4% over a static baseline of the real profile: 437 fixed experts of ~2,600 on the card.)

## 2026-12-04 — Qwen 4 layer-major groups: the tool-call bug found and fixed (branch qwen4/group-fix, from qwen4/opt-int f9ec4db)

**The bug.** In a group the layer loop runs each layer over the sub-batches in turn, but the hc streams' ping-pong state lived outside that loop: `pend` (the block whose combine into the streams is still to do,
fused into the next mix by `hc_prefill_fuse`), and `xo` (the second stream buffer). A sub-batch ended its layer with `pend = f_`; the next sub-batch's first mix then ran `hc_mix_fused(..., pend, inj_)` and folded the
PREVIOUS sub-batch's FFN output and inject (still in `f_`/`inj_`, the next sub-batch's scratch) into its own streams; the streams of sub-batches 2 and 3 were garbage from layer 0 on, and the last sub-batch's
`hc_combine_to` ran once at the end. (Q0's group checks at chunks of 128-512 passed because the harness's tap/teacher paths or `T <= kFuseRows` turn the fusion off; tools' KL looked sane at group = 4 x chunk for
the same reason; the sub-batches were also cut into equal pieces, not max_batch ones.) The first sub-batch (4,096 rows) was right, so the prompt's head was intact and its tail not: prompts of 10-20k tokens lost their tool calls.
**The fix.** Each sub-batch starts a layer with its own `xc = x_ + r0 rows`, `xo = alt`, `pend = nullptr`, and flushes its last combine into its own rows of `x_` at the layer's end (`hc_combine_to`; the fusion still
works inside a layer, attention into the FFN's mix). A group is cut into pieces of max_batch rows (the last takes the rest) instead of equal pieces: the same sub-batches as a prompt of separate steps.
**The equality check** (`eklow-engine-run-qwen4 --eq-out F`, fiona, production placement, Q0 `long` 11,991 tokens, chunk 4096, last 64 logits and 12 one-row steps and one of 4 rows after them): bit-identical is not available,
the plain 4,096-step run is not even equal to itself (two runs differ by up to 1-2 logits in the last rows, cold staging off too: an atomics/CPU-expert order effect in a chaotic MoE; not looked into). So the check is
against llama.cpp's logits (mean KL over the last 64 positions, top-1 agreement): 4,096 steps 0.104 (59/64) and 0.119 (56/64); group 16,384 fixed 0.100 (58/64); group 16,384 before the fix 3.27 (31/64) (4 positions: 0.022 /
0.061 / 1.29). The old behaviour was reproduced with a temporary switch, then removed. Not compared per layer: a group takes no dumps.
**Checks.** `eklow-engine-q3-qwen4` all modes: all passed (0 failed), pool whole; `serve_test_qwen4.py` with `--group 16384`: all ok (cached prefix 10,508 of 10,528, two at once, cancel, end of turn x8); the replay,
`house1121-workout`, a server with production's arguments + `--group 16384`: every episode makes tool calls (14 of 14), passes 0/4, 2/4, 4/6 (6 of 14) against 3/4 and 3/4 with `--group 4096` (group off; earlier
bisect runs of the good configurations: 3/4, 3/4, 4/6, 4/6, 1/3). The first-turn failure (no call at all) is gone; the pass rate is lower with groups on than off in this sample (43% against ~70%, p about 0.1: not shown to
be real, not ruled out): the failures are episodes that never find /srv/household/workouts/log.md. Left open: a longer A/B (n >= 12 each) if the lead wants the default back on.
**Prefill** (`tools/bench/qwen4-cold.sh OUT 3 --group N`, cold prompts of 11.8k, 12.4k, 16.2k tokens, production's arguments, tok/s as logged; fiona not otherwise quiet): group 16,384: 981, 1,419, 1,578; group off (4,096): 502, 895, 943: x1.6-1.9.
