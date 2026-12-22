# Native environment validation

Malformed numeric settings are refused at startup with the variable, supplied value and accepted forms.
The same parser is used by direct CUDA entry points. An unset variable keeps its existing default.
A valid value keeps its existing meaning, including documented caps and clamping.
Diagnostics quote and escape the supplied text so it cannot create another terminal line.
[Environment variable names](environment-names.md) lists every name the source reads, tagged by what it can write, log or load.

See [native runtime settings](environment/runtime.md) for the first part of this table.

| Variable | Accepted explicit value |
| --- | --- |
| `TF_DSV41_MARKOV_TOPK` | DeepSeek-V4.1 on Metal: whole number `0` to `256`; `1..256` extracts exact top-K candidates on the GPU and runs all DSpark Markov steps in one resident threadgroup for filtered `top_k`/`top_p`/`min_p` asks (and supplies GPU candidates for trees), while greedy and raced asks stay on the shared-`w2` full-vocab GPU chain; `0` disables top-K GPU Markov; drafts only, replies are unchanged; default `64` |
| `TF_DSV41_SPEC_NUCLEUS` | DeepSeek-V4.1: `0`, `1`, `on`, `off`, `true` or `false` in any case (blank is 0); `1` lets rounds whose rows ask top-p without top-k speculate too, `0` keeps them plain. Unset follows Early availability on Metal (on when the GPU filtered early picks are there, else off); an explicit value wins. Other text stops the start; drafts only, replies are unchanged |
| `TF_DSV41_DSPARK_BLOCK` | DeepSeek-V4.1 on Metal: drafts a whole-width DSpark pass makes, 1 to 15; `0` keeps the checkpoint's block of 5; default 7. Above the checkpoint's block each slot adapts between it (narrow) and this block (wide): a new request starts narrow; after a verified window with more rows than the narrow block the slot uses wide unless its last full-width pass had a drafts' confidence product below 0.10; at exactly the narrow block's row count it uses wide only when that product is at least 0.50; fewer rows keep it narrow (a window's rows include the pending token). A block under 5 applies to every pass. The depth may verify up to all of them; drafts only, replies are unchanged |
| `TF_INKLING2_PREFILL_CHUNKS` | Inkling 2 Metal: `0` or `1`, default `0`. Skip undrawn intermediate prompt logits and queue chunks with private host metadata; wait before feature/cache callbacks and final host reads. GPU equality and timing unmeasured. |
| `TF_INKLING2_PROMPT_ROWS` | Inkling 2 Mini on CUDA: whole number from `2048` to `8192`, 64-aligned; default `8192`. Caps prefill pass-row scratch allocation and chunk stride for 32 GB VRAM GPUs without altering default `8192` behavior when unset. |
| `TF_INKLING2_SLIDING_V2` | Inkling 2 Mini on CUDA: `0`, `1` or `2`; unset, blank or `0` is off and keeps `tf_ink2_attn` unchanged. `1` enables the 4-warp collaborative `tf_ink2_attn_slide_v2` decode kernel with 64-key split-KV chunks (different partial-reduction order from 256-key chunks; opt-in). `2` enables `tf_ink2_attn_slide_v2` with 256-key chunks (same chunk boundaries as `tf_ink2_attn`). |
| `TF_INKLING2_UNIT_SUMS` | Inkling 2 Mini on Metal: exactly `0` or `1`; unset, blank or `0` is off and keeps the earlier projection, sliding-layer attention, routed-expert and logits kernels on every GPU. `1` on an M5-class GPU (tensor units) takes a prompt's BF16 projections, sliding-layer prompt attention, routed experts and logits on the tensor units, each row's sum made of eight partial sums of consecutive columns added in order. That order differs from the default kernels', so output bytes may differ; equality with the default and timing are unmeasured. No effect on a GPU without tensor units. |
| `TF_INK2_PROF` | Inkling 2 Mini on Metal: exactly `0` or `1`; unset, blank or `0` is off. `1` logs one cumulative line every 64 completed decode steps: wall and GPU milliseconds per step, GPU milliseconds for embedding, each visit's convolution, attention, MoE/MLP and router work, final norm, head and sampling, plus command-buffer commits, completion waits and host reads per step. Enabled profiling splits command buffers and waits at stage boundaries; disabled serving keeps its original dispatch sequence |
| `TF_INKLING2_DRAFT_HEAD_Q4` | Inkling 2 Mini on Metal: exactly `0` or `1`; default `0` (off). `1` quantizes the drafter's copy of the unembedding head to 4-bit affine groups of 64 at load when memory allows (~247 MiB), leaving target verification on unmodified BF16 weights so replies stay identical; unset or blank keeps BF16 |
| `TF_INKLING2_BATCH_RESET` | Inkling 2 Mini on Metal: exactly `0` or `1`, default `1` (on). Batches each reset visit's bank-0 row copies and all cached attention-reset `(role,row)` launches; BF16 values, FP32 reduction order, outputs and 256-row prompt chunks stay unchanged; set `0` to keep the scalar launches |
| `TF_INKLING2_COMMIT_VISITS` | Inkling 2 Mini on Metal: `0`, `4`, `8`, `16` or `48`; default `8`, committing each forward after every eight loop visits on the same queue, with the last piece also carrying the forward tail. `0` keeps one command buffer and one commit for the whole forward. `4`, `16` and `48` are measurement cadences. Command order and output bytes are unchanged; malformed or other values stop model load. This switch is temporary until device A/B evidence lands |
| `TF_INKLING2_FEWER_LAUNCHES` | Inkling 2 Mini on Metal: exactly `0` or `1`, default `0` (opt-in until device byte equality with main is shown). `1` keeps main's fused dense6 projections and additionally fuses six matrix-route projections through 32 rows (M3: 16-32; M5: 8-32) and the three decode role gates. `0` keeps main's projection routing and separate decode role gates. Unset or blank keeps the default; row arithmetic is preserved |
| `TF_INKLING2_METAL_SERIAL` | Inkling 2 Mini on Metal: exactly `0` or `1`; unset, blank or `0` uses two independent exact chains per thread for the one-row router and loop gates. `1` keeps the original `tf_inkling2_router` and `tf_inkling2_loop_gates` kernels. Both forms retain per-chain operation order and output bytes; split and simdgroup-matrix launches are unchanged |
| `TF_DSV41_PREFILL` | DeepSeek-V4.1 on CUDA: `full` (default), `replay` (CED bounded replay) or `cone` (replay's encoder passes, then the decoder's exact suffix cone of a call of at least 2,672 rows); other letter cases are refused, malformed text stops the start naming it. Every rank of a pair must run the same mode: replay and cone join the bootstrap settings agreement, so a mixed pair is refused at start on every rank (full leaves the agreement's digest as upstream's default). `cone` is refused with `TF_DSV41_PF_4K`, `TF_DSV41_PF_TBO`, `TF_DSV41_OWN_PREFILL=0` and `TF_DSV41_PROMPT_TAIL=prefill`; a front stage is refused (headless: the cone's decoder runs the head); sessions taken in one mode never resume in another |
| `TF_DSV41_PREFILL_PIECES` | DeepSeek-V4.1: exactly `0` or `1`, default 0. On CUDA, `1` lets the round planner run prompt pieces and decode rows in one pass; on Metal, `1` runs a prompt a chunk at a time between the other streams' rounds (as `--decode-share` above 0, `TENSORFOLD_PREFILL_ORDER=srpt` or a `TENSORFOLD_PREFILL_POLICY`, `_SHARE` or `_BUDGET` also do), replies taking `--decode-share`, else `TENSORFOLD_PREFILL_SHARE`, else 0.25 of wall time beside it; malformed text stops the start naming it |
| `TF_DSV41_LANE_ALLOC` | DeepSeek-V4.1 CUDA serving: exactly `0` or `1`; default 0. `1` replaces the fixed DSpark row trim with the lane core's measured-width, shared-row and learned-copy allocation, prices and trims copy windows, and skips DSpark proposals for root copies. Rank 0 sends the selected windows to every rank; target verification and emitted token IDs are unchanged |
| `TF_DSV41_CALIB` | DeepSeek-V4.1 draft pricing, any case: `cached`, `default`, `real`, `measure` or `zig`; unset or blank is `cached` on CUDA, and on Metal reads `TF_DSV41_CALIB_FILE` when set or `default` otherwise. `default` prices rounds from the built-in table with nothing timed; `measure` times a table at start, reports it and prices the rounds from it; `zig` reads this engine's stored table for the same shape, and times and stores one when there is none; `cached` and `real` read a stored table. On Metal a stored table also matches the device and checkpoint that stored it. Checked at startup on Metal; on CUDA a malformed value is refused when the engine opens. [Metal measurements](dsv41-metal-draft-pricing.md) |
| `TF_DSV41_CALIB_DIR` | DeepSeek-V4.1 draft pricing: a directory path without control characters where stored tables are read and written; unset or blank is `~/.cache/tensorfold/dsv41-calib`. Checked at startup on Metal; unchecked on CUDA |
| `TF_DSV41_CALIB_FILE` | DeepSeek-V4.1 draft pricing: a path without control characters to one cost table file (JSON: `verify`, `draft`, optional `slot`) read directly instead of searching the directory, including on Metal when `TF_DSV41_CALIB` is unset or blank; unset or blank searches (or keeps `default` on Metal when `TF_DSV41_CALIB` is unset or blank). Checked at startup on Metal; unchecked on CUDA |
| `TF_DSV41_CALIB_SHAPE` | DeepSeek-V4.1 draft pricing, any case: `raw` or `fit`; naming it times every row from 1 to 16 as CUDA does (slow on Metal); unset times a sparse set on Metal and `raw` on CUDA |
| `TF_DSV41_CALIB_STAT` | DeepSeek-V4.1 draft pricing, any case: `median` or `min`, the statistic over a window's timed runs; unset is `min` on Metal and `median` on CUDA |
| `TF_DSV41_CALIB_REPS` | DeepSeek-V4.1 draft pricing: whole number 1 through 50 of timed runs per entry; unset is 3 passes on Metal (cut by the budget) and 5 on CUDA |
| `TF_DSV41_CALIB_WARM` | DeepSeek-V4.1 draft pricing: whole number 0 through 20 of untimed runs before an entry; unset is 3 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_RECHECK` | DeepSeek-V4.1 draft pricing: whole row count 0 through 8 retimed after the sweep; unset is 4 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_CYCLE` | DeepSeek-V4.1 draft pricing: whole row count 0 through 8 timed in interleaved cycles; unset is 4 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_DEEP_REPS` | DeepSeek-V4.1 draft pricing: whole number 1 through 50 of timed runs for rows past 8; unset is 5 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_BUDGET_MS` | DeepSeek-V4.1 draft pricing on Metal: whole milliseconds 0 through 600000 after which later passes of the start-up measurement are dropped, each entry keeping its first timed run (0: no limit); unset is 1000. Read and checked on CUDA but not used there |
| `TF_DSV41_LAYER_HASH` | DeepSeek-V4.1 on CUDA: optional path prefix without control characters; each rank exclusively creates `PREFIX.rankN.jsonl` and traced programs run eagerly; unset or blank is off |
| `XPU_HOST_CACHE` | Flash Next on XPU: exactly `0` or `1`; default 0. `1` keeps prompt-cache snapshots in host RAM instead of GPU memory, up to `--prompt-cache-gib` in all (default 2), copied through a 32 MiB pinned buffer on each GPU; no GPU memory is held back for the cache, so more streams can fit. A restore copies the saved bytes back unchanged |
| `XPU_HOST_CACHE_FAST` | Flash Next on XPU: exactly `0` or `1`; default 0. When `XPU_HOST_CACHE=1`, `1` runs per-rank parallel double-buffered async DMA pipelines with adaptive 8/16/32 MiB staging chunks, non-timestamped host-visible events, multi-threaded host copies, and Linux `MADV_HUGEPAGE` on slabs of 2 MiB or more. Keeps the exact host slab layout of `XPU_HOST_CACHE=1` |
| `XPU_PLE_ASYNC` | Flash Next on XPU: exactly `0` or `1`; default 0. `1` starts a persistent background worker with double-buffered pinned host PLE slabs so prefill chunks (`rows > 16`) overlap CPU PLE n-gram dequantization with GPU layer execution, producing bit-exact embeddings |
| `XPU_CTRL_FAST` | Flash Next on XPU: exactly `0` or `1`; default 0. `1` loads the fast control kernels: past 512 complete QSA blocks the top-512 select runs as a single-launch SLM kernel (`fn_qsa_topk512_select`, no radix scratch), and router top-k, MoE combine and MoE compact up to 16 rows use new kernels. Host tests and live Xe2 GPU contracts hold the select to the stock one bit for bit. Unset or `0` loads none of them and runs main's kernels |
| `XPU_CTRL_FAST` | Flash Next on XPU: exactly `0` or `1`; default 0. `1` loads the fast control kernels: past 512 complete QSA blocks the top-512 select runs as a four-launch radix select (16 parts by 2,048 bins, with its own scratch), and router top-k, MoE combine and MoE compact up to 16 rows use new kernels. Host tests hold the select to the stock one bit for bit; no device run is on record. Unset or `0` loads none of them, allocates no radix scratch and runs main's kernels |
| `XPU_TP_SPIN` | Flash Next on XPU at TP=2: exactly `0` or `1`; default 0. `1` enables device-side cross-GPU spin AllReduce for small `<= 16`-row transfers using atomic sequence flags |
| `XPU_TP_HC_FUSE` | Flash Next on XPU at TP=2: exactly `0` or `1`; default 0. `1` fuses the TP=2 spin AllReduce with hyper-connection writeback and RMSNorm on the decode/verify path (bit-exact with unfused) |
| `XPU_GDN_CHUNK` | Flash Next on XPU: exactly `0` or `1`; default 0. `1` runs Gated DeltaNet prefill of 64 rows or more on the chunked-WY DPAS3 kernels (`fn_gdn_chunk.cl`) paired with 128-GRF zero-SLM `fn_gdn_front_fast` and `fn_gdn_norm_fast` |
| `XPU_TP_SP_HC` | Flash Next on XPU at TP=2: exactly `0` or `1`; default 0. `1` runs sequence-parallel hyper-connection sublayers for `rows >= 64` (FP32 ReduceScatter + slice readout + BF16 AllGather of `mixed`, bit-exact with stock AllReduce) |
| `TF_PREFILL_MIN` | With `--prefill-from`: whole prompt-token count a pull must reach past the Mac's own prefix; default 4096 |
| `TF_PREFILL_CHUNK` | With `--prefill-from`: positive multiple of 16; a pulled prefix ends on this boundary; default 512 |
| `TF_PREFILL_KEEP` | With `--prefill-from`: exactly `0` or `1`; keeps states built on a pulled prefix, marked remote, so a chat's next turn resumes on the Mac; default 1 |
| `TF_PREFILL_AHEAD` | With `--prefill-from`: whole count from 1 of queued requests with a fill under way or landed; default 4 |
| `TF_PREFILL_API_KEY_FILE` | With `--prefill-from`: the path of a file only its owner can read, holding the GB10 server's API key, which the trigger sends as a Bearer token; unset sends none, and a GB10 started with `--api-key` then answers 401 |
| `TF_PRODUCE_HELD_GIB` | With `--mcdma-produce`: whole GiB 1 through 1024 of hand-off exports a GB10 holds at once; an export past it is refused by name and the Mac prefills that prompt itself; default 32 |
| `TF_PREFILL_TIMEOUT_S` | With `--prefill-from`: whole seconds 1 through 86400 for the trigger; default 60 plus 1 per 400 tokens sent |
| `XPU_A8_BITS` | Exactly `4` or `8`, for the XPU quantization study; unset keeps the study's existing setting |
| `XPU_DRAFTER` | A DFlash2 drafter folder path without control characters, read by the standalone `xpu-flashnext` runner (the server takes `--drafter`); set, Flash Next drafts with it instead of the MTP head (FP8 target only: a 4-bit target refuses the drafter); unset or blank keeps MTP drafts |
| `XPU_MTP` | Flash Next on XPU: exactly `0` or `1`; default on. `0` disables MTP drafting; unset or `1` leaves drafts to `--no-drafts` and `--drafter`. The target verifies every draft, so tokens are unchanged |
| `XPU_MTP_DEPTH` | Flash Next on XPU: whole draft depth from 1 to 15; default 6 |
| `XPU_MTP_CONF` | Flash Next on XPU: finite cumulative log-probability cut for drafts; default -0.4 |
| `TENSORFOLD_XPU_MTP` | Nemotron on XPU: only exact `0` keeps the `mtp-4bit.safetensors` head out; unset or any other text loads it when the checkpoint carries one |
| `XPU_DFLASH2_TAP_MODE` | Flash Next on XPU with a DFlash2 drafter: exactly `mean` or `mixed`; default `mixed` feeds the drafter the next layer's attention input, `mean` the mean of the four streams. It changes only what the drafter proposes; the target checks every draft |
| `XPU_DF2_SHORTLIST` | Flash Next on XPU with a DFlash2 drafter: exactly `0` or `1`; default 0. `1` narrows the drafter's `lm_head` to 16-aligned Qwen4 vocabulary slices (`[0, 98304)` and `[248000, 248320)`) with per-stream hysteresis widening back to full vocabulary on sustained outside tokens |
| `XPU_DF2_TP_TOPK` | Flash Next on XPU with a DFlash2 drafter at TP > 1: exactly `0` or `1`; default 0. `1` runs per-rank top-16 selection on each rank's vocabulary shard and merges `[nd, 16]` candidates on rank 0 instead of copying full-vocabulary logits over PCIe |
| `XPU_DF2_ASYNC` | Flash Next on XPU with a DFlash2 drafter: exactly `0` or `1`; default 0. `1` pipelines batched stream commit and DFlash2 draft proposals behind a single host synchronization with ping-pong TP events |
| `LFM3_FUSE` | Whole u32 fusion mask; default 7 |
| `TF_SLIDE_POCKET_KEY` | Exactly `auto`, `reply`, `subject` or `both`; default `auto` |
| `TF_SLIDE_FIT_GIB` | Whole native-size nonnegative GiB count; default 4 |
| `TF_SLIDE_TAKE_OUT_CHECK` | Exactly `0` or `1`, read once when the server starts with `--slide`; `1` takes every kept lesson out again to check that the facts before it come back as they were; default off |
| `TF_SLIDE_TAP_CHECK` | Exactly `0` or `1`; `1` checks a pass's tapped rows against a fresh run's; default off |
| `TF_SLIDE_TRACE` | `0`, `1`, `true` or `false`; `1` logs folded-memory routes, taught text and cues (raw text in logs); default off |
| `TF_SLIDE_LEGACY` | `0`, `1`, `true` or `false`; `1` serves `--slide` on Nemotron and Llama with the pocket learner instead of folded memory; default off |
| `TF_SLIDE_FAST_CUES` | `0`, `1`, `true` or `false`; `1` skips the model-written concept cues of a folded-memory lesson; default off |
| `TF_SLIDE_AUTO_ALL` | `0`, `1`, `true` or `false`; `1` lets automatic learning take every key's chat turns; by default only admin-scoped keys' (or every turn on a server without keys) |
| `TF_SLIDE_AUTO` | `0`, `1`, `true` or `false`; `0` turns off learning from chat turns under `--slide`; default on |
| `TF_SLIDE_POCKET_DUMP` | A directory path without control characters, used as given; each lesson's read rows are written there for offline study. Unset or blank writes none |
| `TF_SLIDE_FORGET_FAIL` | Whole u32 fact index, zero off; only checked in a slide-test-hooks build |
| `TF_DSV41_COPY_DRAFTER` | DeepSeek-V4.1 on CUDA: exactly `0` or `1`; enables the lookup planner (regardless of `TF_DSV41_LOOKUP_PLAN`) with continuation-ranked band matching, adaptive doubling (`8 -> 15`), and expected-yield gating; refused when `TF_DSV41_LOOKUP` is blank or off; default off |
| `TF_QWEN35_CPU_THREADS` | Whole count 1 through 255 of CPU worker threads beside the engine thread; unset: the logical CPUs less one. The three `TF_QWEN35_CPU_*` settings are checked only by the `zig build native-cpu` binary |
| `TF_QWEN35_CPU_WINDOWS` | `0` or `1`; `1` admits verify windows of up to 16 rows on the CPU engine once its exactness check passes |
| `TF_QWEN35_CPU_TRACE` | `0` or `1`; `1` prints each one-token draw's top two logits and their margin on stderr |
| `TF_CPU_AARCH64_SME2` | Strict `0` or `1`; unset/`0` preserves the existing Ling CPU projection selector without a capability probe. `1` admits only aarch64 Linux with OS HWCAP2 SME, SME2 and SME_F32F32; unsupported hosts refuse before GGUF opening. Simultaneous `TF_LING_AVX2=1` refuses. This selects an explicitly labelled contract scaffold using unchanged portable arithmetic, with no SME instructions or acceleration claim. F32 GGUF rows use the existing serial/persistent-worker interfaces; quantized rows stay unchanged. BF16 operator fixtures share the contract. macOS and other operating systems are not admitted |
| `TF_LING_AVX2` | Strict `0` or `1`; unset/`0` is off. Blank, whitespace and invalid text fail by name at Ling CPU GGUF setup, before file opening. Off selects the unchanged portable entry without an ISA probe; projection calls never read the flag. `1` requires x86_64 Linux, CPUID AVX2/FMA and OS XCR0 SSE+YMM state, otherwise setup warns and selects portable rows. Function target attributes admit AVX2/FMA even for a baseline binary. The four FMA chains reorder sums: this is approximate arithmetic, can change tokens, and has no model quality or speed qualification. The GGUF tool uses it for F32 dense rows; BF16 operators have host fixtures, while quantized dots retain their existing path |
| `TF_LING_SME2` | Exactly `0` or `1`, checked once at first Ling CPU row projection; default off. `1` on an aarch64 Linux host with FEAT_SME2 (probed through AT_HWCAP2) accumulates each dense row dot through four independent 8-lane accumulators instead of one, feeding the wider vector pipes; the reduction order differs from the default kernel's, so results are not bit-exact against the default path — the arm only exists when asked. On any other host `1` warns and rows keep the portable path |

The video-token reader has no fixed model-independent token ceiling. Its unsigned storage width is not a useful token budget.
The request geometry and model context decide whether a parsed budget fits; zero remains accepted as before.

u32 means 0 through 4294967295. Native-size counts use the platform's unsigned integer size.
Existing numeric spellings accepted by each reader, such as leading zeroes, remain valid.
Pressure, prefix-wait and restore-prefetch values retain trimming of spaces and tabs.
Prefix-wait and restore-prefetch still require the first remaining character to be a digit.
CUDA device/segments and the slide test hook retain their space trimming.
Other numeric readers do not gain whitespace aliases. Empty or whitespace-only text keeps its documented default unless a variable explicitly refuses blank text.
`TF_WO_SPLIT` and `TF_QWEN4_EXPERT_BLOCKS` refuse blank text.
`TF_GEMMA4_CHUNK_SOLO` is the exception to "as before": its old reader refused blank text, and now reads it as off.
The table checks only that it is a whole number; the lane core's `solo_chunk.parse` judges it against the family's grid.
`TENSORFOLD_CUDA_KERNELS` is an exception to the blank rule: the main CUDA open takes a blank value as a folder name and refuses it (it holds no `aot.json`), and the Qwen4 and Drama 3 opens refuse a value of only whitespace; Qwen3 reads a blank value as unset.
The two `TF_DRAMA_*` settings are another: their old reader refused text of only tabs or line breaks, and now reads it as unset.

An explicit `--device` or `--segments` wins over its environment value, even if the ignored value is malformed.
`--carveout` likewise enables the carveout regardless of its enable variable.
The carveout size is checked only when the carveout is enabled, and still rounds to framebuffer rows.
`TF_NO_TREES` retains precedence over `TF_DRAFT_NODES`.
Backend-specific settings are checked when that backend starts; slide settings require learning to be enabled.
The `TF_GLM_*` rows are checked when GLM's CUDA family opens, on every rank, so they never stop another family; on Metal `TF_GLM_STARTUP_WARMUP` is read and validated when GLM opens, and `TF_GLM_DRAFT_CONFIDENCE` and `TF_GLM_DFLASH_MAX_CTX` are read and validated when GLM loads `--drafter`.
Common server settings are checked before checkpoint resolution, including when no request would use them yet.
Direct family readers also refuse malformed values when called without the server.

## Pull behind a proxy

`tensorfold pull` reads the proxy variables the Hugging Face CLI reads: `HTTPS_PROXY` for https requests,
`HTTP_PROXY` for http ones and `ALL_PROXY` for either. The lower-case spelling wins when both are set, as in curl.
Every request goes through the proxy, including the storage host a hub redirect names; each hop takes the proxy for its own scheme.
`NO_PROXY` sends a host direct: `*`, an exact host, a domain suffix (`.example.org`, `*.example.org` or `example.org`)
or any of those with `:port`. Address ranges (CIDR) are not matched.
Only `http://` proxies are supported; pull opens a CONNECT tunnel through them, so the proxy must allow CONNECT to the hub's port.
Credentials in the proxy URL (`http://user:password@host:port`) are sent to the proxy only; messages show `http://host:port`.
Pull waits `TENSORFOLD_PULL_CONNECT_SECONDS` for each connection and `TENSORFOLD_PULL_STALL_SECONDS` for each next byte.
A stalled file resumes from its `.incomplete` bytes with a range request at most 3 times, then pull stops and names the proxy in use.
Windows uses the same proxy routes and timeout settings through native asynchronous sockets.

## Flash Next

Flash Next checks these 58 settings when its engine loads, before any device or checkpoint work: a malformed value
stops the start with the variable, the supplied text and the accepted forms.

| Variable | Accepted explicit value |
| --- | --- |
| `TF_FLASHNEXT_PDL` | Exactly `0` or `1`; default off. Native CUDA sm90+ launches guarded HC, GDN, attention, router and qmmf entries dependently. Routed expert plans and kernels keep their existing launches. CUDA assembly and full-model exactness gates are required before enabling |
| `TF_FLASHNEXT_HIP_TAIL_GRAPH` | Exactly `0` or `1`; default off. HIP tail graphs on one admitted stream and one rank, with the normal graph policy enabled. Keeps draw-result waits and protects staging reuse; device exactness and timing qualification remain required |
| `TF_FLASHNEXT_PROMPT_BF16` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_WINDOW_GRAPH` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_WINDOW_GRAPH_PARITY` | Exactly `0` or `1`; default off. For one stream, `1` keeps CUDA graphs for both sequence-state/draft-spare pointer orientations, avoiding recapture after whole-window accepts |
| `TF_FLASHNEXT_LANE_PARTS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_KEEP_INPASS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_FIRST_EARLY` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_GPU_TOPK` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_BATCH_GDN_WIDE` | Exactly `0` or `1`; default off. Metal batch segments of 8 or 16 rows use non-replay GDN when enabled |
| `TF_FLASHNEXT_GDN_FUSED` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_GDN_VSPLIT` | Exactly `0` or `1`; default off. On CUDA `qwen4_moe` single-rank prefill (`rows >= 64`), `1` runs bit-exact parallel-V recurrence `fn_gdn_chain_v8` (grid `32x8`, `gdn_tpr::tree<2>` order) with in-pass snapshot cut support |
| `TF_FLASHNEXT_HEAD_MXFP8` | Exactly `0` or `1`; default off. `1` asks for the BF16 lm_head re-coded to MXFP8 (E4M3 codes, one UE8M0 scale per 32 inputs) at load; it is a host contract only, so every Flash Next backend refuses `1` by name at start-up, before the checkpoint or a device opens. Unset and `0` keep today's BF16 head |
| `TF_FLASHNEXT_GDN_CHAIN_TPR` | Exactly `0` or `1`; default off: opt into the two-thread reduction for ordinary recurrence rows below 64 |
| `TF_FLASHNEXT_GDN_LANES` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_BATCH_HEADS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_SAMPLED_HEADS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_SHARED_SIDE` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_HEAD_SCREEN` | Exactly `0` or `1`; default off (unset is off; set blank or whitespace is refused). `1` builds a group-64 affine 4-bit shadow copy of an unsplit BF16 output head at load alongside per-column conservative FP32 Cauchy-Schwarz residual/rounding bounds. Dispatches only on the typed unmasked, unpenalized greedy token-only shared verify path (`[rows, 4]` fp32 argmax via `GreedyBestOut`, never writing shadow logits to any logit buffer); all sampled, top-k, masked, penalized, single-stream, `.last`, draft-head and host-logit paths keep exact BF16 projection |
| `TF_FLASHNEXT_ROUTED_PLAN` | Exactly `0` or `1`; default off. On one-rank CUDA, `1` leaves the shared-only item out of routed expert plans, preserving selection, accumulation order, rounding and output bytes |
| `TF_FLASHNEXT_HC_FUSE` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_READOUT_FUSED` | Exactly `0` or `1`; default on. `0` restores the five-launch read-out; Metal, HIP and an MLX affine read-out refuse an explicit `1` |
| `TF_FLASHNEXT_KEEP_LATE` | Exactly `0` or `1`; unset or blank leaves the choice to the loader |
| `TF_FLASHNEXT_PENALTIES` | Exactly `0` or `1`; default on. The CUDA lanes serve `presence_penalty` and `frequency_penalty` (OpenAI semantics over the reply's tokens, prompt tokens not counted); `0` advertises `penalties: false` and refuses a nonzero penalty, as before. Ranked (TP=2) serving never offers them |
| `TF_FLASHNEXT_LOOP_GRAPHS` | Exactly `0` or `1`; default on. With `--loop-adapter` at two passes or more, verify windows, shared windows and rollback replays run as CUDA graphs whose keys add the adapter's scratch and each extra pass's saved rows; `0` runs them eagerly with the same tokens |
| `TF_FLASHNEXT_LOOP_LATE` | Exactly `0` or `1`; default on. With `--loop-adapter` at two passes or more, each extra pass's DeltaNet slot keeps its own pending-row log under `TF_FLASHNEXT_KEEP_LATE`; `0` replays a partial keep instead. Pending rows run on one GPU only |
| `TF_FLASHNEXT_DECODE_GRAPH` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_GRAPH_TAIL` | Exactly `0` or `1`; default off. `1` queues a lone drafted window's rollback copies (the n-gram tail before the pass, its rows after) and, for an unmasked greedy draw or one whose sampling is unusable, the row best over its scores, inside that window's CUDA graph when one exists, using the same arguments in the same order; an ineligible window runs them eagerly in that order, so tokens keep their bits |
| `TF_FLASHNEXT_SPLIT_DENSE` | Exactly `0` or `1`; default on: two ranks split the BF16 dense projections |
| `TF_FLASHNEXT_SHARD_HEAD` | Exactly `0` or `1`; default off: each rank keeps its half of the output head |
| `TF_FLASHNEXT_FUSED_SPLIT` | Exactly `0` or `1`; default `1` on CUDA (0 disables). Runs CUDA split-K lane calls of 2,048 columns or more on the fused form, with the same bits; Metal and HIP refuse explicit `1` |
| `TF_FLASHNEXT_ATTN_LANES` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_WARM_AHEAD` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_WARM_ASYNC` | Exactly `0` or `1`; default `1` (on). When `TF_FLASHNEXT_WARM_AHEAD=1`, runs file hints on a scoped helper thread joined before each prompt chunk returns; set `0` to run hints synchronously |
| `TF_FLASHNEXT_TABLE_WARM` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_GATHER_EARLY` | Exactly `0` or `1`; default `1` (on). Gathers a shared pass's n-gram rows for every stream in one pool call, so the pass shares one distinct-row read and one set of parked readers; the rows, their order and every reply are the per-stream call's; set `0` to disable |
| `TF_FLASHNEXT_PROFILE` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_ROUND_PROFILE` | Exactly `0` or `1`; default off. `1` records the time of a pass's parts (input, attention, read-out, MoE, head) on the stream's clock and prints one line a pass and a totals line at release; the graph paths stand down so the marks land on real launches. With it off no event is created and the pass is byte-identical |
| `TF_FLASHNEXT_LANE_PRICES` | Exactly `0` or `1`; default off. `1` times Flash Next's verify windows, shared passes and one chained draft step at load (with an MTP head, one rank) and lets those prices choose draft depths and shared budgets; off, scheduling is the node-chance rule and nothing is timed |
| `TF_FLASHNEXT_VERIFY_HOST_LOGITS` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_PREFILL_MTP_LEAN` | Exactly `0` or `1`; default off on both the Flash Next and Qwen4-35B-A3B shapes until device equality and timing qualify a Qwen4-35B-A3B default. For eligible lane-free prompt-only MTP rounds, `1` keeps only the KV/indexer caches, skips unread proposal work and graph capture, and bounds each prompt piece by 3,072 rows and one quarter of the admitted scratch capacity; capacity permitting, pieces remain wider than the default 256 rows |
| `TF_FLASHNEXT_DRAFTS` | Whole draft count; default 6, then clamped to 1 through 15 |
| `TF_FLASHNEXT_DRAFTS_GREEDY` | Whole draft count; default 8, then clamped to 1 through 15 |
| `TF_FLASHNEXT_GREEDY_WIDE` | Whole round width; default 4 |
| `TF_FLASHNEXT_WINDOW_ROWS` | Whole row count; default the shared round's rows, capped by them |
| `TF_FLASHNEXT_WINDOW_CHECK` | Exactly `0` or `1`; default off. `1` measures, before the model serves, the widest verify window whose every row scores byte-equal to its one-token step, and widens a lone stream's copy window up to it, past the 32 rows served without it and at most the 48 rows a window's pending-row log holds; a check that cannot run, fails, or proves nothing past 32 rows leaves 32 |
| `TF_FLASHNEXT_READOUT_ROWS` | Whole row count; default 64; `0` never takes the tiles |
| `TF_FLASHNEXT_CHUNK` | Whole prompt rows a pass, 1 through 16384; default 3072 |
| `TF_FLASHNEXT_CHUNK_SOLO` | Whole prompt rows a pass with no stream decoding, from the chunk `TF_FLASHNEXT_CHUNK` resolves to through 16384; unset or blank is the larger of that chunk and 8192 on a server of one stream, and that chunk elsewhere |
| `TF_FLASHNEXT_FACT_ROWS` | Exactly `0`, `64` or `128`; default 64. `128` uses the opt-in 128-pair items; `0` never takes the tiles; any other value stops the start |
| `TF_FLASHNEXT_KV_PAGE_TEST` | Whole page size the kernels take: whole blocks of the indexer's ratio up to the window; unset or blank leaves the plain caches |
| `TF_FLASHNEXT_CONFIDENCE` | Finite number, negative values included; default -0.4, the chain's own stop |
| `TF_FLASHNEXT_PROMPT` | Exactly `rows` for the rows path; unset or blank keeps the plain path |
| `TF_FLASHNEXT_DRAFT_HEAD` | Exactly `bf16` or `affine4`; unset or blank is `affine4`, a bf16 language head's draft rows held as 4-bit affine groups of 32. `bf16` keeps the rows as stored. Drafts only, so replies are unchanged |
| `FZ_BATCH_MTP_CHAIN` | Exactly `0` or `1`; `1` chains a batch's MTP drafts; default 0 |
| `FZ_BATCH_MTP_SERIAL` | Exactly `0` or `1`; `1` gives each stream its own draft command buffers; default 0 |
| `FZ_VERIFY_OVERLAP` | Exactly `0` or `1`; `0` verifies on a serial encoder; default 1 |
| `FZ_SETTLE_SYNC` | Exactly `0` or `1`; set drops the cross-round fence; default unset |
| `TF_FLASHNEXT_PROMPT_EXPERT_TILE` | Exactly `0`, `1` or `2` (off, up, both up and down); default 0 |
| `TF_FLASHNEXT_LOAD_THREADS` | Whole load-thread count 1 through 32; default 8 |
| `TF_FLASHNEXT_TEMPERATURE` | Finite sampling temperature; default 1 |
| `TF_FLASHNEXT_TOP_P` | Finite nucleus probability; default 0.95 |
| `TF_FLASHNEXT_TOP_K` | Whole top-k count 0 through 4294967295; default 20 |
| `TF_FLASHNEXT_REPEAT` | Whole decode repeat count; default 1 |
| `TF_FLASHNEXT_SEED` | Whole unsigned 64-bit sampling seed; unset keeps sampling off |
| `TF_FLASHNEXT_PLE_IO` | Exactly `mmap` or `pread`; unset picks by platform |
| `TENSORFOLD_CHECKPOINT_SHA256` | 64 hex digits of the checkpoint digest; unset hashes the checkpoint |
| `TENSORFOLD_PREFILL_SHARE` | Finite share greater than 0 and at most 1 (the lane host takes 0.01 to 1); presence selects decode sharing |
| `TF_FLASHNEXT_MTP_WEIGHTS` | Exactly `checkpoint` or `mxfp8`; unset or blank is `checkpoint`, the MTP drafter's rows as the checkpoint stores them. `mxfp8` re-codes the drafter's BF16 linears to MXFP8 as they load, leaving its two fusion projections and its shared expert as stored, on CUDA only: on Metal, HIP or XPU, or where a drafter linear is stored as anything but BF16, it stops the start naming the setting |

An on-by-default switch keeps the same kernels and bits as off; only the launch count changes.
The two row counts and the two draft counts keep their existing clamps after parsing.
The two chunk settings keep their cross-setting rule in the family, which the table cannot state on its own: the family
checks a solo chunk reaches at least the chunk `TF_FLASHNEXT_CHUNK` resolves to, and its refusal names that setting and
the rows it must reach. An unset or blank solo chunk is the larger of that chunk and 8192 on a server of one stream
(`--parallel 1` on one rank), and that chunk elsewhere, where solo passes are off. An empty or whitespace-only value of
either setting takes the unset default above, like every other setting here.

## Inkling 2 Mini Metal EXL3

Inkling 2 Mini Metal EXL3 validates these 21 settings when the engine loads, before any device or checkpoint work:
a malformed value stops startup with the variable, the supplied text and the accepted forms.

| Name | Accepted values |
| --- | --- |
| `TF_EXL3_DISP` | 0 or 1 (1 logs EXL3 dispatch and barrier totals; default 0) |
| `TF_INK_AUTO_DRAFTER` | 0 or 1 (1 auto-loads a bundled Inkling 2 Mini drafter/ or dflash2/ DFlash2 sidecar when --drafter is omitted; default 1) |
| `TF_INK_DF2_CHANCES` | 0 or 1 (1 records DFlash2 draft token probabilities; default 0) |
| `TF_INK_DF2_CONF_LOG` | 0 or 1 (1 logs DFlash2 confidence; default 0) |
| `TF_INK_DF2_FLOOR` | a finite probability from 0 to 1 (DFlash2 verification floor; default 0.4 in fast profile) |
| `TF_INK_DF2_GUMBEL_ALPHA` | positive number <= 2 (Gumbel noise weight alpha for sampled Inkling 2 Mini DFlash2 drafting; default 0.85) |
| `TF_INK_DF2_GUMBEL_COUPLE` | 0 or 1 (1 couples Inkling 2 Mini DFlash2 drafts on sampled streams to target keyed Gumbel-Max noise; default 1) |
| `TF_INK_DF2_TREE` | 0 or 1 (1 enables fixed-budget calibrated best-first DFlash2 tree verify on Inkling 2 Mini; default 1 in fast profile, 0 in bare) |
| `TF_INK_DF2_TREE_BUDGET` | integer 2..16 (total verify rows for lone Inkling 2 Mini DFlash2 tree; default 8) |
| `TF_INK_DF2_TREE_SLOPE` | positive number <= 4 (initial logistic calibration slope for Inkling 2 Mini DFlash2 tree; default 0.85) |
| `TF_INK_DF2_VOCAB` | a path to a DFlash2 shortlist vocab table |
| `TF_INK_DRAFTER` | dspark or dflash2 (overrides drafter type auto-detection) |
| `TF_INK_DRAFT_CONF` | 0 or 1 (1 computes DSpark draft confidence; default 0) |
| `TF_INK_DRAFT_CONF_LOG` | 0 or 1 (1 logs DSpark draft confidence; default 0) |
| `TF_INK_DRAFT_FLOOR` | a finite probability from 0 to 1 (DSpark verification floor) |
| `TF_INK_DRAFT_MAX_LANES` | a whole lane count (0 drafts at every width; default 12 in fast profile, 0 in bare) |
| `TF_INK_FAST_PROFILE` | 0 or 1 (1 enables the proven Inkling 2 Mini Metal fast-path defaults when unset; set 0 to use bare defaults; default 1) |
| `TF_INK_PROMPT_ROWS` | 128, 512, 1024, 2048 or 4096 (Inkling 2 Mini Metal fast-profile prompt chunk rows; default from RAM: 4096 at 32 GB or more, 512 from 20 GB, else 128) |
| `TF_INK_SHARED_DRAFTS` | a whole draft cap per stream in a shared round (clamped to 1..7; default 7 in fast profile, 3 in bare) |
| `TF_INK_STAGE_MS` | 0 or 1 (1 splits pass stages into separate command buffers for stagems logging; default 0) |
| `TF_INK_STAGE_MS_PREFILL` | 0 or 1 (1 extends TF_INK_STAGE_MS per-stage GPU timing to prefill chunks past 16 rows; default 0) |
| `TF_INK_TAIL_HASH` | 0 or 1 (1 logs prefill tail hidden hash; default 0) |

## Existing lenient switches

These settings retain their existing boolean policies rather than gaining new aliases or refusals:

- `TF_GRAPH_CACHE`: exact `0` or case-insensitive `off` disables graphs; every other value leaves the family's settings unchanged.
  Inkling 2 Mini CUDA uses up to eight refreshing graphs for native decode and eligible chain verification rounds.
  Prompt forwards, TFQ3/TFQ5 experts and unsupported shapes keep direct launches. The graph refresh records each
  round's live arguments; capture/refresh refusal keeps the direct path. `0` provides the same-kernel eager A/B arm.
- Kolibri pages: exact `TENSORFOLD_KOLIBRI_KV_PAGES=0` disables requested pages; other text keeps the option unchanged.
- Dory pages: unset or exact `TENSORFOLD_DORY_KV_PAGES=0` uses windows; every other present value selects pages.
- Gemma 4 graph replay: exact `TENSORFOLD_GEMMA4_GRAPHS=0` runs CUDA decode forwards eagerly; unset, empty and every
  other value keeps graph replay.
- Spark2.5 graph replay: exact `TENSORFOLD_SPARK_GRAPHS=0` runs CUDA decode forwards eagerly; unset, empty and every
  other value keeps graph replay.
- Dory graph replay: exact `TENSORFOLD_DORY_GRAPHS=0` runs CUDA decode forwards eagerly; unset, empty and every other
  value keeps graph replay.
- `TF_SLIDE_EDIT`, `TF_SLIDE_PROBE` and `TF_SLIDE_ROUTED` select modes by presence, even empty or `0`; probe wins over edit.
- `TF_COOP_SPLIT` retains its first-character `0` disabling rule, `TF_NEMOTRON_TRACE` its first-character `1` trace rule,
  and `TF_SLIDE_FIT_REDUCE` its exact `tree` reduction selection. These developer switches keep their existing semantics.
- GLM: `GLM_EHPROJ_NAX` retains its first-character `0` disabling rule, `TF_GLM_DFLASH2_PROF` enables by presence,
  even empty or `0`, and `TF_KV_POISON` (also read by Nemotron) is on only for exact `1`.
- The existing tool-grammar, rows-sync, log-time, memory-pressure and XPU-MTP boolean policies are unchanged.
- `TENSORFOLD_HTTP_STRICT_INPUT_LIMITS`: exact `1` enables the server's strict input limits; unset and every other value leave them off.
- Flash Next keeps its lenient readers where they are: `TF_FLASHNEXT_TP` and `TF_FLASHNEXT_LOGITS` take a path,
  `TF_FLASHNEXT_OWNED` a list, and `TF_FLASHNEXT_DEPTH_LOG` and `TF_TP_TRACE`/`TF_TP_LOCAL`/`TF_TP_STATS` select by presence.
  In host-sync mode, `TF_TP_STATS` reports cumulative successful-handoff counts by kind every 4,096 cuts, with mean
  host microseconds for producer end/commit/completion, relay plus flush, peer acquire, and shared-event/consumer
  encoder creation, plus maximum total handoff time. GPU execution and scheduling are included in producer wall time;
  later layer encoding and final submission are outside those samples. Leave it unset for throughput measurements.
  The tool-only sampling settings of the MTP check and the `FZ_` developer switches are strict rows above.
The fabric/tp config helper keeps its runtime-name lookup instead of gaining a startup row: it carries the lenient switches above and transport names read only by tools, which no server would set.

The profile registry reports selected arithmetic/experimental overrides; it does not change their parsing or defaults.
See [profiles](profiles.md) for classes, scopes and grouped slide-learning names.
`capabilities --json` no longer advertises `TENSORFOLD_NO_UPDATE_CHECK` or `HF_HUB_OFFLINE`: the native binary reads neither.
The command-line `--no-update-check` remains an accepted no-op.


### NemoChonk runtime settings

Checked when a NemoChonk serve path opens, before checkpoint or GPU work. Values are exactly `0` or `1`; blank text
is invalid where the registry row does not admit it (same as other strict family tables).

| Setting | Accepted value | Default | Effect |
| --- | --- | --- | --- |
| `TF_NEMOCHONK_MTP` | Exactly `0` or `1` | `1` when Tree-MTP weights exist | Metal and CUDA: disable or keep multi-token prediction draft rounds. |
| `TF_NEMOCHONK_PRIVATE_EXPERTS` | Exactly `0` or `1` | `1` when host RAM ≥ 128 GiB | Metal only: keep routed experts in private host memory instead of sharing the global pool. |
| `TF_NEMOCHONK_GRAPHS` | Exactly `0` or `1` | `1` | CUDA only: capture replay graphs for steady decode; `0` forces eager launches. |
| `TF_NEMOCHONK_SHORTLIST` | Exactly `0` or `1` | `1` | CUDA only: use the 64K expert shortlist path; `0` keeps the full routed table. |
| `TF_NEMOCHONK_DFLASH2_SHORTLIST` | Exactly `0` or `1` | `1` | Metal only: `1` uses the exact BF16 ASCII_64K shortlist inside the DFlash2 drafter; `0` keeps the full routed table there. |
| `TF_NEMOCHONK_DFLASH2_LBF11_NAX` | Exactly `0` or `1` | `1` | Metal only: `1` uses bit-exact Metal 4 LBF11 NAX for 6..16-row DFlash2 projections; `0` keeps the legacy path. |
| `TF_NEMOCHONK_DFLASH2_TREE` | Exactly `0` or `1` | `1` | Metal only: `1` enables Tree-DFlash2 speculative drafting; `0` forces linear chain DFlash2. |
| `TF_NEMOCHONK_DFLASH2_RAW_TAP` | Exactly `0` or `1` | Auto from drafter config | Metal only: `1` forces un-normalized `wide_residual_readout` taps for DFlash2 drafters; `0` uses normalized taps. |

See [NemoChonk 95B recipe](recipes/nemochonk-95b.md) for architecture context; CUDA kernels landed in #10647.

### Qwen mapped-host KV capacity mode

`TF_QWEN_KV_HOST=1` opts the dense and MoE CUDA hybrids into mapped pinned-host KV pages (#2637).
It requires `TF_QWEN_KV_PAGES` and `TF_QWEN_KV_PAGES_ALL=1`, `--parallel 1`, and a discrete GPU.
State and verify runs remain on the device. Spill, disk snapshots and `TF_QWEN_KV_SHARE` are refused by name.
The default path, with the switch unset, retains its existing plan, allocations and execution.

| Setting | Accepted value | Default | Effect |
|---|---|---|---|
| `TF_QWEN_KV_HOST_GIB` | Positive whole GiB, at most 17179869183 | Unset or blank | Optional upper limit; below a whole KV window including lookahead is refused. Runs are not charged to this cap. |

This is a capacity tradeoff, not a speed claim: attention reads mapped host KV over the device interconnect.
Set `--prompt-cache-gib` explicitly to bound the separate host prompt cache.
Host-on inference equality and performance on a discrete GPU remain device checks, not host-test results.

The CUDA prefill trace selects the first Qwen CUDA request after setup until stream release, including its target prompt and trailing
DFlash2/MTP final-row prompt absorb after first-token sampling. Only prompt callbacks are traced. Use one request per process for cold comparisons. It records nested intervals,
not additive phase totals. Prompt chunks run eager on this path; capture/replay counters report actual driver calls.
The records use `sequence` and `parent` because completion can arrive out of order. A pending event is polled at
existing waits and callbacks. Teardown emits unresolved times as null and marks the record incomplete; it adds no wait.
A captured tap gather has no separate event time; its executed graph is timed by the enclosing absorb interval.
`layers_run` includes a partially executed final layer; `unread_last_layer` and its skipped output rows name that cut.
Restored-token/KV/recurrent flags report a successful restore path, not a byte hash of the resulting state.
Linux RSS and VmHWM are physical process observations, including trace overhead; VmHWM is a lifetime high-water mark.
CUDA and pinned peaks are owned-buffer counters since their existing last reset, not a sum with RSS or driver-private memory.
The trace does not reset these counters. Null physical fields and incomplete/event-unavailable rows cannot qualify a run.

### DeepSeek V4.1 runtime settings

These settings are checked when the DeepSeek family opens, before assets or GPU resources.
The parser treats unset or blank text as absent, except the stall timeout, draft-graph maximum/group, graph cache maximum/growth controls and session residency/staging controls, whose current readers refuse blank; graph bucket/rows use the reader-specific rules below.
Readers retain their own defaults and presence checks: blank `TF_DSV41_LOOKUP` disables lookup, and presence readers see the original text.
`TF_DSV41_BOOT_MEASURED` retains its legacy fallback to automatic selection for unrecognized text.
Paths keep each reader's original trimming; control characters are refused without printing the path.
Tool controls for decode-TP gates, KV checks and the session-slots CLI stay local to those tools.

| Setting | Accepted values |
| --- | --- |
| `TF_DSV41_AOT_TRACE` | a path without control characters |
| `TF_DSV41_GRAMMAR_TOKENIZER` | a path without control characters |
| `TF_DSV41_ACCEPT_LOG` | a path without control characters |
| `TF_DSV41_PHASES_OUT` | a path without control characters |
| `TF_DSV41_PREPARED` | a path without control characters |
| `TF_DSV41_PROFILE` | a path without control characters |
| `TF_DSV41_TRACE_TOKENS` | a path without control characters |
| `TF_DSV41_CALIB_DIR` | a path without control characters; checked at startup on Metal; unchecked on CUDA |
| `TF_DSV41_CALIB_FILE` | a path without control characters; checked at startup on Metal; unchecked on CUDA |
| `TF_DSV41_SESSION_DISK` | a path without control characters |
| `TF_DSV41_PF_DENSE_TABLE` | a path without control characters |
| `TF_TP_KERNEL_IMAGE` | a transport kernel image path without control characters |
| `TF_DSV41_BRANCHES` | 0 or off or serial or e4 or 1 or on or streams (case-insensitive) |
| `TF_DSV41_BRANCHES_ROWS` | a whole count 1..4096 (default 64) |
| `TF_DSV41_BRANCHES_PRIO` | main or side or equal |
| `TF_DSV41_DRAFT_GRAPHS` | 0 (host), 1 (device candidates and CUDA graphs), or device (eager device candidates); unset or blank: host |
| `TF_DSV41_DRAFT_GRAPHS_MAX` | a whole maximum draft graph count from 0 to 4294967295 (unset: 32; blank refused) |
| `TF_DSV41_GRAPH_FLOOR` | shed or hold (unset or blank: shed) |
| `TF_DSV41_DRAFT_CHAIN` | 0 or 1 (1 runs the draft chain on the device; unset or blank: host chain) |
| `TF_DSV41_DRAFT_OVERLAP` | 0 or 1 (1 overlaps device-started ingests with the window tail; unset or blank: serial) |
| `TF_DSV41_DRAFT_CAPTURE` | 0 or 1 (1 captures each new draft pass key; unset or blank: no captures) |
| `TF_DSV41_SAMP_BATCH` | 0 or 1 (1 batches keyed sampling segments; unset or blank: 0) |
| `TF_DSV41_DRAFT_BATCH_PROJ` | 0 (per slot), 1 (one batched projection), or check (batched plus per-slot comparison); unset or blank: 0 |
| `TF_DSV41_SLOT_DRAFT_GROUP` | a positive whole slot group no larger than the runtime group maximum (unset: that maximum; blank refused) |
| `TF_DSV41_ENGRAM_GATE` | 0 or 1 |
| `TF_DSV41_ENGRAM_GATE_ROWS` | a whole count 1..4294967295 (default 128) |
| `TF_DSV41_ENGRAM_GATE_TIMEOUT_S` | a finite number from 0 to 9223372036 (default 30) |
| `TF_DSV41_ENGRAM_WAIT_S` | a finite number from 0 to 18446744073 (default 300) |
| `TF_DSV41_GRAPHS_MAX` | a whole graph-cache maximum from 0 to 2147483647 (unset: 48; blank refused) |
| `TF_DSV41_GRAPH_BUCKET` | a whole count 1..4294967295 (default 2048); graph capture refuses blank and padded text, while draft pricing trims text and treats blank as unset |
| `TF_DSV41_GRAPH_BUCKET_GROW` | a finite graph bucket growth factor from 1 to 16 (unset: 1.25; blank refused) |
| `TF_DSV41_GRAPH_ROWS_MAX` | a whole count 0..18446744073709551615 (default 64); graph capture requires 1–64 and refuses blank and padded text, while draft pricing trims text, treats blank as unset and clamps to 1–64 |
| `TF_DSV41_LIN2` | 0 or off or 1 or on or lanes or linear (case-insensitive) |
| `TF_DSV41_LIN2_PF` | 0 or 1 |
| `TF_DSV41_LIN2_CLUSTER` | 0 or 1 |
| `TF_DSV41_LIN2_WK` | a whole count 4 / 8 (default both) |
| `TF_DSV41_L2PF` | 0 or off or none or false or 1 or on or true or bulk (case-insensitive) |
| `TF_DSV41_L2PF_ROWS` | a whole count 0..4294967295 (default 16) |
| `TF_DSV41_L2PF_MB` | any finite number (default emitter value) |
| `TF_DSV41_L2PF_CHUNK_KB` | any finite number (default emitter value) |
| `TF_DSV41_L2PF_PACE_GBPS` | any finite number (default emitter value) |
| `TF_DSV41_L2PF_PACE_CTAS` | any finite number (default emitter value) |
| `TF_DSV41_L2PF_DELAY_US` | any finite number (default emitter value) |
| `TF_DSV41_L2PF_SITES` | comma-separated x, o or f, three entries (case-insensitive) |
| `TF_DSV41_L2PF_PACE_SITES` | comma-separated x or f, two entries (case-insensitive) |
| `TF_DSV41_L2PF_AT` | one comma-separated before entry (any case) (case-insensitive) |
| `TF_DSV41_PROMPT_PROF` | 0 or 1 |
| `TF_DSV41_PHASES` | 0 (off), 1 (wall phases), or sync (synchronized phases); unset or blank: off |
| `TF_DSV41_PREPARED_WRITE` | 0 or 1 |
| `TF_DSV41_PREPARED_VERIFY` | 0 or 1 |
| `TF_DSV41_ROUND_GRAPH` | 0, 1 or split and gate separated by comma or space |
| `TF_DSV41_ROUND_GRAPH_HEAD` | a whole count 1..4294967295 (default existing head) |
| `TF_DSV41_SAMP_STATS` | split (statistics over every SM) or row (one CTA a row); unset or blank: split |
| `TF_DSV41_PIECES_FLOOR` | 0 or 1 |
| `TF_DSV41_SESSION_DISK_MIN` | a whole count 0..18446744073709551615 (default existing minimum) |
| `TF_DSV41_SESSION_RESIDENT` | a whole idle-chat residency count from 0 to 4294967295 (unset: unlimited; 0: none idle; blank refused) |
| `TF_DSV41_SESSION_RAM_MIB` | a whole count 0..18446744073709551615 (default existing budget) |
| `TF_DSV41_SESSION_STAGING_MIB` | a whole session staging MiB count from 0 to 4294967295 (unset: 128; blank refused) |
| `TF_DSV41_SESSION_DISK_GIB` | a finite number from 0 to 17179869183 (default existing budget) |
| `TF_DSV41_SESSION_RESIDENT_GIB` | a finite nonnegative idle-resident byte budget in GiB up to 17179869183 (unset: unlimited; 0: none idle; blank refused) |
| `TF_SESSIONS_DISK_URING` | 0 or 1 (0 keeps the sequential chunk preads; unset or blank: batched reads on one io_uring) |
| `TF_DSV41_ENGRAM_WARM` | 0 or 1 |
| `TF_DSV41_STALL_EXIT_S` | whole watchdog seconds from 0 to 18446744073 (unset: no stall watchdog; blank refused) |
| `TF_DSV41_GM_GU2` | 0 or 1 |
| `TF_DSV41_PF_4K` | 0 or 1 |
| `TF_DSV41_PF_4K_MEMORY_OK` | 0 or 1 |
| `TF_DSV41_PF_OVERLAP_SITE` | 0 or 1 |
| `TF_DSV41_PF_TBO` | 0 or 1 |
| `TF_DSV41_INDEX_BOUND` | 0 or 1 |
| `TF_DSV41_X3LD_EPI` | 0 or 1 |
| `TF_DSV41_PF_DENSE` | off or 0 or no or false or fused (case-insensitive) |
| `TF_DSV41_GM_V2` | 0 or 1 or split |
| `TF_DSV41_PF_DENSE_CFG` | configuration id 0-7, optionally followed by group 1-1024 (default 8) |
| `TF_DSV41_PF_OVERLAP` | a whole count 0..8 (default 0) |
| `TF_DSV41_MHC_SITE_ROWS` | a whole count 0 or 256..4096, a multiple of 16 (default 0) |
| `TF_DSV41_PF_TBO_GM_SMS` | a whole count 0 or 8..48 (default 0) |
| `TF_DSV41_STREAM_RB` | a whole count 0 / 1 / 2 / 4 (default 0) |
| `TF_DSV41_MHC_PFDEC` | a whole count 0..64 (default 0) |
| `TF_DSV41_PREFILL` | `full` (default, exact), `replay` (opt-in bounded 128-row decoder suffix replay on CUDA and Metal; replay is not exact and changes output tokens on prompts longer than the kept suffix; Metal refuses prompts shorter than the kept suffix), or `cone` (opt-in CUDA replay encoder passes then exact decoder suffix cone; matches `full` token-for-token) |
| `TF_DSV41_PROMPT_TAIL` | verify or prefill |
| `TF_DSV41_MHC_DEFER_AT` | 0 or off or exchange (case-insensitive) |
| `TF_DSV41_MHC_DEFER_AT_ROWS` | a whole count 0..64 (default 0) |
| `TF_DSV41_ATTN_SPLIT` | a whole count 0..18446744073709551615 (default 0) |
| `TF_DSV41_ATTN_ROPE` | 0 or 1 |
| `TF_DSV41_MHC_TAIL` | 0 or 1 |
| `TF_DSV41_MOE_BF16` | 0 or 1 |
| `TF_DSV41_PRUNE_KIT` | 0 or 1 |
| `TF_DSV41_RG_PRUNE` | 0 or 1 |
| `TF_DSV41_RMS_FOLD` | 0 or 1 |
| `TF_DSV41_CALIB` | cached or default or real or measure or zig (case-insensitive) |
| `TF_DSV41_CALIB_SHAPE` | raw or fit (case-insensitive) |
| `TF_DSV41_CALIB_STAT` | median or min (case-insensitive) |
| `TF_DSV41_CALIB_REPS` | a whole count 1..50 (default 5) |
| `TF_DSV41_CALIB_WARM` | a whole count 0..20 (default 3 raw / 2 fit) |
| `TF_DSV41_CALIB_RECHECK` | a whole count 0..8 (default 4 raw / 2 fit) |
| `TF_DSV41_CALIB_CYCLE` | a whole count 0..8 (default 4 raw / 0 fit) |
| `TF_DSV41_CALIB_DEEP_REPS` | a whole count 1..50 (default 5 raw / 3 fit) |
| `TF_DSV41_CODE_ACCEPT` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_DRAFT_SKIP` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_FORESPARK` | Exactly `0` or `1`; unset: `0`. Blank, whitespace, padded values and word aliases are refused. At `1`, bucket-aware throughput budgeting applies only to all-DSpark joint rounds. Its zero-floor relaxation requires draft skipping and a known first token. This branch replaces mode-2 fairness weighting; mixed rounds retain baseline floors, fairness and expansion, and single/static/joint-0 paths stay unchanged |
| `TF_DSV41_SAMPLED_CAL` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_DRAFT_TEMP_SCALE` | a finite draft temperature scale of at least 0 (1 = unchanged, 0 = greedy draft) |
| `TF_DSV41_DRAFT_TEMP_ADAPT` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_HYBRID_SPARK` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_HYBRID_MAX_ROWS` | a whole count 16..64 (default 32 when enabled, 16 when off) |
| `TF_DSV41_C1_CONCAVE_COPY` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_COPY_LOGISTIC` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_HYBRID_CONTAINS` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_SPEC_DRAFT` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_SPEC_NUCLEUS` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_DEPTH` | cost or static (case-insensitive) |
| `TF_DSV41_DRAFT_DEPTH` | 0..15; enabled Hybrid Spark: 0..max_rows-1 (up to 63) |
| `TF_DSV41_DEPTH_JOINT` | 0 or off or false or 1 or on or true or 2 (case-insensitive) |
| `TF_DSV41_DEPTH_FAIR` | a finite number from 0 to 4 (default existing fair term) |
| `TF_DSV41_DEPTH_HOST_MS` | a finite number from 0 to 100 (default existing host term) |
| `TF_DSV41_DRAFT_PLAIN_STREAMS` | a whole count 0..16 (default 0) |
| `TF_DSV41_LOOKUP_MIN` | a whole count 1..64 (default 4) |
| `TF_DSV41_MAX_ROWS` | a whole count 2..16 (default 16) |
| `TF_DSV41_TREE` | a whole count 0 / 2 / 3 / 4 (default 0) |
| `TF_DSV41_TREE_DUP_MS` | a finite number from 0 (default 0.4) |
| `TF_DSV41_TREE_ROWS` | a whole count 1..15 (default 4) |
| `TF_DSV41_TREE_PC` | 0 or off or false |
| `TF_DSV41_POST_BOOT_GIB` | a finite number from 0 (default existing budget) |
| `TF_DSV41_BOOT_GROWTH_GIB` | a finite number from 0 (default existing budget) |
| `TF_DSV41_SERVE_DIP_GIB` | a finite number from 0 (default existing budget) |
| `TF_DSV41_BOOT_MEASURED` | auto or 1 or on or yes or true or 0 or off or no or false (case-insensitive) |
| `TF_DSV41_KV_SPLIT_COMPACT` | 0 or off or no or false or 1 or on or yes or true or force (case-insensitive) |
| `TF_DSV41_PREFILL_CHUNK` | a whole count 32..4096, a multiple of 16 (default automatic) |
| `TF_DSV41_FRONT_STAGE` | 0 or 1; `1` opens a CUDA DeepSeek-V4.1 TP rank as a headless front stage (layers 0..31, no LM head or DSpark) for disaggregated 3-node serving |
| `TF_DSV41_FRONT_ONCE` | 0 or 1; `1` stops `tf-dsv41 front-serve` after one client disconnect or connect timeout instead of re-entering the accept loop |
| `TF_DSV41_FRONT_TIMING` | 0 or 1; `1` logs per-RPC front-stage prefill and window timings on stderr |
| `TF_DSV41_3NODE_TIMING` | 0 or 1; `1` logs per-round front RDMA and Metal tail GPU timings on stderr |
| `TF_DSV41_STAGE_PEER` | a whole fabric peer rank from 0 to 4294967295 overriding the default peer selected from the MCDMA stage link descriptor JSON |
| `TF_DSV41_STAGE_LINK` | a path without control characters to the MCDMA stage link descriptor JSON; enables 3-node disaggregated Metal tail mode (layers 32..39 + LM head + DSpark) |

`TF_DSV41_GRAPH_ROWS_MAX` keeps both readers: graph capture requires 1–64, while draft pricing clamps to its window.
`TF_DSV41_PF_4K=1` still requires `TF_DSV41_PF_4K_MEMORY_OK=1`; configured prompt rows must then equal 4096.
Without PF_4K, prompt chunks and rows use multiples of 16 in 32–2048; the lower configured size wins.
L2 prefetch numeric overrides must match the active emitter; its site lists keep their original fixed entry counts.
Accept logging and prompt profiling retain presence semantics: a present `0` still enables the marker.


## Paged prompt states on disk

`TF_KV_PAGE_DISK=1` on every rank opts GLM CUDA into a per-page disk tier when `TF_KV_SHARE=n`
and `--prompt-cache-disk DIR` are enabled. It is off by default pending device replay.
The tier saves each rank's exact KV pages and recurrence state. It reads queued
requests ahead, extends the available prefix, and recomputes any cut with a missing
or invalid file. Checkpoint content, serving code, kernels, device and driver,
arithmetic settings, chunk schedule and exact optional cache salt separate files.

File writes run on a background thread. Disk cap, daily-write cap and free-space
floor use the existing learned-cache budgets. Incomplete staging yields to request
memory pressure. The prompt-cache log counts restored cuts and misses from missing
pages, key mismatch, budget, corrupt files and I/O errors. Host KV pages remain
unsupported by this opt-in. The whole-state disk image path and other families'
existing disk caches retain their own rules. Like the paged backend cache itself,
this tier is outside the shared cache-flush endpoint; that endpoint returns 501. Stop serving before removing this tier's files.

### GLM-Flash index nonfinite scores

`TF_GLM_INDEX_NAN=1` preserves a NaN index dot in both CUDA score implementations.
The default (`0` or unset) retains the existing `fmaxf(x, 0)` arithmetic and kernel symbols.
Finite scores keep their operation order. The opt-in intentionally changes nonfinite results.


## EXL3 split-K on Metal

`TF_EXL3_ROW_SPLIT_K` defaults to `16` for the DeepSeek server; `0` and `1` retain the literal legacy row/gate-up library sources and acquire no walk library, walk pipeline or split-partials buffer. The optional walk source is separate from those default libraries. Selected split counts above one request it only after the existing split/reduce pipelines are available; optional library or pipeline failure retains the existing fallback.

The walk is eligible per projection call: one unrouted, unindexed row, N divisible by 16, split count 2–32, and a selected pipeline supporting at least `32 * split_count` threads. Aligned mul1 widths 4/6/8/10/12 halves may use the lean kernel; otherwise the general walk is considered. Missing or insufficient walk capacity retains two-pass split/reduce when its partials buffer and column capacity fit, then the default row path otherwise. A one-row prompt tail can meet the same predicate; this is not a request-level decode-only switch.

The DeepSeek loader keeps the existing selected split-partials allocation for the two-pass fallback. With the setting at `0` or `1`, the loader's library and pipeline inventory matches the single-pass row path's. All resources remain owned by the existing projection/lane lifetime.

The one-pass and two-pass algorithms do not have universally identical arithmetic: the walk balances K blocks with floor boundaries, the two-pass arm uses ceil-sized chunks, and their local reductions differ. The retained source claims require exact byte tests on each qualified cell; the default does not waive equality. The paired fixture covers general/mcg and lean/mul1 kernels at 7 (uneven), 16 and 24 slices, BF16 and FP32 final output, and every raw FP32 sum. It requires an observed walk dispatch, observed split/reduce fallback and a rejected changed-store control in each cell. Insufficient-thread fallback is a separate case and cannot pass as a walk cell. The boundary matrix captures the literal split-disabled baseline before checking all counts.

New host-only fixtures and source checks do not qualify device arithmetic, served tokens or speed. Qualification requires the named M3 Ultra and M5 Ultra device cells, exact sums/final bytes and token IDs, concurrent/solo and fresh/resumed equality, cached-token counts, and mirrored per-workload timings. Keep the existing external-drafter refusal for this EXL3 setup. No universal bit-equality or speed claim is made for unmeasured shapes, devices or settings.

### Shared Gemma text snapshot capacity

`TENSORFOLD_GEMMA_CACHE_POOL` is off when unset, empty or whitespace-only. A nonempty value selects an initialized
absolute directory on a local filesystem supporting process file locks. See [cache-pool.md](cache-pool.md) for setup.
Each participating Gemma Metal text server retains its own disk store, checkpoint/variant identity and prompt state.
The common files hold local capacity credits only; no weights, KV payloads or state cross the pool or a machine boundary.

Startup refuses a relative/unavailable path, malformed or incomplete layout, symlink/nonregular/hard-linked pool file,
a local snapshot ceiling below the minimum, unavailable minimum credits, disabled conversation store or spill mode.
Files open with independent no-follow and nonblocking flags, then descriptor validation; errors close acquired handles.
Stop all participants before replacing the directory or layout. Keep its parent private to one trusted operator.

Only an idle eligible host sheds a snapshot with complete matching backing and no borrowers, spill pins, pending writes,
reservation or confidential/keep-other guard. It drops that snapshot before returning its credits. Exit releases locks.
The budget covers accounted prompt snapshots only, excluding weights, live KV, scratch, staging, disk and total RSS.
Vision, drafter and assistant restrictions of the text restart adapter remain. This adds no permission to admit media.

## Metal weight-only opt-in kernels (`TF_WO_*`)

Seven settings choose extra Metal kernels for weight-only projections. Each is exactly `0` or `1`. A blank value or any
other text is refused by name when the projection kernels load. All seven are read once, before the projection library
is compiled, and stay fixed for the life of the loaded kernels.

| Setting | Default | Acts when |
| --- | --- | --- |
| `TF_WO_BF16_FAST` | `0` | Parent for BF16 projections. |
| `TF_WO_BF16_TILED` | `1` | Only with `TF_WO_BF16_FAST=1`. `0` keeps one row a threadgroup. |
| `TF_WO_BF16_SG` | `0` | Only with `TF_WO_BF16_FAST=1`. Can change tokens. |
| `TF_WO_MLX8_FAST` | `0` | Parent for 8-bit and 4-bit affine projections (mlx8 and mlx4). |
| `TF_WO_MLX8_TILED` | `1` | Only with `TF_WO_MLX8_FAST=1`. `0` keeps one row a threadgroup. |
| `TF_WO_MLX8_SG` | `0` | Only with `TF_WO_MLX8_FAST=1`. Can change tokens. |
| `TF_WO_MLX8_SG64` | `0` | Only with `TF_WO_MLX8_FAST=1` and `TF_WO_MLX8_SG=1`. Can change tokens. |

The MLX8-named settings also select the mlx4 kernels.

**Default path.** With both FAST parents unset or `0`, the projection library is compiled from main's four sources and
no `TF_WO_*` pipeline is created. A child setting without its parent changes nothing. A set parent appends
`weight_only_gemv.metal`, `weight_only_sg.metal`, `weight_only_gemv4.metal` and `weight_only_sg4.metal`, and creates
only the pipelines its settings can select: `TILED=0` skips the 4-row kernels, SG off skips the SG kernels and
`SG64` off skips the 64-row kernels. A missing pipeline, or one that allows too few threads, is not an error.

**Which projections.** A production projection with group 64 and K a multiple of 64; BF16 needs 2-byte-aligned weights,
affine needs BF16 scales and biases at 2-byte-aligned offsets. Other routes come first. Qwen4 selects EXL3, then
eligible Metal 4 BF16, then Q8 before the shared projection. `TF_QWEN4_FAST_PROJ=1` sends every non-F16 projection to
its own kernels before any `TF_WO_*` kernel is considered. The fused head argmax (`TF_QWEN4_FUSED_ARGMAX`) is separate.

**Order.** Each step is taken only if its pipeline exists; otherwise the next one is tried.

- BF16: SG at 16 rows or more (32-row tiles from 32 rows, else 16-row tiles); then, for K from 1024 to 16384 and N at
  most 512, deep-K 4-row tiles (TILED, more than one row, N at least 64) or deep-K one row a threadgroup; then wide
  4-row tiles (TILED, more than one row); then wide one row a threadgroup; then the maintained
  `tf_weight_only_projection`.
- Affine: deep-K for one row with K from 1024 to 16384 and N at most 512; then SG at 16 rows or more (64-row tiles
  from 64 rows with `SG64`, 32-row tiles from 32 rows, else 16-row tiles); then wide 4-row tiles (TILED, more than one
  row); then wide one row a threadgroup; then `tf_weight_only_projection`.

**Exactness.** The FAST and TILED kernels keep the maintained kernel's per-lane FP32 FMA order, shuffle tree and
group-sum order in source. They are exact candidates. Byte equality on M3 Ultra and M5 Ultra is still to be run.
The SG kernels are not exact. They convert BF16 activations, BF16 weights and dequantized affine weights to half before
the `simdgroup_matrix` multiply, with FP32 accumulators. Half narrows the range: values above 65504 in magnitude become
infinite, and values below 2^-14 lose precision or flush to zero below 2^-24. Dequantized affine weights are rounded to
half's 10-bit mantissa. The additions also run in another order. The SG settings have no quality receipt yet and are
not qualified for serving.

## Diffusion image serving (CUDA)

- `TF_IDEOGRAM46_PRECISION`: Ideogram 4.6 dev DiT precision (`bf16` default, or Blackwell `sm_120+` quantized modes `nvfp4-sel`, `nvfp4-hybrid`, `nvfp4`).
- `TF_QWEN_IMAGE_PRECISION`: Qwen-Image-2.1 DiT precision (`bf16` default, or Blackwell `sm_120+` quantized modes `nvfp4-sel`, `nvfp4-hybrid`, `nvfp4`).
- `TF_QWEN_IMAGE_LORA`: Optional safetensors LoRA file path merged into Qwen-Image-2.1 DiT weights at startup.
- `TF_QWEN_IMAGE_LORA_SCALE`: Finite signed LoRA merge scale for `TF_QWEN_IMAGE_LORA` (default `1.0`).
