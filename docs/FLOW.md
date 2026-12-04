Here is a walkthrough of miniserve, following the life of the process and then the life of a single request. The core idea to hold onto throughout: **every engine step runs one flat, unpadded stream of tokens through the model, where each request contributes however many tokens it currently owes, and all K/V lives in fixed-size pages that requests point to through a page table.** Prefill, chunked prefill, decode and speculative verification are not separate code paths; they are the same operation with different token counts.

Written against the package layout (`miniserve/`), not the original single-file `serve.py`. Where a name moved, this document uses the current one.

## 1. The three layers

The code is organised as three layers that communicate through narrow interfaces:

1. **HTTP layer** (`api/app.py`, `api/routers/`, `AsyncEngine`): FastAPI on the asyncio event loop. Validates requests, tokenizes, streams results. Never touches the GPU.
2. **Engine layer** (`engine/engine.py`, `core/scheduler.py`, `core/kv_cache.py`, `Detokenizer`, `engine/reasoning.py`): a synchronous loop on a dedicated thread. Decides who runs each step and how many tokens, manages page ownership, turns sampled ids into text. Pure bookkeeping, apart from calling the runner.
3. **GPU runtime** (`runner/model_runner.py`, `model/transformer.py`, `attention/`, `model/sampling.py`): turns the scheduler's decisions into tensors, runs the forward pass, samples.

The engine layer only ever manipulates integers (token ids, block ids, counters). The runtime only ever sees a list of `ScheduledRequest(req, num_computed, num_new, num_draft, draft_ids)`.

There is a fourth thing that is deliberately *not* a layer: `api/gateway.py` (section 15) is a separate process in front of the server, and `tui.py` is a separate process in front of that. Neither imports the engine.

## 2. Startup

`cli.py` parses arguments into an `EngineConfig`, and `__post_init__` resolves the hardware-dependent choices:

- **device** through `platform.resolve_device`: mps, then cuda, then cpu.
- **dtype** from the checkpoint when it ships fp16 or bf16, otherwise bf16 on cuda and fp16 elsewhere; fp32 on cpu.
- **attention backend**: `sdpa` on anything but cpu, which keeps the `torch` reference because it is easier to debug. `flash_attn` warns and falls back to `sdpa` (there is no FlashAttention build here); `metal` is rejected off MPS.
- **CUDA graphs** are forced off whenever the device is not cuda, and off on the `torch` backend whose Python loop cannot be captured.
- **EAGLE** (`--eagle-model`) disables prefix caching and CUDA graphs, and checks the draft length against the step budget.
- `max_num_batched_tokens` must be at least `max_num_seqs`, since every running request needs at least one token per step.

`Engine.__init__` then builds everything in this order:

**Tokenizer and stop ids.** Stop ids are the tokenizer's EOS plus whatever `generation_config.json` lists, since chat models often have several end-of-turn tokens. The same pass looks for single-token `<think>` / `</think>` markers, which is what makes `max_thinking_tokens` available (section 12).

**Model loading (`model/loader.py`).** Downloads only `*.json`, `*.safetensors`, and tokenizer files. Builds the `Model` directly on the device with the target dtype as the default (so parameters are allocated once in fp16/bf16, not created in fp32 and converted), then opens each safetensors shard and copies tensors into matching parameters, fusing qkv and gate/up and stripping the `model.` prefix HF checkpoints use. With `--quantization int8`, each tensor is quantized as it is read into a `QLinear` (int8 weights, one fp16 scale per output channel, `aten::_weight_int8pack_mm` at runtime), so an 8B checkpoint never holds its fp16 weights in memory. With `--compile`, the per-layer norm + rotary chains are handed to `torch.compile`; that is kernel fusion, not graph replay (see [MPS.md](MPS.md) §4). The model precomputes RoPE `cos` and `sin` tables for every absolute position up to `max_model_len`, so at runtime rotary embedding is a table lookup indexed by position.

**The drafter**, if `--eagle-model` is set: a single-layer EAGLE-3 head, validated against the target's hidden size, vocabulary and head dim (section 13).

**Persistent buffers.** The runner allocates fixed device buffers for `input_ids`, `positions`, `slot_mapping`, `query_start_loc`, `cu_seqlens_k`, and `block_table`, sized for the largest step, plus numpy host buffers that `_prepare` fills with slice assignments. Every step copies into these same buffers rather than allocating new tensors — a requirement for CUDA graphs (section 10), and a measurable win without them.

**KV cache sizing (`allocate_kv_cache`).** This is a profiling run:

1. Bind a `None` forward context and run a forward over `max_num_batched_tokens` dummy tokens, plus logits and softmax for a full decode batch. With no metadata, `Attention.forward` skips the cache entirely, so the run only measures weights plus activations.
2. Read the high-water mark: `max_memory_allocated()` plus `mem_get_info()` on CUDA; `torch.mps.driver_allocated_memory()` against `recommended_max_memory()` on MPS, where the driver allocation never shrinks and so acts as a peak counter.
3. `budget = total * gpu_memory_utilization - other - peak`.
4. Bytes per page = `2 (K,V) * layers * block_size * Hkv * D * element_size`, plus one extra layer's worth when a drafter is loaded.
5. `num_blocks = min(budget // bytes_per_block, max_num_seqs * max_blocks_per_seq + 1)`. The cap avoids allocating more pages than could ever be used; the `+1` is page 0. Fewer than two blocks is a startup error that names the knobs to turn.

Each layer gets one tensor shaped `[2, num_blocks, block_size, Hkv, D]`. Every layer uses the same page ids, so one block table per request serves all layers.

One consequence worth knowing: because the profiling pass skips attention, any temporary memory attention itself allocates (notably the per-request gather) is not included in the peak.

**CUDA graph capture** (section 10), then the `KVCacheManager` with `num_blocks`, then the `Scheduler`.

Finally `serve` wraps the engine in `AsyncEngine`, which the FastAPI lifespan starts, and hands the app to uvicorn.

## 3. A request arrives

For `/v1/chat/completions`:

1. Message content given as a list of parts is flattened to text (image parts are dropped; this is a text-only server).
2. `n != 1` is a 400, and so is `max_thinking_tokens` on a model with no thinking markers.
3. `apply_chat_template(..., add_generation_prompt=True)` renders the conversation into the exact string format the model was trained on, ending with the assistant turn header.
4. The router tokenizes **on the event loop**, not the engine thread, for two reasons: it needs the prompt length to compute the default `max_tokens`, and a prompt that is too long must be rejected here with a 400 (`code="context_length_exceeded"`). If it reached the engine thread it would raise there and kill it, hanging every later request.
5. `build_sampling_params()` builds `SamplingParams`. Missing fields fall back to the model's shipped `generation_config.json` defaults (for Qwen3, temperature 0.6, top-p 0.95, top-k 20), matching vLLM. `max_tokens` defaults to the remaining context window. `max_thinking_tokens` and `trace` ride along here too.
6. `AsyncEngine.generate()` creates a per-request `asyncio.Queue`, registers `(event_loop, queue)` in `self.streams` under a fresh request id, and puts `("add", rid, (prompt_ids, params))` into the thread-safe `inbox`. It then awaits its queue and yields each `Output` as it arrives.

If the client disconnects mid-stream, the generator's `finally` block runs with `finished == False` and sends `("abort", rid, None)`, which makes the engine free the request's pages and count the finish as `reason="abort"`.

## 4. The engine thread loop

`AsyncEngine._loop` runs forever:

1. If the engine has no work, block on `inbox.get()` so the thread sleeps instead of spinning.
2. Drain every message currently in the inbox without blocking: `add` calls `engine.add_request`, `abort` calls `engine.abort`.
3. Call `engine.step()` once.
4. For each `Output`, look up its stream and push it with `loop.call_soon_threadsafe(q.put_nowait, o)`. This is the thread boundary: asyncio queues are not thread-safe, so the engine thread schedules the put onto the event loop instead of calling it directly.

An exception inside a step is delivered to the affected request as an error `Output` rather than killing the thread.

`add_request` creates a `Request`, a `Detokenizer`, optionally a `Reasoning` state machine and a trace buffer, and appends the request to the scheduler's `waiting` deque.

## 5. The `Request` and its central invariant

The fields that matter:

- `token_ids`: prompt plus everything generated so far; `output_ids` is the generated tail.
- `num_computed_tokens`: how many of those tokens already have K/V written in the cache.
- `block_ids`: the page table, logical block i maps to physical page `block_ids[i]`.
- `block_hashes`: one hash per full block, for prefix caching.
- `arrival`, `first_scheduled`, `first_token`, `last_token`: `perf_counter` stamps that feed the histograms ([MONITORING.md](MONITORING.md) §3).
- `eagle_feature`: the drafter's carried hidden state, dropped on preemption.

The amount of work a request owes is simply `num_tokens - num_computed_tokens`:

- A fresh 1000-token prompt owes 1000.
- After a 512-token chunk, it owes 488.
- After the prompt completes and one token is sampled and appended, `num_tokens` grows by 1, so it owes exactly 1. That is decode.

This is why there is no separate decode path in the scheduler.

## 6. The scheduler: who runs, and how many tokens

`schedule()` has a single token budget, `max_num_batched_tokens`, shared by prefill chunks, decode tokens and draft tokens. This is what bounds the latency impact of long prompts: a 10,000-token prompt can only consume one budget's worth per step, so running decodes are never stalled for more than one step.

**Phase 1, running requests, oldest first.** For each running request, `n = min(owed, budget)`, then `kv.reserve(req, n, [])` reserves pages. If the reservation fails, the scheduler **preempts the newest running request**: frees its pages, resets its `num_computed_tokens` to 0, drops its `eagle_feature`, and pushes it to the front of `waiting`. It retries until the reservation succeeds or the request has preempted itself. Evicting from the newest end guarantees a request is never evicted to make room for one younger than itself, so older requests make progress. A preempted request is recomputed from scratch later, but its full blocks usually come back from the prefix cache, so recomputation is mostly a cache hit.

A decoding request with a drafter attached then asks for draft tokens too: `num_draft` is clamped by the remaining budget (leaving one token for every request behind it), by `max_tokens`, by `max_model_len`, by the pool size, and finally by trying smaller reservations until one fits. Speculation never preempts anyone.

**Phase 2, waiting requests, FIFO.** Skipped entirely if anything was preempted this step (the cache is already oversubscribed). Otherwise, while there is budget and a free sequence slot:

1. `find_cached_prefix(req)` returns the pages holding the longest cached prefix.
2. `n = min(num_tokens - cached_tokens, budget)`.
3. `reserve(req, n, cached)` attaches the cached pages and reserves new ones. If it fails, admission stops. Note it is `break`, not `continue`: the head of the queue blocks everything behind it, even a short request that would fit. That is strict FIFO with head-of-line blocking, chosen for fairness and simplicity.
4. On success, `num_computed_tokens = cached_tokens`, `first_scheduled` is stamped once (never on re-admission, which would hide the real queue time), and the request moves to `running`.

**Phase 3, emit the batch.** For each running request with a plan, create `ScheduledRequest` capturing the *current* `num_computed_tokens`, then advance `num_computed_tokens += num_new` **before the model runs**. The runner needs the old value for positions and slots; the advance is optimistic.

A worked example with budget 2048 and block size 256: A and B are decoding, C is a new 3000-token prompt whose first 256 tokens are a cached system prompt.

| Request | Owed | Cached | Scheduled this step | Next step owes |
|---|---|---|---|---|
| A | 1 | | 1 | 1 (after sampling) |
| B | 1 | | 1 | 1 (after sampling) |
| C | 3000 | 256 | min(2744, 2046) = 2046 | 698 |

C's chunk does not reach the end of its prompt, so no logits are computed for it at all this step (section 9).

## 7. The KV cache manager

This class only manages integers; it never touches GPU memory.

**Paging.** Token i of a request lives at logical block `i // B`, offset `i % B`, physical page `block_ids[i // B]`, and flat slot `page * B + offset`. Pages need not be contiguous, so memory never fragments and a request only holds pages it actually uses. Page 0 is a reserved null page that padding writes into and that is always masked out.

**Reference counts and the free list.** `ref_cnt[b]` counts how many active requests use page b. The free list is an `OrderedDict` used as an LRU queue: allocation pops from the front, freeing appends to the back. Both are O(1), including removing a page from the middle when a cached page is reclaimed.

**Prefix hashing.** Each full block's hash is `hash((parent_hash, tokens_in_block))`. Chaining the parent matters because K/V depends on everything before it: the same four tokens after different prefixes produce different K/V, so they must not match. Only full blocks are hashed; a partially filled tail block is never shared. `update_hashes` only hashes blocks that are newly full, so hashing is incremental rather than per-step.

**`find_cached_prefix`** walks the request's block hashes left to right and stops at the first miss, because a hit after a miss would have been computed against a different prefix. It caps hits at `(num_tokens - 1) // B` blocks so at least one token always runs. The cache stores K/V, not hidden states or logits, so a request whose entire prompt hit the cache would have nothing to feed the model and no logits to sample its first token from.

**`reserve`** computes:

```
total = num_computed + len(cached) * B + num_new
need  = ceil(total / B) - len(block_ids) - len(cached)
reclaim = cached pages with ref_cnt == 0   (they sit on the free list)
```

and fails without mutating anything if `need + reclaim > num_free`. `need` can be 0 during decode, when the new token fits in the existing tail page. When popping a fresh page off the free list, any stale hash on it is removed from `hash_to_block`; this is eviction, and that old prefix is lost.

**`register_full_blocks`** hashes and publishes any block that is now full. Publishing is deliberately *separate* from reserving: the engine calls it after the step, with the token count that was actually accepted, so a block filled by rejected draft tokens is never published as a reusable prefix. (`allocate()` still does both in one call, for the demo and the tests.) **`trim`** is the other half: it hands back the trailing pages a rejected draft no longer needs.

Registration during a step is still same-step correct: in every layer, the K/V write for all tokens in the step (`index_copy_`) happens before attention in that layer, so a second request that hits a page written this step reads it after it is written, at the same absolute positions.

**`free_request`** decrements ref counts in *reverse* block order, so a finished request's tail pages land on the free list before its head pages, and are therefore evicted first. Head pages (system prompts, shared instructions) are the ones most likely to be reused, so they survive longest. Hashes stay in `hash_to_block` until the page is actually reused.

## 8. Packing the batch (`ModelRunner._prepare`)

The scheduler's list becomes one flat stream. With block size 16: A is decoding at position 37 with pages `[7, 3, 12]`, B is a new 5-token prompt with page `[5]`:

```
input_ids       [a37, b0, b1, b2, b3, b4]
positions       [37,  0,  1,  2,  3,  4]
slot_mapping    [197, 80, 81, 82, 83, 84]     12*16 + 37%16 = 197
query_start_loc [0, 1, 6]                     request i owns rows qsl[i]:qsl[i+1]
seq_lens        [38, 5]                       keys visible after this step's write
cu_seqlens_k    [0, 38, 43]
block_table     [[7, 3, 12], [5, 0, 0]]       padded with null page 0
decode_rows     [0]                           query length 1
prefill_rows    [1]                           everything else
logit_rows      [5]                           only B completes its prompt here
```

No padding is needed between requests; `query_start_loc` and `cu_seqlens_k` describe where each request's queries and keys begin. All of it is staged in numpy host buffers and shipped with one copy per field, then bound as `AttnMetadata` in the forward context for every attention layer to read.

`_prepare` also precomputes, once per step rather than once per layer, the decode rows' flattened page index (`decode_block_index`), their key-padding mask (`decode_mask`), and where their single queries sit in the packed stream (`decode_q_index`).

Only `logit_rows` go through the LM head, and a request contributes rows **only when its prompt completes this step**, which avoids a vocabulary-sized matmul for every prefill token. A request verifying `k` drafts contributes `k + 1` rows.

## 9. The forward pass

`Model.forward` embeds tokens, looks up `cos` and `sin` at each token's absolute position, and runs each decoder layer: pre-norm, attention, residual, pre-norm, SwiGLU MLP (or an MoE block), residual. Absolute positions are what make chunked prefill and prefix reuse correct: the second chunk of a prompt starts at position 2046, not 0, so its rotary embeddings match what a single full prefill would have produced.

Inside `Attention.forward`:

1. Project to q, k, v in one fused matmul (with bias for Qwen2, per-head RMSNorm on q and k for Qwen3), apply rotary.
2. Write the new K/V into the cache in one call: `k_cache.view(-1, Hkv, D).index_copy_(0, slot_mapping, k)`. The view flattens page and offset into a single slot axis, so slot `s` is exactly the flat index from section 7.
3. Attend over each request's full context through its page table, via the configured backend.

**`sdpa` (default off CPU).** Three paths over one page pool:

- *Pure decode step*: one `index_select` gathers every decode row's pages at once and one SDPA call covers the whole batch, with a key-padding mask over their different context lengths. The gather uses `index_select` rather than `pool[blocks]` on purpose: advanced indexing runs an index kernel per page on MPS and is 7-8x slower for the same bytes.
- *Mixed step*: decode rows are pulled out with `decode_q_index`, run through that same batched path, and scattered back; the one or two prefill chunks run per request with a bottom-right causal mask.
- *Uniform query length above 1* (speculative verification): one batched SDPA with a bottom-right causal mask built over unequal context lengths.

**`metal`** (MPS only): a Metal kernel compiled at runtime with `torch.mps.compile_shader`, attending page by page with a split-KV online softmax and a combine pass, so K/V never leaves the pool. It covers pure-decode steps with head dims up to 256 and divisible by 4, and defers to `sdpa` for everything else. See [MPS.md](MPS.md) §3.3.

**`torch` (reference, default on CPU):** for each request, gather its live pages into a dense prefix, build the bottom-right causal mask explicitly, and call SDPA, with `enable_gqa=True` so the KV heads are never physically replicated. Slow (Python loop, full copy of every context), but easy to verify, and `attn-demo` checks the backends against each other on scattered pages.

**CUDA graphs for decode.** A small model's decode step is hundreds of tiny kernels, and launching them from Python costs more than running them. At startup, for each bucket size (1, 2, 4, 8, 16, ... up to `max_num_seqs`, largest first so smaller graphs reuse its memory pool), the runner prepares a batch of dummy one-token requests, runs one warm-up forward, then records a second forward into a `CUDAGraph`. A graph records kernel launches with fixed memory addresses, which is why all inputs live in the persistent buffers. At runtime, if every request in the batch has `num_new == 1`, the runner picks the smallest bucket that fits, copies real data into the buffers, pads the remainder with dummy rows that write into the null page, and replays. Any batch containing a prefill chunk runs eagerly. Metal exposes no capture/replay API, so this path never runs on a Mac ([MPS.md](MPS.md) §1); `--compile` is the local substitute, and it is fusion, not replay.

## 10. Sampling and committing tokens

**`sample`** handles a batch where each row may have different settings. If every row is greedy, it returns the argmax. Otherwise it takes the top `k` candidates per row with `topk` — bounded by the largest requested top-k, or a fixed nucleus budget when only top-p is set, falling back to the full vocabulary only for plain temperature sampling — divides by per-row temperature, drops candidates failing top-k (`rank >= k`) or top-p (`cumsum - p > top_p`, which always keeps the most likely token), and samples with the Gumbel-max trick (`argmax(log p + Gumbel noise)` is an exact draw from `p`). Rows with temperature 0 are then replaced by their argmax. The final `.tolist()` also synchronises with the device, which is why the timestamp taken right after it is honest ([MONITORING.md](MONITORING.md) §2).

**Back in `Engine.step`,** for each sampled request:

1. If it verified drafts, accept the longest prefix where the target's own sample matched the draft, truncate at a stop id, roll `num_computed_tokens` back by the rejected count and `kv.trim()` the pages they no longer need.
2. `register_full_blocks` on the accepted token count, so only accepted tokens become a reusable prefix.
3. For each accepted token: let the thinking state machine see it (section 12), record log-probabilities if requested or if the request is traced, append it, observe TTFT or ITL, and check stop conditions — `"stop"` on a stop id (unless `ignore_eos` or the token was forced), `"length"` at `max_tokens` or `max_model_len`. `scheduler.finish` removes the request from `running` and frees its pages onto the LRU list.
4. Run the detokenizer and emit an `Output` with the full text, the new delta, token ids, finish state, prompt and cached-token counts, and the reasoning fields.

Chunked prefills that stop mid-prompt never reach this loop at all: the runner does not sample them.

`Output.token_ids` aliases the request's own list rather than copying it — copying per token is quadratic over a long response — so consumers read it and must not mutate it.

## 11. Incremental detokenization

Decoding the whole output every step would be quadratic, and decoding single tokens in isolation breaks on tokenizers where a token's text depends on its neighbours (leading spaces, multi-byte characters split across tokens). The detokenizer keeps two offsets, `prefix` and `read`, and each step decodes `ids[prefix:read]` (already emitted) and `ids[prefix:]` (with new tokens). The difference is the delta. If the new text ends in U+FFFD, a multi-byte UTF-8 character is incomplete, so it waits for the next token. After emitting, the window slides forward (`prefix, read = read, len(ids)`), so each step decodes only a few tokens of context.

## 12. Thinking budgets and traces

Two engine-side features ride on the commit loop.

**`max_thinking_tokens`** (chat only, and only for models whose `<think>` / `</think>` markers are single tokens) attaches a `Reasoning` state machine to the request. It watches for the opening marker, counts tokens inside the block, and when the budget is reached it queues the closing marker and the separator and **forces** them in place of whatever was sampled. Forced tokens never trigger the stop check. The exit is recorded as `natural`, `budget`, or `unterminated` if the request finished inside the block, and shows up both on the `Output` and as `miniserve_thinking_exits_total{reason}`.

**`trace: true`** records one entry per committed token — phase (`before` / `inside` / `after`), whether it was forced, its log probability, the distribution's entropy, and the elapsed time since arrival. Completed traces are readable at `/v1/traces/{id}` (the latest 128 are kept in memory) and, with `serve --trace-dir`, written as one NDJSON file per request.

Both of these, and teacher forcing, fall back to standard decoding when a drafter is loaded: the acceptance loop and the forced-token queue have not been reconciled.

## 13. Speculative decoding

With `--eagle-model`, a single-layer EAGLE-3 head drafts `--eagle-tokens` tokens for each decoding request, reusing the target's block tables and one extra layer's worth of KV pages. Verification is structurally a chunked prefill: `k + 1` queries against an existing paged prefix with a bottom-right causal mask, which `slot_mapping`, the block table and the token budget already handle.

Acceptance is one `sample()` call over all verification rows with each request's own parameters; a draft is accepted only where the target's own sample matches it, which keeps one code path for greedy and sampled requests and preserves the target distribution. `miniserve_draft_tokens_total` and `miniserve_accepted_draft_tokens_total` appear on `/metrics` whenever a drafter is loaded. Design notes and the remaining gaps are in [SPECULATIVE_DECODING.md](SPECULATIVE_DECODING.md).

## 14. Back to the client

Each `Output` travels back through the event loop into the request's queue. For streaming, every output becomes an SSE `data:` event shaped like an OpenAI chunk, the last one carries `usage` (including `prompt_tokens_details.cached_tokens`, which shows prefix cache hits), followed by `data: [DONE]`. For non-streaming, the handler drains the generator and returns the final accumulated text.

## 15. The gateway

`main.py gateway` is a separate process: a token-aware reverse proxy for a miniserve server kept on a private interface. Clients authenticate with a bearer key from `MINISERVE_GATEWAY_TENANTS` (a JSON map of key to weight). For each request it reserves prompt plus maximum completion tokens from that tenant's bucket, refunds the difference once usage comes back (including from a streamed response, which it parses as it forwards), orders queued requests by weighted virtual finish time so a heavier weight gets proportionally more throughput, caps concurrency upstream, and sheds new requests when the upstream's `kv_cache_usage_ratio` is above `--kv-limit`. A disconnecting client releases its reservation. `tests/test_gateway.py` covers weighted admission, refunds and shedding.

## 16. The benchmark mode

`bench` compares three runs on identical prompts (a deterministic mix of short and long instructions behind a shared system prompt, rendered through the model's chat template):

1. **HF static batching:** fixed batches in arrival order, left-padded to the longest prompt, and each batch finishes only when its slowest row does. It counts the waste directly, as `padded_prompt_tokens`.
2. **miniserve without prefix caching:** continuous batching means a finished request leaves immediately and a waiting one takes its slot on the next step, with no padding.
3. **miniserve with prefix caching:** the shared system prompt is computed once and its pages reused, shown in the `cached` column.

Each arm loads its own engine and does a throwaway warm-up request so lazy kernel compilation is not timed. It reports wall time, requests per second, output and total tokens per second, p50 TTFT, and p50/p90 completion times. The completion-time percentiles are where continuous batching shows its advantage most clearly, since short requests no longer wait behind long ones.

## 17. Limits of the design

These are deliberate simplifications rather than bugs, but they define where the system breaks down:

- **Strict FIFO admission** causes head-of-line blocking: one large waiting prompt blocks smaller ones behind it.
- **Self-preemption loop:** if a single request cannot fit even with the cache empty, it is preempted and retried forever. A fuller engine would reject it upfront by checking it against total cache capacity.
- **Optimistic state advance:** `num_computed_tokens` is updated before the forward runs. If the forward raises, the affected requests are failed, but the counter has already moved.
- **No CPU and GPU overlap:** scheduling and batch packing run while the GPU sits idle. Production engines prepare step N+1 while step N executes.
- **Prefill runs eagerly**, and RoPE scaling is ignored: only `rope_theta` is read, so a model using a scaled RoPE variant (linear, yarn, llama3) loads and runs with plain RoPE rather than being rejected.
- **Prefix caching and speculation are mutually exclusive**, because draft K/V would be published under lookahead-unaware block hashes.
- **Prefix hashes use Python's built-in `hash`**, which is fine for an in-process cache but has a non-zero collision probability; vLLM offers a cryptographic hash option for this reason.
- **`stop` strings, `seed` and `n > 1` are accepted by the schemas and ignored**, and logprobs are computed internally but never serialised. See [TODO.md](TODO.md) item 9.

The scheduler and the KV manager are where most of the subtle invariants live, and they need no model or GPU to test; today only the KV manager is covered ([TODO.md](TODO.md) Part B).
