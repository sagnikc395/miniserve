# TODO

Open work across the repo. Background on the macOS constraints is in [MPS.md](MPS.md),
the design walkthrough is in [FLOW.md](FLOW.md), the hot-path analysis is in
[V2.md](V2.md), and the architecture diagrams are in [README.md](../README.md);
this file is the actionable list.

Measurements below were taken on: M4, 24 GB, macOS 26.5, torch 2.14.1, Python 3.13.

## What runs today

| Path | Status |
|---|---|
| `uv run main.py attn-demo` | works, matches naive attention to ~2e-7 |
| `uv run main.py kv-demo` | works |
| `uv run pytest` | 18 passed (`KVCacheManager`, gateway, metrics, reasoning) |
| `uv run main.py generate` | works, synchronous engine, streams to stdout |
| `uv run main.py serve` | works, OpenAI-compatible, SSE streaming, `/metrics` + traces |
| `uv run main.py gateway` | works, token-aware reverse proxy in front of a private server |
| `uv run main.py bench` | works, both miniserve arms + optional HF baseline |
| `uv run tui.py` | works, `--spawn` owns the server |
| loading a real checkpoint | works (dense + MoE, fused qkv / gate_up, optional int8) |
| EAGLE-3 speculative decoding | works via `--eagle-model`, greedy and sampled |
| Metal paged decode kernel | works via `--attention-backend metal` on MPS |

The end-to-end path is complete. What is left is the last of the **performance**
work (Part A), **test coverage** (Part B), and a short list of loose ends (Part C).

---

# Part A — attention performance

## 1. ~~The `sdpa` backend is an alias, and unreachable on Mac~~ — done

`paged_sdpa_attention()` now returns a real closure that is distinct from
`torch_ref_attention`, and `EngineConfig.__post_init__` selects `sdpa` on anything
that is not CPU (CPU keeps `torch` because it is easier to debug).

`torch_ref_attention` stays as the correctness oracle. It matches the naive unpaged
path to ~2e-7 across prefill, decode, chunked prefill, mixed and GQA steps. Keep
diffing the fast path against it.

## 2. ~~Use `enable_gqa=True` instead of `repeat_interleave`~~ — done

Both paths now pass `enable_gqa=True` and no longer materialize `H/Hkv` physical
copies of the KV heads, and the mask is skipped when it would be all-True.

Decode step, fp16, `H=16, Hkv=2, D=128, kv_len=2048`:

| path | per call |
|---|---|
| `repeat_interleave` + all-True bool mask | 460.2 us |
| `enable_gqa=True`, no mask | 50.4 us |

`max abs diff: 0.0` — identical numerics, ~9x cheaper.

## 3. The page gather — **mostly addressed, the dense-slot option is dropped**

The original measurement: `_gather_prefix` copied a request's whole context out of
the pool every layer, every step — 366.2 us/call for K alone at `block_size=16`,
20.5 ms per decode step across 28 layers.

Three changes since, all in `attention/paged_sdpa.py` and `attention/metal.py`:

- **`index_select` instead of advanced indexing.** `pool[blocks]` runs an index
  kernel per page on MPS; `pool.index_select(0, blocks)` is 7-8x cheaper for the
  same bytes (551 us -> 65 us at 2048 keys), and a 2-D `pool[block_table]` is
  another 10x worse. That single substitution is most of the win.
- **One gather for the whole decode batch.** `_decode_attention` builds the rows'
  block tables into one flat index in the runner (`meta.decode_block_index`) and
  issues a single `index_select` + a single SDPA per layer, with a key-padding
  mask over the rows' different context lengths.
- **A Metal paged decode kernel** (`--attention-backend metal`), which attends
  page-by-page with a split-KV online softmax and a combine pass, so K/V never
  leaves the pool. This is the fix [MPS.md](MPS.md) §3.3 describes. It covers
  pure-decode steps with head dims <= 256 and divisible by 4; everything else
  falls back to SDPA.

Still open: the gather is unavoidable on the SDPA path, and `--attention-backend
metal` only accelerates decode. The `kv_layout: "dense_slots"` escape hatch has
been **removed** from `config.py` — the Metal kernel took its place, and reserving
dense capacity per slot is not worth the memory on a unified-memory machine.

## 4. ~~Collapse the per-request Python loop~~ — done for decode, open for prefill

A step where every request decodes goes through `_decode_attention`: one gather and
one SDPA for the whole batch, so 28 dispatches per step instead of 16 x 28 = 448.
A **mixed** step no longer falls back wholesale to the reference backend either:
decode rows are pulled out with `meta.decode_q_index`, run batched, and scattered
back, while only the prefill chunks (usually one or two) run per request in
`_prefill_rows`.

What remains is the prefill loop itself. A block mask over the packed stream would
let one dispatch cover prefill chunks and decode tokens together; with chunked
prefill and one or two prefill rows per step, that is now a small win, not a large
one.

## 5. CUDA graphs are captured but never exercised here

`capture_cuda_graphs` / `graph_sizes` / the `self.graphs` lookup in `run()` are
written and look correct, but MPS exposes no capture/replay API and
`EngineConfig.__post_init__` forces `use_cuda_graphs = False` off CUDA
([MPS.md](MPS.md) section 1). So the code is untested in practice. Either verify it
on a CUDA box or treat it as aspirational. The `pad_to` bucketing it introduced is
useful on its own and is what `--compile` wants too.

---

# Part B — tests

Still the thinnest part of the repo.

## 6. Coverage today: KV cache, gateway, metrics, reasoning

`uv run pytest` is 18 tests across `tests/test_kv_cache.py` (including the
speculative case: draft tokens that fill a block and are then trimmed must leave
`hash_to_block` unchanged), `tests/test_gateway.py` (weighted admission, refunds,
shedding), `tests/test_metrics.py` (histogram rendering) and
`tests/test_reasoning.py` (thinking budget, forced closing marker, exit reasons).
`tests/fakes.py` has `FakeTokenizer`, `FakeEngine`, `FakeAsyncEngine` and
`FakeRequest`; only the gateway and metrics tests use them so far.

In rough order of value, still uncovered:

- **`Scheduler`** — the subtlest code in the repo and completely untested. Worth
  covering: the chunked-prefill budget (a prompt longer than
  `max_num_batched_tokens` is split across steps and nothing else starves);
  preemption (newest victim first, budget returned to the pool, victim requeued at
  the front, `num_computed_tokens` reset, `eagle_feature` dropped); the
  `victim is req` degenerate case; that admission is skipped in any step that
  preempted; and the EAGLE draft-length clamp, which must never preempt a running
  request to make room for speculation. All of it runs on CPU with no model loaded.
- **The attention backends.** `attn-demo`'s naive-path comparison is already an
  integration test; promote it to a real pytest case, including the mixed
  decode+prefill split and the Metal kernel's SDPA fallback conditions.
- **`sample()`** — top-k and top-p boundaries under the `topk` candidate path
  (the exclusive cumsum means the token that crosses the threshold is kept), mixed
  per-row temperatures in one batch, `temperature == 0` rows taking the argmax
  path, and teacher forcing via `forced_token_ids`.
- **`ModelRunner._prepare`** — slot mapping arithmetic against a hand-built block
  table, `query_start_loc` prefix sums, `logit_rows` pointing only at rows whose
  prompt completes this step, and the `pad_to` dummy rows.
- **The API layer** — `FakeAsyncEngine` exists precisely for this: the
  prompt-too-long 400 with `code="context_length_exceeded"`, `n != 1` -> 400, the
  SSE chunk shape, the usage chunk under `stream_options.include_usage`, `[DONE]`,
  abort-on-disconnect, and `/v1/traces/{id}`.
- **`Detokenizer`** — the multi-byte UTF-8 hold-back.
- **`runner/memory.py`** — pure arithmetic, trivial to test.

## 7. No end-to-end golden test

Nothing in `pytest` asserts that greedy generation from a fixed prompt produces a
fixed token sequence. [SPECULATIVE_DECODING.md](SPECULATIVE_DECODING.md) assumes
that test exists ("greedy output with speculation enabled is token-for-token
identical to greedy output without it"); today that parity is only checked by hand
in `demos/issue_demos.py eagle` and recorded in
[output/issues/05-eagle.txt](../output/issues/05-eagle.txt). Promote it.

Use the smallest real checkpoint that works (`HuggingFaceTB/SmolLM2-135M-Instruct`),
`--device cpu --attention-backend torch`, temperature 0. Mark it slow so the default
run stays fast.

---

# Part C — loose ends

## 8. ~~Declared-but-unused config fields~~ — done

`kv_layout` is gone. `decode_backend` is wired: `"compiled"` hands the per-layer
norm + rotary chains to `torch.compile` (`--compile`), which is fusion, not replay
(see [MPS.md](MPS.md) §4). `quantization` (`none` / `int8`, `-q`) was added and is
read by the loader.

## 9. Accepted-but-ignored API fields

`api/schemas.py` declares `stop` and `seed` on both request models, and neither is
honoured anywhere:

- **`stop`** needs string-level stop sequences in `Engine.step`, which means checking
  the detokenized text, not just token ids — plus truncating the emitted delta at the
  match. Non-trivial because a stop string can straddle a token boundary and a delta
  may already have been streamed.
- **`seed`** is per-request; `EngineConfig.seed` is global and applied once in
  `ModelRunner.__init__`. Honouring it per request means a generator per request in
  `sample()`.

Either implement them or reject them with a 400 rather than silently ignoring them —
silently ignoring `stop` is the one most likely to surprise a client.

`SamplingParams.return_logprobs` and `Request.logprobs` are plumbed all the way
through `Engine.step` and `Output`, but no route exposes them: `/v1/completions`
returns a hardcoded `"logprobs": None`. The engine-side work is done; only the
serialisation is missing. (`trace: true` *is* exposed, through
`/v1/traces/{id}` and `serve --trace-dir`.)

## 10. `pyproject.toml` has no `[build-system]`

`[project.scripts]` declares a `miniserve` console script, but without a build backend
the package is never installed, so the entry point is inert and everything runs as
`uv run main.py`. `cli.py` already has fallbacks for this (`attn-demo` / `kv-demo`
re-derive the repo root to import `demos/`). Either add a build backend and make the
console script real, or drop `[project.scripts]` so it stops implying something that
does not work.

## 11. No public API surface

`miniserve/__init__.py` and every package `__init__.py` are empty, so callers reach
deep into module paths (`from miniserve.engine.engine import Engine`). Fine for a
reading-oriented repo, but re-exporting `EngineConfig`, `Engine`, `AsyncEngine` and
`SamplingParams` from `miniserve/__init__.py` would make the library usable without
knowing the layout.

## 12. ~~Monitoring stack documented but not committed~~ — done

`deploy/` is in the repo (docker-compose, `prometheus.yml`, promtail, Loki, Grafana
provisioning and the dashboard JSON), and the six latency histograms
[MONITORING.md](MONITORING.md) §3-4 designed are implemented in
`miniserve/metrics.py` and exported by `api/routers/metrics.py`, along with the
`reason` label on `miniserve_requests_finished_total`.

Still open from that doc: `miniserve_step_batched_tokens` is a gauge of the *last*
step, which is useless as a distribution. Make it a histogram if batch fill matters.

## 13. Stray empty `metrics/` directory

`metrics/` at the repo root is empty and nothing references it (git does not track
empty directories, so this is a local leftover). Delete it.

## 14. Tensor parallelism stays unimplemented, on purpose

`loader.shard_config` and `load_shard` raise `NotImplementedError` for `tp_size > 1`.
Sharding needs per-key split dimensions that do not exist, and a silently wrong
sharded model is far worse than a failed load. Leave it; just don't pass `tp_size`.

---

# Part D — speculative decoding, after EAGLE-3

[SPECULATIVE_DECODING.md](SPECULATIVE_DECODING.md) is the design note; the
single-layer EAGLE-3 drafter (`model/eagle.py`, `--eagle-model`) implements it. All
five seams it called out are in place:

1. `_prepare` emits one logit row per sampled position, so verification returns
   `[rows, V]` rather than one row per sequence.
2. `Engine.step` commits a list of tokens per sequence and truncates at the first
   stop id.
3. `KVCacheManager.reserve()` (pages only) is split from `register_full_blocks()`
   (hash and publish), which the engine calls **after** acceptance, plus `trim()`
   to hand back pages that rejected drafts no longer need. The quiet prefix-cache
   bug that motivated the split is covered in `tests/test_kv_cache.py`.
4. `_batched_attention` covers a uniform query length > 1 with a bottom-right
   causal mask over unequal context lengths.
5. `sample()` is called once over every verification row with each request's own
   parameters, and a draft token is accepted only where the target's own sample
   matches it. That keeps one code path for greedy and sampled requests and
   preserves the target distribution, including the correction token on the
   first mismatch.

What is left:

- **Prefix caching is disabled whenever `--eagle-model` is set**
  (`EngineConfig.__post_init__`), because draft K/V would be hashed and published
  under lookahead-unaware block hashes. Lookahead-aware hashing for the draft pool
  is the fix; until then EAGLE and prefix caching are mutually exclusive, and so are
  EAGLE and CUDA graphs.
- **No n-gram / prompt-lookup proposer.** It needs no model and no KV budget, works
  with greedy and sampled requests, and would be the one speculative path that
  composes with prefix caching. The `Proposer` interface the design note sketches
  does not exist yet; `Eagle` is called directly from the runner.
- **Requests with a thinking budget, per-token tracing, or teacher forcing fall
  back to standard decoding** — the acceptance loop and the forced-token queue have
  not been reconciled.
