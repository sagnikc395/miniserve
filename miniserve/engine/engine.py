import asyncio
import json
import logging
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import torch
from transformers.generation.configuration_utils import GenerationConfig
from transformers.models.auto.tokenization_auto import AutoTokenizer

from miniserve.core.kv_cache import KVCacheManager
from miniserve.core.scheduler import Scheduler
from miniserve.core.sequence import Request
from miniserve.engine.reasoning import Reasoning
from miniserve.metrics import EngineMetrics
from miniserve.runner.model_runner import ModelRunner
from miniserve.sampling import SamplingParams

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Output:
    request_id: str
    text: str  # fully generated text so far
    delta: str  # new text since the previous output
    token_ids: list[int]  # all generated token ids so far
    finished: bool
    finish_reason: str | None  # "stop" | "length" | "abort" | "error" | None
    num_prompt_tokens: int
    num_cached_tokens: int  # prefix-cache hits, reported as usage.cached_tokens
    logprobs: list[torch.Tensor] | None = None
    error: str | None = None
    reasoning_tokens: int | None = None
    thinking_exit_reason: str | None = None


# detokenize and return back the generated token IDs into text
# also avoid emitting a trailing escape sequence because it can mean that
# a multi byte UTF-8 character is incomplete and needs another token
class Detokenizer:
    def __init__(self, tok) -> None:
        self.tok = tok
        self.text = ""
        self.prefix = 0
        self.read = 0

    def update(self, ids, final) -> str:
        old = self.tok.decode(ids[self.prefix : self.read], skip_special_tokens=True)
        new = self.tok.decode(ids[self.prefix :], skip_special_tokens=True)

        if len(new) <= len(old) or (new.endswith("\ufffd") and not final):
            return ""

        delta = new[len(old) :]
        self.text += delta
        self.prefix, self.read = self.read, len(ids)
        return delta


class Engine:
    def __init__(self, cfg, *, tokenizer=None, runner=None):
        self.cfg = cfg
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(cfg.model)
        self.stop_ids = {self.tokenizer.eos_token_id}
        vocab = self.tokenizer.get_vocab()
        self.thinking_ids = (vocab["<think>"], vocab["</think>"]) if {
            "<think>", "</think>"
        } <= vocab.keys() else None
        self.thinking_separator = (
            self.tokenizer.encode("\n\n", add_special_tokens=False)
            if self.thinking_ids else []
        )
        self.trace_dir = Path(cfg.trace_dir) if cfg.trace_dir else None
        if self.trace_dir:
            self.trace_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.traces: OrderedDict[str, list[dict]] = OrderedDict()

        # sampling defaults shipped with the model (vLLM does the same)
        self.generation_defaults = {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
        }
        try:
            gen = GenerationConfig.from_pretrained(cfg.model, local_files_only=tokenizer is not None)
            # some model could have multiple stop ids, so keep them all
            eos = gen.eos_token_id
            self.stop_ids |= set(eos if isinstance(eos, list) else [eos])
            for name in ("temperature", "top_p", "top_k"):
                value = getattr(gen, name, None)
                if value is not None:
                    self.generation_defaults[name] = value
        except Exception:
            pass

        # if none is in here then just remove it
        self.stop_ids.discard(None)

        # set up runner
        self.runner = runner if runner is not None else ModelRunner(cfg)
        num_blocks = self.runner.allocate_kv_cache()
        if cfg.use_cuda_graphs:
            self.runner.capture_cuda_graphs()

        # setup the kv cache and the scheduler
        self.kv = KVCacheManager(num_blocks, cfg.block_size, cfg.enable_prefix_caching)
        self.scheduler = Scheduler(cfg, self.kv)

        # setup storage for the rest
        self.detok: dict[str, Detokenizer] = {}
        self.requests: dict[str, Request] = {}
        self.m = EngineMetrics()

        self.started_at = time.time()
        self.num_requests = 0
        self.num_finished = 0
        self.num_prompt_tokens = 0
        self.num_generated_tokens = 0
        self.num_cached_tokens = 0
        self.num_steps = 0
        self.last_step_tokens = 0
        self.draft_tokens = 0
        self.accepted_draft_tokens = 0

    @property
    def max_model_len(self) -> int:
        return min(self.cfg.max_model_len, (len(self.kv.ref_cnt) - 1) * self.cfg.block_size)

    def encode(self, prompt) -> list[int]:
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if not 0 < len(ids) < self.max_model_len:
            raise ValueError(
                f"prompt has {len(ids)} tokens; must be between 1 and "
                f"{self.max_model_len - 1}"
            )
        return ids

    def add_request(self, prompt, params: SamplingParams, request_id=None):
        ids = self.encode(prompt)
        req_id = request_id or uuid.uuid4().hex

        req = Request(req_id, ids, params)
        if self.thinking_ids:
            opening, closing = self.thinking_ids
            # The last marker wins. Older turns can contain completed thinking.
            phase = next(
                ("inside" if t == opening else "before"
                 for t in reversed(ids) if t in self.thinking_ids),
                "before",
            )
            req.reasoning = Reasoning(
                opening, closing, self.thinking_separator, params.max_thinking_tokens,
                phase=phase,
            )
        elif params.max_thinking_tokens is not None:
            raise ValueError("this model does not expose <think> and </think> token ids")

        self.requests[req_id] = req
        self.scheduler.add(req)
        self.detok[req_id] = Detokenizer(self.tokenizer)

        self.num_requests += 1
        self.num_prompt_tokens += len(ids)
        return req_id

    def abort(self, request_id: str):
        # client has disappeared, just stop and give its KV blocks back.
        req = self.requests.pop(request_id, None)
        if req is not None and not req.finished:
            self.scheduler.finish(req, "abort")
            self.num_finished += 1
            m = self.m.finished
            m["abort"] = m.get("abort", 0) + 1
            self._save_trace(req)
        self.detok.pop(request_id, None)

    def has_work(self):
        return self.scheduler.has_work()

    def _save_trace(self, req):
        if req.trace is None:
            return
        self.traces[req.request_id] = req.trace
        if len(self.traces) > 128:
            self.traces.popitem(last=False)
        if self.trace_dir:
            path = self.trace_dir / (quote(req.request_id, safe="") + ".ndjson")
            try:
                with open(path, "x", encoding="utf-8",
                          opener=lambda file, flags: os.open(file, flags, 0o600)) as handle:
                    for entry in req.trace:
                        handle.write(json.dumps(entry) + "\n")
            except OSError:
                logger.exception("failed to write trace for %s", req.request_id)

    @torch.inference_mode()
    def step(self):
        start = time.perf_counter()
        batch = self.scheduler.schedule()
        if not batch:
            return []

        # the runner only samples the rows whose prompt is complete this
        # step: a chunked prefill that stops mid-prompt wrote its K/V and has
        # no real next token, so it does not come back here at all
        sampled, tokens, logits = self.runner.run(batch)
        # after run(): the sampler ends in .tolist(), which forced the sync, so
        # `now` reflects real GPU completion (docs/MONITORING.md §2)
        now = time.perf_counter()
        for i, verified in zip(sampled, tokens):
            s = batch[i]
            if s.num_draft:
                accepted = len(verified) - 1
                if not s.req.params.ignore_eos:
                    stop = next((j for j, tok in enumerate(verified) if tok in self.stop_ids), None)
                    if stop is not None:
                        del verified[stop + 1:]
                        accepted = min(accepted, stop + 1)
                s.req.num_computed_tokens -= s.num_draft - accepted
                self.kv.trim(s.req)
                self.draft_tokens += s.num_draft
                self.accepted_draft_tokens += accepted
        for s in batch:
            self.kv.register_full_blocks(s.req, s.req.num_computed_tokens)

        outputs = []
        scheduled_tokens = (
            (row, i, tok)
            for row, (i, verified) in enumerate(zip(sampled, tokens))
            for tok in verified
        )
        for row, i, tok in scheduled_tokens:
            req = batch[i].req
            if req.finished:
                continue

            reasoning = req.reasoning
            stop_ids = () if req.params.ignore_eos else self.stop_ids
            tok, phase, forced = (
                reasoning.accept(tok, stop_ids) if reasoning else (tok, "before", False)
            )

            if req.params.return_logprobs or req.trace is not None:
                lp = torch.log_softmax(logits[row].float(), dim=-1)
                if req.params.return_logprobs:
                    req.logprobs.append(lp.cpu())
                if req.trace is not None:
                    probs = lp.exp()
                    logprob, entropy = torch.stack(
                        [lp[tok], -torch.special.xlogy(probs, probs).sum()]
                    ).tolist()
                    req.trace.append({
                        "token_id": tok, "phase": phase, "forced": forced,
                        "logprob": logprob, "entropy": entropy,
                        "elapsed_s": now - req.arrival,
                    })

            req.append_token(tok)
            n_out = req.num_output_tokens

            if req.first_token is None:
                self.m.observe_first_token(req, now)
            else:
                self.m.observe_next_token(req, now)

            # stop conditions: EOS (unless ignored) or no token space left
            if tok in stop_ids and not forced:
                self.scheduler.finish(req, "stop")
            elif n_out >= req.params.max_tokens or req.num_tokens >= self.max_model_len:
                self.scheduler.finish(req, "length")

            delta = self.detok[req.request_id].update(req.output_ids, req.finished)
            self.num_generated_tokens += 1
            thinking_exit = reasoning.exit_reason if reasoning else None
            if req.finished and reasoning and reasoning.phase == "inside":
                thinking_exit = "unterminated"

            # `token_ids` is the request's own output list, not a copy: copying
            # it per token is quadratic over a long response (docs/V2.md P9).
            # Consumers read it; they must not mutate it.
            out = Output(
                request_id=req.request_id,
                text=self.detok[req.request_id].text,
                delta=delta,
                token_ids=req.output_ids,
                finished=req.finished,
                finish_reason=req.finish_reason,
                num_prompt_tokens=req.prompt_len,
                num_cached_tokens=req.num_cached_tokens,
                logprobs=req.logprobs if req.params.return_logprobs else None,
                reasoning_tokens=reasoning.count if reasoning else None,
                thinking_exit_reason=thinking_exit,
            )
            outputs.append(out)

            if req.finished:
                self.num_finished += 1
                self.num_cached_tokens += req.num_cached_tokens
                self.m.observe_finish(req, now)
                if reasoning:
                    self.m.reasoning_tokens += reasoning.count
                if thinking_exit:
                    counts = self.m.thinking_exits
                    counts[thinking_exit] = counts.get(thinking_exit, 0) + 1
                self._save_trace(req)
                self.requests.pop(req.request_id, None)
                self.detok.pop(req.request_id, None)

        self.num_steps += 1
        self.last_step_tokens = sum(s.num_new for s in batch)
        self.m.step_duration.observe(time.perf_counter() - start)
        return outputs

    def stats(self) -> dict:
        total_blocks = len(self.kv.ref_cnt) - 1  # page 0 is reserved
        used_blocks = total_blocks - self.kv.num_free
        return {
            "model": self.cfg.model,
            "started_at": self.started_at,
            "uptime_s": time.time() - self.started_at,
            "requests": self.num_requests,
            "finished": self.num_finished,
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "prompt_tokens": self.num_prompt_tokens,
            "generated_tokens": self.num_generated_tokens,
            "cached_tokens": self.num_cached_tokens,
            "steps": self.num_steps,
            "last_step_tokens": self.last_step_tokens,
            "preemptions": getattr(self.scheduler, "preemptions", 0),
            "kv_used_blocks": used_blocks,
            "kv_total_blocks": total_blocks,
            "kv_usage_ratio": used_blocks / total_blocks if total_blocks else 0.0,
            "finished_reasons": dict(self.m.finished),
            "draft_tokens": self.draft_tokens,
            "accepted_draft_tokens": self.accepted_draft_tokens,
        }


class AsyncEngine:
    """Runs the synchronous engine on a dedicated thread.

    The FastAPI event loop submits `add` / `abort` messages through `inbox` and
    receives `Output` objects through a per-request asyncio queue.
    """

    def __init__(self, engine: Engine):
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        self.streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._thread: threading.Thread | None = None
        self._closed = False

    def start(self):
        if self._thread is not None:
            return self
        self._thread = threading.Thread(
            target=self._loop, name="miniserve-engine", daemon=True
        )
        self._thread.start()
        return self

    def stop(self):
        if self._closed:
            return
        self._closed = True
        self.inbox.put(None)
        if (
            self._thread is not None
            and self._thread.is_alive()
            and threading.current_thread() is not self._thread
        ):
            self._thread.join(timeout=5)

    close = stop

    # ---- engine thread -------------------------------------------------
    def _handle(self, message):
        kind, rid, payload = message
        if kind == "add":
            prompt, params = payload
            try:
                self.engine.add_request(prompt, params, request_id=rid)
            except Exception as exc:
                logger.exception("failed to add request %s", rid)
                self._deliver_error(rid, exc)
        elif kind == "abort":
            self.engine.abort(rid)
            self._dispatch([Output(rid, "", "", [], True, "abort", 0, 0)])

    def abort(self, request_id: str):
        self.inbox.put(("abort", request_id, None))

    def _deliver_error(self, rid, exc):
        stream = self.streams.get(rid)
        if stream is None:
            return
        loop, q = stream
        out = Output(
            request_id=rid,
            text="",
            delta="",
            token_ids=[],
            finished=True,
            finish_reason="error",
            num_prompt_tokens=0,
            num_cached_tokens=0,
            logprobs=None,
            error=str(exc),
        )
        loop.call_soon_threadsafe(q.put_nowait, out)

    def _dispatch(self, outputs):
        for out in outputs:
            stream = self.streams.get(out.request_id)
            if stream is None:
                continue
            loop, q = stream
            loop.call_soon_threadsafe(q.put_nowait, out)

    def _loop(self):
        while not self._closed:
            try:
                while True:
                    message = self.inbox.get_nowait()
                    if message is None:
                        return
                    self._handle(message)
            except queue.Empty:
                pass

            if self.engine.has_work():
                try:
                    outputs = self.engine.step()
                except Exception as exc:
                    logger.exception("engine step failed")
                    for request_id in list(self.engine.requests):
                        self.engine.abort(request_id)
                        self._deliver_error(request_id, exc)
                    continue
                self._dispatch(outputs)
                continue

            # idle: sleep until a request arrives
            message = self.inbox.get()
            if message is None:
                return
            self._handle(message)

    # ---- event loop ----------------------------------------------------
    async def generate(
        self, prompt, params: SamplingParams, request_id: str | None = None
    ):
        # validate here as well so a bad prompt cannot kill the engine thread
        if isinstance(prompt, str):
            self.engine.encode(prompt)

        rid = request_id or uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        self.streams[rid] = (loop, q)
        self.inbox.put(("add", rid, (prompt, params)))

        finished = False
        try:
            while True:
                out = await q.get()
                if out.error is not None:
                    raise RuntimeError(out.error)
                finished = out.finished
                yield out
                if finished:
                    break
        finally:
            self.streams.pop(rid, None)
            if not finished:
                self.abort(rid)
