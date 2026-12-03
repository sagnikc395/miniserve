"""Reproduce the four open-issue demos with real model weights."""

import argparse
import asyncio
import gc
import json
import re
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import torch
import uvicorn
from fastapi.testclient import TestClient

from miniserve.api.app import create_app
from miniserve.api.gateway import create_gateway
from miniserve.attention.backends import get_attention_fn
from miniserve.attention.metadata import AttnMetadata
from miniserve.config import EngineConfig
from miniserve.engine.engine import Engine
from miniserve.sampling import SamplingParams

QWEN = "Qwen/Qwen3-1.7B"
SMOL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def dump(label, value):
    print(json.dumps({"check": label, **value}, ensure_ascii=False), flush=True)


def reasoning(device, output, gsm8k):
    cfg = EngineConfig(
        QWEN,
        device=device,
        max_model_len=384,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        trace_dir=str(output / "traces"),
    )
    with TestClient(create_app(cfg)) as client:

        def chat(prompt, **options):
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": QWEN,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 192,
                    **options,
                },
            )
            response.raise_for_status()
            return response.json()

        prompt = "What is 2 + 2? End your answer with #### followed by the number."
        plain = chat(prompt, max_thinking_tokens=8)
        traced = chat(prompt, max_thinking_tokens=8, trace=True)
        assert plain["choices"] == traced["choices"]
        assert "#### 4" in traced["choices"][0]["message"]["content"]
        assert traced["usage"]["thinking_exit_reason"] == "budget"
        assert traced["usage"]["completion_tokens_details"]["reasoning_tokens"] == 8
        trace = client.get("/v1/traces/" + traced["id"]).json()["tokens"]
        assert any(token["forced"] for token in trace)
        trace_path = output / "traces" / (traced["id"] + ".ndjson")
        assert [
            json.loads(line) for line in trace_path.read_text().splitlines()
        ] == trace
        dump(
            "budget, tracing parity and persisted NDJSON",
            {
                "usage": traced["usage"],
                "choice": traced["choices"][0],
                "trace": trace,
            },
        )
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(
                ("miniserve_reasoning_tokens_total", "miniserve_thinking_exits_total")
            ):
                print(line)

        if gsm8k:
            rows = json.loads(gsm8k.read_text())["rows"]
            for budget in (0, 24, 96):

                def solve(record):
                    prompt = (
                        record["row"]["question"]
                        + "\nPut the final numeric answer in \\boxed{...}."
                    )
                    return chat(
                        prompt, max_thinking_tokens=budget, max_tokens=budget + 160
                    )

                correct = reasoning_tokens = 0
                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(solve, rows))
                for record, result in zip(rows, results):
                    text = result["choices"][0]["message"]["content"]
                    matches = re.findall(
                        r"(?:####\s*|\\boxed\{\s*|\banswer is\s*\$?)(-?[\d,]+(?:\.\d+)?)",
                        text.rsplit("</think>", 1)[-1],
                        flags=re.IGNORECASE,
                    )
                    answer = matches[-1].replace(",", "") if matches else None
                    expected = (
                        record["row"]["answer"]
                        .rsplit("####", 1)[1]
                        .strip()
                        .replace(",", "")
                    )
                    correct += answer == expected
                    reasoning_tokens += result["usage"]["completion_tokens_details"][
                        "reasoning_tokens"
                    ]
                    dump(
                        "GSM8K example",
                        {
                            "budget": budget,
                            "row": record["row_idx"],
                            "answer": answer,
                            "expected": expected,
                            "text": text,
                        },
                    )
                dump(
                    "GSM8K accuracy",
                    {
                        "budget": budget,
                        "correct": correct,
                        "total": len(rows),
                        "mean_reasoning_tokens": reasoning_tokens / len(rows),
                    },
                )


def metal():
    torch.manual_seed(0)
    device, bs, heads, kv_heads, dim = "mps", 16, 16, 8, 128
    backend, sdpa = get_attention_fn("metal"), get_attention_fn("sdpa")
    cases = [(torch.float16, [1, 17]), (torch.float32, [93, 127])]
    cases += [
        (torch.bfloat16, [2048 - 31 * i for i in range(batch)]) for batch in (1, 4, 16)
    ]
    for dtype, lens in cases:
        batch = len(lens)
        width = (max(lens) + bs - 1) // bs
        pages = batch * width + 1
        table = (
            torch.randperm(pages - 1, device=device, dtype=torch.int32).reshape(
                batch, width
            )
            + 1
        )
        q = torch.randn(batch, heads, dim, device=device, dtype=dtype)
        k, v = torch.randn(
            2, pages, bs, kv_heads, dim, device=device, dtype=dtype
        ).unbind()
        starts = torch.arange(batch + 1, device=device, dtype=torch.int32)
        cu_lens = torch.tensor([0, *lens], device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        meta = AttnMetadata(
            starts[:-1],
            starts,
            cu_lens,
            table,
            batch,
            1,
            max(lens),
            list(range(batch + 1)),
            lens,
            list(range(batch)),
            [],
        )
        meta.decode_block_index = table.flatten()
        meta.decode_kv_len = width * bs
        meta.decode_mask = (
            torch.arange(width * bs, device=device)[None, :]
            < torch.tensor(lens, device=device)[:, None]
        )[:, None, None, :]
        args = q, k, v, meta, dim**-0.5
        actual, expected = backend(*args), sdpa(*args)
        torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0.004, rtol=0.02)

        def timing(fn):
            torch.mps.synchronize()
            start = time.perf_counter()
            for _ in range(30):
                fn(*args)
            torch.mps.synchronize()
            return round((time.perf_counter() - start) * 1e6 / 30, 1)

        dump(
            "Metal decode vs SDPA",
            {
                "batch": batch,
                "contexts": lens,
                "dtype": str(dtype),
                "max_abs_error": (actual.float() - expected.float()).abs().max().item(),
                "metal_us": timing(backend),
                "sdpa_us": timing(sdpa),
            },
        )


def eagle(device, draft):
    prompts = [
        "The capital of France is",
        "Write a Python function that checks whether a word is a palindrome.\n\n",
        "Once upon a time, in a small village by the sea,",
    ]
    results = []
    for spec in (None, draft):
        cfg = EngineConfig(
            QWEN,
            device=device,
            max_model_len=256,
            max_num_seqs=2,
            max_num_batched_tokens=16,
            enable_prefix_caching=False,
            eagle_model=spec,
            eagle_tokens=3,
        )
        engine = Engine(cfg)

        def generate(engine, prompt, length):
            engine.add_request(prompt, SamplingParams(temperature=0, max_tokens=length))
            start = time.perf_counter()
            first = final = None
            while engine.has_work():
                for out in engine.step():
                    if first is None:
                        first = time.perf_counter()
                    final = out
            ms = (time.perf_counter() - first) / max(1, len(final.token_ids) - 1) * 1000
            return final, round(ms, 2), round(first - start, 3)

        generate(engine, "Warmup", 8)
        offset = engine.stats()
        runs = []
        for prompt in prompts:
            out, ms, ttft = generate(engine, prompt, 64)
            runs.append(out.token_ids)
            dump(
                "EAGLE-3 generation",
                {
                    "speculation": bool(spec),
                    "prompt": prompt,
                    "tokens": len(out.token_ids),
                    "token_ids": out.token_ids,
                    "text": out.text,
                    "decode_ms_per_token": ms,
                    "ttft_s": ttft,
                },
            )
        results.append(runs)
        counts = engine.stats()
        dump(
            "EAGLE-3 counts",
            {
                key: counts[key] - offset[key]
                for key in ("draft_tokens", "accepted_draft_tokens", "steps")
            },
        )
        if spec:
            assert counts["accepted_draft_tokens"] > offset["accepted_draft_tokens"]
            engine.add_request(
                prompts[0], SamplingParams(temperature=0.7, max_tokens=16)
            )
            while engine.has_work():
                for out in engine.step():
                    if out.finished:
                        dump(
                            "sampled EAGLE-3 request",
                            {
                                "temperature": 0.7,
                                "token_ids": out.token_ids,
                                "text": out.text,
                                "draft_tokens": engine.draft_tokens
                                - counts["draft_tokens"],
                            },
                        )
            assert engine.draft_tokens > counts["draft_tokens"]
        del engine
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
    assert results[0] == results[1]
    dump("greedy equality", {"matched_prompts": len(prompts)})


@asynccontextmanager
async def live(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, access_log=False, log_level="warning")
        )
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(60):
                while not server.started:
                    if task.done():
                        task.result()
                        raise RuntimeError("server exited during startup")
                    await asyncio.sleep(0.02)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await task


async def gateway(device):
    cfg = EngineConfig(
        SMOL,
        device=device,
        max_model_len=256,
        max_num_seqs=2,
        max_num_batched_tokens=64,
    )
    async with live(create_app(cfg)) as url, httpx.AsyncClient(base_url=url) as backend:
        chat = {
            "model": SMOL,
            "messages": [{"role": "user", "content": "Reply with just OK."}],
            "max_tokens": 128,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        capacity = (await backend.post("/internal/chat/token-cost", json=chat)).json()[
            "tokens"
        ]
        app = create_gateway(
            url,
            {"demo": 1, "other": 2},
            capacity=capacity,
            refill=0,
            concurrency=2,
            kv_limit=0.01,
        )
        async with live(app) as proxy, httpx.AsyncClient(base_url=proxy) as client:
            auth = {"Authorization": "Bearer demo"}
            response = await client.post(
                "/v1/chat/completions", headers=auth, json=chat
            )
            response.raise_for_status()
            usage = next(
                json.loads(line[6:])["usage"]
                for line in response.text.splitlines()
                if line.startswith("data: {") and "total_tokens" in line
            )
            assert usage["total_tokens"] < capacity
            frames = [line for line in response.text.splitlines() if line]
            dump(
                "SSE usage and refund",
                {
                    "reserved": capacity,
                    "usage": usage,
                    "frame_count": len(frames),
                    "frames": [frames[0], *frames[-3:]],
                },
            )
            follow = {
                "model": SMOL,
                "prompt": "The sky is",
                "max_tokens": 1,
                "temperature": 0,
            }
            response = await client.post("/v1/completions", headers=auth, json=follow)
            assert response.status_code == 200
            dump(
                "same tenant uses refunded tokens",
                {"status": response.status_code, "body": response.json()},
            )
            response = await client.post(
                "/v1/chat/completions", headers=auth, json=chat
            )
            assert response.status_code == 429
            dump(
                "token bucket rejects another full reservation",
                {"status": response.status_code, "body": response.json()},
            )

            stream = {
                **follow,
                "max_tokens": capacity - 8,
                "ignore_eos": True,
                "stream": True,
            }
            async with client.stream(
                "POST",
                "/v1/completions",
                json=stream,
                headers={"Authorization": "Bearer other"},
            ) as response:
                response.raise_for_status()
                frame = await anext(response.aiter_lines())
                assert "data:" in frame
                busy = await client.post("/v1/completions", headers=auth, json=follow)
                assert busy.status_code == 503
                dump(
                    "KV-based shedding",
                    {"status": busy.status_code, "body": busy.json()},
                )
            async with asyncio.timeout(10):
                while True:
                    stats = (await backend.get("/stats")).json()
                    if (
                        stats["finished_reasons"].get("abort")
                        and not stats["kv_used_blocks"]
                    ):
                        break
                    await asyncio.sleep(0.02)
            dump(
                "client disconnected and KV pages were released",
                {"upstream_stats": stats},
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issue", choices=("reasoning", "gateway", "metal", "eagle"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", type=Path, default=Path("/tmp/miniserve-demos"))
    parser.add_argument("--gsm8k", type=Path)
    parser.add_argument("--draft", default="Lichen-Creator/Qwen3-1.7B_eagle3")
    args = parser.parse_args()
    if args.issue == "reasoning":
        reasoning(args.device, args.output, args.gsm8k)
    elif args.issue == "gateway":
        asyncio.run(gateway(args.device))
    elif args.issue == "metal":
        metal()
    else:
        eagle(args.device, args.draft)


if __name__ == "__main__":
    main()
