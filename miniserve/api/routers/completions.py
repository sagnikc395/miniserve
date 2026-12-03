from contextlib import aclosing

from fastapi import APIRouter, Depends

from miniserve.api.deps import get_engine
from miniserve.api.errors import APIError, error_body
from miniserve.api.routers.common import (
    created,
    CompletionStream,
    finish_reason,
    new_id,
    sse,
    usage,
)
from miniserve.api.schemas import CompletionRequest, build_sampling_params
from miniserve.engine.engine import AsyncEngine

router = APIRouter()


def _prompts(body: CompletionRequest):
    prompt = body.prompt
    if isinstance(prompt, str):
        return [prompt]
    if isinstance(prompt, list):
        if not prompt:
            raise APIError(400, "prompt must not be empty", param="prompt")
        if all(isinstance(x, int) for x in prompt):
            return [list(prompt)]
        if all(isinstance(x, str) for x in prompt):
            return list(prompt)
    raise APIError(400, "prompt must be a string or a list of strings", param="prompt")


def prepare_completions(engine, body):
    if body.n != 1:
        raise APIError(400, "only n=1 is supported", param="n")

    prompts = _prompts(body)
    if body.stream and len(prompts) != 1:
        raise APIError(400, "streaming requires exactly one prompt", param="prompt")

    prepared = []
    for prompt in prompts:
        ids = engine.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
        if not ids:
            raise APIError(400, "the prompt is empty", param="prompt")
        if len(ids) >= engine.max_model_len:
            raise APIError(
                400,
                f"prompt is too long: {len(ids)} tokens > "
                f"{engine.max_model_len - 1} maximum",
                param="prompt",
                code="context_length_exceeded",
            )
        params = build_sampling_params(
            body,
            engine.generation_defaults,
            prompt_len=len(ids),
            max_model_len=engine.max_model_len,
        )
        prepared.append((prompt, ids, params))
    return prepared


@router.post("/v1/completions")
async def completions(
    body: CompletionRequest,
    aeng: AsyncEngine = Depends(get_engine),
):
    engine = aeng.engine
    prepared = prepare_completions(engine, body)
    model = body.model or engine.cfg.model
    if body.stream:
        _, ids, params = prepared[0]
        rid = new_id("cmpl")
        include_usage = bool(body.stream_options and body.stream_options.include_usage)
        return CompletionStream(_stream(aeng, ids, params, rid, model, include_usage), rid)

    choices = []
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    cached_tokens = 0
    for index, (prompt, ids, params) in enumerate(prepared):
        rid = new_id("cmpl")
        final = None
        async for out in aeng.generate(ids, params, request_id=rid):
            final = out
        if final is None:
            raise APIError(500, "the engine produced no output", type="server_error")
        counts = usage(final)
        for key in totals:
            totals[key] += counts[key]
        cached_tokens += final.num_cached_tokens
        text = final.text
        if body.echo:
            text = (
                prompt if isinstance(prompt, str) else engine.tokenizer.decode(ids)
            ) + text
        choices.append(
            {
                "index": index,
                "text": text,
                "logprobs": None,
                "finish_reason": finish_reason(final),
            }
        )

    return {
        "id": new_id("cmpl"),
        "object": "text_completion",
        "created": created(),
        "model": model,
        "choices": choices,
        "usage": {**totals, "prompt_tokens_details": {"cached_tokens": cached_tokens}},
    }


async def _stream(aeng, ids, params, rid, model, include_usage):
    stamp = created()
    final = None

    try:
        async with aclosing(aeng.generate(ids, params, request_id=rid)) as stream:
            async for out in stream:
                final = out
                if not out.delta:
                    continue
                yield sse(
                    {
                        "id": rid,
                        "object": "text_completion",
                        "created": stamp,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "text": out.delta,
                                "logprobs": None,
                                "finish_reason": None,
                            }
                        ],
                    }
                )


        yield sse(
            {
                "id": rid,
                "object": "text_completion",
                "created": stamp,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "text": "",
                        "logprobs": None,
                        "finish_reason": finish_reason(final)
                        if final is not None
                        else "stop",
                    }
                ],
            }
        )
        if include_usage and final is not None:
            yield sse(
                {
                    "id": rid,
                    "object": "text_completion",
                    "created": stamp,
                    "model": model,
                    "choices": [],
                    "usage": usage(final),
                }
            )
    except Exception as exc:
        yield sse(error_body(f"generation failed: {exc}", type="server_error"))

    yield sse("[DONE]")
