import json
import time
import uuid

import anyio
from fastapi.responses import StreamingResponse

from miniserve.engine.engine import Output


class CompletionStream(StreamingResponse):
    def __init__(self, content, request_id):
        super().__init__(content, media_type="text/event-stream",
                         headers={"X-Request-ID": request_id})

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def created() -> int:
    return int(time.time())


def usage(out: Output) -> dict:
    prompt = out.num_prompt_tokens
    completion = len(out.token_ids)
    result = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": out.num_cached_tokens},
    }
    if out.reasoning_tokens is not None:
        result["completion_tokens_details"] = {"reasoning_tokens": out.reasoning_tokens}
        result["thinking_exit_reason"] = out.thinking_exit_reason
    return result


def sse(payload) -> str:
    if isinstance(payload, str):
        return f"data: {payload}\n\n"
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def finish_reason(out: Output) -> str:
    reason = out.finish_reason or "stop"
    return "stop" if reason == "abort" else reason
