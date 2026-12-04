"""Token-aware reverse proxy for a private miniserve upstream."""

import asyncio
import heapq
import json
import math
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

from miniserve.api.errors import APIError, api_error_handler, install_error_handlers


@dataclass
class Tenant:
    weight: float
    balance: float
    updated: float
    finish: float = 0


class Admission:
    def __init__(self, weights, capacity, refill, concurrency):
        self.tenants = {
            key: Tenant(weight, capacity, time.monotonic())
            for key, weight in weights.items()
        }
        self.capacity, self.refill, self.concurrency = capacity, refill, concurrency
        self.active = 0
        self.waiting = []
        self.virtual_time = 0
        self.serial = 0

    def credit(self, tenant, tokens):
        now = time.monotonic()
        tenant.balance = min(
            self.capacity,
            tenant.balance + (now - tenant.updated) * self.refill + tokens,
        )
        tenant.updated = now

    def _dispatch(self):
        while self.waiting and self.active < self.concurrency:
            finish, _, ready = heapq.heappop(self.waiting)
            self.virtual_time = finish
            self.active += 1
            ready.set()

    @asynccontextmanager
    async def admit(self, tenant, cost, request):
        self.credit(tenant, 0)
        if cost > tenant.balance:
            raise APIError(
                429, "tenant token limit exceeded", code="rate_limit_exceeded"
            )
        if len(self.waiting) >= 128:
            raise APIError(503, "gateway queue is full")
        tenant.balance -= cost
        previous_finish = tenant.finish
        tenant.finish = max(self.virtual_time, tenant.finish) + cost / tenant.weight
        self.serial += 1
        ready = asyncio.Event()
        ticket = (tenant.finish, self.serial, ready)
        heapq.heappush(self.waiting, ticket)
        self._dispatch()
        try:
            async with asyncio.timeout(60):
                while not ready.is_set():
                    if await request.is_disconnected():
                        raise APIError(499, "client disconnected")
                    try:
                        await asyncio.wait_for(ready.wait(), 0.1)
                    except TimeoutError:
                        continue
        except (Exception, asyncio.CancelledError) as exc:
            self.credit(tenant, cost)
            if ready.is_set():
                self.release()
            else:
                self.waiting.remove(ticket)
                heapq.heapify(self.waiting)
                if tenant.finish == ticket[0]:
                    tenant.finish = previous_finish
            if isinstance(exc, TimeoutError):
                raise APIError(503, "gateway queue timed out") from exc
            raise

        try:
            yield
        finally:
            self.release()

    def release(self):
        self.active -= 1
        self._dispatch()


class ProxyStream(StreamingResponse):
    def __init__(self, content, close, headers):
        super().__init__(content, media_type="text/event-stream", headers=headers)
        self.close = close

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.close()


def create_gateway(upstream, weights, *, capacity, refill, concurrency, kv_limit):
    if not weights or any(
        not key or not math.isfinite(weight) or weight <= 0
        for key, weight in weights.items()
    ):
        raise ValueError(
            "configure at least one nonempty tenant key with a positive weight"
        )
    if (
        capacity < 1
        or concurrency < 1
        or not math.isfinite(refill)
        or refill < 0
        or not 0 < kv_limit <= 1
    ):
        raise ValueError("invalid gateway capacity, refill, concurrency or KV limit")
    admission = Admission(weights, capacity, refill, concurrency)

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(
            base_url=upstream, timeout=httpx.Timeout(60, connect=5), trust_env=False
        ) as client:
            app.state.upstream = client
            yield

    app = FastAPI(lifespan=lifespan)
    install_error_handlers(app)

    def authenticate(request):
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        tenant = admission.tenants.get(key) if scheme.lower() == "bearer" else None
        if tenant is None:
            raise APIError(401, "invalid gateway API key")
        return tenant

    @app.exception_handler(httpx.HTTPError)
    async def upstream_error(request, exc):
        return await api_error_handler(request, APIError(502, "upstream unavailable"))

    @app.get("/v1/models")
    async def models(request: Request):
        authenticate(request)
        response = await app.state.upstream.get("/v1/models")
        return Response(
            response.content, response.status_code, media_type="application/json"
        )

    async def proxy(request, body, route, quote_path):
        tenant = authenticate(request)
        client = app.state.upstream
        quote = await client.post(quote_path, json=body)
        if quote.status_code != 200:
            return Response(
                quote.content, quote.status_code, media_type="application/json"
            )
        quote = quote.json()
        cost = quote["tokens"]
        reservation = admission.admit(tenant, cost, request)
        await reservation.__aenter__()
        streaming = False
        debited = False
        try:
            metrics = await client.get("/metrics")
            metrics.raise_for_status()
            match = re.search(
                r"^miniserve_kv_cache_usage_ratio\{[^\n]*\}\s+(\S+)",
                metrics.text,
                re.MULTILINE,
            )
            if match is None:
                raise APIError(502, "upstream KV usage metric is missing")
            if float(match[1]) >= kv_limit:
                raise APIError(
                    503, "upstream KV cache is saturated", code="kv_cache_saturated"
                )

            stream = quote["stream"]
            include_usage = quote["include_usage"]
            if stream:
                body = {**body, "stream_options": {"include_usage": True}}
            debited = True
            upstream_request = client.build_request("POST", route, json=body)
            response = await client.send(upstream_request, stream=stream)
            if response.is_error or not stream:
                payload = await response.aread()
                await response.aclose()
                if response.is_error:
                    debited = False
                else:
                    used = json.loads(payload)["usage"]["total_tokens"]
                    admission.credit(tenant, max(0, cost - used))
                return Response(
                    payload, response.status_code, media_type="application/json"
                )

            request_id = response.headers.get("x-request-id")
            done = False

            async def forward():
                nonlocal done
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        done = True
                    else:
                        usage = json.loads(data).get("usage")
                        if usage is not None:
                            admission.credit(
                                tenant, max(0, cost - usage["total_tokens"])
                            )
                            if not include_usage:
                                continue
                    yield line + "\n\n"

            async def close():
                try:
                    await response.aclose()
                    if not done and request_id:
                        await client.post(f"/internal/abort/{request_id}", timeout=5)
                except httpx.HTTPError:
                    pass  # Closing the upstream stream also cancels its generation.
                finally:
                    await reservation.__aexit__(None, None, None)

            streaming = True
            return ProxyStream(
                forward(), close, {"X-Request-ID": request_id} if request_id else {}
            )
        finally:
            if not streaming:
                if not debited:
                    admission.credit(tenant, cost)
                await reservation.__aexit__(None, None, None)

    @app.post("/v1/chat/completions")
    async def chat(request: Request, body: dict):
        return await proxy(
            request, body, "/v1/chat/completions", "/internal/chat/token-cost"
        )

    @app.post("/v1/completions")
    async def completions(request: Request, body: dict):
        return await proxy(
            request, body, "/v1/completions", "/internal/completions/token-cost"
        )

    return app
