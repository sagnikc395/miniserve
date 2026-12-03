import asyncio

import httpx
from fastapi.testclient import TestClient

from miniserve.api.gateway import Admission, create_gateway


def test_weighted_admission():
    class Connected:
        async def is_disconnected(self):
            return False

    async def check():
        order = []
        admission = Admission({"slow": 1, "fast": 3}, 100, 0, 1)

        async def enqueue(key):
            async with admission.admit(admission.tenants[key], 9, Connected()):
                order.append(key)

        async with admission.admit(admission.tenants["slow"], 1, Connected()):
            slow = asyncio.create_task(enqueue("slow"))
            await asyncio.sleep(0)
            fast = asyncio.create_task(enqueue("fast"))
            await asyncio.sleep(0)
        await asyncio.gather(slow, fast)
        assert order == ["fast", "slow"]
        assert admission.active == 0

    asyncio.run(check())


def test_gateway_refunds_usage_and_sheds_load():
    saturated = False

    def upstream(request):
        if request.url.path.endswith("/token-cost"):
            return httpx.Response(
                200, json={"tokens": 8, "stream": True, "include_usage": False}
            )
        if request.url.path == "/metrics":
            ratio = int(saturated)
            return httpx.Response(
                200,
                text=f'miniserve_kv_cache_usage_ratio{{model_name="demo"}} {ratio}\n',
            )
        return httpx.Response(
            200, text='data: {"usage":{"total_tokens":3}}\n\ndata: [DONE]\n\n'
        )

    app = create_gateway(
        "http://backend", {"abc": 1}, capacity=11, refill=0, concurrency=1, kv_limit=0.9
    )
    with TestClient(app) as client:
        backend = httpx.AsyncClient(
            transport=httpx.MockTransport(upstream), base_url="http://backend"
        )
        app.state.upstream = backend
        auth = {"Authorization": "Bearer abc"}
        endpoint = "/v1/chat/completions"
        assert client.post(endpoint, json={}).status_code == 401
        saturated = True
        assert client.post(endpoint, json={}, headers=auth).status_code == 503
        saturated = False
        assert client.post(endpoint, json={}, headers=auth).text == "data: [DONE]\n\n"
        assert client.post(endpoint, json={}, headers=auth).status_code == 200
        assert client.post(endpoint, json={}, headers=auth).status_code == 429
        client.portal.call(backend.aclose)
