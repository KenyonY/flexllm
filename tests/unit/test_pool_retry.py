"""Count actual HTTP requests across endpoint switches and local retries (#16)."""

import asyncio
from collections import Counter

import pytest
from aiohttp import web

from flexllm import LLMClient, LLMHTTPError, LLMTimeoutError, ResponseCacheConfig


@pytest.fixture
async def failing_pool(aiohttp_server):
    calls = []

    async def fail(request):
        body = await request.json()
        calls.append((body["messages"][0]["content"], request.match_info["node"]))
        status = int(request.match_info["status"])
        if not status:
            await asyncio.sleep(0.3)
            status = 503
        return web.json_response({"error": "unavailable"}, status=status)

    app = web.Application()
    app.router.add_post("/{status}/{node}/v1/chat/completions", fail)
    server = await aiohttp_server(app)

    def pool(status=503, **kwargs):
        endpoints = [
            {"base_url": str(server.make_url(f"/{status}/{i}/v1")), "model": "m"} for i in range(6)
        ]
        return LLMClient(endpoints=endpoints, retry_delay=0, **kwargs)

    return pool, calls


@pytest.mark.parametrize("retries, expected", [(None, 6), (0, 1), (1, 2), (2, 3)])
async def test_distributed_budget_per_item(failing_pool, retries, expected):
    pool, calls = failing_pool
    async with pool(retry_times=retries) as client:
        items = [item async for item in client.chat_batch_iter(["a", "b"], show_progress=False)]
    assert sorted(i for i, _ in items) == [0, 1]
    assert all(result.error.status_code == 503 for _, result in items)
    assert Counter(msg for msg, _ in calls) == {"a": expected, "b": expected}
    assert len(set(calls)) == len(calls)


@pytest.mark.parametrize("stream", [False, True])
async def test_attempts_split_across_limited_endpoints(failing_pool, stream):
    pool, calls = failing_pool
    sent = []
    async with pool(
        status=429, retry_times=4, max_fallback_attempts=2, on_request_sent=sent.append
    ) as client:
        with pytest.raises(LLMHTTPError) as exc:
            if stream:
                async for _ in client.chat_stream("hi"):
                    pytest.fail("No stream events expected")
            else:
                await client.chat("hi")
    assert exc.value.status_code == 429
    assert sorted(Counter(calls).values()) == [2, 3]
    assert sent == [int(node) for _, node in calls]


@pytest.mark.parametrize("distribute", [True, False])
async def test_timeout_budget(failing_pool, distribute):
    pool, calls = failing_pool
    async with pool(status=0, timeout=0.1, retry_times=2, max_fallback_attempts=2) as client:
        batch = await client.chat_batch(["hi"], distribute=distribute, show_progress=False)
    assert isinstance(batch.errors[0], LLMTimeoutError)
    assert sorted(Counter(calls).values()) == [1, 2]


async def test_batch_request_sent_before_response_on_each_route(aiohttp_server, monkeypatch):
    # 同一网关的两个密钥：A 返回 503，B 成功，调用方只收到一条结果。
    monkeypatch.setattr("flexllm.clients.pool.randbelow", lambda n: 0)
    events = []

    async def handler(request):
        key = request.headers["Authorization"]
        events.append(key)
        if key == "Bearer A":
            return web.json_response({"error": "unavailable"}, status=503)
        return web.json_response({"choices": [{"message": {"content": "ok"}}]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    server = await aiohttp_server(app)
    endpoints = [
        {"base_url": str(server.make_url("/v1")), "api_key": key, "model": "m"}
        for key in ("A", "B")
    ]
    async with LLMClient(endpoints=endpoints, on_request_sent=events.append) as client:
        items = [item async for item in client.chat_batch_iter(["hi"], show_progress=False)]

    assert [(i, result.content) for i, result in items] == [(0, "ok")]
    assert events == [0, "Bearer A", 1, "Bearer B"]


async def test_request_sent_ignores_cache_and_isolates_callback_errors(aiohttp_server, tmp_path):
    sent = []

    def record(index):
        sent.append(index)
        raise RuntimeError("metrics unavailable")

    async def handler(request):
        return web.json_response({"choices": [{"message": {"content": "ok"}}]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    server = await aiohttp_server(app)
    async with LLMClient(
        base_url=str(server.make_url("/v1")),
        model="m",
        cache=ResponseCacheConfig.with_ttl(cache_dir=str(tmp_path)),
        on_request_sent=record,
    ) as client:
        assert (await client.chat("hi")).content == "ok"
        assert (await client.chat("hi")).cached
    assert sent == [0]
