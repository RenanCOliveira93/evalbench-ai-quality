from __future__ import annotations

from typing import Any

import fakeredis
import pytest

from evalbench.adapters.providers.base import CompletionResponse
from evalbench.runners.cache import InMemoryCache, RedisCache
from evalbench.runners.queue import InProcessQueue, RedisQueue


async def echo(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("fail"):
        raise RuntimeError("boom")
    return {"kind": kind, **payload}


async def test_in_process_queue_idempotent_and_failure() -> None:
    q = InProcessQueue(echo)
    await q.submit("j1", "run", {"x": 1})
    await q.submit("j1", "run", {"x": 2})
    await q.submit("j2", "run", {"fail": True})
    await q.join()
    assert (await q.status("j1")) == {"state": "done", "kind": "run", "result": {"kind": "run", "x": 1}}
    assert (await q.status("j2"))["state"] == "failed"  # type: ignore[index]
    assert await q.status("nope") is None


async def test_redis_queue_with_fake_server() -> None:
    q = RedisQueue.__new__(RedisQueue)
    q._redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    await q.submit("a", "run", {"x": 1})
    await q.submit("a", "run", {"x": 1})  # duplicate ignored
    await q.submit("b", "run", {"fail": True})
    assert await q.work(echo, stop_after=5) == 2
    assert (await q.status("a"))["state"] == "done"  # type: ignore[index]
    assert (await q.status("b"))["state"] == "failed"  # type: ignore[index]


async def test_redis_cache_round_trip() -> None:
    cache = RedisCache.__new__(RedisCache)
    cache._redis = fakeredis.FakeAsyncRedis()
    cache._prefix = "t:"
    resp = CompletionResponse(text="hi", model="m", provider="mock")
    assert await cache.get("k") is None
    await cache.set("k", resp, 60)
    assert (await cache.get("k")) == resp


async def test_in_memory_cache_ttl_and_eviction() -> None:
    cache = InMemoryCache(max_items=1)
    resp = CompletionResponse(text="hi", model="m", provider="mock")
    await cache.set("a", resp, 0)
    await cache.set("b", resp, 0)
    assert await cache.get("a") is None and await cache.get("b") == resp
    await cache.set("c", resp, -1)  # already expired
    assert await cache.get("c") is None


async def test_redis_queue_survives_broker_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from redis.exceptions import ConnectionError as RedisConnectionError

    q = RedisQueue("redis://localhost:6379/0")
    fake = fakeredis.FakeAsyncRedis(decode_responses=True)
    q._redis = fake
    monkeypatch.setattr(RedisQueue, "RECONNECT_DELAY_SECONDS", 0.0)
    real_blpop = fake.blpop
    calls = {"n": 0}

    async def flaky_blpop(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RedisConnectionError("broker restarting")
        return await real_blpop(*args, **kwargs)

    monkeypatch.setattr(fake, "blpop", flaky_blpop)

    async def handler(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    await q.submit("j1", "run", {})
    assert await q.work(handler, stop_after=1) == 1
    assert calls["n"] == 2
    assert (await q.status("j1"))["state"] == "done"  # type: ignore[index]
