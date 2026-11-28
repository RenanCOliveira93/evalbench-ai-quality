"""Job queue for asynchronous runs submitted through the API.

* ``InProcessQueue`` (default): ``asyncio`` tasks inside the API process. Zero
  infrastructure; jobs die with the process (the idempotent run key makes resubmission safe
  and resumes from stored case results).
* ``RedisQueue``: the API pushes JSON jobs to a Redis list; ``evalbench worker`` processes
  pop them (BLPOP). Scale workers horizontally; status lives in Redis hashes.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

log = logging.getLogger(__name__)

Handler = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


class JobQueue(Protocol):
    async def submit(self, job_id: str, kind: str, payload: dict[str, Any]) -> str: ...
    async def status(self, job_id: str) -> dict[str, Any] | None: ...


class InProcessQueue:
    def __init__(self, handler: Handler) -> None:
        self._handler = handler
        self._status: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def submit(self, job_id: str, kind: str, payload: dict[str, Any]) -> str:
        current = self._status.get(job_id)
        if current and current["state"] in ("queued", "running", "done"):
            return job_id  # idempotent submission
        self._status[job_id] = {"state": "queued", "kind": kind}
        self._tasks[job_id] = asyncio.create_task(self._run(job_id, kind, payload))
        return job_id

    async def _run(self, job_id: str, kind: str, payload: dict[str, Any]) -> None:
        self._status[job_id] = {"state": "running", "kind": kind}
        try:
            result = await self._handler(kind, payload)
            self._status[job_id] = {"state": "done", "kind": kind, "result": result}
        except Exception as exc:
            log.exception("job %s failed", job_id)
            self._status[job_id] = {"state": "failed", "kind": kind, "error": repr(exc)[:500]}

    async def status(self, job_id: str) -> dict[str, Any] | None:
        return self._status.get(job_id)

    async def join(self) -> None:
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)


class RedisQueue:
    LIST = "evalbench:jobs"
    STATUS = "evalbench:job:"
    BLOCK_SECONDS = 5
    RECONNECT_DELAY_SECONDS = 2.0

    def __init__(self, url: str) -> None:
        from redis import asyncio as aioredis  # noqa: PLC0415

        # A blocking BLPOP holds the socket for up to BLOCK_SECONDS; the socket read timeout
        # must be longer or the client aborts a perfectly healthy idle wait.
        self._redis = aioredis.from_url(
            url,
            decode_responses=True,
            socket_timeout=self.BLOCK_SECONDS + 10,
            socket_connect_timeout=5,
            health_check_interval=30,
        )

    async def submit(self, job_id: str, kind: str, payload: dict[str, Any]) -> str:
        created = await self._redis.set(
            self.STATUS + job_id, json.dumps({"state": "queued", "kind": kind}), nx=True
        )
        if created:
            await self._redis.rpush(
                self.LIST, json.dumps({"job_id": job_id, "kind": kind, "payload": payload})
            )
        return job_id

    async def status(self, job_id: str) -> dict[str, Any] | None:
        raw = await self._redis.get(self.STATUS + job_id)
        return None if raw is None else dict(json.loads(raw))

    async def work(self, handler: Handler, *, stop_after: int | None = None) -> int:
        from redis.exceptions import ConnectionError as RedisConnectionError  # noqa: PLC0415
        from redis.exceptions import TimeoutError as RedisTimeoutError  # noqa: PLC0415

        processed = 0
        while stop_after is None or processed < stop_after:
            try:
                item = await self._redis.blpop([self.LIST], timeout=self.BLOCK_SECONDS)
            except (RedisConnectionError, RedisTimeoutError) as exc:
                # A broker restart or network blip must not kill the worker: wait and resume.
                log.warning("queue unavailable (%s); retrying", exc)
                await asyncio.sleep(self.RECONNECT_DELAY_SECONDS)
                continue
            if item is None:
                if stop_after is not None:
                    break
                continue
            job = json.loads(item[1])
            key = self.STATUS + job["job_id"]
            await self._redis.set(key, json.dumps({"state": "running", "kind": job["kind"]}))
            try:
                result = await handler(job["kind"], job["payload"])
                await self._redis.set(
                    key, json.dumps({"state": "done", "kind": job["kind"], "result": result})
                )
            except Exception as exc:
                log.exception("job %s failed", job["job_id"])
                await self._redis.set(
                    key, json.dumps({"state": "failed", "kind": job["kind"], "error": repr(exc)[:500]})
                )
            processed += 1
        return processed
