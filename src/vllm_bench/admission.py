"""Bounded concurrency & queue admission control for vLLM streaming endpoints."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass


class AdmissionRejectedError(Exception):
    """Raised when the bounded queue is full and the request is shed with HTTP 429."""

    def __init__(self, retry_after_s: int = 1, reason: str = "admission_queue_full") -> None:
        super().__init__(reason)
        self.retry_after_s = retry_after_s
        self.reason = reason


class QueueTimeoutError(Exception):
    """Raised when a queued request exceeds its TTFT queue wait budget (HTTP 503)."""

    def __init__(self, waited_ms: float) -> None:
        super().__init__(f"queue_timeout_after_{waited_ms:.1f}ms")
        self.waited_ms = waited_ms


@dataclass(slots=True)
class AdmissionSnapshot:
    max_inflight: int
    max_queue: int
    inflight: int
    queued: int
    admitted_total: int
    shed_total: int
    queue_timeout_total: int
    completed_total: int


class AdmissionController:
    """Bounds active GPU decode slots + bounded waiting queue to protect TTFT p95."""

    def __init__(
        self,
        max_inflight: int = 16,
        max_queue: int = 8,
        queue_timeout_s: float = 10.0,
        retry_after_s: int = 1,
    ) -> None:
        if max_inflight < 1:
            raise ValueError("max_inflight must be >= 1")
        if max_queue < 0:
            raise ValueError("max_queue must be >= 0")
        if queue_timeout_s <= 0:
            raise ValueError("queue_timeout_s must be > 0")
        self.max_inflight = max_inflight
        self.max_queue = max_queue
        self.queue_timeout_s = queue_timeout_s
        self.retry_after_s = retry_after_s

        self._capacity = max_inflight + max_queue
        self._in_system = 0
        self._inflight = 0
        self._lock = asyncio.Lock()
        self._exec_sem = asyncio.Semaphore(max_inflight)

        self.admitted_total = 0
        self.shed_total = 0
        self.queue_timeout_total = 0
        self.completed_total = 0

    def snapshot(self) -> AdmissionSnapshot:
        queued = max(self._in_system - self._inflight, 0)
        return AdmissionSnapshot(
            max_inflight=self.max_inflight,
            max_queue=self.max_queue,
            inflight=self._inflight,
            queued=queued,
            admitted_total=self.admitted_total,
            shed_total=self.shed_total,
            queue_timeout_total=self.queue_timeout_total,
            completed_total=self.completed_total,
        )

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[float]:
        """Acquire a GPU execution slot or fail fast with AdmissionRejectedError / QueueTimeoutError.

        Yields queue_wait_ms (float).
        """
        t0 = time.perf_counter()
        async with self._lock:
            if self._in_system >= self._capacity:
                self.shed_total += 1
                raise AdmissionRejectedError(
                    retry_after_s=self.retry_after_s,
                    reason=f"capacity_reached ({self._in_system}/{self._capacity})",
                )
            self._in_system += 1
            self.admitted_total += 1

        acquired = False
        try:
            try:
                await asyncio.wait_for(self._exec_sem.acquire(), timeout=self.queue_timeout_s)
                acquired = True
            except TimeoutError as exc:
                waited_ms = (time.perf_counter() - t0) * 1000.0
                async with self._lock:
                    self.queue_timeout_total += 1
                raise QueueTimeoutError(waited_ms) from exc

            async with self._lock:
                self._inflight += 1
            queue_wait_ms = (time.perf_counter() - t0) * 1000.0
            yield queue_wait_ms
        finally:
            async with self._lock:
                if acquired:
                    self._inflight -= 1
                    self.completed_total += 1
                self._in_system -= 1
            if acquired:
                self._exec_sem.release()
