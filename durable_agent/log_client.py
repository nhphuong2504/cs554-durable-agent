"""Per-workflow handles to the log, used by the runtime.

The runtime does not care where the log lives. Three implementations:

* ``LocalLog``  - direct access to a ``LogStore`` (single-process mode, tests)
* ``HttpLog``   - through the coordinator's HTTP API (cluster mode)
* ``NullLog``   - persists nothing; used for the no-fault-tolerance baseline
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from .log_store import LogStore, StaleEpochError


class LocalLog:
    def __init__(self, store: LogStore, workflow_id: str, epoch: int):
        self.store, self.workflow_id, self.epoch = store, workflow_id, epoch

    def load(self) -> dict:
        return self.store.load(self.workflow_id)

    def append(self, recs: list[dict]) -> None:
        self.store.append(self.workflow_id, self.epoch, recs)

    def checkpoint(self, turn: int, step_seq: int, state: Any) -> None:
        self.store.save_checkpoint(self.workflow_id, self.epoch, turn, step_seq, state)

    def complete(self, result: Any) -> None:
        self.store.complete(self.workflow_id, self.epoch, result)

    def fail(self, error: str) -> None:
        self.store.fail(self.workflow_id, self.epoch, error)


class NullLog:
    """Baseline B0: nothing is recorded, so recovery restarts from scratch.
    Completion is still reported so that the coordinator knows it finished."""

    def __init__(self, inner: LocalLog | "HttpLog"):
        self.inner = inner

    def load(self) -> dict:
        return {"epoch": self.inner.epoch, "checkpoint": None, "records": []}

    def append(self, recs: list[dict]) -> None:
        pass

    def checkpoint(self, turn: int, step_seq: int, state: Any) -> None:
        pass

    def complete(self, result: Any) -> None:
        self.inner.complete(result)

    def fail(self, error: str) -> None:
        self.inner.fail(error)


class HttpLog:
    """Talks to the coordinator. Transient network errors are retried; a 409
    answer means the lease was superseded and surfaces as StaleEpochError."""

    def __init__(self, client: httpx.Client, workflow_id: str, epoch: int, retry_for: float = 10.0):
        self.client, self.workflow_id, self.epoch = client, workflow_id, epoch
        self.retry_for = retry_for

    def _request(self, method: str, path: str, json: dict | None = None) -> dict:
        deadline = time.monotonic() + self.retry_for
        delay = 0.05
        while True:
            try:
                resp = self.client.request(method, path, json=json)
            except httpx.TransportError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 1.0)
                continue
            if resp.status_code == 409:
                raise StaleEpochError(resp.json().get("detail", "stale epoch"))
            resp.raise_for_status()
            return resp.json()

    def load(self) -> dict:
        return self._request("GET", f"/log/{self.workflow_id}/load")

    def append(self, recs: list[dict]) -> None:
        self._request("POST", f"/log/{self.workflow_id}/append", {"epoch": self.epoch, "records": recs})

    def checkpoint(self, turn: int, step_seq: int, state: Any) -> None:
        self._request("POST", f"/log/{self.workflow_id}/checkpoint",
                      {"epoch": self.epoch, "turn": turn, "step_seq": step_seq, "state": state})

    def complete(self, result: Any) -> None:
        self._request("POST", f"/log/{self.workflow_id}/complete", {"epoch": self.epoch, "result": result})

    def fail(self, error: str) -> None:
        self._request("POST", f"/log/{self.workflow_id}/fail", {"epoch": self.epoch, "error": error})
