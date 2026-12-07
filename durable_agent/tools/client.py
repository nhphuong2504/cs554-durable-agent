"""Clients the runtime uses to call tools (in-process or over HTTP)."""

from __future__ import annotations

import time

import httpx

from .service import ToolBusy, ToolService


class LocalTools:
    def __init__(self, service: ToolService):
        self.service = service

    def call(self, name: str, args: dict, *, key=None, workflow_id=None, step_seq=None) -> dict:
        while True:
            try:
                return self.service.call(name, args, key=key, workflow_id=workflow_id, step_seq=step_seq)
            except ToolBusy:
                time.sleep(0.01)


class HttpTools:
    """Retries on network errors and on 409 (same key still in flight).

    Note: with key=None a retry after a lost response executes the tool again.
    That is exactly the duplicate-side-effect bug the naive baselines exhibit.
    """

    def __init__(self, base_url: str, timeout: float = 10.0, retry_for: float = 30.0):
        self.client = httpx.Client(base_url=base_url, timeout=timeout)
        self.retry_for = retry_for

    def call(self, name: str, args: dict, *, key=None, workflow_id=None, step_seq=None) -> dict:
        body = {"name": name, "args": args, "key": key, "workflow_id": workflow_id, "step_seq": step_seq}
        deadline = time.monotonic() + self.retry_for
        delay = 0.02
        while True:
            try:
                resp = self.client.post("/call", json=body)
                if resp.status_code != 409:
                    resp.raise_for_status()
                    return resp.json()
            except httpx.TransportError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"tool {name} unavailable")
            time.sleep(delay)
            delay = min(delay * 2, 0.5)
