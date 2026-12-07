"""Worker process: heartbeats, pulls assignments, runs workflows in threads.

A worker keeps no durable state of its own. Everything needed to resume a
workflow lives in the coordinator's log, so any worker can pick up any
workflow after the one running it disappears.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback

import httpx

from .agents import get_agent
from .context import FaultPlan, Revoked
from .llm import MockLLM
from .log_client import HttpLog, NullLog
from .log_store import StaleEpochError
from .runtime import run_workflow
from .tools import HttpTools

log = logging.getLogger("durable_agent.worker")


class Worker:
    def __init__(self, worker_id: str, coordinator_url: str, tools_url: str, *, capacity: int = 2,
                 heartbeat_interval: float = 0.5, mode: str = "durable", checkpoint_every: int = 5,
                 llm_latency: float = 0.0, crash_at: str | None = None):
        if mode not in ("durable", "naive", "no_ft"):
            raise ValueError(f"unknown mode {mode}")
        self.worker_id = worker_id
        self.coordinator_url = coordinator_url
        self.tools_url = tools_url
        self.capacity = capacity
        self.heartbeat_interval = heartbeat_interval
        self.mode = mode
        self.checkpoint_every = checkpoint_every if mode != "no_ft" else 0
        self.llm = MockLLM(latency=llm_latency)
        # crash_at applies to the first workflow this worker runs, e.g. "4:after_tool"
        self.fault = FaultPlan.parse(crash_at)
        if self.fault:
            self.fault.mode = "kill"
        self.running: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def serve(self) -> None:
        client = httpx.Client(base_url=self.coordinator_url, timeout=5.0)
        log.info("worker %s up (mode=%s)", self.worker_id, self.mode)
        while not self._stop.is_set():
            with self._lock:
                running = list(self.running)
            try:
                resp = client.post(f"/workers/{self.worker_id}/heartbeat",
                                   json={"capacity": self.capacity, "running": running})
                resp.raise_for_status()
                reply = resp.json()
            except httpx.HTTPError as e:
                log.warning("heartbeat failed: %s", e)
                time.sleep(self.heartbeat_interval)
                continue
            for wf_id in reply["revoke"]:
                with self._lock:
                    ev = self.running.get(wf_id)
                if ev:
                    log.info("lease on %s revoked", wf_id)
                    ev.set()
            for a in reply["assign"]:
                self._start(a)
            time.sleep(self.heartbeat_interval)

    def stop(self) -> None:
        self._stop.set()

    def _start(self, a: dict) -> None:
        cancel = threading.Event()
        with self._lock:
            old = self.running.get(a["workflow_id"])
            if old:
                old.set()
            self.running[a["workflow_id"]] = cancel
        threading.Thread(target=self._run, args=(a, cancel), daemon=True,
                         name=f"wf-{a['workflow_id']}").start()

    def _run(self, a: dict, cancel: threading.Event) -> None:
        wf_id, epoch = a["workflow_id"], a["epoch"]
        client = httpx.Client(base_url=self.coordinator_url, timeout=10.0)
        wlog = HttpLog(client, wf_id, epoch)
        if self.mode == "no_ft":
            wlog = NullLog(wlog)
        fault, self.fault = self.fault, None
        t0 = time.time()
        try:
            out = run_workflow(get_agent(a["agent"]), wlog, HttpTools(self.tools_url), self.llm,
                               workflow_id=wf_id, input=a["input"], checkpoint_every=self.checkpoint_every,
                               idempotency=(self.mode == "durable"), fault=fault, cancel=cancel)
            log.info("%s done in %.2fs (epoch %d, executed=%d replayed=%d reexecuted=%d)", wf_id,
                     time.time() - t0, epoch, out.stats.executed, out.stats.replayed, out.stats.reexecuted)
        except (StaleEpochError, Revoked) as e:
            log.info("%s abandoned at epoch %d: %s", wf_id, epoch, e)
        except Exception as e:  # application error: record it, do not retry forever
            log.error("%s failed: %s", wf_id, traceback.format_exc())
            try:
                wlog.fail(f"{type(e).__name__}: {e}")
            except Exception:
                pass
        finally:
            with self._lock:
                if self.running.get(wf_id) is cancel:
                    del self.running[wf_id]
            client.close()
