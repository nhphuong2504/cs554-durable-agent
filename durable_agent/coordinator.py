"""Coordinator: owns the durable store, detects failures, (re)assigns work.

Workers *pull* work: every heartbeat returns the workflows newly assigned to
that worker and the ones it must give up. A background failure detector
marks a worker dead when no heartbeat arrived within ``heartbeat_timeout``
seconds, releases its leases and reschedules its workflows on the least
loaded live worker. Each assignment bumps the workflow's epoch, which the
store uses as a fencing token for every subsequent write.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import records as R
from .log_store import LogStore, StaleEpochError, UnknownWorkflowError


@dataclass
class WorkerInfo:
    worker_id: str
    capacity: int
    last_heartbeat: float
    alive: bool = True
    outbox: list = field(default_factory=list)  # assignments not yet delivered


class Coordinator:
    def __init__(self, store: LogStore, heartbeat_timeout: float = 2.0, check_interval: float = 0.05):
        self.store = store
        self.heartbeat_timeout = heartbeat_timeout
        self.check_interval = check_interval
        self.workers: dict[str, WorkerInfo] = {}
        self.events: list[dict] = []
        self._resumed: set[tuple[str, int]] = set()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle ------------------------------------------------------------
    def start(self) -> None:
        # Workflows left 'running' by a previous coordinator incarnation have no
        # live owner any more: make them schedulable again.
        for wf in self.store.list_workflows(R.RUNNING):
            self.store.release(wf["id"])
        self._thread = threading.Thread(target=self._detector_loop, name="failure-detector", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _event(self, kind: str, **fields: Any) -> None:
        self.events.append({"ts": time.time(), "kind": kind, **fields})

    # -- failure detection ----------------------------------------------------
    def _detector_loop(self) -> None:
        while not self._stop.wait(self.check_interval):
            self.check_failures()

    def check_failures(self) -> None:
        now = time.time()
        with self._lock:
            for w in self.workers.values():
                if w.alive and now - w.last_heartbeat > self.heartbeat_timeout:
                    w.alive = False
                    w.outbox.clear()
                    self._event("worker_dead", worker=w.worker_id, silent_for=round(now - w.last_heartbeat, 3))
                    for wf in self.store.list_workflows(R.RUNNING):
                        if wf["owner"] == w.worker_id:
                            self.store.release(wf["id"])
                            self._event("released", workflow_id=wf["id"], worker=w.worker_id, epoch=wf["epoch"])
            self.schedule()

    # -- scheduling -----------------------------------------------------------
    def schedule(self) -> None:
        """Assign pending workflows to the least loaded live workers."""
        with self._lock:
            pending = self.store.list_workflows(R.PENDING)
            if not pending:
                return
            load = {wid: 0 for wid, w in self.workers.items() if w.alive}
            for wf in self.store.list_workflows(R.RUNNING):
                if wf["owner"] in load:
                    load[wf["owner"]] += 1
            for wf in pending:
                free = [wid for wid, n in load.items() if n < self.workers[wid].capacity]
                if not free:
                    break
                wid = min(free, key=lambda k: (load[k], k))
                epoch = self.store.assign(wf["id"], wid)
                load[wid] += 1
                self.workers[wid].outbox.append(
                    {"workflow_id": wf["id"], "epoch": epoch, "agent": wf["agent"], "input": wf["input"]})
                self._event("assigned", workflow_id=wf["id"], worker=wid, epoch=epoch)

    # -- worker API -----------------------------------------------------------
    def heartbeat(self, worker_id: str, capacity: int, running: list[str]) -> dict:
        now = time.time()
        with self._lock:
            w = self.workers.get(worker_id)
            if w is None:
                w = self.workers[worker_id] = WorkerInfo(worker_id, capacity, now)
                self._event("worker_joined", worker=worker_id)
            elif not w.alive:
                w.alive = True
                self._event("worker_rejoined", worker=worker_id)
            w.last_heartbeat, w.capacity = now, capacity
            revoke = []
            for wf_id in running:
                try:
                    wf = self.store.get_workflow(wf_id)
                except UnknownWorkflowError:
                    revoke.append(wf_id)
                    continue
                if wf["owner"] != worker_id or wf["status"] != R.RUNNING:
                    revoke.append(wf_id)
            self.schedule()
            assign, w.outbox = w.outbox, []
        return {"assign": assign, "revoke": revoke}

    def note_load(self, workflow_id: str) -> None:
        self._event("loaded", workflow_id=workflow_id)

    def note_append(self, workflow_id: str, epoch: int) -> None:
        if (workflow_id, epoch) not in self._resumed:
            self._resumed.add((workflow_id, epoch))
            self._event("first_append", workflow_id=workflow_id, epoch=epoch)

    def note_stale(self, workflow_id: str, epoch: int, op: str) -> None:
        self._event("stale_rejected", workflow_id=workflow_id, epoch=epoch, op=op)

    def note_finished(self, workflow_id: str, kind: str) -> None:
        self._event(kind, workflow_id=workflow_id)
        self.schedule()


# -- HTTP layer ---------------------------------------------------------------
class SubmitRequest(BaseModel):
    agent: str
    input: dict[str, Any] = {}
    workflow_id: Optional[str] = None


class HeartbeatRequest(BaseModel):
    capacity: int = 2
    running: list[str] = []


class AppendRequest(BaseModel):
    epoch: int
    records: list[dict[str, Any]]


class CheckpointRequest(BaseModel):
    epoch: int
    turn: int
    step_seq: int
    state: Any


class CompleteRequest(BaseModel):
    epoch: int
    result: Any = None


class FailRequest(BaseModel):
    epoch: int
    error: str


def create_app(coord: Coordinator) -> FastAPI:
    app = FastAPI(title="durable-agent coordinator")
    store = coord.store

    @app.on_event("startup")
    def _startup() -> None:
        coord.start()

    @app.on_event("shutdown")
    def _shutdown() -> None:
        coord.stop()

    def fenced(workflow_id: str, epoch: int, op: str, fn):
        try:
            return fn()
        except StaleEpochError as e:
            coord.note_stale(workflow_id, epoch, op)
            raise HTTPException(status_code=409, detail=str(e))
        except UnknownWorkflowError:
            raise HTTPException(status_code=404, detail=f"unknown workflow {workflow_id}")

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.post("/workflows")
    def submit(req: SubmitRequest) -> dict:
        wf = store.create_workflow(req.agent, req.input, req.workflow_id)
        coord._event("submitted", workflow_id=wf)
        coord.schedule()
        return {"workflow_id": wf}

    @app.get("/workflows")
    def list_workflows(status: Optional[str] = None) -> list[dict]:
        return store.list_workflows(status)

    @app.get("/workflows/{workflow_id}")
    def get_workflow(workflow_id: str) -> dict:
        try:
            wf = store.get_workflow(workflow_id)
        except UnknownWorkflowError:
            raise HTTPException(status_code=404, detail="unknown workflow")
        wf["log_size"] = store.log_size(workflow_id)
        return wf

    @app.get("/workflows/{workflow_id}/log")
    def read_log(workflow_id: str) -> list[dict]:
        return store.read_log(workflow_id)

    @app.post("/workers/{worker_id}/heartbeat")
    def heartbeat(worker_id: str, req: HeartbeatRequest) -> dict:
        return coord.heartbeat(worker_id, req.capacity, req.running)

    @app.get("/workers")
    def workers() -> list[dict]:
        now = time.time()
        return [{"worker_id": w.worker_id, "alive": w.alive, "capacity": w.capacity,
                 "since_heartbeat": round(now - w.last_heartbeat, 3)} for w in coord.workers.values()]

    @app.get("/log/{workflow_id}/load")
    def load(workflow_id: str) -> dict:
        coord.note_load(workflow_id)
        return fenced(workflow_id, -1, "load", lambda: store.load(workflow_id))

    @app.post("/log/{workflow_id}/append")
    def append(workflow_id: str, req: AppendRequest) -> dict:
        seq = fenced(workflow_id, req.epoch, "append",
                     lambda: store.append(workflow_id, req.epoch, req.records))
        coord.note_append(workflow_id, req.epoch)
        return {"seq": seq}

    @app.post("/log/{workflow_id}/checkpoint")
    def checkpoint(workflow_id: str, req: CheckpointRequest) -> dict:
        fenced(workflow_id, req.epoch, "checkpoint",
               lambda: store.save_checkpoint(workflow_id, req.epoch, req.turn, req.step_seq, req.state))
        return {"ok": True}

    @app.post("/log/{workflow_id}/complete")
    def complete(workflow_id: str, req: CompleteRequest) -> dict:
        fenced(workflow_id, req.epoch, "complete", lambda: store.complete(workflow_id, req.epoch, req.result))
        coord.note_finished(workflow_id, "completed")
        return {"ok": True}

    @app.post("/log/{workflow_id}/fail")
    def fail(workflow_id: str, req: FailRequest) -> dict:
        fenced(workflow_id, req.epoch, "fail", lambda: store.fail(workflow_id, req.epoch, req.error))
        coord.note_finished(workflow_id, "failed")
        return {"ok": True}

    @app.get("/events")
    def events(since: float = 0.0) -> list[dict]:
        return [e for e in list(coord.events) if e["ts"] >= since]

    return app
