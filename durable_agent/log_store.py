"""Durable store: workflows, the write-ahead log and checkpoints, in SQLite.

Only one process (the coordinator, or the single process in local mode) opens
the database file. Every mutation runs in a ``BEGIN IMMEDIATE`` transaction
guarded by a lock, and every write on behalf of a worker carries the epoch of
the lease under which the worker runs. With fencing enabled, a write whose
epoch is not the workflow's current epoch is rejected (``StaleEpochError``),
so a worker that was presumed dead cannot corrupt the log when it wakes up.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from . import records as R

SCHEMA = """
CREATE TABLE IF NOT EXISTS workflows (
    id          TEXT PRIMARY KEY,
    agent       TEXT NOT NULL,
    input       TEXT NOT NULL,
    status      TEXT NOT NULL,
    epoch       INTEGER NOT NULL DEFAULT 0,
    owner       TEXT,
    result      TEXT,
    error       TEXT,
    created_at  REAL NOT NULL,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS log (
    workflow_id TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    type        TEXT NOT NULL,
    step_seq    INTEGER,
    epoch       INTEGER NOT NULL,
    payload     TEXT NOT NULL,
    ts          REAL NOT NULL,
    PRIMARY KEY (workflow_id, seq)
);
CREATE TABLE IF NOT EXISTS checkpoints (
    workflow_id TEXT NOT NULL,
    turn        INTEGER NOT NULL,
    step_seq    INTEGER NOT NULL,
    log_seq     INTEGER NOT NULL,
    state       TEXT NOT NULL,
    ts          REAL NOT NULL,
    PRIMARY KEY (workflow_id, turn)
);
"""


class StaleEpochError(Exception):
    """A write came from a worker whose lease has been superseded."""


class UnknownWorkflowError(KeyError):
    pass


class LogStore:
    def __init__(self, path: str, synchronous: str = "FULL", fencing: bool = True, fullfsync: bool = False):
        self.path = path
        self.fencing = fencing
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(f"PRAGMA synchronous={synchronous}")
        self._conn.execute("PRAGMA busy_timeout=5000")
        if fullfsync:
            # macOS: plain fsync() does not flush the drive's write cache; F_FULLFSYNC does.
            # No effect on Linux, where fsync() already reaches stable storage.
            self._conn.execute("PRAGMA fullfsync=ON")
            self._conn.execute("PRAGMA checkpoint_fullfsync=ON")
        self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _txn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    # -- workflows -----------------------------------------------------------
    def create_workflow(self, agent: str, input: dict, workflow_id: str | None = None) -> str:
        wf = workflow_id or f"wf-{uuid.uuid4().hex[:10]}"
        with self._txn() as c:
            c.execute(
                "INSERT INTO workflows(id, agent, input, status, created_at) VALUES (?,?,?,?,?)",
                (wf, agent, json.dumps(input), R.PENDING, time.time()),
            )
        return wf

    def get_workflow(self, workflow_id: str) -> dict:
        with self._lock:
            row = self._conn.execute("SELECT * FROM workflows WHERE id=?", (workflow_id,)).fetchone()
        if row is None:
            raise UnknownWorkflowError(workflow_id)
        return self._wf_dict(row)

    def list_workflows(self, status: str | None = None) -> list[dict]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM workflows WHERE status=? ORDER BY created_at", (status,)).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM workflows ORDER BY created_at").fetchall()
        return [self._wf_dict(r) for r in rows]

    @staticmethod
    def _wf_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["input"] = json.loads(d["input"])
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return d

    def assign(self, workflow_id: str, worker_id: str) -> int:
        """Give the workflow a new lease; returns the new epoch (fencing token)."""
        with self._txn() as c:
            c.execute(
                "UPDATE workflows SET status=?, owner=?, epoch=epoch+1 WHERE id=?",
                (R.RUNNING, worker_id, workflow_id),
            )
            return c.execute("SELECT epoch FROM workflows WHERE id=?", (workflow_id,)).fetchone()[0]

    def release(self, workflow_id: str) -> None:
        """Take the lease away (owner died); the workflow becomes schedulable."""
        with self._txn() as c:
            c.execute(
                "UPDATE workflows SET status=?, owner=NULL WHERE id=? AND status=?",
                (R.PENDING, workflow_id, R.RUNNING),
            )

    def _check_epoch(self, c: sqlite3.Connection, workflow_id: str, epoch: int) -> None:
        row = c.execute("SELECT epoch, status FROM workflows WHERE id=?", (workflow_id,)).fetchone()
        if row is None:
            raise UnknownWorkflowError(workflow_id)
        if self.fencing and (row["epoch"] != epoch or row["status"] != R.RUNNING):
            raise StaleEpochError(
                f"{workflow_id}: write with epoch {epoch}, current epoch {row['epoch']} ({row['status']})")

    # -- log -----------------------------------------------------------------
    def append(self, workflow_id: str, epoch: int, recs: list[dict]) -> int:
        """Atomically append records; returns the seq of the last one."""
        with self._txn() as c:
            self._check_epoch(c, workflow_id, epoch)
            return self._append(c, workflow_id, epoch, recs)

    @staticmethod
    def _append(c: sqlite3.Connection, workflow_id: str, epoch: int, recs: list[dict]) -> int:
        seq = c.execute("SELECT COALESCE(MAX(seq), -1) FROM log WHERE workflow_id=?",
                        (workflow_id,)).fetchone()[0]
        now = time.time()
        for r in recs:
            seq += 1
            c.execute(
                "INSERT INTO log(workflow_id, seq, type, step_seq, epoch, payload, ts) VALUES (?,?,?,?,?,?,?)",
                (workflow_id, seq, r["type"], r.get("step_seq"), epoch,
                 json.dumps(r.get("payload", {})), now),
            )
        return seq

    def save_checkpoint(self, workflow_id: str, epoch: int, turn: int, step_seq: int, state: Any) -> None:
        with self._txn() as c:
            self._check_epoch(c, workflow_id, epoch)
            log_seq = c.execute("SELECT COALESCE(MAX(seq), -1) FROM log WHERE workflow_id=?",
                                (workflow_id,)).fetchone()[0]
            c.execute(
                "INSERT OR REPLACE INTO checkpoints(workflow_id, turn, step_seq, log_seq, state, ts)"
                " VALUES (?,?,?,?,?,?)",
                (workflow_id, turn, step_seq, log_seq, json.dumps(state), time.time()),
            )

    def complete(self, workflow_id: str, epoch: int, result: Any) -> None:
        with self._txn() as c:
            self._check_epoch(c, workflow_id, epoch)
            self._append(c, workflow_id, epoch, [{"type": R.DONE, "payload": {"result": result}}])
            c.execute("UPDATE workflows SET status=?, result=?, finished_at=? WHERE id=?",
                      (R.COMPLETED, json.dumps(result), time.time(), workflow_id))

    def fail(self, workflow_id: str, epoch: int, error: str) -> None:
        with self._txn() as c:
            self._check_epoch(c, workflow_id, epoch)
            self._append(c, workflow_id, epoch, [{"type": R.FAILED, "payload": {"error": error}}])
            c.execute("UPDATE workflows SET status=?, error=?, finished_at=? WHERE id=?",
                      (R.FAILED_STATUS, error, time.time(), workflow_id))

    def load(self, workflow_id: str) -> dict:
        """Everything a worker needs to resume: latest checkpoint + log suffix."""
        with self._lock:
            wf = self._conn.execute("SELECT epoch FROM workflows WHERE id=?", (workflow_id,)).fetchone()
            if wf is None:
                raise UnknownWorkflowError(workflow_id)
            cp = self._conn.execute(
                "SELECT turn, step_seq, log_seq, state FROM checkpoints WHERE workflow_id=?"
                " ORDER BY turn DESC LIMIT 1", (workflow_id,)).fetchone()
            min_step = cp["step_seq"] if cp else 0
            rows = self._conn.execute(
                "SELECT * FROM log WHERE workflow_id=? AND step_seq IS NOT NULL AND step_seq>=?"
                " ORDER BY seq", (workflow_id, min_step)).fetchall()
        checkpoint = None
        if cp:
            checkpoint = {"turn": cp["turn"], "step_seq": cp["step_seq"],
                          "log_seq": cp["log_seq"], "state": json.loads(cp["state"])}
        return {"epoch": wf["epoch"], "checkpoint": checkpoint, "records": [self._rec(r) for r in rows]}

    def read_log(self, workflow_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM log WHERE workflow_id=? ORDER BY seq",
                                      (workflow_id,)).fetchall()
        return [self._rec(r) for r in rows]

    def log_size(self, workflow_id: str) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM log WHERE workflow_id=?",
                                      (workflow_id,)).fetchone()[0]

    @staticmethod
    def _rec(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["payload"] = json.loads(d["payload"])
        return d
