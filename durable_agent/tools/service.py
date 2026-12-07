"""Simulated external tools with idempotency-key deduplication.

The tool service plays the role of the outside world (mail server, file
store, payment provider). Every execution is recorded in the ``effects``
table, which is the ground truth the correctness checker counts.

Deduplication protocol for a request carrying a key:

    1. INSERT key with status 'pending' (unique)   -- claims the key
         key already 'done'    -> return the stored response, do nothing
         key still 'pending'   -> ToolBusy (caller retries shortly)
    2. perform the side effect
    3. UPDATE key to 'done' with the response

Requests without a key (the naive baselines) are always executed.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS idempotency (
    key       TEXT PRIMARY KEY,
    status    TEXT NOT NULL,
    response  TEXT,
    ts        REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS effects (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    tool        TEXT NOT NULL,
    side_effect INTEGER NOT NULL,
    key         TEXT,
    workflow_id TEXT,
    step_seq    INTEGER,
    args        TEXT NOT NULL
);
"""

# name -> does it change the outside world?
TOOLS = {
    "search": False,
    "send_email": True,
    "write_file": True,
    "charge": True,
    "record": True,
}


class ToolBusy(Exception):
    """Another call with the same key is still in progress."""


class UnknownTool(KeyError):
    pass


class ToolService:
    def __init__(self, path: str, latency: float = 0.0):
        self.latency = latency
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def call(self, name: str, args: dict, key: str | None = None,
             workflow_id: str | None = None, step_seq: int | None = None) -> dict:
        if name not in TOOLS:
            raise UnknownTool(name)
        if key is not None:
            with self._lock:
                row = self._conn.execute("SELECT status, response FROM idempotency WHERE key=?",
                                         (key,)).fetchone()
                if row is not None:
                    if row["status"] == "done":
                        return json.loads(row["response"])
                    raise ToolBusy(key)
                self._conn.execute("INSERT INTO idempotency(key, status, ts) VALUES (?, 'pending', ?)",
                                   (key, time.time()))
        try:
            response = self._execute(name, args, key, workflow_id, step_seq)
        except BaseException:
            if key is not None:  # release the claim so a retry can run
                with self._lock:
                    self._conn.execute("DELETE FROM idempotency WHERE key=? AND status='pending'", (key,))
            raise
        if key is not None:
            with self._lock:
                self._conn.execute("UPDATE idempotency SET status='done', response=? WHERE key=?",
                                   (json.dumps(response), key))
        return response

    def _execute(self, name: str, args: dict, key, workflow_id, step_seq) -> dict:
        if self.latency:
            time.sleep(self.latency)
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO effects(ts, tool, side_effect, key, workflow_id, step_seq, args)"
                " VALUES (?,?,?,?,?,?,?)",
                (time.time(), name, int(TOOLS[name]), key, workflow_id, step_seq, json.dumps(args, sort_keys=True)),
            )
            effect_id = cur.lastrowid
        if name == "search":
            h = hashlib.sha256(args.get("query", "").encode()).hexdigest()
            return {"results": [f"doc-{h[i:i + 6]}" for i in (0, 6, 12)]}
        if name == "send_email":
            return {"message_id": f"msg-{effect_id}", "to": args.get("to")}
        if name == "write_file":
            return {"path": args.get("path"), "bytes": len(str(args.get("content", "")))}
        if name == "charge":
            return {"charge_id": f"ch-{effect_id}", "amount": args.get("amount")}
        return {"ok": True, "id": effect_id}

    # -- inspection (checker, CLI) -------------------------------------------
    def effects(self, workflow_id: str | None = None) -> list[dict]:
        with self._lock:
            if workflow_id:
                rows = self._conn.execute("SELECT * FROM effects WHERE workflow_id=? ORDER BY id",
                                          (workflow_id,)).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM effects ORDER BY id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["args"] = json.loads(d["args"])
            out.append(d)
        return out
