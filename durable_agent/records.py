"""Log record types and small helpers shared by every component.

A workflow's write-ahead log is an ordered list of records. Each record is a
plain dict so that it can be stored in SQLite and sent over HTTP unchanged:

    {"seq": 7, "type": "STEP_RESULT", "step_seq": 3, "epoch": 2,
     "payload": {...}, "ts": 1733112345.12}
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Record types ---------------------------------------------------------------
STEP_INTENT = "STEP_INTENT"   # written before a side-effecting tool call
STEP_RESULT = "STEP_RESULT"   # written after an LLM/tool/clock step returns
DONE = "DONE"                 # workflow finished, payload holds the result
FAILED = "FAILED"             # workflow raised an application error

# Workflow statuses -----------------------------------------------------------
PENDING = "pending"
RUNNING = "running"
COMPLETED = "done"
FAILED_STATUS = "failed"


def canonical_json(value: Any) -> str:
    """Deterministic JSON encoding (sorted keys, no whitespace)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def step_signature(kind: str, name: str, args: dict) -> str:
    """Fingerprint of a step, used to detect non-deterministic replays."""
    return hashlib.sha256(canonical_json([kind, name, args]).encode()).hexdigest()[:16]


def idempotency_key(workflow_id: str, step_seq: int) -> str:
    """Deterministic key: the same step of the same workflow always gets the
    same key, no matter which worker or which attempt executes it."""
    return hashlib.sha256(f"{workflow_id}:{step_seq}".encode()).hexdigest()
