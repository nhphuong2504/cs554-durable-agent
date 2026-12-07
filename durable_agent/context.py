"""DurableContext: the only door through which an agent touches the world.

Every ``ctx.llm(...)``, ``ctx.tool(...)`` or ``ctx.now()`` call is a *step*
with a deterministic sequence number. For each step the context either

* returns the result already recorded in the log (replay), or
* executes it and records the result before handing it to the agent.

Tool steps (which may have side effects) follow a three-phase protocol:

    1. append STEP_INTENT  (step_seq, tool, args signature, idempotency key)
    2. call the tool with the idempotency key
    3. append STEP_RESULT

If the worker dies between 2 and 3, replay finds an INTENT without a RESULT
and calls the tool again with the *same* key; the tool service recognises the
key and returns the original result instead of acting twice.
"""

from __future__ import annotations

import os
import signal
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import records as R

CRASH_POINTS = ("before_intent", "after_intent", "after_tool", "after_result")


class NonDeterminismError(RuntimeError):
    """The agent asked for a different step than the one recorded in the log."""


class Revoked(Exception):
    """The coordinator took this workflow away from the worker."""


class SimulatedCrash(BaseException):
    """Raised by FaultPlan in 'raise' mode. BaseException so that agent code
    catching ``Exception`` cannot swallow it, just like a real crash."""


@dataclass
class FaultPlan:
    """Crash deterministically at a given step and point.

    mode='raise' -> raise SimulatedCrash (in-process tests)
    mode='kill'  -> SIGKILL the current process (real crash, cluster mode)
    """
    step_seq: int | None = None
    point: str | None = None
    mode: str = "raise"
    fired: bool = False

    @classmethod
    def parse(cls, spec: str | None) -> "FaultPlan | None":
        """'3:after_tool' or '3:after_tool:kill'."""
        if not spec:
            return None
        parts = spec.split(":")
        if parts[1] not in CRASH_POINTS:
            raise ValueError(f"unknown crash point {parts[1]!r}; choose from {CRASH_POINTS}")
        return cls(int(parts[0]), parts[1], parts[2] if len(parts) > 2 else "raise")

    def check(self, point: str, step_seq: int) -> None:
        if self.fired or point != self.point or step_seq != self.step_seq:
            return
        self.fired = True
        if self.mode == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        raise SimulatedCrash(f"crash at step {step_seq} {point}")


@dataclass
class StepStats:
    executed: int = 0      # steps actually performed during this attempt
    replayed: int = 0      # steps answered from the log
    reexecuted: int = 0    # tool steps with INTENT but no RESULT, called again
    first_exec_at: float | None = None  # wall time of the first executed step


class DurableContext:
    def __init__(self, workflow_id: str, log, tools, llm, recorded: list[dict], start_seq: int = 0,
                 *, idempotency: bool = True, fault: FaultPlan | None = None,
                 cancel: threading.Event | None = None):
        self.workflow_id = workflow_id
        self._log, self._tools, self._llm = log, tools, llm
        self.next_seq = start_seq
        self.idempotency = idempotency
        self.fault = fault
        self.cancel = cancel
        self.stats = StepStats()
        self._intents: dict[int, dict] = {}
        self._results: dict[int, dict] = {}
        for r in recorded:
            if r["type"] == R.STEP_INTENT:
                self._intents[r["step_seq"]] = r["payload"]
            elif r["type"] == R.STEP_RESULT:
                # first result wins; later duplicates can only come from an unfenced zombie
                self._results.setdefault(r["step_seq"], r["payload"])

    # -- public API for agents ----------------------------------------------
    def llm(self, prompt: str, **params: Any) -> str:
        return self._step("llm", "llm", {"prompt": prompt, **params},
                          lambda key, seq: self._llm.complete(prompt, **params))

    def tool(self, name: str, **args: Any) -> dict:
        return self._step("tool", name, args,
                          lambda key, seq: self._tools.call(name, args, key=key,
                                                            workflow_id=self.workflow_id, step_seq=seq))

    def now(self) -> float:
        """Logged clock read: replays return the same time."""
        return self._step("clock", "now", {}, lambda key, seq: time.time())

    # -- the core ------------------------------------------------------------
    def _check(self, point: str, seq: int) -> None:
        if self.fault:
            self.fault.check(point, seq)

    def _step(self, kind: str, name: str, args: dict, fn: Callable[[str | None, int], Any]) -> Any:
        if self.cancel is not None and self.cancel.is_set():
            raise Revoked(self.workflow_id)
        seq = self.next_seq
        self.next_seq += 1
        sig = R.step_signature(kind, name, args)

        recorded = self._results.get(seq)
        if recorded is not None:
            if recorded["sig"] != sig:
                raise NonDeterminismError(
                    f"step {seq}: log has {recorded.get('name')}, agent asked for {name}")
            self.stats.replayed += 1
            return recorded["value"]

        key = R.idempotency_key(self.workflow_id, seq) if self.idempotency else None
        if kind == "tool":
            intent = self._intents.get(seq)
            if intent is not None:
                if intent["sig"] != sig:
                    raise NonDeterminismError(f"step {seq}: intent for {intent['name']}, agent asked for {name}")
                self.stats.reexecuted += 1
            else:
                self._check("before_intent", seq)
                self._log.append([{"type": R.STEP_INTENT, "step_seq": seq,
                                   "payload": {"kind": kind, "name": name, "sig": sig, "key": key, "args": args}}])
                self._check("after_intent", seq)

        if self.stats.first_exec_at is None:
            self.stats.first_exec_at = time.time()
        value = fn(key, seq)
        self._check("after_tool", seq)
        self._log.append([{"type": R.STEP_RESULT, "step_seq": seq,
                           "payload": {"kind": kind, "name": name, "sig": sig, "value": value}}])
        self._check("after_result", seq)
        self.stats.executed += 1
        return value
