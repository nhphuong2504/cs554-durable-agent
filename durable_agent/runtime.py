"""Run (or resume) one workflow to completion.

Recovery = load the latest checkpoint, restore the agent state saved there,
then run the remaining turns. Steps of those turns that are already in the
log are answered from the log, so the agent fast-forwards to where the
previous attempt stopped and continues from there.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

from .context import DurableContext, FaultPlan, StepStats


@dataclass
class RunOutcome:
    result: Any
    stats: StepStats
    resumed_from_turn: int


def run_workflow(agent, log, tools, llm, *, workflow_id: str, input: dict,
                 checkpoint_every: int = 5, idempotency: bool = True,
                 fault: FaultPlan | None = None, cancel: threading.Event | None = None) -> RunOutcome:
    loaded = log.load()
    cp = loaded["checkpoint"]
    if cp:
        state, turn, start_seq = cp["state"], cp["turn"], cp["step_seq"]
    else:
        state, turn, start_seq = agent.init(input), 0, 0
    resumed_from = turn

    ctx = DurableContext(workflow_id, log, tools, llm, loaded["records"], start_seq,
                         idempotency=idempotency, fault=fault, cancel=cancel)
    while not agent.done(state):
        state = agent.step(state, ctx)
        turn += 1
        if checkpoint_every and turn % checkpoint_every == 0:
            # JSON round trip = a deep copy, and proves the state is serialisable
            log.checkpoint(turn, ctx.next_seq, json.loads(json.dumps(state)))

    result = agent.result(state)
    log.complete(result)
    return RunOutcome(result, ctx.stats, resumed_from)
