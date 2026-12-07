"""Single-process mode: log, tools and LLM in one process.

Used by unit tests, the crash-point sweep (experiment E1a) and the overhead
micro-benchmark (E3). Crashes are simulated with ``SimulatedCrash``; a
"recovery" is simply a new call to ``run`` with a fresh lease (epoch).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .agents import get_agent
from .context import FaultPlan
from .llm import MockLLM
from .log_client import LocalLog, NullLog
from .log_store import LogStore
from .runtime import RunOutcome, run_workflow
from .tools import LocalTools, ToolService

MODES = ("durable", "naive", "no_ft")
"""durable = WAL + replay + idempotency keys (our system)
naive   = WAL + replay, but tool calls carry no idempotency key   (baseline B1)
no_ft   = nothing logged, a crash restarts the workflow from zero (baseline B0)"""


@dataclass
class LocalRuntime:
    store: LogStore
    tools: ToolService
    llm: MockLLM

    @classmethod
    def open(cls, directory: str, *, synchronous: str = "FULL", fullfsync: bool = False,
             tool_latency: float = 0.0, llm_latency: float = 0.0) -> "LocalRuntime":
        os.makedirs(directory, exist_ok=True)
        return cls(LogStore(os.path.join(directory, "log.db"), synchronous=synchronous, fullfsync=fullfsync),
                   ToolService(os.path.join(directory, "tools.db"), latency=tool_latency),
                   MockLLM(latency=llm_latency))

    def close(self) -> None:
        self.store.close()
        self.tools.close()

    def submit(self, agent: str, input: dict, workflow_id: str | None = None) -> str:
        return self.store.create_workflow(agent, input, workflow_id)

    def run(self, workflow_id: str, *, mode: str = "durable", checkpoint_every: int = 5,
            fault: FaultPlan | None = None, worker: str = "local") -> RunOutcome:
        """One attempt. Takes a fresh lease, so it also serves as 'recover'."""
        wf = self.store.get_workflow(workflow_id)
        epoch = self.store.assign(workflow_id, worker)
        log = LocalLog(self.store, workflow_id, epoch)
        if mode == "no_ft":
            log = NullLog(log)
        return run_workflow(get_agent(wf["agent"]), log, LocalTools(self.tools), self.llm,
                            workflow_id=workflow_id, input=wf["input"],
                            checkpoint_every=checkpoint_every if mode != "no_ft" else 0,
                            idempotency=(mode == "durable"), fault=fault)
