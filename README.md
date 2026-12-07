# durable-agent: a fault-tolerant durable execution runtime for LLM agent workflows

LLM agents run multi-step loops (plan, call tools, read results, repeat). If the process
running an agent crashes half way, restarting from scratch wastes work, and naive retry
can repeat tool calls that have real side effects (an email sent twice, a card charged twice).

This project is a small Python middleware that makes such workflows survive crashes:

* every LLM and tool step is recorded in a **write-ahead log** before its result is used;
* agent state is **checkpointed** every K turns; recovery = latest checkpoint + replay of the log suffix;
* tool calls carry deterministic **idempotency keys**, so a step re-executed after a crash
  does not repeat its side effect (**effectively-once** execution);
* a **coordinator** detects dead workers with **heartbeats** and moves their workflows to
  healthy workers; every move bumps an **epoch** that fences off writes from a worker that
  was only frozen, not dead.

LLM responses are mocked deterministically, so everything runs on a laptop without a GPU or API key.

## Architecture

```
            submit
 client ─────────────▶ ┌──────────────── coordinator (FastAPI) ────────────────┐
                       │ scheduler: leases + epochs   failure detector: hb ≤ T │
                       │ durable store (SQLite, WAL): workflows · log · ckpts  │
                       └──────▲──────────────────────▲───────────────────▲─────┘
             heartbeat, log   │                      │                   │
                       ┌──────┴─────┐          ┌─────┴──────┐     ┌──────┴─────┐
                       │  worker 1  │          │  worker 2  │ ... │  worker N  │   separate OS processes
                       │ agent+ctx  │          │ agent+ctx  │     │ agent+ctx  │
                       └──────┬─────┘          └────────────┘     └────────────┘
                              │ tool call + Idempotency key
                       ┌──────▼─────────────────────────┐   ┌──────────────┐
                       │ tool service (FastAPI, SQLite) │   │  Mock LLM    │ (in each worker)
                       │ dedup table key → response     │   └──────────────┘
                       │ effects table = ground truth   │
                       └────────────────────────────────┘
```

| Module | Responsibility |
| --- | --- |
| `durable_agent/log_store.py` | SQLite store: workflows, append-only log, checkpoints; epoch fencing inside each transaction |
| `durable_agent/context.py` | `DurableContext`: `ctx.llm()`, `ctx.tool()`, `ctx.now()`; replay-or-execute, 3-phase tool protocol, non-determinism check, crash-point injection |
| `durable_agent/runtime.py` | `run_workflow`: restore checkpoint, run turns, checkpoint every K turns, complete |
| `durable_agent/log_client.py` | `LocalLog` (in-process), `HttpLog` (via coordinator), `NullLog` (baseline B0) |
| `durable_agent/coordinator.py` | Heartbeats, failure detector, least-loaded scheduler, lease/epoch, HTTP API, event trace |
| `durable_agent/worker.py` | Heartbeat loop, pulls assignments, runs workflows in threads, honours revocations |
| `durable_agent/tools/` | Simulated tools (`search`, `send_email`, `write_file`, `charge`, `record`) with key dedup |
| `durable_agent/llm.py` | `MockLLM` (deterministic, configurable latency), `CachedLLM` (record/replay) |
| `durable_agent/agents.py` | Example agents: `research_email`, `batch_processor`, `synthetic_chain` |
| `durable_agent/checker.py` | Correctness oracle: no lost step, no duplicated side effect |
| `durable_agent/cluster.py` | Starts/kills/freezes a local multi-process cluster (demo, tests, experiments) |
| `experiments/` | `run.py` (E1–E4) and `plots.py` (figures in `results/`) |

### How a tool step works

```
STEP_INTENT(step_seq, tool, args-signature, key)  ─▶ log      (1)
tool call with key = sha256(workflow_id:step_seq)  ─▶ tool    (2)   tool: key seen? return stored response
STEP_RESULT(step_seq, value)                        ─▶ log      (3)
```

A crash between (2) and (3) leaves an INTENT without a RESULT. On recovery the step is
called again with the same key and the tool service returns the original response instead
of acting twice. LLM and clock steps are logged as RESULT only, so a replay sees exactly
the answers the first attempt saw, even with a non-deterministic real LLM.

### Writing an agent

Agents are explicit loops over a JSON state, so the state can be checkpointed:

```python
class MyAgent(Agent):
    name = "my_agent"
    def init(self, input):  return {"i": 0, "done": False}
    def step(self, s, ctx):                      # one turn
        plan = ctx.llm(f"PLAN: {s['i']}")
        ctx.tool("send_email", to="a@b.c", body=plan)
        s["i"] += 1; s["done"] = s["i"] == 3
        return s
```

`step` must be deterministic given the state and what `ctx` returns (use `ctx.now()`,
not `time.time()`). If replay asks for a different step than the log holds, the runtime
raises `NonDeterminismError` instead of silently diverging.

## User guide

### Requirements

Python 3.10+ on Linux or macOS. Dependencies: `fastapi`, `uvicorn`, `httpx`, `pydantic`
(runtime), `pytest`, `matplotlib` (tests and figures).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 1. One-command demo

```bash
python -m durable_agent demo
```

Starts a coordinator, a tool service and 3 workers as separate processes, submits two
workflows, `kill -9`s the worker running the first one half way, and checks the result
against a fault-free reference run. Expected output (timings vary):

```
[demo] 'report' is half way (6 log records) on w1: kill -9 w1
   +  2.99s  worker_dead  {'worker': 'w1', 'silent_for': 2.043}
   +  3.00s  assigned     {'workflow_id': 'report', 'worker': 'w2', 'epoch': 2}
   +  3.57s  completed    {'workflow_id': 'report'}
   report   status=done  lost=0 duplicated side effects=0 tool executions=5 (reference 5)
[demo] PASS: every step ran, no side effect ran twice
```

Run `python -m durable_agent demo --mode naive` to watch the same scenario without
idempotency keys.

### 2. Run the components by hand (four terminals)

```bash
python -m durable_agent coordinator --db log.db --port 8000 --heartbeat-timeout 2
python -m durable_agent tools --db tools.db --port 8001 --latency 0.5
python -m durable_agent worker --id w1
python -m durable_agent worker --id w2

python -m durable_agent submit --agent research_email --input '{"topic": "consensus", "to": "me@x.edu"}'
python -m durable_agent status                 # workflows, owners, epochs, workers
# kill -9 the worker that owns the workflow, then:
python -m durable_agent status                 # the workflow moves to the other worker
python -m durable_agent effects                # every side effect happened once
```

Worker options: `--mode durable|naive|no_ft`, `--checkpoint-every K`, `--llm-latency S`,
`--crash-at STEP:POINT` (kill itself at a precise point, e.g. `3:after_tool`; points are
`before_intent`, `after_intent`, `after_tool`, `after_result`).

### 3. Single-process mode

```bash
python -m durable_agent local --dir run1 --agent research_email --crash-at 6:after_tool
# CRASHED: crash at step 6 after_tool. Run the same command without --crash-at to recover.
python -m durable_agent local --dir run1 --agent research_email
# resumed from turn 5; steps executed=1 replayed=0 re-executed=1
```

### 4. Tests

```bash
python -m pytest -q
```

`tests/test_core.py` crashes every agent at every step and crash point and checks
exactly-once recovery; `tests/test_cluster.py` uses real processes, `SIGKILL` and `SIGSTOP`.

### 5. Experiments

```bash
python experiments/run.py all          # about 10-15 minutes; add --quick for a smaller run
python experiments/plots.py            # figures into results/
```

## Results

Measured on the author's Mac laptop (macOS) with every process on one machine; raw data in
`results/*.csv`. Timings at millisecond scale are noisy, so medians are reported.

**E1 – correctness under failures.** A run is correct when the workflow completes with no lost step
and no duplicated side effect (ground truth: the tool service's `effects` table).

| System | E1a: every crash point (112 crashes) | E1b: 1–3 random SIGKILLs per workflow (30 workflows) |
| --- | --- | --- |
| Durable (ours) | 112/112 correct, 0 duplicates | 30/30 correct, 0 duplicates (55 kills) |
| B1 naive retry (log, no keys) | 92/112 correct, 20 duplicates | 4/30 correct, 28 duplicates (55 kills) |
| B0 no fault tolerance | 26/112 correct, 396 duplicates | 4/30 correct, 191 duplicates (60 kills) |

No system lost a step (every workflow finishes); the baselines pay in repeated side effects.
B1 fails exactly at crashes between the tool call and the log write: a log alone is not
enough, the idempotency key closes that window.

![E1](results/fig_e1_correctness.png)

**E2 – recovery time** (SIGKILL → first new step on another worker, 100-step workflow):

| Heartbeat timeout T | Detection | Reassign + pick-up | Load + replay | Total |
| --- | --- | --- | --- | --- |
| 0.5 s | 0.45 s | 0.11 s | 2.9 ms | 0.56 s |
| 1 s | 0.91 s | 0.09 s | 5.3 ms | 1.00 s |
| 2 s | 1.91 s | 0.30 s | 7.6 ms | 2.21 s |
| 4 s | 3.39 s | 0.44 s | 7.8 ms | 3.83 s |

Failure detection dominates; load + replay stays under 10 ms for workflows of 50–400 steps,
with or without checkpoints (the mock agent's turns are trivial to re-run).

![E2](results/fig_e2_recovery_breakdown.png) ![E2](results/fig_e2_replay_vs_length.png)

**E3 – overhead** (median ms per step over 9 runs, 200-step workflow, in process):

| Configuration | Tools 0 ms | Tools 1 ms | Tools 10 ms |
| --- | --- | --- | --- |
| B0 no fault tolerance | 0.13 | 1.65 | 12.78 |
| Log, `synchronous=FULL` (default) | 0.39 | 2.15 | 13.70 |
| Log FULL + checkpoint every turn | 0.44 | 2.19 | 13.94 |
| Log FULL + `--fullfsync` (power-loss safe on macOS) | 6.57 | 7.96 | 22.75 |

The default adds 0.26–0.92 ms per step (7 % once tools take 10 ms). Through HTTP on the
cluster a step costs 4.82 ms instead of 2.30 ms (two log round trips per tool step). Each
step adds about 260 bytes of log. **macOS caveat:** `fsync()` on macOS does not flush the
drive cache, so `synchronous=FULL` is cheap but not power-loss safe. `--fullfsync`
(`PRAGMA fullfsync`) makes it safe at about 3–5 ms per commit. Batching the RESULT of one step
with the INTENT of the next would halve the number of commits.

![E3](results/fig_e3_overhead.png)

**E4 – frozen worker (SIGSTOP, reassignment, SIGCONT), 5 runs each.**

| Fencing | Stale writes rejected | Stale writes accepted | Duplicate log results | Duplicate side effects |
| --- | --- | --- | --- | --- |
| on | 5 | 0 | 0 | 0 |
| off | 0 | 15 | 10 | 0 |

Without fencing the woken-up worker keeps writing into a log that already belongs to another
worker. Idempotency keys still prevent duplicate side effects, but the log is corrupted.

## Assumptions and limitations

* Workers fail by crashing or freezing (crash-stop, plus pauses). The coordinator and its
  disk do not fail; the coordinator is a single point of failure (a replicated log, e.g.
  Raft, would remove it).
* Tools must accept an idempotency key. For a real external API without one, the 3-phase
  protocol still detects the uncertain step, but cannot make it effectively-once.
* Everything runs on one machine; the network is the loopback interface.
* On macOS, power-loss durability needs `--fullfsync` on the coordinator (slower commits).
* Agent turns must be deterministic given the state and the logged step results.
* The LLM is mocked; `CachedLLM` can wrap a real client to record once and replay offline.

## References

* C. Mohan et al., "ARIES: A Transaction Recovery Method…", ACM TODS, 1992 – write-ahead logging.
* T. D. Chandra, S. Toueg, "Unreliable Failure Detectors for Reliable Distributed Systems", JACM, 1996.
* C. Gray, D. Cheriton, "Leases: An Efficient Fault-Tolerant Mechanism…", SOSP, 1989.
* E. N. Elnozahy et al., "A Survey of Rollback-Recovery Protocols in Message-Passing Systems", ACM Computing Surveys, 2002.
* M. Kleppmann, *Designing Data-Intensive Applications*, O'Reilly, 2017 – fencing tokens.
* Temporal, DBOS, Azure Durable Functions, Restate – durable execution systems that inspired the design.
* Stripe API documentation, "Idempotent requests".
* Libraries: FastAPI, Uvicorn, HTTPX, Pydantic, SQLite (Python `sqlite3`), pytest, Matplotlib.
