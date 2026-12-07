"""Command line entry point: ``python -m durable_agent <command> ...``"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time


def cmd_coordinator(a) -> None:
    import uvicorn

    from .coordinator import Coordinator, create_app
    from .log_store import LogStore

    store = LogStore(a.db, synchronous=a.synchronous, fencing=not a.no_fencing, fullfsync=a.fullfsync)
    coord = Coordinator(store, heartbeat_timeout=a.heartbeat_timeout)
    uvicorn.run(create_app(coord), host=a.host, port=a.port, log_level="warning")


def cmd_tools(a) -> None:
    import uvicorn

    from .tools.server import create_app
    from .tools.service import ToolService

    uvicorn.run(create_app(ToolService(a.db, latency=a.latency)), host=a.host, port=a.port, log_level="warning")


def cmd_worker(a) -> None:
    from .worker import Worker

    Worker(a.id, a.coordinator, a.tools, capacity=a.capacity, heartbeat_interval=a.heartbeat_interval,
           mode=a.mode, checkpoint_every=a.checkpoint_every, llm_latency=a.llm_latency,
           crash_at=a.crash_at).serve()


def cmd_submit(a) -> None:
    import httpx

    r = httpx.post(f"{a.coordinator}/workflows",
                   json={"agent": a.agent, "input": json.loads(a.input), "workflow_id": a.workflow_id})
    r.raise_for_status()
    print(r.json()["workflow_id"])


def cmd_status(a) -> None:
    import httpx

    if a.workflow_id:
        print(json.dumps(httpx.get(f"{a.coordinator}/workflows/{a.workflow_id}").json(), indent=2))
        return
    for wf in httpx.get(f"{a.coordinator}/workflows").json():
        print(f"{wf['id']:<16} {wf['agent']:<16} {wf['status']:<8} epoch={wf['epoch']} owner={wf['owner']}")
    for w in httpx.get(f"{a.coordinator}/workers").json():
        print(f"worker {w['worker_id']:<6} alive={w['alive']} last heartbeat {w['since_heartbeat']}s ago")


def cmd_effects(a) -> None:
    import httpx

    for e in httpx.get(f"{a.tools}/effects", params={"workflow_id": a.workflow_id} if a.workflow_id else {}).json():
        print(f"#{e['id']:<4} {e['workflow_id']:<14} step {e['step_seq']:<3} {e['tool']:<11} {json.dumps(e['args'])[:70]}")


def cmd_local(a) -> None:
    from .context import FaultPlan, SimulatedCrash
    from .local import LocalRuntime

    rt = LocalRuntime.open(a.dir)
    try:
        rt.store.get_workflow(a.workflow_id)
        print(f"resuming {a.workflow_id}")
    except KeyError:
        rt.submit(a.agent, json.loads(a.input), a.workflow_id)
        print(f"created {a.workflow_id}")
    try:
        out = rt.run(a.workflow_id, mode=a.mode, checkpoint_every=a.checkpoint_every,
                     fault=FaultPlan.parse(a.crash_at))
    except SimulatedCrash as e:
        print(f"CRASHED: {e}. Run the same command without --crash-at to recover.")
        sys.exit(1)
    s = out.stats
    print(f"done: {json.dumps(out.result)}")
    print(f"resumed from turn {out.resumed_from_turn}; steps executed={s.executed} "
          f"replayed={s.replayed} re-executed={s.reexecuted}")
    print(f"side effects recorded by the tool service: "
          f"{sum(e['side_effect'] for e in rt.tools.effects(a.workflow_id))}")


def reference_effects(agent: str, input: dict) -> list[dict]:
    """Side effects of a fault-free single-process run (the checker's oracle)."""
    from .local import LocalRuntime

    with tempfile.TemporaryDirectory() as d:
        rt = LocalRuntime.open(d)
        wf = rt.submit(agent, input, "ref")
        rt.run(wf)
        effects = rt.tools.effects(wf)
        rt.close()
    return effects


def cmd_demo(a) -> None:
    from . import checker
    from .cluster import Cluster

    workdir = a.workdir or tempfile.mkdtemp(prefix="durable-demo-")
    jobs = {"report": ("research_email", {"topic": "durable execution", "to": "prof@example.edu"}),
            "billing": ("batch_processor", {"n": 4})}
    print(f"[demo] starting coordinator, tool service and 3 workers (logs in {workdir})")
    with Cluster(workdir, n_workers=3, tool_latency=0.25, mode=a.mode) as c:
        t0 = time.time()
        for wf, (agent, inp) in jobs.items():
            c.submit(agent, inp, wf)
            print(f"[demo] submitted {wf} ({agent})")
        c.wait_until(lambda: c.workflow("report")["log_size"] >= 6, timeout=30)
        victim = c.workflow("report")["owner"]
        print(f"[demo] 'report' is half way ({c.workflow('report')['log_size']} log records) on {victim}: kill -9 {victim}")
        c.kill(victim)
        c.wait_done(list(jobs), timeout=60)
        print("[demo] coordinator events:")
        for e in c.events():
            if e["kind"] in ("worker_dead", "released", "assigned", "completed"):
                rest = {k: v for k, v in e.items() if k not in ("ts", "kind")}
                print(f"   +{e['ts'] - t0:6.2f}s  {e['kind']:<12} {rest}")
        print("[demo] correctness check against a fault-free reference run:")
        all_ok = True
        for wf, (agent, inp) in jobs.items():
            rep = checker.check(c.log(wf), c.effects(wf), reference_effects(agent, inp))
            all_ok &= checker.ok(rep)
            print(f"   {wf:<8} status={c.workflow(wf)['status']:<5} lost={rep['lost_steps']} "
                  f"duplicated side effects={rep['duplicate_side_effects']} "
                  f"tool executions={rep['tool_executions']} (reference {rep['reference_tool_executions']})")
        print("[demo] PASS: every step ran, no side effect ran twice" if all_ok
              else "[demo] FAIL: see the counts above")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="durable_agent", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("coordinator", help="run the coordinator (log + failure detector)")
    s.add_argument("--db", default="log.db")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--heartbeat-timeout", type=float, default=2.0)
    s.add_argument("--synchronous", default="FULL", choices=["OFF", "NORMAL", "FULL"])
    s.add_argument("--no-fencing", action="store_true", help="accept writes from stale epochs (for E4)")
    s.add_argument("--fullfsync", action="store_true", help="macOS: flush the drive cache on every commit")
    s.set_defaults(fn=cmd_coordinator)

    s = sub.add_parser("tools", help="run the simulated tool service")
    s.add_argument("--db", default="tools.db")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8001)
    s.add_argument("--latency", type=float, default=0.0, help="seconds per tool call")
    s.set_defaults(fn=cmd_tools)

    s = sub.add_parser("worker", help="run a worker")
    s.add_argument("--id", required=True)
    s.add_argument("--coordinator", default="http://127.0.0.1:8000")
    s.add_argument("--tools", default="http://127.0.0.1:8001")
    s.add_argument("--capacity", type=int, default=2)
    s.add_argument("--heartbeat-interval", type=float, default=0.5)
    s.add_argument("--mode", default="durable", choices=["durable", "naive", "no_ft"])
    s.add_argument("--checkpoint-every", type=int, default=5)
    s.add_argument("--llm-latency", type=float, default=0.0)
    s.add_argument("--crash-at", help="kill this worker at STEP:POINT of its first workflow")
    s.set_defaults(fn=cmd_worker)

    s = sub.add_parser("submit", help="submit a workflow")
    s.add_argument("--coordinator", default="http://127.0.0.1:8000")
    s.add_argument("--agent", required=True)
    s.add_argument("--input", default="{}")
    s.add_argument("--workflow-id")
    s.set_defaults(fn=cmd_submit)

    s = sub.add_parser("status", help="show workflows and workers")
    s.add_argument("--coordinator", default="http://127.0.0.1:8000")
    s.add_argument("workflow_id", nargs="?")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("effects", help="list side effects recorded by the tool service")
    s.add_argument("--tools", default="http://127.0.0.1:8001")
    s.add_argument("--workflow-id")
    s.set_defaults(fn=cmd_effects)

    s = sub.add_parser("local", help="run/resume a workflow in a single process")
    s.add_argument("--dir", default="local-run")
    s.add_argument("--agent", default="research_email")
    s.add_argument("--input", default="{}")
    s.add_argument("--workflow-id", default="wf-local")
    s.add_argument("--mode", default="durable", choices=["durable", "naive", "no_ft"])
    s.add_argument("--checkpoint-every", type=int, default=5)
    s.add_argument("--crash-at", help="simulate a crash at STEP:POINT, e.g. 6:after_tool")
    s.set_defaults(fn=cmd_local)

    s = sub.add_parser("demo", help="start a cluster, kill a worker mid-workflow, check the outcome")
    s.add_argument("--workdir")
    s.add_argument("--mode", default="durable", choices=["durable", "naive", "no_ft"])
    s.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    a.fn(a)


if __name__ == "__main__":
    main()
