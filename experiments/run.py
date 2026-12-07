"""Experiments E1-E4. Each writes a CSV under results/.

    python experiments/run.py e1a      # crash-point sweep, single process
    python experiments/run.py e1b      # random SIGKILLs on a real cluster
    python experiments/run.py e2       # recovery time breakdown
    python experiments/run.py e3       # logging / checkpoint overhead
    python experiments/run.py e4       # frozen (zombie) worker, fencing on/off
    python experiments/run.py all [--quick]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import random
import statistics
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from durable_agent import checker  # noqa: E402
from durable_agent.__main__ import reference_effects  # noqa: E402
from durable_agent.cluster import Cluster  # noqa: E402
from durable_agent.context import CRASH_POINTS, FaultPlan, SimulatedCrash  # noqa: E402
from durable_agent.local import MODES, LocalRuntime  # noqa: E402

RESULTS = os.path.join(ROOT, "results")


def write_csv(name: str, rows: list[dict]) -> str:
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")
    return path


def summarise(rows: list[dict], by: list[str], fields: list[str]) -> None:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[b] for b in by), []).append(r)
    for k, g in groups.items():
        parts = [f"{f}={sum(float(r[f]) for r in g):g}" for f in fields]
        print(f"  {dict(zip(by, k))} runs={len(g)} " + " ".join(parts))


# -- E1a: every crash point, every mode, in a single process --------------------
E1_WORKLOADS = {
    "research_email": {"topic": "durable execution", "to": "prof@example.edu"},
    "batch_processor": {"n": 4},
    "synthetic_chain": {"steps": 10, "llm_every": 3},
}


def e1a(quick: bool = False) -> None:
    rows = []
    for agent, inp in E1_WORKLOADS.items():
        ref = reference_effects(agent, inp)
        with tempfile.TemporaryDirectory() as d:
            rt = LocalRuntime.open(d)
            wf = rt.submit(agent, inp, "probe")
            rt.run(wf)
            n_steps = 1 + max(r["step_seq"] for r in rt.store.read_log(wf) if r["step_seq"] is not None)
            rt.close()
        for mode, seq, point in itertools.product(MODES, range(n_steps), CRASH_POINTS):
            with tempfile.TemporaryDirectory() as d:
                rt = LocalRuntime.open(d)
                wf = rt.submit(agent, inp, "wf")
                try:
                    rt.run(wf, mode=mode, fault=FaultPlan(seq, point), checkpoint_every=2)
                    crashed = False
                except SimulatedCrash:
                    crashed = True
                    rt.run(wf, mode=mode, checkpoint_every=2)
                rep = checker.check(rt.store.read_log(wf), rt.tools.effects(wf), ref)
                rt.close()
            if not crashed:  # e.g. an "intent" point on an LLM step: no crash happened
                continue
            rows.append({"agent": agent, "mode": mode, "step_seq": seq, "point": point,
                         "correct": int(checker.ok(rep)), "lost_steps": rep["lost_steps"],
                         "duplicate_side_effects": rep["duplicate_side_effects"],
                         "extra_tool_executions": rep["extra_tool_executions"]})
    write_csv("e1a_crash_points.csv", rows)
    summarise(rows, ["mode"], ["correct", "lost_steps", "duplicate_side_effects", "extra_tool_executions"])


# -- E1b: random SIGKILLs on a real cluster --------------------------------------
def e1b(quick: bool = False) -> None:
    runs = 8 if quick else 30
    agent, inp = "batch_processor", {"n": 6}
    ref = reference_effects(agent, inp)
    rng = random.Random(554)
    rows = []
    for mode in MODES:
        with tempfile.TemporaryDirectory() as d, \
                Cluster(d, n_workers=3, mode=mode, tool_latency=0.05, heartbeat_timeout=0.6,
                        heartbeat_interval=0.15) as c:
            spare = 100
            for run in range(runs):
                wf = c.submit(agent, inp, f"{mode}-{run}")
                kills = rng.choice([1, 2, 3])
                done_kills = 0
                for _ in range(kills):
                    time.sleep(rng.uniform(0.05, 0.9))
                    info = c.workflow(wf)
                    if info["status"] != "running" or not info["owner"]:
                        continue
                    c.kill(info["owner"])
                    done_kills += 1
                    spare += 1
                    c.start_worker(f"w{spare}")  # keep the pool at 3 workers
                ok_done = c.wait_done([wf], timeout=60)
                rep = checker.check(c.log(wf), c.effects(wf), ref)
                rows.append({"mode": mode, "run": run, "kills": done_kills, "completed": int(ok_done),
                             "correct": int(checker.ok(rep)), "lost_steps": rep["lost_steps"],
                             "duplicate_side_effects": rep["duplicate_side_effects"],
                             "extra_tool_executions": rep["extra_tool_executions"]})
                print(f"  e1b {mode} run {run}: kills={done_kills} dup={rep['duplicate_side_effects']} "
                      f"lost={rep['lost_steps']} extra={rep['extra_tool_executions']}")
    write_csv("e1b_random_kills.csv", rows)
    summarise(rows, ["mode"], ["kills", "correct", "lost_steps", "duplicate_side_effects", "extra_tool_executions"])


# -- E2: recovery time ------------------------------------------------------------
def recovery_once(c: Cluster, wf: str, n: int, frac: float = 0.6) -> dict:
    c.submit("synthetic_chain", {"steps": n, "llm_every": 0}, wf)
    assert c.wait_until(lambda: c.workflow(wf)["log_size"] >= int(2 * n * frac), timeout=120)
    victim = c.workflow(wf)["owner"]
    t_kill = c.kill(victim)
    assert c.wait_done([wf], timeout=120)
    ev = [e for e in c.events(since=t_kill) if e.get("workflow_id") == wf or e.get("worker") == victim]
    t_dead = next(e["ts"] for e in ev if e["kind"] == "worker_dead" and e["worker"] == victim)
    assigned = next(e for e in ev if e["kind"] == "assigned" and e["ts"] >= t_dead)
    t_loaded = next(e["ts"] for e in ev if e["kind"] == "loaded" and e["ts"] >= assigned["ts"])
    t_resumed = next(e["ts"] for e in ev if e["kind"] == "first_append" and e["epoch"] == assigned["epoch"])
    return {"detect_s": t_dead - t_kill, "reassign_s": t_loaded - t_dead, "replay_s": t_resumed - t_loaded,
            "total_s": t_resumed - t_kill, "victim": victim}


def e2(quick: bool = False) -> None:
    reps = 2 if quick else 3
    rows = []
    # (a) failure-detection timeout T, heartbeat every T/4
    for T in ([0.5, 2.0] if quick else [0.5, 1.0, 2.0, 4.0]):
        with tempfile.TemporaryDirectory() as d, \
                Cluster(d, n_workers=3, tool_latency=0.005, heartbeat_timeout=T, heartbeat_interval=T / 4) as c:
            for r in range(reps):
                m = recovery_once(c, f"T{T}-{r}", 100)
                c.start_worker(f"r{r}")
                rows.append({"sweep": "timeout", "timeout_s": T, "steps": 100, "checkpoint_every": 5, "rep": r,
                             **{k: round(v, 4) for k, v in m.items() if k != "victim"}})
                print("  e2", rows[-1])
    # (b) workflow length N x checkpoint interval K, T fixed
    for K in [0, 5, 25]:
        with tempfile.TemporaryDirectory() as d, \
                Cluster(d, n_workers=3, tool_latency=0.0, heartbeat_timeout=1.0, heartbeat_interval=0.25,
                        checkpoint_every=K) as c:
            for N, r in itertools.product([50, 200] if quick else [50, 100, 200, 400], range(reps)):
                m = recovery_once(c, f"K{K}-N{N}-{r}", N)
                c.start_worker(f"r{N}-{r}")
                rows.append({"sweep": "length", "timeout_s": 1.0, "steps": N, "checkpoint_every": K, "rep": r,
                             **{k: round(v, 4) for k, v in m.items() if k != "victim"}})
                print("  e2", rows[-1])
    write_csv("e2_recovery.csv", rows)


# -- E3: overhead ---------------------------------------------------------------
def time_local(mode: str, synchronous: str, K: int, latency: float, n: int, fullfsync: bool = False) -> dict:
    with tempfile.TemporaryDirectory(dir=ROOT) as d:  # on the project's disk, not a RAM-backed /tmp
        rt = LocalRuntime.open(d, synchronous=synchronous, fullfsync=fullfsync, tool_latency=latency)
        wf = rt.submit("synthetic_chain", {"steps": n, "llm_every": 0}, "wf")
        t0 = time.perf_counter()
        rt.run(wf, mode=mode, checkpoint_every=K)
        dt = time.perf_counter() - t0
        log_bytes = sum(len(str(r["payload"])) for r in rt.store.read_log(wf))
        rt.close()
    return {"ms_per_step": 1000 * dt / n, "log_bytes_per_step": log_bytes / n}


def e3(quick: bool = False) -> None:
    reps, n = (3, 100) if quick else (9, 200)
    configs = [("no_ft", "FULL", 0, False, "no fault tolerance (B0)"),
               ("durable", "OFF", 0, False, "WAL, no fsync"),
               ("durable", "NORMAL", 0, False, "WAL, sync NORMAL"),
               ("durable", "FULL", 0, False, "WAL, sync FULL"),
               ("durable", "FULL", 0, True, "WAL, sync FULL + fullfsync"),
               ("durable", "FULL", 5, False, "WAL FULL + checkpoint K=5"),
               ("durable", "FULL", 1, False, "WAL FULL + checkpoint K=1")]
    rows = []
    for latency in [0.0, 0.001, 0.01]:
        for mode, sync, K, full, label in configs:
            ms = [time_local(mode, sync, K, latency, n, full) for _ in range(reps)]
            rows.append({"setting": "local", "platform": sys.platform, "tool_latency_ms": latency * 1000, "config": label,
                         "ms_per_step_median": round(statistics.median(m["ms_per_step"] for m in ms), 4),
                         "ms_per_step_min": round(min(m["ms_per_step"] for m in ms), 4),
                         "log_bytes_per_step": round(ms[0]["log_bytes_per_step"], 1)})
            print("  e3", rows[-1])
    # end to end through HTTP on the cluster
    for mode in ["no_ft", "durable"]:
        with tempfile.TemporaryDirectory() as d, Cluster(d, n_workers=1, mode=mode, tool_latency=0.0) as c:
            times = []
            for r in range(reps):
                t0 = time.time()
                wf = c.submit("synthetic_chain", {"steps": n, "llm_every": 0}, f"{mode}-{r}")
                c.wait_done([wf], timeout=120)
                ev = [e for e in c.events(since=t0) if e.get("workflow_id") == wf]
                t_start = next(e["ts"] for e in ev if e["kind"] == "assigned")
                t_end = next(e["ts"] for e in ev if e["kind"] == "completed")
                times.append(1000 * (t_end - t_start) / n)
        rows.append({"setting": "cluster", "platform": sys.platform, "tool_latency_ms": 0.0,
                     "config": "no fault tolerance (B0)" if mode == "no_ft" else "WAL, sync FULL + checkpoint K=5",
                     "ms_per_step_median": round(statistics.median(times), 4),
                     "ms_per_step_min": round(min(times), 4), "log_bytes_per_step": ""})
        print("  e3", rows[-1])
    write_csv("e3_overhead.csv", rows)


# -- E4: frozen worker (zombie), fencing on/off --------------------------------------
def e4(quick: bool = False) -> None:
    reps = 3 if quick else 5
    n = 40
    ref = reference_effects("synthetic_chain", {"steps": n, "llm_every": 0})
    rows = []
    for fencing in [True, False]:
        with tempfile.TemporaryDirectory() as d, \
                Cluster(d, n_workers=2, fencing=fencing, tool_latency=0.1, heartbeat_timeout=0.8,
                        heartbeat_interval=0.2) as c:
            for r in range(reps):
                wf = f"{'fenced' if fencing else 'unfenced'}-{r}"
                c.submit("synthetic_chain", {"steps": n, "llm_every": 0}, wf)
                assert c.wait_until(lambda: c.workflow(wf)["log_size"] >= 20, timeout=30)
                zombie = c.workflow(wf)["owner"]
                c.pause(zombie)
                assert c.wait_until(lambda: c.workflow(wf)["epoch"] >= 2 and c.workflow(wf)["log_size"] >= 30,
                                    timeout=30)
                c.resume(zombie)
                c.wait_done([wf], timeout=60)
                time.sleep(1.0)  # let the zombie finish whatever it still does
                log = c.log(wf)
                first_new = min(x["seq"] for x in log if x["epoch"] >= 2)
                rep = checker.check(log, c.effects(wf), ref)
                rows.append({
                    "fencing": int(fencing), "rep": r,
                    "stale_writes_rejected": sum(1 for e in c.events() if e["kind"] == "stale_rejected"
                                                 and e["workflow_id"] == wf),
                    "stale_writes_accepted": sum(1 for x in log if x["epoch"] == 1 and x["seq"] > first_new),
                    "duplicate_log_results": rep["duplicate_log_results"],
                    "duplicate_side_effects": rep["duplicate_side_effects"],
                    "done_records": sum(1 for x in log if x["type"] == "DONE"),
                    "correct": int(checker.ok(rep) and rep["duplicate_log_results"] == 0),
                })
                print("  e4", rows[-1])
                c.resume(zombie)
    write_csv("e4_zombie.csv", rows)
    summarise(rows, ["fencing"], ["stale_writes_rejected", "stale_writes_accepted", "duplicate_log_results",
                                  "duplicate_side_effects", "correct"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["e1a", "e1b", "e2", "e3", "e4", "all"])
    p.add_argument("--quick", action="store_true", help="fewer repetitions")
    a = p.parse_args()
    todo = ["e1a", "e1b", "e2", "e3", "e4"] if a.which == "all" else [a.which]
    for name in todo:
        t0 = time.time()
        print(f"== {name} ==")
        globals()[name](a.quick)
        print(f"== {name} took {time.time() - t0:.0f}s ==")


if __name__ == "__main__":
    main()
