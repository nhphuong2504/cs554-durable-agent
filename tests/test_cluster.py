"""Integration tests: real processes, real SIGKILL / SIGSTOP."""

from durable_agent import checker
from durable_agent.__main__ import reference_effects
from durable_agent.cluster import Cluster


def test_killed_worker_workflows_finish_elsewhere_exactly_once(tmp_path):
    jobs = {"a": ("research_email", {"topic": "x"}), "b": ("batch_processor", {"n": 3}),
            "c": ("synthetic_chain", {"steps": 12})}
    with Cluster(str(tmp_path), n_workers=3, tool_latency=0.05, heartbeat_timeout=1.0,
                 heartbeat_interval=0.2) as c:
        for wf, (agent, inp) in jobs.items():
            c.submit(agent, inp, wf)
        assert c.wait_until(lambda: c.workflow("c")["log_size"] >= 8, timeout=20)
        victim = c.workflow("c")["owner"]
        c.kill(victim)
        assert c.wait_done(list(jobs), timeout=60)
        assert any(e["kind"] == "worker_dead" and e["worker"] == victim for e in c.events())
        for wf, (agent, inp) in jobs.items():
            rep = checker.check(c.log(wf), c.effects(wf), reference_effects(agent, inp))
            assert checker.ok(rep), (wf, rep)


def test_crash_between_tool_call_and_log_write(tmp_path):
    # worker w1 SIGKILLs itself right after the tool returned, before logging the result
    with Cluster(str(tmp_path), n_workers=0, heartbeat_timeout=1.0, heartbeat_interval=0.2) as c:
        c.start_worker("w1", crash_at="3:after_tool")
        assert c.wait_until(lambda: any(w["alive"] for w in c.api.get("/workers").json()), timeout=15)
        c.submit("synthetic_chain", {"steps": 6, "llm_every": 0}, "z")
        assert c.wait_until(lambda: c.procs["w1"].poll() is not None, timeout=20)
        c.start_worker("w2")
        assert c.wait_done(["z"], timeout=30)
        rep = checker.check(c.log("z"), c.effects("z"), reference_effects("synthetic_chain", {"steps": 6, "llm_every": 0}))
        assert checker.ok(rep), rep


def test_fencing_stops_a_frozen_worker(tmp_path):
    with Cluster(str(tmp_path), n_workers=2, tool_latency=0.1, heartbeat_timeout=0.8,
                 heartbeat_interval=0.2) as c:
        c.submit("synthetic_chain", {"steps": 30, "llm_every": 0}, "z")
        assert c.wait_until(lambda: c.workflow("z")["log_size"] >= 10, timeout=20)
        zombie = c.workflow("z")["owner"]
        c.pause(zombie)
        assert c.wait_until(lambda: c.workflow("z")["epoch"] == 2, timeout=10)
        assert c.wait_until(lambda: c.workflow("z")["log_size"] >= 30, timeout=20)
        c.resume(zombie)
        assert c.wait_done(["z"], timeout=30)
        rep = checker.check(c.log("z"), c.effects("z"), reference_effects("synthetic_chain", {"steps": 30, "llm_every": 0}))
        assert checker.ok(rep), rep
        assert rep["duplicate_log_results"] == 0
