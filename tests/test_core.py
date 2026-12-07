import itertools

import pytest

from durable_agent import checker
from durable_agent import records as R
from durable_agent.context import CRASH_POINTS, FaultPlan, NonDeterminismError, SimulatedCrash
from durable_agent.local import LocalRuntime
from durable_agent.log_store import StaleEpochError

AGENTS = {
    "research_email": {"topic": "durable execution", "to": "a@b.c"},
    "batch_processor": {"n": 3},
    "synthetic_chain": {"steps": 6, "llm_every": 2},
}


def reference(tmp_path, agent, input):
    rt = LocalRuntime.open(str(tmp_path / "ref"))
    wf = rt.submit(agent, input, "wf-1")
    rt.run(wf)
    out = rt.store.read_log(wf), rt.tools.effects(wf)
    rt.close()
    return out


def crash_then_recover(directory, agent, input, fault, mode="durable", checkpoint_every=2):
    rt = LocalRuntime.open(directory)
    wf = rt.submit(agent, input, "wf-1")
    crashed = False
    try:
        rt.run(wf, mode=mode, fault=fault, checkpoint_every=checkpoint_every)
    except SimulatedCrash:
        crashed = True
        rt.run(wf, mode=mode, checkpoint_every=checkpoint_every)  # recovery attempt
    out = rt.store.read_log(wf), rt.tools.effects(wf), crashed
    rt.close()
    return out


@pytest.mark.parametrize("agent", AGENTS)
def test_every_crash_point_recovers_exactly_once(tmp_path, agent):
    ref_log, ref_effects = reference(tmp_path, agent, AGENTS[agent])
    n_steps = 1 + max(r["step_seq"] for r in ref_log if r["step_seq"] is not None)
    crashes = 0
    for seq, point in itertools.product(range(n_steps), CRASH_POINTS):
        log, effects, crashed = crash_then_recover(
            str(tmp_path / f"{seq}-{point}"), agent, AGENTS[agent], FaultPlan(seq, point))
        crashes += crashed
        report = checker.check(log, effects, ref_effects)
        assert checker.ok(report), (seq, point, report)
        assert report["duplicate_log_results"] == 0
    assert crashes >= n_steps * 2  # every step has at least after_tool / after_result


def test_naive_retry_duplicates_when_crash_between_tool_and_result(tmp_path):
    _, ref_effects = reference(tmp_path, "research_email", AGENTS["research_email"])
    send_seq = next(e["step_seq"] for e in ref_effects if e["tool"] == "send_email")
    log, effects, _ = crash_then_recover(str(tmp_path / "naive"), "research_email",
                                         AGENTS["research_email"], FaultPlan(send_seq, "after_tool"),
                                         mode="naive")
    report = checker.check(log, effects, ref_effects)
    assert report["duplicate_side_effects"] == 1  # the email went out twice


def test_no_ft_restarts_from_scratch_and_duplicates(tmp_path):
    _, ref_effects = reference(tmp_path, "batch_processor", AGENTS["batch_processor"])
    log, effects, _ = crash_then_recover(str(tmp_path / "noft"), "batch_processor",
                                         AGENTS["batch_processor"], FaultPlan(5, "after_result"),
                                         mode="no_ft")
    report = checker.check(log, effects, ref_effects)
    assert report["duplicate_side_effects"] > 0
    assert report["extra_tool_executions"] > 0


def test_recovery_starts_from_latest_checkpoint(tmp_path):
    rt = LocalRuntime.open(str(tmp_path))
    wf = rt.submit("synthetic_chain", {"steps": 20, "llm_every": 0})
    with pytest.raises(SimulatedCrash):
        rt.run(wf, fault=FaultPlan(15, "after_result"), checkpoint_every=5)
    out = rt.run(wf, checkpoint_every=5)
    # checkpoint after 15 turns covers steps 0..14; step 15 is in the log suffix
    assert out.resumed_from_turn == 15
    assert out.stats.replayed == 1 and out.stats.executed == 4  # steps 16..19
    rt.close()


def test_stale_epoch_is_fenced(tmp_path):
    rt = LocalRuntime.open(str(tmp_path))
    wf = rt.submit("synthetic_chain", {"steps": 3})
    old = rt.store.assign(wf, "w1")
    new = rt.store.assign(wf, "w2")
    assert new == old + 1
    with pytest.raises(StaleEpochError):
        rt.store.append(wf, old, [{"type": R.STEP_RESULT, "step_seq": 0, "payload": {}}])
    rt.store.append(wf, new, [{"type": R.STEP_RESULT, "step_seq": 0, "payload": {}}])
    rt.close()


def test_nondeterministic_agent_is_detected(tmp_path):
    rt = LocalRuntime.open(str(tmp_path))
    wf = rt.submit("synthetic_chain", {"steps": 3, "llm_every": 0})
    with pytest.raises(SimulatedCrash):
        rt.run(wf, fault=FaultPlan(1, "after_result"), checkpoint_every=0)
    # tamper with the recorded signature, as if the agent code had changed
    rt.store._conn.execute("UPDATE log SET payload=json_set(payload, '$.sig', 'x') WHERE step_seq=0")
    with pytest.raises(NonDeterminismError):
        rt.run(wf, checkpoint_every=0)
    rt.close()


def test_tool_service_deduplicates_by_key(tmp_path):
    rt = LocalRuntime.open(str(tmp_path))
    a = rt.tools.call("send_email", {"to": "x"}, key="k1")
    b = rt.tools.call("send_email", {"to": "x"}, key="k1")
    c = rt.tools.call("send_email", {"to": "x"})
    assert a == b and c != a
    assert len(rt.tools.effects()) == 2
    rt.close()
