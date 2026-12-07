"""Correctness checker.

A workflow run is correct when

  * it completed (a DONE record exists),
  * no step was lost: every side effect of a fault-free reference run of the
    same agent and input also happened in this run, and
  * no side effect was duplicated: each distinct side effect happened once.

The ground truth is the tool service's ``effects`` table, not the log, so a
bug in the runtime cannot hide a duplicate.
"""

from __future__ import annotations

from collections import Counter

from . import records as R


def effect_signature(e: dict) -> tuple:
    return (e["step_seq"], e["tool"], R.canonical_json(e["args"]))


def check(log: list[dict], effects: list[dict], reference_effects: list[dict]) -> dict:
    side = [e for e in effects if e["side_effect"]]
    ref_side = Counter(effect_signature(e) for e in reference_effects if e["side_effect"])
    seen = Counter(effect_signature(e) for e in side)

    lost = sum(max(0, n - seen[s]) for s, n in ref_side.items())
    duplicated = sum(max(0, n - max(ref_side.get(s, 1), 1)) for s, n in seen.items())
    result_steps = Counter(r["step_seq"] for r in log if r["type"] == R.STEP_RESULT)
    return {
        "completed": any(r["type"] == R.DONE for r in log),
        "lost_steps": lost,
        "duplicate_side_effects": duplicated,
        "tool_executions": len(effects),
        "reference_tool_executions": len(reference_effects),
        "extra_tool_executions": len(effects) - len(reference_effects),
        "duplicate_log_results": sum(n - 1 for n in result_steps.values() if n > 1),
    }


def ok(report: dict) -> bool:
    return report["completed"] and report["lost_steps"] == 0 and report["duplicate_side_effects"] == 0
