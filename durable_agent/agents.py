"""Example agents written as explicit loops over a JSON-serialisable state.

An agent implements four functions:

    init(input)       -> state
    step(state, ctx)  -> state     one turn: think (LLM) and act (tools)
    done(state)       -> bool
    result(state)     -> JSON value

``step`` must be deterministic given the state and the values returned by
``ctx``: no direct calls to time, random or the network (use ``ctx.now()``,
``ctx.tool(...)``). The runtime checks this on replay.
"""

from __future__ import annotations

import json


class Agent:
    name = "base"

    def init(self, input: dict) -> dict:
        raise NotImplementedError

    def step(self, state: dict, ctx) -> dict:
        raise NotImplementedError

    def done(self, state: dict) -> bool:
        return bool(state.get("done"))

    def result(self, state: dict):
        return state.get("result")


class ResearchEmailAgent(Agent):
    """plan -> search each query -> summarise -> write report -> email it."""
    name = "research_email"

    def init(self, input: dict) -> dict:
        return {"topic": input.get("topic", "durable execution"), "to": input.get("to", "prof@example.edu"),
                "phase": "plan", "queries": [], "i": 0, "notes": [], "done": False}

    def step(self, s: dict, ctx) -> dict:
        if s["phase"] == "plan":
            s["queries"] = json.loads(ctx.llm(f"PLAN: {s['topic']}"))
            s["phase"] = "search"
        elif s["phase"] == "search":
            q = s["queries"][s["i"]]
            hits = ctx.tool("search", query=q)["results"]
            s["notes"].append(f"{q}: {', '.join(hits)}")
            s["i"] += 1
            if s["i"] == len(s["queries"]):
                s["phase"] = "write"
        elif s["phase"] == "write":
            summary = ctx.llm("SUMMARIZE: " + " | ".join(s["notes"]))
            path = f"reports/{s['topic'].replace(' ', '_')}.md"
            ctx.tool("write_file", path=path, content=summary)
            s.update(summary=summary, path=path, phase="email")
        elif s["phase"] == "email":
            sent = ctx.tool("send_email", to=s["to"], subject=f"Report: {s['topic']}", body=s["summary"])
            s.update(done=True, result={"report": s["path"], "message_id": sent["message_id"]})
        return s


class BatchProcessorAgent(Agent):
    """For each item: classify with the LLM, file it, and charge the account."""
    name = "batch_processor"

    def init(self, input: dict) -> dict:
        items = input.get("items") or [f"order-{i}" for i in range(input.get("n", 5))]
        return {"items": items, "i": 0, "charged": [], "done": False}

    def step(self, s: dict, ctx) -> dict:
        item = s["items"][s["i"]]
        label = ctx.llm(f"CLASSIFY: {item}")
        ctx.tool("write_file", path=f"inbox/{label}/{item}.json", content=item)
        ch = ctx.tool("charge", account=item, amount=10 + s["i"])
        s["charged"].append(ch["charge_id"])
        s["i"] += 1
        if s["i"] == len(s["items"]):
            s.update(done=True, result={"processed": len(s["items"]), "charges": s["charged"]})
        return s


class SyntheticChainAgent(Agent):
    """N turns, each one side-effecting tool call; an LLM call every k turns.
    Used to measure overhead and recovery time as a function of length."""
    name = "synthetic_chain"

    def init(self, input: dict) -> dict:
        return {"n": int(input.get("steps", 20)), "llm_every": int(input.get("llm_every", 5)),
                "i": 0, "acc": 0, "done": False}

    def step(self, s: dict, ctx) -> dict:
        note = ""
        if s["llm_every"] and s["i"] % s["llm_every"] == 0:
            note = ctx.llm(f"NOTE: {s['i']}")
        r = ctx.tool("record", i=s["i"], note=note)
        s["acc"] += r["id"] % 7  # make the state depend on tool output
        s["i"] += 1
        if s["i"] == s["n"]:
            s.update(done=True, result={"steps": s["n"]})
        return s


REGISTRY: dict[str, Agent] = {a.name: a for a in (ResearchEmailAgent(), BatchProcessorAgent(), SyntheticChainAgent())}


def get_agent(name: str) -> Agent:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown agent {name!r}; available: {sorted(REGISTRY)}") from None
