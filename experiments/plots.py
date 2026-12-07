"""Figures for the report, from the CSVs in results/.  python experiments/plots.py"""

from __future__ import annotations

import csv
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

# categorical slots 1-3 of the reference palette, fixed order; text in neutral inks
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODE_COLOR = {"durable": BLUE, "naive": ORANGE, "no_ft": AQUA}
MODE_LABEL = {"durable": "Durable (ours)", "naive": "B1 naive retry", "no_ft": "B0 no fault tolerance"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
})


def read(name: str) -> list[dict]:
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


def save(fig, name: str) -> None:
    fig.tight_layout()
    path = os.path.join(RES, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def bar_labels(ax, bars, fmt="{:g}") -> None:
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK)


def fig_e1() -> None:
    a, b = read("e1a_crash_points.csv"), read("e1b_random_kills.csv")
    modes = ["durable", "naive", "no_ft"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.6))
    xs = range(2)
    w = 0.26
    for i, m in enumerate(modes):
        pct = [100 * statistics.mean(int(r["correct"]) for r in rows if r["mode"] == m) for rows in (a, b)]
        dup = [sum(int(r["duplicate_side_effects"]) for r in rows if r["mode"] == m) for rows in (a, b)]
        pos = [x + (i - 1) * w for x in xs]
        bar_labels(ax1, ax1.bar(pos, pct, w - 0.02, color=MODE_COLOR[m], label=MODE_LABEL[m]), "{:.0f}%")
        bar_labels(ax2, ax2.bar(pos, dup, w - 0.02, color=MODE_COLOR[m], label=MODE_LABEL[m]), "{:.0f}")
    na = sum(1 for r in a if r["mode"] == "durable")
    nb = sum(1 for r in b if r["mode"] == "durable")
    ticks = [f"E1a crash-point sweep\n({na} crashes)", f"E1b random SIGKILLs\n({nb} workflows)"]
    for ax in (ax1, ax2):
        ax.set_xticks(list(xs), ticks)
    ax1.set_ylabel("runs correct (%)")
    ax1.set_ylim(0, 115)
    ax1.set_title("Runs with no lost and no duplicated step", fontsize=10, color=INK, loc="left")
    ax2.set_ylabel("duplicated side effects (total)")
    ax2.set_title("Side effects executed more than once", fontsize=10, color=INK, loc="left")
    ax2.set_ylim(0, max(1, ax2.get_ylim()[1] * 1.1))
    fig.legend(*ax1.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3)
    save(fig, "fig_e1_correctness.png")


def fig_e2() -> None:
    rows = read("e2_recovery.csv")
    t = defaultdict(list)
    for r in rows:
        if r["sweep"] == "timeout":
            t[float(r["timeout_s"])].append(r)
    Ts = sorted(t)
    parts = [("detect_s", "failure detection", BLUE), ("reassign_s", "reassign + pick-up", ORANGE),
             ("replay_s", "load + replay", AQUA)]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    bottom = [0.0] * len(Ts)
    labels = [f"T = {T:g} s" for T in Ts]
    replay_ms = 1000 * statistics.mean(float(r["replay_s"]) for T in Ts for r in t[T])
    parts[2] = ("replay_s", f"load + replay (~{replay_ms:.0f} ms, too thin to see)", AQUA)
    for key, label, color in parts:
        vals = [statistics.mean(float(r[key]) for r in t[T]) for T in Ts]
        ax.bar(labels, vals, 0.55, bottom=bottom, color=color, label=label, edgecolor="white", linewidth=1.5)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for x, total in enumerate(bottom):
        ax.annotate(f"{total:.2f} s", (x, total), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    ax.set_ylabel("seconds from SIGKILL to first new step")
    ax.set_xlabel("heartbeat timeout T (heartbeat every T/4); workflow of 100 steps")
    ax.legend(loc="upper left")
    save(fig, "fig_e2_recovery_breakdown.png")

    by = defaultdict(list)
    for r in rows:
        if r["sweep"] == "length":
            by[(int(r["checkpoint_every"]), int(r["steps"]))].append(1000 * float(r["replay_s"]))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for K, color in zip([0, 5, 25], [ORANGE, BLUE, AQUA]):
        Ns = sorted(n for k, n in by if k == K)
        ys = [statistics.mean(by[(K, n)]) for n in Ns]
        name = "no checkpoint" if K == 0 else f"checkpoint every {K} turns"
        ax.plot(Ns, ys, color=color, linewidth=2, marker="o", markersize=5, label=name)
    ax.set_xlabel("workflow length (steps); crash at 60%")
    ax.set_ylabel("load + replay (ms)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper left")
    save(fig, "fig_e2_replay_vs_length.png")


def fig_e3() -> None:
    rows = [r for r in read("e3_overhead.csv") if r["setting"] == "local"]
    lat = sorted({float(r["tool_latency_ms"]) for r in rows})
    base = {float(r["tool_latency_ms"]): float(r["ms_per_step_median"]) for r in rows
            if r["config"].startswith("no fault")}
    configs = {r["config"] for r in rows}
    series = [("WAL, no fsync", "log, no fsync", AQUA), ("WAL, sync FULL", "log, fsync every commit", BLUE),
              ("WAL FULL + checkpoint K=1", "+ checkpoint every turn", ORANGE)]
    if "WAL, sync FULL + fullfsync" in configs:  # macOS: flush the drive cache too
        series.append(("WAL, sync FULL + fullfsync", "log, F_FULLFSYNC (macOS)", YELLOW))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    w = 0.8 / len(series)
    for i, (cfg, label, color) in enumerate(series):
        vals = []
        for L in lat:
            v = next(float(r["ms_per_step_median"]) for r in rows
                     if r["config"] == cfg and float(r["tool_latency_ms"]) == L)
            vals.append(v - base[L])
        pos = [x + (i - (len(series) - 1) / 2) * w for x in range(len(lat))]
        bar_labels(ax, ax.bar(pos, vals, w - 0.02, color=color, label=label), "{:.2f}")
    ax.set_xticks(range(len(lat)),
                  [f"tool latency {L:g} ms\n(B0: {base[L]:.2f} ms/step)" for L in lat])
    ax.set_ylabel("added time per step vs B0 (ms)")
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo * 1.3, 0), hi * 1.08)  # timing noise can make an overhead negative: show it
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, fontsize=8.5)
    save(fig, "fig_e3_overhead.png")


if __name__ == "__main__":
    fig_e1()
    fig_e2()
    fig_e3()
