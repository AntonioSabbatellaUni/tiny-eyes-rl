"""PNG reward charts.

  python scripts/plot_progress.py [csv] [outdir]           v1 pilot1 charts from results/2026-11-23_pilot1_progress.csv
  python scripts/plot_progress.py train_<run>.log [outdir] v2: mean reward per GRPO update from a veRL training log
(needs matplotlib; run it in a throwaway container, e.g. python:3.12 + pip install matplotlib)
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/2026-11-23_pilot1_progress.csv")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/figures")
out.mkdir(parents=True, exist_ok=True)

if src.suffix == ".log":  # v2: "step:N - ... critic/score/mean:X" lines written by veRL
    import re
    pts = {}
    for line in open(src, errors="ignore"):
        m = re.search(r"step:(\d+) - .*?critic/score/mean:(?:np\.float64\()?([0-9.]+)", line)
        if m:
            pts[int(m.group(1))] = float(m.group(2))
    xs, ys = sorted(pts), [pts[k] for k in sorted(pts)]
    roll = [sum(ys[max(0, i - 4):i + 1]) / len(ys[max(0, i - 4):i + 1]) for i in range(len(ys))]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(xs, ys, color="#2a78d6", lw=1.2, alpha=0.45, marker="o", ms=4, label="mean reward per update")
    ax.plot(xs, roll, color="#2a78d6", lw=2.6, label="5-update rolling mean")
    ax.set_ylim(0, max(1.0, max(ys) * 1.05))  # the WebShop perfect-purchase bonus can push reward above 1
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("GRPO update")
    ax.set_ylabel("mean episode reward")
    run = src.stem.removeprefix("train_")
    ax.set_title(f"{run}: training reward per GRPO update", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{run}_reward.png", dpi=150)
    print("wrote", out / f"{run}_reward.png")
    sys.exit(0)
data = defaultdict(dict)  # (kind, task, obs) -> {step: value}
for r in csv.DictReader(open(src)):
    data[(r["kind"], r["task"], r["obs"])][int(r["step"])] = float(r["value"])

TASKS = ["click-button", "click-link", "enter-text"]
COL = {"click-button": "#2a78d6", "click-link": "#eb6834", "enter-text": "#1baf7a", "total": "#6b6b66"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.8})


def series(kind, task, obs):
    d = data.get((kind, task, obs), {})
    return sorted(d), [d[s] * 100 for s in sorted(d)]


def total(kind, obs):
    per = [data.get((kind, t, obs), {}) for t in TASKS]
    steps = sorted(set.intersection(*(set(p) for p in per))) if all(per) else []
    return steps, [sum(p[s] for p in per) / 3 * 100 for s in steps]


def accuracy_chart(kind, title, subtitle, fname, old_dashed):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ends = []
    lines = [(t, COL[t]) for t in TASKS] + [("total", COL["total"])]
    for name, c in lines:
        obs_now = "merged"
        xs, ys = total(kind, obs_now) if name == "total" else series(kind, name, obs_now)
        if kind == "val60":  # val60 mixes obs types along the steps; plot the whole line
            xs, ys = (total(kind, "old") if name == "total" else series(kind, name, "old"))
            x2, y2 = total(kind, "merged") if name == "total" else series(kind, name, "merged")
            xs, ys = xs + x2, ys + y2
        ax.plot(xs, ys, color=c, lw=2, marker="o", ms=6, label=name)
        if ys:
            ends.append([ys[-1], xs[-1], f"{name.split('-')[-1]} {ys[-1]:.0f}%"])
        if old_dashed:
            xo, yo = total(kind, "old") if name == "total" else series(kind, name, "old")
            ax.plot(xo, yo, color=c, lw=1.5, ls="--", marker="o", ms=4, alpha=0.5)
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 4.5 points apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 4.5)
    for y, x, text in ends:
        ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    if old_dashed:
        ax.plot([], [], color="#6b6b66", ls="--", label="old obs (no merge)")
    if kind == "val60":
        ax.axvline(25, color="#9a9a94", ls=":", lw=1)
        ax.text(24.5, 93, "merged obs →", ha="right", fontsize=8, color="#6b6b66")
    ax.set_ylim(0, 100)
    ax.set_xlabel("training step")
    ax.set_ylabel("success rate (%)")
    ax.set_title(title, loc="left", fontweight="bold", pad=22)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=8.5, color="#6b6b66")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9)
    ax.margins(x=0.08)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


accuracy_chart("eval300", "Accuracy on 300 paired episodes (100 per task)",
               "greedy, seeds 100020-100119; solid = merged obs, dashed = old obs; no 300-episode eval at step 10",
               "pilot1_eval300.png", True)
accuracy_chart("val60", "verl validation (60 episodes, 20 per task)",
               "built-in val every 10 steps; merged obs only at step 30, so 20→30 is not like-for-like",
               "pilot1_val60.png", False)

d = data[("train_reward", "all", "old")] | data[("train_reward", "all", "merged")]
steps = sorted(d)
r = [d[s] for s in steps]
roll = [sum(r[max(0, i - 4):i + 1]) / len(r[max(0, i - 4):i + 1]) for i in range(len(r))]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(steps, r, color=COL["click-button"], lw=1.2, alpha=0.45, label="reward per step")
ax.plot(steps, roll, color=COL["click-button"], lw=2.6, label="5-step rolling mean")
ax.axvline(20.5, color="#9a9a94", ls=":", lw=1)
ax.text(20.8, 0.95, "merged obs, 50% enter-text →", fontsize=8, color="#6b6b66")
ax.set_ylim(0, 1)
ax.set_xlabel("training step")
ax.set_ylabel("mean episode reward")
ax.set_title("Training reward per step (4 prompts × 8 samples; 31–40 = pilot2 k11–20)", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(out / "pilot1_train_reward.png", dpi=150)
print("wrote", *sorted(p.name for p in out.glob("pilot1_*.png")))
