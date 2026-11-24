"""Summaries for the WebShop and WebArena rollout runs (markdown tables on stdout).

Reads results/v2/webshop_rollouts.jsonl and results/v2/webarena_rollouts.jsonl; WebArena
scores come from runs/v2-wa/rollouts/s*/<task>/eval_result.json (native evaluator).
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tiny_eyes.v2_rollouts import is_mixed  # noqa: E402


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def webarena_scores(episodes: list[dict]) -> None:
    for ep in episodes:
        f = ROOT / "runs/v2-wa/rollouts" / f"s{ep['sample']}" / str(ep["task_id"]) / "eval_result.json"
        ep["reward"] = json.loads(f.read_text()).get("score", 0.0) if f.exists() else None
        ep["eval_status"] = (json.loads(f.read_text()).get("status") if f.exists() else "missing")


def table(episodes: list[dict], key: str) -> None:
    groups = defaultdict(list)
    for ep in episodes:
        groups[ep["task_id"]].append(ep)
    print(f"\n### Per task ({key})\n")
    print("| task | split | rewards (samples) | mixed | decisions/ep | invalid/ep | gen tok/dec | prompt tok (mean/max) | obs tok est (mean) | why ended |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    mixed_n = 0
    for tid in sorted(groups):
        eps = sorted(groups[tid], key=lambda e: e["sample"])
        rewards = [e["reward"] for e in eps if e.get("reward") is not None]
        mixed = is_mixed(rewards)
        mixed_n += mixed
        decs = [d for e in eps for d in e["decisions"]]
        gen = [d["generated_tokens"] for d in decs]
        prompt = [d["prompt_tokens"] for d in decs]
        obs = [d.get("obs_tokens_est", d.get("ax_tokens_est", 0)) for d in decs]
        why = Counter(e["terminal_reason"] for e in eps)
        print(f"| {tid} | {eps[0]['split']} | {', '.join(f'{r:.2f}' for r in rewards)} | "
              f"{'yes' if mixed else 'no'} | {statistics.mean(len(e['decisions']) for e in eps):.1f} | "
              f"{statistics.mean(e['invalid'] for e in eps):.2f} | {statistics.mean(gen):.1f} | "
              f"{statistics.mean(prompt):.0f} / {max(prompt)} | {statistics.mean(obs):.0f} | "
              f"{dict(why)} |")
    print(f"\nmixed groups: {mixed_n}/{len(groups)} ({mixed_n / len(groups):.0%})")


def overall(name: str, episodes: list[dict]) -> None:
    rewards = [e["reward"] for e in episodes if e.get("reward") is not None]
    dec = [d for e in episodes for d in e["decisions"]]
    print(f"\n## {name}\n")
    print(f"episodes: {len(episodes)}")
    print(f"reward distribution: {dict(sorted(Counter(round(r, 3) for r in rewards).items()))}")
    print(f"mean reward: {statistics.mean(rewards):.3f}; reward>0: {sum(r > 0 for r in rewards)}"
          f"/{len(rewards)}; reward==1: {sum(r >= 1 for r in rewards)}/{len(rewards)}")
    print(f"decisions: mean {statistics.mean(len(e['decisions']) for e in episodes):.2f}; "
          f"invalid per episode: {statistics.mean(e['invalid'] for e in episodes):.2f}")
    print(f"action kinds: {dict(Counter(d.get('kind') for d in dec))}")
    print(f"generated tokens per decision: mean {statistics.mean(d['generated_tokens'] for d in dec):.1f}, "
          f"max {max(d['generated_tokens'] for d in dec)}")
    prompt = [d["prompt_tokens"] for d in dec]
    print(f"prompt tokens per decision: mean {statistics.mean(prompt):.0f}, max {max(prompt)}")
    print(f"terminal reasons: {dict(Counter(e['terminal_reason'] for e in episodes))}")
    print(f"ended with reward 0: {sum(1 for e in episodes if e.get('reward') in (0, 0.0))}")
    print(f"episode wall time: mean {statistics.mean(e['duration_s'] for e in episodes):.1f} s")


def main() -> None:
    ws = ROOT / "results/v2/webshop_rollouts.jsonl"
    if ws.exists():
        eps = load(ws)
        overall("WebShop Small (train pool)", eps)
        table(eps, "WebShop")
    wa = ROOT / "results/v2/webarena_rollouts.jsonl"
    if wa.exists():
        eps = load(wa)
        webarena_scores(eps)
        overall("WebArena-Verified shopping_admin", eps)
        table(eps, "WebArena")


if __name__ == "__main__":
    main()
