"""One-line summary of a checkpoint mini-eval (scripts/v2/ckpt_mini_eval.sh).

  python -m tiny_eyes.v2_mini_eval <miniwob.jsonl> <webshop.jsonl> [--label L] [--expected MW,WS]  -> JSON on stdout
Per suite: expected, scored, infra_errors (env/tunnel failure after the client's retries), missing (never written).
Infra errors and missing episodes are left out of the score denominators; complete is true only if every expected
episode was scored (null without --expected: unknown).
share_unparseable: no valid action for the current page (unparseable or unsafe reply, or a BID not in the tree:
  MiniWoB kind "invalid", WebShop error "unsafe_or_invalid"); share_rejected: a valid-looking action the env refused.
Greedy runs are not bit-reproducible on vLLM (batch composition changes the math): on 2026-11-28 two runs of
v2pilot4 step10 gave MiniWoB 5 vs 4 of 13 and WebShop mean 0.596 vs 0.545, so read differences below ~1-2
MiniWoB tasks or ~0.05 WebShop mean as noise.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tiny_eyes.v2_eval_table import load_jsonl


def _kind(action: str | None) -> str:
    a = (action or "").strip()
    if a.startswith("click("):
        return "click"
    if a.startswith("fill("):
        return "fill"
    return "other" if a else "unparseable"


def _key(r: dict) -> tuple:
    if "task_id" in r:  # WebShop
        return r["task_id"], r.get("sample")
    return r.get("task"), r.get("seed"), r.get("group_index")


def _suite(rows: list[dict], expected: int | None) -> dict:
    """Counts unique episodes (MiniWoB task+seed+group, WebShop task_id+sample), so a duplicated row
    cannot stand in for a missing one."""
    keys = {_key(r) for r in rows}
    scored = {_key(r) for r in rows if not r.get("infra_error")}
    expected = len(keys) if expected is None else expected
    return {"expected": expected, "scored": len(scored), "infra_errors": len(keys - scored),
            "missing": max(0, expected - len(keys)), "duplicates": len(rows) - len(keys)}


def summarize(miniwob: list[dict], webshop: list[dict], label: str = "",
              expected: tuple[int | None, int | None] = (None, None)) -> dict:
    """miniwob: miniwob_screen.py episodes; webshop: webshop_rollouts.py episodes."""
    suites = {"miniwob": _suite(miniwob, expected[0]), "webshop": _suite(webshop, expected[1])}
    miniwob = [ep for ep in miniwob if not ep.get("infra_error")]
    webshop = [ep for ep in webshop if not ep.get("infra_error")]
    kinds: dict[str, int] = {}
    thinking: list[int] = []
    items = [i for ep in miniwob for i in ep.get("actions", [])]
    items += [i for ep in webshop for i in ep.get("decisions", [])]
    for item in items:
        k = _kind(item.get("action"))
        # unparseable: no valid action for this page (MiniWoB kind "invalid": unparseable, unsafe or BID not in tree;
        # WebShop error "unsafe_or_invalid").
        # rejected: parsed, but the env refused it (MiniWoB "rejected"; any other WebShop invalid).
        if item.get("kind") == "invalid":
            k = "unparseable" if item.get("error", "unsafe_or_invalid") == "unsafe_or_invalid" else "rejected"
        elif item.get("rejected"):
            k = "rejected"
        kinds[k] = kinds.get(k, 0) + 1
        thinking.append(int(item.get("thinking_tokens") or 0))
    total = sum(kinds.values())
    rewards = [float(ep.get("reward") or 0) for ep in webshop]

    def share(k: str) -> float | None:
        return round(kinds.get(k, 0) / total, 3) if total else None

    return {
        "label": label,
        "miniwob_successes": sum(float((ep.get("result") or {}).get("reward") or 0) > 0 for ep in miniwob),
        "miniwob_episodes": len(miniwob),
        "webshop_purchases": sum(ep.get("terminal_reason") == "purchased" for ep in webshop),
        "webshop_full": sum(r >= 1.0 for r in rewards),
        "webshop_episodes": len(webshop),
        "webshop_mean_reward": round(sum(rewards) / len(rewards), 3) if rewards else None,
        "share_click": share("click"), "share_fill": share("fill"),
        "share_unparseable": share("unparseable"), "share_rejected": share("rejected"),
        "mean_thinking_tokens": round(sum(thinking) / len(thinking), 1) if thinking else None,
        **suites,
        "complete": None if None in expected else all(
            v["scored"] == v["expected"] and not v["missing"] and not v["duplicates"] for v in suites.values()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("miniwob")
    ap.add_argument("webshop")
    ap.add_argument("--label", default="")
    ap.add_argument("--expected", default=None, help="MW,WS expected episode counts (default: rows found)")
    a = ap.parse_args()
    exp = tuple(int(x) for x in a.expected.split(",")) if a.expected else (None, None)
    load = lambda p: load_jsonl(Path(p)) if Path(p).exists() else []  # noqa: E731
    print(json.dumps(summarize(load(a.miniwob), load(a.webshop), a.label, exp)))


if __name__ == "__main__":
    main()
