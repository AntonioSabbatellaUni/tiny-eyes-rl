"""One-line summary of a checkpoint mini-eval (scripts/v2/ckpt_mini_eval.sh).

  python -m tiny_eyes.v2_mini_eval <miniwob.jsonl> <webshop.jsonl> [--label L]  -> JSON on stdout
share_unparseable: the reply had no parseable action; share_rejected: parsed, but the env refused it.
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


def summarize(miniwob: list[dict], webshop: list[dict], label: str = "") -> dict:
    """miniwob: miniwob_screen.py episodes; webshop: webshop_rollouts.py episodes."""
    kinds: dict[str, int] = {}
    thinking: list[int] = []
    items = [i for ep in miniwob for i in ep.get("actions", [])]
    items += [i for ep in webshop for i in ep.get("decisions", [])]
    for item in items:
        k = _kind(item.get("action"))
        # unparseable: no action in the reply (MiniWoB kind "invalid"; WebShop error "unsafe_or_invalid").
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
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("miniwob")
    ap.add_argument("webshop")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    load = lambda p: load_jsonl(Path(p)) if Path(p).exists() else []  # noqa: E731
    print(json.dumps(summarize(load(a.miniwob), load(a.webshop), a.label)))


if __name__ == "__main__":
    main()
