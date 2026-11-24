"""Smoke test for the local Kiwix Wikipedia env (no model, no GPU).

1. AXTree size of 3 live article pages (Playwright aria snapshot of <body>).
2. Native reward check on 3 WebArena-Verified tasks that reference wikipedia.
   Only the AgentResponseEvaluator is run (answer checking). The
   NetworkEventEvaluator needs the map/gitlab site, which this env does not
   serve, so the full task reward is NOT computed here.

Run from the repo root on the M5 with the wiki venv:
    runs/v2-wiki/venv/bin/python scripts/v2/wiki_smoke.py
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright
from webarena_verified import WebArenaVerified
from webarena_verified.core.evaluation.evaluators.agent_response_evaluator import (
    AgentResponseEvaluator,
)
from webarena_verified.types.eval import TaskEvalContext
from webarena_verified.types.tracing import NetworkTrace

ROOT = Path(__file__).resolve().parents[2]
BASE = "http://100.82.143.17:8895/content/wikipedia_en_top_maxi_2026-09"
ARTICLES = ["Christopher_Nolan", "Stephen_King", "Philadelphia_76ers"]
# Native WebArena-Verified tasks whose intent needs the wiki; answer-only check.
TASKS = [97, 265, 267]
OUT_JSON = ROOT / "results" / "v2" / "wikipedia_env_smoke.json"


def approx_tokens(text: str) -> int:
    # Rough estimate (≈4 chars/token for English). Not a model tokenizer count.
    return max(1, round(len(text) / 4))


def axtree_sizes() -> list[dict]:
    rows = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        for art in ARTICLES:
            t0 = time.time()
            page.goto(f"{BASE}/{art}", wait_until="load", timeout=60000)
            tree = page.locator("body").aria_snapshot()
            rows.append({
                "article": art,
                "url": f"{BASE}/{art}",
                "axtree_chars": len(tree),
                "axtree_approx_tokens": approx_tokens(tree),
                "seconds": round(time.time() - t0, 2),
            })
        browser.close()
    return rows


def wrong_answer(retrieved):
    """A plausible but wrong answer for each expected shape (perturb the last value)."""
    data = copy.deepcopy(retrieved)
    if isinstance(data, list) and data and isinstance(data[0], str):
        return ["0km" if "km" in data[0] or "m" in data[0] else "wrong"]
    if isinstance(data, list) and data and isinstance(data[0], dict):
        item = data[0]
        for k, v in list(item.items()):
            if k == "relation_id":
                item[k] = int(v) + 1
            elif isinstance(v, str):
                item[k] = "00:00:01" if ":" in v else "0km"
        return [item]
    return "wrong"


def native_rewards() -> list[dict]:
    wa = WebArenaVerified()
    cfg = wa.config
    out = []
    for tid in TASKS:
        task = wa.get_task(tid)
        # Native answer-checking spec of this task (first eval entry = AgentResponseEvaluator).
        agent_eval = next(e for e in task.eval if e.evaluator == "AgentResponseEvaluator")
        expected = agent_eval.expected
        retrieved = expected.retrieved_data
        correct = {"task_type": expected.task_type, "status": expected.status,
                   "retrieved_data": retrieved}
        wrong = {"task_type": expected.task_type, "status": expected.status,
                 "retrieved_data": wrong_answer(retrieved)}
        row = {"task_id": tid, "intent": task.intent[:160], "expected": retrieved}
        for label, resp in (("correct", correct), ("wrong", wrong)):
            ctx = TaskEvalContext(
                task=task,
                agent_response_raw=resp,
                network_trace=_empty_trace(),
                config=cfg,
            )
            res = AgentResponseEvaluator().evaluate(context=ctx, config=agent_eval)
            row[label] = {"answer": resp["retrieved_data"], "score": float(res.score),
                          "status": str(res.status)}
        out.append(row)
    return out


def _empty_trace():
    # AgentResponseEvaluator never reads the network trace; an empty trace object suffices.
    return NetworkTrace(events=[], is_playwright=False, src_file=Path("/dev/null"))


def main() -> None:
    sizes = axtree_sizes()
    rewards = native_rewards()
    result = {
        "env": {"kiwix": BASE, "zim": "wikipedia_en_top_maxi_2026-09.zim"},
        "axtree": sizes,
        "native_answer_rewards": rewards,
        "note": ("Reward = native AgentResponseEvaluator only; NetworkEventEvaluator "
                 "needs map/gitlab, not served here."),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
