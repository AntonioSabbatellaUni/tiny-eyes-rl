"""Frozen-eval table: base / step10 / step20 over the four suites. Pure functions, no network.

Each suite's raw rows are normalised to Episode, then summarised the same way:
  success_rate        successes / episodes that have an outcome
  completed           episodes with an outcome (not an infrastructure error, not an unscored run)
  invalid_per_episode invalid replies (frozen parser rejected the reply) per completed episode
  tokens_per_task     generated tokens per completed episode (sum over decisions)
  latency_per_task    wall-clock seconds per completed episode
A value the producer does not record is reported as n/a, never as 0.

Suites: MiniWoB test split (miniwob_screen.py, purpose eval), WebShop held-out (webshop_rollouts.py),
WebArena held-out (webarena_rollouts.py + native evaluator), day-to-day test split (daytoday_bench.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

SUITES = ("miniwob_test", "webshop_heldout", "webarena_heldout", "daytoday_test")
LABELS = ("base", "step10", "step20")
# tags from v2_daytoday.py that mean the run did not reach the model's verdict (not a model failure)
DAYTODAY_INFRA_TAGS = frozenset({"runner-error", "site-blocked"})


@dataclass(frozen=True)
class Episode:
    success: bool
    completed: bool
    invalid: int | None
    decisions: int | None
    tokens: int | None
    latency_s: float | None
    context_overflow: bool = False  # prompt over the model context: not counted in success_rate


def _tokens(decisions: Iterable[Mapping]) -> int | None:
    values = [d.get("generated_tokens") for d in decisions]
    return None if any(v is None for v in values) else sum(int(v) for v in values)


def _scored(rec: Mapping) -> bool:
    """Completed rows carry a numeric reward; None or missing means unscored."""
    return isinstance(rec.get("reward"), (int, float)) and not isinstance(rec.get("reward"), bool)


def miniwob_episode(rec: Mapping) -> Episode:
    actions = rec.get("actions") or []
    result = rec.get("result") or {}
    reward = float(result.get("reward", 0) or 0)
    overflow = bool(result.get("context_overflow"))
    return Episode(success=reward > 0, completed=not rec.get("infra_error") and not result.get("error")
                   and _scored(result) and not overflow,
                   context_overflow=overflow,
                   invalid=sum(1 for a in actions if a.get("kind") == "invalid"),
                   decisions=len(actions), tokens=_tokens(actions),
                   latency_s=_float(rec.get("duration_s")))


def webshop_episode(rec: Mapping) -> Episode:
    decisions = rec.get("decisions") or []
    reason = rec.get("terminal_reason") or ""
    invalid = rec.get("invalid")
    return Episode(success=float(rec.get("reward", 0) or 0) > 0,
                   completed=reason not in ("error", "env_error") and not rec.get("infra_error")
                   and _scored(rec) and not rec.get("context_overflow"),
                   context_overflow=bool(rec.get("context_overflow")),
                   invalid=int(invalid) if invalid is not None else sum(
                       1 for d in decisions if d.get("kind") == "invalid"),
                   decisions=len(decisions), tokens=_tokens(decisions),
                   latency_s=_float(rec.get("duration_s")))


def webarena_episode(rec: Mapping, score: float | None) -> Episode:
    """score: the native evaluator's score for this sample, or None when it was never scored."""
    decisions = rec.get("decisions") or []
    return Episode(success=score is not None and score >= 1.0, completed=score is not None,
                   invalid=int(rec.get("invalid", 0) or 0), decisions=len(decisions),
                   tokens=_tokens(decisions), latency_s=_float(rec.get("duration_s")))


def daytoday_episode(rec: Mapping) -> Episode:
    # day-to-day rows carry no per-decision token counts and no invalid-reply count: both n/a
    return Episode(success=bool(rec.get("success")),
                   completed=rec.get("tag") not in DAYTODAY_INFRA_TAGS and rec.get("tag") != "context-overflow",
                   context_overflow=rec.get("tag") == "context-overflow",
                   invalid=None, decisions=_int(rec.get("decisions")), tokens=None,
                   latency_s=_float(rec.get("wall_s")))


def summarize(episodes: Iterable[Episode]) -> dict:
    eps = list(episodes)
    done = [e for e in eps if e.completed]
    def mean(values: list) -> float | None:
        vals = [v for v in values if v is not None]
        return None if not vals or len(vals) < len(values) else sum(vals) / len(vals)
    return {"episodes": len(eps), "completed": len(done),
            "context_overflow": sum(e.context_overflow for e in eps),
            "success_rate": (sum(e.success for e in done) / len(done)) if done else None,
            "invalid_per_episode": mean([e.invalid for e in done]),
            "tokens_per_task": mean([e.tokens for e in done]),
            "latency_per_task": mean([e.latency_s for e in done])}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _float(v) -> float | None:
    return None if v is None else float(v)


def _int(v) -> int | None:
    return None if v is None else int(v)


def _fmt(value, pattern: str) -> str:
    return "n/a" if value is None else pattern.format(value)


def cell(summary: Mapping | None, skipped: str | None) -> str:
    if skipped:
        return f"not run: {skipped}"
    if summary is None or not summary["episodes"]:
        return "not run"
    rate = summary["success_rate"]
    overflow = summary.get("context_overflow")
    overflow = f", {overflow} context_overflow" if overflow else ""
    return (f"{_fmt(rate and 100 * rate, '{:.1f}%')} ({summary['completed']}/{summary['episodes']}{overflow}) · "
            f"inv {_fmt(summary['invalid_per_episode'], '{:.2f}')} · "
            f"tok {_fmt(summary['tokens_per_task'], '{:.0f}')} · "
            f"{_fmt(summary['latency_per_task'], '{:.1f}')} s")


def table(results: Mapping[str, Mapping[str, Mapping]], skipped: Mapping[str, Mapping[str, str]] | None = None) -> str:
    """results[label][suite] -> summary dict; skipped[label][suite] -> reason. Markdown table out."""
    skipped = skipped or {}
    head = ["| suite | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    rows = []
    for suite in SUITES:
        cells = [cell(results.get(label, {}).get(suite), skipped.get(label, {}).get(suite))
                 for label in LABELS]
        rows.append(f"| {suite} | " + " | ".join(cells) + " |")
    legend = ("Cell: success (completed/episodes) · invalid replies per completed episode · generated tokens "
              "per completed episode · wall-clock seconds per completed episode. n/a = not recorded by that suite.")
    return "\n".join(["# Frozen eval: base / step10 / step20", "", legend, "", *head, *rows]) + "\n"
