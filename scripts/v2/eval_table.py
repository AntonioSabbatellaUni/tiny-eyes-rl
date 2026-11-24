"""Build the base / step10 / step20 frozen-eval table (library: tiny_eyes.v2_eval_table).

  python scripts/v2/eval_table.py --run RUN [--root results/v2/RUN] [--out results/v2/<date>_<run>_eval.md]

Reads <root>/<label>/ for label in base, step10, step20:
  miniwob_test.jsonl        miniwob_screen.py rows (purpose eval, MiniWoB test split)
  webshop_heldout.jsonl     webshop_rollouts.py rows, or webshop_heldout.skipped.json {"reason": ...}
  webarena_heldout.jsonl    webarena_rollouts.py rows + <label>/webarena_eval/ native scores, or a .skipped.json
  *daytoday_<label>.jsonl   daytoday_bench.py rows (split test only), or a .skipped.json
A missing suite is printed as "not run: <reason>" and never counted as 0.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tiny_eyes import v2_eval_table as ev  # noqa: E402


def _skip_reason(label_dir: Path, suite: str) -> str | None:
    f = label_dir / f"{suite}.skipped.json"
    return json.loads(f.read_text()).get("reason", "skipped") if f.exists() else None


def suite_episodes(label_dir: Path, label: str) -> dict[str, list[ev.Episode] | None]:
    out: dict[str, list[ev.Episode] | None] = {}
    f = label_dir / "miniwob_test.jsonl"
    out["miniwob_test"] = [ev.miniwob_episode(r) for r in ev.load_jsonl(f)] if f.exists() else None
    f = label_dir / "webshop_heldout.jsonl"
    out["webshop_heldout"] = [ev.webshop_episode(r) for r in ev.load_jsonl(f)] if f.exists() else None
    f = label_dir / "webarena_heldout.jsonl"
    if f.exists():
        from tiny_eyes.v2_curriculum import load_webarena_scores
        scores = load_webarena_scores(label_dir / "webarena_eval")
        out["webarena_heldout"] = [ev.webarena_episode(r, scores.get((int(r["task_id"]), int(r["sample"]))))
                                   for r in ev.load_jsonl(f)]
    else:
        out["webarena_heldout"] = None
    days = [p for p in sorted(label_dir.glob("*daytoday_*.jsonl")) if "preflight" not in p.name]
    rows = [r for p in days for r in ev.load_jsonl(p) if r.get("split", "test") == "test"]
    out["daytoday_test"] = [ev.daytoday_episode(r) for r in rows] if days else None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--root")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    root = Path(args.root or ROOT / "results/v2" / args.run)
    results: dict[str, dict] = {}
    skipped: dict[str, dict] = {}
    for label in ev.LABELS:
        label_dir = root / label
        episodes = suite_episodes(label_dir, label) if label_dir.exists() else {}
        results[label], skipped[label] = {}, {}
        for suite in ev.SUITES:
            eps = episodes.get(suite)
            if eps is None:
                short = suite.replace("_heldout", "_heldout").replace("_test", "")
                skipped[label][suite] = _skip_reason(label_dir, short) or _skip_reason(label_dir, suite) \
                    or "no output in " + str(label_dir.relative_to(ROOT) if label_dir.is_relative_to(ROOT) else label_dir)
            else:
                results[label][suite] = ev.summarize(eps)
    stamp = dt.date.today().isoformat()
    out = Path(args.out or ROOT / "results/v2" / f"{stamp}_{args.run}_eval.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ev.table(results, skipped))
    out.with_suffix(".json").write_text(json.dumps({"run": args.run, "results": results,
                                                    "skipped": skipped}, indent=1) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
