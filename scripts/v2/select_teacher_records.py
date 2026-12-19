"""Pick teacher live/self-hosted episodes for SFT and give them unique task ids.

Each teacher run writes its own generated manifest whose ids restart at gen001, so the same id names
different tasks across runs. This keeps an episode when the answer/URL checker passed (judge row
`checker`, which includes the train-only loose match) and the agent finished cleanly; when the teacher
judge did not also say yes, the answer must appear in a page the agent saw. Kept records are renamed
live/<prefix>-<id> with reward 1, and a combined train manifest is written for
`build_sft_data.py --live-manifest`. Dev/test domains are refused again here.

  python scripts/v2/select_teacher_records.py --out-dir runs/collect-20261217/sft \
    --set c:runs/collect-20261217/live_tasks.json:runs/collect-20261217/live_judged.jsonl:'runs/collect-20261217/*daytoday_live-s*.jsonl'
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tiny_eyes.v2_daytoday import normalize  # noqa: E402
from tiny_eyes.v2_propose import _observations, excluded_domains, site_allowed  # noqa: E402

ODD = re.compile(r"[\ue000-\uf8ff\x00-\x08\x0b-\x1f]|\\u[0-9a-fA-F]{4}")  # icon glyphs (raw or escaped), controls


def grounded(record: dict) -> bool:
    """The answer (normalized) is in the text of a page the agent saw."""
    answer = normalize(record.get("answer"))
    return len(answer) >= 2 and any(answer in normalize(o) for o in _observations(record))


def why_not(record: dict, judged: dict, task: dict, excluded: set[str]) -> str | None:
    if not site_allowed(task["start_url"], excluded):
        return "dev/test or banned domain"
    if not judged.get("checker"):
        return "checker failed"
    if (record.get("outcome") != "agent finished" or record.get("invalid", 0) or record.get("action_errors", 0)
            or record.get("forced_close_decisions", 0)):
        return "not a clean finish"
    if record.get("answer") and ODD.search(record["answer"]):
        return "odd characters in the answer"
    if judged.get("judge") is not True and task["kind"] == "answer" and not grounded(record):
        return "judge did not confirm and the answer is in no recorded page"
    return None


def select(sets: list[tuple[str, str, str, list[str]]]) -> tuple[list[dict], list[dict], dict]:
    excluded = excluded_domains()
    records, tasks, reasons, goals = [], [], {}, set()
    for prefix, manifest, judged_path, globs in sets:
        by_id = {t["id"]: t for t in json.loads(Path(manifest).read_text())["tasks"]}
        verdicts = {(j["run"], j["task_id"]): j for j in map(json.loads, Path(judged_path).read_text().splitlines())}
        for path in sorted(p for g in globs for p in glob.glob(g)):
            for line in Path(path).read_text().splitlines():
                rec = json.loads(line)
                task, judged = by_id.get(rec["task_id"]), verdicts.get((rec.get("run"), rec["task_id"]))
                if task is None or judged is None:
                    reasons["no task or verdict"] = reasons.get("no task or verdict", 0) + 1
                    continue
                key = (normalize(task["goal"]), task["start_url"])  # same task proposed again in another round
                why = why_not(rec, judged, task, excluded) or ("duplicate task" if key in goals else None)
                if why:
                    reasons[why] = reasons.get(why, 0) + 1
                    continue
                goals.add(key)
                new_id = f"{prefix}-{task['id']}"
                tasks.append({**task, "id": new_id, "split": "train"})
                records.append({**rec, "task_id": new_id, "task": f"live/{new_id}", "reward": 1.0, "split": "train"})
    return records, tasks, reasons


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True,
                    help="PREFIX:MANIFEST:JUDGED_JSONL:GLOB[,GLOB...] (one per teacher run)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    sets = []
    for spec in args.set:
        prefix, manifest, judged, globs = spec.split(":", 3)
        sets.append((prefix, manifest, judged, globs.split(",")))
    prefixes = [p for p, *_ in sets]
    if len(set(prefixes)) != len(prefixes) or not all(re.fullmatch(r"[A-Za-z0-9]+", p) for p in prefixes):
        ap.error("--set prefixes must be unique and alphanumeric (they make the task ids unique)")
    records, tasks, reasons = select(sets)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "teacher_records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    (out / "teacher_tasks.json").write_text(json.dumps({"name": "teacher_live_train", "split": "train", "tasks": tasks},
                                                       indent=1, ensure_ascii=False) + "\n")
    sites = {t["site"] for t in tasks}
    print(json.dumps({"kept": len(records), "sites": len(sites), "dropped": reasons}))


if __name__ == "__main__":
    main()
