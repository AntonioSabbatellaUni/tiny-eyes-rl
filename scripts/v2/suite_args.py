"""Task lists for each stage, read from the manifests (so no list is typed by hand). Prints one line.

  suite_args.py miniwob-test              MiniWoB test families (held-out eval, purpose eval)
  suite_args.py miniwob-screen            MiniWoB train families of the proposed manifest
  suite_args.py webshop-train [N]         curated WebShop train goal indices (first N if given)
  suite_args.py webshop-test              WebShop held-out goal indices (human goals, eval only)
  suite_args.py webarena-eval [N]         first N WebArena eval_only task ids (default 40, a documented subset)
  suite_args.py daytoday-test             day-to-day test task ids (count only is printed by --count)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIW = ROOT / "manifests/v2_miniwob_tasks.json"
PROP = ROOT / "manifests/v2_miniwob_tasks.proposed.json"
WS = ROOT / "manifests/v2_webshop_tasks.json"
WA = ROOT / "manifests/v2_webarena_tasks.json"
DT = ROOT / "manifests/v2_daytoday_tasks.json"


def _ids(entries: list[dict], key: str = "task_id") -> list[int]:
    return sorted(int(e[key]) for e in entries)


def run(args: list[str]) -> str:
    kind = args[0]
    n = int(args[1]) if len(args) > 1 else None
    if kind == "miniwob-test":
        test = json.loads(MIW.read_text())["test"]
        return ",".join(e["task_id"] for e in test)
    if kind == "miniwob-screen":
        train = json.loads(PROP.read_text())["train"]
        return ",".join(e["task_id"] for e in train)
    if kind == "webshop-train":
        ids = json.loads(WS.read_text())["screen_train_goal_ids"]
        return ",".join(map(str, ids[:n]))
    if kind == "webshop-validation":
        ids = _ids(json.loads(WS.read_text())["validation"])
        return ",".join(map(str, ids[:n]))
    if kind == "webshop-test":
        return ",".join(map(str, _ids(json.loads(WS.read_text())["test"])))
    if kind == "webarena-eval":
        ids = [int(e["task_id"]) for e in json.loads(WA.read_text())["eval_only"]]
        return ",".join(map(str, sorted(ids)[: n or 40]))
    if kind == "daytoday-test":
        tasks = json.loads(DT.read_text())["tasks"]
        return ",".join(t["id"] for t in tasks if t["split"] == "test")
    raise SystemExit(f"unknown kind: {kind}")


if __name__ == "__main__":
    if sys.argv[1:] in ([], ["-h"], ["--help"]):
        print(__doc__)
    else:
        print(run(sys.argv[1:]))
