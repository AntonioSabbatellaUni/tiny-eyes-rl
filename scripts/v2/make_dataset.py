"""Create veRL rows for the v2 pilot's mixed MiniWoB/WebShop curriculum.

  make_dataset.py OUT_DIR                       train = manifests/v2_miniwob_tasks.json train list (default)
  make_dataset.py OUT_DIR --curriculum PATH     train = status "train" tasks of a curriculum manifest
                                                (manifests/v2_curriculum_<run>.json, scripts/v2/curriculum_manifest.py),
                                                rows split by sampling weight: the same total as the default.
Test families are refused in both modes (checked against the official and the proposed manifest).
Val panel: the proposed manifest's MiniWoB validation families (click-dialog, click-button-sequence;
form-sequence is unsolvable with BIDs) x TINY_EYES_V2_VAL_SEEDS seeds, the 13 MiniWoB test families x
TINY_EYES_V2_VAL_DEV_SEEDS development seeds (300000+, disjoint from the 200000+ frozen-eval seeds; never
trained on) and the first TINY_EYES_V2_VAL_GOALS WebShop validation goals, one row each. Validation at
step 0 scores the init checkpoint, so every later validation is a paired comparison on the same rows.
split="validation" keeps rewards native.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifests/v2_miniwob_tasks.json"
PROPOSED = ROOT / "manifests/v2_miniwob_tasks.proposed.json"


def env_of(task: str) -> str:
    return task.split("/", 1)[0] if task.startswith(("webshop/", "webarena/")) else "miniwob"


def build_rows(tasks: list[str], seeds: range, split: str) -> list[dict]:
    return [
        {
            "data_source": task,
            "agent_name": "tiny_eyes_v2",
            "prompt": [{"role": "user", "content": f"{task} seed {seed}"}],
            "extra_info": {"task": task, "env_type": env_of(task), "seed": seed, "split": split,
                           "prompt_version": "browsergym-bid-v1", "index": seed},
        }
        for task in tasks for seed in seeds
    ]


def weighted_rows(weights: dict[str, float], total: int) -> list[dict]:
    """Rows per task proportional to its weight; total rows ~= total (at least one per task)."""
    norm = sum(weights.values())
    rows: list[dict] = []
    for task, w in sorted(weights.items()):
        n = max(1, round(total * w / norm))
        rows += build_rows([task], range(n), "train")
    return rows


DEV_SEED0 = 300_000  # = tiny_eyes.train.v2_env.DEV_SEED0 (the env guard allows test families only from here)


def validation_rows(val_tasks: list[str], webshop: dict, val_seeds: int, dev_tasks: list[str] = (),
                    dev_seeds: int = 0, goals: int = 24) -> list[dict]:
    dev = build_rows(sorted(dev_tasks), range(DEV_SEED0, DEV_SEED0 + dev_seeds), "validation")
    goals = [f"webshop/goal{e['task_id']}" for e in webshop["validation"][:goals]]
    shop = build_rows(goals, range(100_000, 100_001), "validation")
    for row in shop:  # one veRL val metric for all goals (data_source groups metrics); the goal stays in extra_info
        row["data_source"] = "webshop"
    return build_rows(val_tasks, range(100_000, 100_000 + val_seeds), "validation") + dev + shop


def test_families(*manifests: dict) -> set[str]:
    return {item["task_id"] for m in manifests for item in m.get("test", [])}


def main(out_dir: str, curriculum: str | None = None) -> None:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    webshop = json.loads((ROOT / "manifests/v2_webshop_tasks.json").read_text())
    proposed = json.loads(PROPOSED.read_text())
    val_tasks = [item["task_id"] for item in (proposed or manifest)["validation"]]
    test_tasks = test_families(manifest, proposed)
    train_seeds = int(os.environ.get("TINY_EYES_V2_TRAIN_SEEDS", "128"))
    val_seeds = int(os.environ.get("TINY_EYES_V2_VAL_SEEDS", "12"))
    if curriculum:
        cur = json.loads(Path(curriculum).read_text())
        train_entries = [t for t in cur["tasks"] if t["status"] == "train"]
        weights = {t["task"]: t["weight"] for t in train_entries}
        if not weights:
            raise SystemExit(f"curriculum {curriculum} has no train task")
        train_tasks = sorted(weights)
        if any(t.startswith("webarena/") for t in train_tasks):
            raise SystemExit("refused: WebArena tasks are eval-only")
        invalid_env = [t["task"] for t in train_entries
                       if t.get("env", env_of(t["task"])) != env_of(t["task"])]
        if invalid_env:
            raise SystemExit(f"refused: curriculum env type mismatch: {invalid_env}")
        if set(train_tasks) & test_tasks:
            raise SystemExit(f"refused: test family in curriculum train list: {set(train_tasks) & test_tasks}")
        if set(train_tasks) & set(val_tasks):
            raise SystemExit("refused: validation family in curriculum train list")
        allowed = {item["task_id"] for m in (manifest, proposed) for item in m["train"]}
        reserved = {item["task_id"] for m in (manifest, proposed) for item in m["validation"]}
        unknown = {t for t in train_tasks if env_of(t) == "miniwob"} - (allowed - reserved)
        if unknown:
            raise SystemExit(f"refused: unapproved MiniWoB families: {sorted(unknown)}")
        webshop_train = {f"webshop/goal{e['task_id']}" for e in webshop["train"]}
        bad_webshop = {t for t in train_tasks if t.startswith("webshop/")} - webshop_train
        if bad_webshop:
            raise SystemExit(f"refused: non-train WebShop goals in curriculum: {sorted(bad_webshop)}")
        train_rows = weighted_rows(weights, train_seeds * len(weights))
        source = f"curriculum {cur['run']} ({len(weights)} tasks, weights {cur['achieved_mix']})"
    else:
        train_tasks = [item["task_id"] for item in manifest["train"]]
        assert not (set(train_tasks) & set(val_tasks) or set(train_tasks) & test_tasks
                    or set(val_tasks) & test_tasks)
        train_rows = build_rows(train_tasks, range(train_seeds), "train")
        source = "manifests/v2_miniwob_tasks.json train list"
    val_rows = validation_rows(val_tasks, webshop, val_seeds, sorted(test_tasks),
                               int(os.environ.get("TINY_EYES_V2_VAL_DEV_SEEDS", "8")),
                               int(os.environ.get("TINY_EYES_V2_VAL_GOALS", "100")))
    import pandas as pd  # only here: the checks above must run without pandas (tests, dry runs)
    train, val = pd.DataFrame(train_rows), pd.DataFrame(val_rows)
    train.to_parquet(root / "train.parquet")
    val.to_parquet(root / "val.parquet")
    counts = {env: sum(env_of(t) == env for t in train_tasks) for env in ("miniwob", "webshop")}
    print(f"train={len(train)} val={len(val)} source={source} env_tasks={counts} tasks={','.join(train_tasks)} "
          f"val_tasks={','.join(sorted({r['data_source'] for r in val_rows}))} test_tasks_excluded={len(test_tasks)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="data/v2")
    ap.add_argument("--curriculum")
    a = ap.parse_args()
    main(a.out_dir, a.curriculum)
