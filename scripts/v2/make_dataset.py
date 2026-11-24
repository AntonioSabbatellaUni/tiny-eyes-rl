"""Create veRL rows for on-demand screenshot pilot MiniWoB tasks."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

MANIFEST = Path(__file__).resolve().parents[2] / "manifests/v2_miniwob_tasks.json"


def build_rows(tasks: list[str], seeds: range, split: str) -> list[dict]:
    return [
        {
            "data_source": task,
            "agent_name": "tiny_eyes_v2",
            "prompt": [{"role": "user", "content": f"{task} seed {seed}"}],
            "extra_info": {"task": task, "seed": seed, "split": split,
                           "prompt_version": "browsergym-bid-v1", "index": seed},
        }
        for task in tasks for seed in seeds
    ]


def main(out_dir: str) -> None:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    train_tasks = [item["task_id"] for item in manifest["train"]]
    val_tasks = [item["task_id"] for item in manifest["validation"]]
    test_tasks = {item["task_id"] for item in manifest["test"]}
    assert not (set(train_tasks) & set(val_tasks) or set(train_tasks) & test_tasks
               or set(val_tasks) & test_tasks)
    train_seeds = int(os.environ.get("TINY_EYES_V2_TRAIN_SEEDS", "128"))
    val_seeds = int(os.environ.get("TINY_EYES_V2_VAL_SEEDS", "24"))
    train = pd.DataFrame(build_rows(train_tasks, range(train_seeds), "train"))
    val = pd.DataFrame(build_rows(val_tasks, range(100_000, 100_000 + val_seeds), "validation"))
    train.to_parquet(root / "train.parquet")
    val.to_parquet(root / "val.parquet")
    print(f"train={len(train)} val={len(val)} tasks={','.join(train_tasks)} "
          f"val_tasks={','.join(val_tasks)} test_tasks_excluded={len(test_tasks)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/v2")
