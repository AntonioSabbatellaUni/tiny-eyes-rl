"""Dataset rows for the pilot: curriculum weights, test-family refusal, default unchanged. No pandas needed."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("make_dataset", ROOT / "scripts/v2/make_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_weighted_rows_follow_the_sampling_weights():
    mod = _load()
    rows = mod.weighted_rows({"browsergym/miniwob.a": 0.75, "browsergym/miniwob.b": 0.25}, total=40)
    counts = {}
    for r in rows:
        counts[r["extra_info"]["task"]] = counts.get(r["extra_info"]["task"], 0) + 1
    assert counts == {"browsergym/miniwob.a": 30, "browsergym/miniwob.b": 10}
    assert all(r["extra_info"]["split"] == "train" for r in rows)


def test_every_weighted_task_gets_at_least_one_row():
    mod = _load()
    rows = mod.weighted_rows({"browsergym/miniwob.a": 0.999, "browsergym/miniwob.b": 0.001}, total=10)
    assert {r["extra_info"]["task"] for r in rows} == {"browsergym/miniwob.a", "browsergym/miniwob.b"}


def test_a_test_family_in_a_curriculum_is_refused(tmp_path):
    mod = _load()
    cur = {"run": "t", "achieved_mix": {"miniwob": 1.0},
           "tasks": [{"task": "browsergym/miniwob.click-tab", "status": "train", "weight": 1.0}]}
    path = tmp_path / "cur.json"
    path.write_text(json.dumps(cur))
    with pytest.raises(SystemExit, match="test family"):
        mod.main(str(tmp_path / "out"), str(path))


def test_a_curriculum_without_train_tasks_is_refused(tmp_path):
    mod = _load()
    path = tmp_path / "cur.json"
    path.write_text(json.dumps({"run": "t", "achieved_mix": {}, "tasks": []}))
    with pytest.raises(SystemExit, match="no train task"):
        mod.main(str(tmp_path / "out"), str(path))
