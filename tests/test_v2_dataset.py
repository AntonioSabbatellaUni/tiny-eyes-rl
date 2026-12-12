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


def test_mixed_curriculum_rows_keep_environment_type_and_train_split():
    mod = _load()
    rows = mod.weighted_rows({"browsergym/miniwob.click-button": 0.6,
                              "webshop/goal8": 0.4}, total=10)
    types = {r["extra_info"]["env_type"] for r in rows}
    assert types == {"miniwob", "webshop"}
    assert all(r["extra_info"]["split"] == "train" for r in rows)


def test_a_test_family_in_a_curriculum_is_refused(tmp_path):
    mod = _load()
    cur = {"run": "t", "achieved_mix": {"miniwob": 1.0},
           "tasks": [{"task": "browsergym/miniwob.click-tab", "status": "train", "weight": 1.0}]}
    path = tmp_path / "cur.json"
    path.write_text(json.dumps(cur))
    with pytest.raises(SystemExit, match="test family"):
        mod.main(str(tmp_path / "out"), str(path))


def test_train_rejects_unassigned_variant_even_when_absent_from_test_list(tmp_path):
    mod = _load()
    path = tmp_path / "cur.json"
    path.write_text(json.dumps({"tasks": [{"task": "browsergym/miniwob.choose-date-nodelay",
                                           "weight": 1, "status": "train"}]}))
    with pytest.raises(SystemExit, match="unapproved"):
        mod.main(str(tmp_path / "out"), str(path))


def test_a_curriculum_without_train_tasks_is_refused(tmp_path):
    mod = _load()
    path = tmp_path / "cur.json"
    path.write_text(json.dumps({"run": "t", "achieved_mix": {}, "tasks": []}))
    with pytest.raises(SystemExit, match="no train task"):
        mod.main(str(tmp_path / "out"), str(path))


def test_curriculum_refuses_a_webshop_validation_goal(tmp_path):
    mod = _load()
    webshop = json.loads((ROOT / "manifests/v2_webshop_tasks.json").read_text())
    goal = webshop["validation"][0]["task_id"]
    path = tmp_path / "cur.json"
    path.write_text(json.dumps({"run": "t", "achieved_mix": {"webshop": 1.0},
                                "tasks": [{"env": "webshop", "task": f"webshop/goal{goal}",
                                           "status": "train", "weight": 1.0}]}))
    with pytest.raises(SystemExit, match="non-train WebShop goals"):
        mod.main(str(tmp_path / "out"), str(path))


def test_validation_panel_is_solvable_and_disjoint_from_train_and_test():
    mod = _load()
    proposed = json.loads(mod.PROPOSED.read_text())
    webshop = json.loads((ROOT / "manifests/v2_webshop_tasks.json").read_text())
    cur = json.loads((ROOT / "manifests/v2_curriculum_v2pilot8.json").read_text())
    rows = mod.validation_rows([i["task_id"] for i in proposed["validation"]], webshop, 12)
    assert all(r["extra_info"]["split"] == "validation" for r in rows)
    sources = [r["data_source"] for r in rows]
    assert {d: sources.count(d) for d in sources} == {
        "browsergym/miniwob.click-dialog": 12, "browsergym/miniwob.click-button-sequence": 12, "webshop": 24}
    tasks = [r["extra_info"]["task"] for r in rows]
    miniwob = [t for t in tasks if not t.startswith("webshop/")]
    assert {t: miniwob.count(t) for t in miniwob} == {
        "browsergym/miniwob.click-dialog": 12, "browsergym/miniwob.click-button-sequence": 12}
    goals = [t for t in tasks if t.startswith("webshop/")]
    assert len(goals) == len(set(goals)) == 24
    reserved = {f"webshop/goal{e['task_id']}" for k in ("train", "generalization_test", "test")
                for e in webshop[k]}
    test = mod.test_families(proposed, json.loads(mod.MANIFEST.read_text()))
    assert not set(tasks) & (reserved | test | {t["task"] for t in cur["tasks"]})


def test_dev_panel_uses_test_families_only_on_dev_seeds():
    mod = _load()
    webshop = json.loads((ROOT / "manifests/v2_webshop_tasks.json").read_text())
    test = sorted(mod.test_families(json.loads(mod.PROPOSED.read_text()), json.loads(mod.MANIFEST.read_text())))
    rows = mod.validation_rows(["browsergym/miniwob.click-dialog"], webshop, 2, test, 8, 100)
    dev = [r for r in rows if r["extra_info"]["task"] in test]
    assert len(dev) == 8 * len(test) and {r["data_source"] for r in dev} == set(test)
    assert all(300_000 <= r["extra_info"]["seed"] < 300_008 for r in dev)  # frozen eval uses 200000+
    shop = [r for r in rows if r["data_source"] == "webshop"]
    assert len({r["extra_info"]["task"] for r in shop}) == 100
