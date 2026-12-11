"""Curriculum screen -> sampling manifest: group classification, variance drop, mixture fallbacks."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tiny_eyes import v2_curriculum as cur

ROOT = Path(__file__).resolve().parents[1]


def _mw(task, seed, reward, group):
    return {"task": task, "seed": seed, "group_index": group, "result": {"reward": reward}}


def _miniwob_rows(task, seed, successes, n=8):
    return [_mw(task, seed, 1.0 if i < successes else 0.0, i) for i in range(n)]


def test_curriculum_refuses_injected_rows():
    with pytest.raises(ValueError, match="Re-screen"):
        cur.screen({"webshop": [{"task_id": 0, "reward": 1}, {"task_id": 0, "reward": 0, "fault": "stale-click"}]})


@pytest.mark.parametrize("bad", [{"infra_error": True}, {"context_overflow": True}, {"reward": None}])
def test_unscored_rows_drop_their_group_and_are_reported(bad):
    dropped = []
    out = cur.screen({"webshop": [{"task_id": 0, "reward": 1}, {"task_id": 0, "reward": 0, **bad},
                                  {"task_id": 1, "reward": 1}]}, dropped=dropped)
    assert list(out["webshop"]) == ["webshop/goal1"]
    assert dropped == [("webshop", "webshop/goal0", "all")]
    rows = _miniwob_rows("browsergym/miniwob.click-a", 42, 4) + [_mw("browsergym/miniwob.click-a", 43, 1.0, 0)]
    rows[0] = {**rows[0], "result": {"error": "boom"}}
    dropped = []
    out = cur.screen({"miniwob": rows}, dropped=dropped)["miniwob"]["browsergym/miniwob.click-a"]
    assert out["rollouts"] == 1 and dropped == [("miniwob", "browsergym/miniwob.click-a", "seed42")]


def test_groups_are_classified_per_prompt_not_per_episode():
    rows = (_miniwob_rows("browsergym/miniwob.click-a", 42, 8)      # all_success
            + _miniwob_rows("browsergym/miniwob.click-a", 43, 0)    # all_fail
            + _miniwob_rows("browsergym/miniwob.click-a", 44, 3))   # mixed
    out = cur.screen({"miniwob": rows})["miniwob"]["browsergym/miniwob.click-a"]
    assert out["groups"] == {"all_success": 1, "all_fail": 1, "mixed": 1}
    assert out["rollouts"] == 24 and out["success_rate"] == pytest.approx(11 / 24, abs=1e-4)
    assert out["family"] == "click-a"


def test_webshop_one_group_per_goal_and_webarena_scored_by_native_evaluator():
    ws = [{"task_id": 0, "sample": s, "reward": 1.0 if s < 4 else 0.0} for s in range(8)]
    wa = [{"task_id": 11, "sample": s} for s in range(4)]
    scores = {(11, 0): 0.0, (11, 1): 0.0, (11, 2): 1.0, (11, 3): 0.5}  # 0.5 is not a success
    out = cur.screen({"webshop": ws, "webarena": wa}, scores)
    assert out["webshop"]["webshop/goal0"]["groups"] == {"all_success": 0, "all_fail": 0, "mixed": 1}
    assert out["webarena"]["webarena/11"]["groups"] == {"all_success": 0, "all_fail": 0, "mixed": 1}
    assert out["webarena"]["webarena/11"]["success_rate"] == 0.25


def test_no_variance_tasks_are_dropped_and_mixture_is_50_35_15_when_all_admitted():
    # MiniWoB: 2 mixed families; WebShop: 1 mixed goal (training is blocked, so it is excluded below)
    screened = {
        "miniwob": {"browsergym/miniwob.a": {"family": "a", "rollouts": 16, "success_rate": .5,
                                             "groups": {"all_success": 0, "all_fail": 0, "mixed": 2}},
                    "browsergym/miniwob.b": {"family": "b", "rollouts": 8, "success_rate": 1.0,
                                             "groups": {"all_success": 1, "all_fail": 0, "mixed": 0}}},
        "webshop": {"webshop/goal0": {"family": "webshop/goal0", "rollouts": 8, "success_rate": .5,
                                      "groups": {"all_success": 0, "all_fail": 0, "mixed": 1}}},
    }
    m = cur.build_manifest(screened, run="t", created="2026-11-24", trainable=("miniwob", "webshop"))
    status = {t["task"]: t["status"] for t in m["tasks"]}
    assert status["browsergym/miniwob.b"] == "dropped_no_variance"
    assert status["browsergym/miniwob.a"] == "train"
    assert m["achieved_mix"]["miniwob"] == pytest.approx(0.5 / 0.85, abs=1e-4)
    assert m["achieved_mix"]["webshop"] == pytest.approx(0.35 / 0.85, abs=1e-4)
    assert m["reallocated_from"] == {"webarena": 0.15}
    assert sum(t["weight"] for t in m["tasks"]) == pytest.approx(1.0, abs=1e-4)


def test_webshop_can_be_marked_unavailable_and_its_share_reallocated_to_miniwob():
    screened = {
        "miniwob": {"browsergym/miniwob.a": {"family": "a", "rollouts": 8, "success_rate": .5,
                                             "groups": {"all_success": 0, "all_fail": 0, "mixed": 1}}},
        "webshop": {"webshop/goal0": {"family": "webshop/goal0", "rollouts": 8, "success_rate": .5,
                                      "groups": {"all_success": 0, "all_fail": 0, "mixed": 1}}},
    }
    m = cur.build_manifest(screened, run="t", created="2026-11-24", trainable=("miniwob",))
    status = {t["task"]: t["status"] for t in m["tasks"]}
    assert status["webshop/goal0"] == "blocked"
    assert m["achieved_mix"] == {"miniwob": 1.0, "webshop": 0.0, "webarena": 0.0}
    assert m["reallocated_from"] == {"webshop": 0.35, "webarena": 0.15}
    assert m["tasks"][0]["weight"] == pytest.approx(1.0)


def test_default_trainable_mix_admits_webshop_and_reallocates_only_webarena():
    screened = {
        "miniwob": {"browsergym/miniwob.a": {"family": "a", "rollouts": 8, "success_rate": .5,
                                             "groups": {"all_success": 0, "all_fail": 0, "mixed": 1}}},
        "webshop": {"webshop/goal8": {"family": "webshop/goal8", "rollouts": 8, "success_rate": .5,
                                       "groups": {"all_success": 0, "all_fail": 0, "mixed": 1}}},
    }
    manifest = cur.build_manifest(screened, run="t", created="2026-11-24")
    assert manifest["achieved_mix"]["miniwob"] == pytest.approx(0.50 / 0.85, abs=1e-4)
    assert manifest["achieved_mix"]["webshop"] == pytest.approx(0.35 / 0.85, abs=1e-4)
    assert manifest["reallocated_from"] == {"webarena": 0.15}


def test_webarena_without_mixed_groups_is_eval_only_and_never_trained():
    screened = {
        "miniwob": {"browsergym/miniwob.a": {"family": "a", "rollouts": 8, "success_rate": .5,
                                             "groups": {"all_success": 0, "all_fail": 0, "mixed": 1}}},
        "webarena": {"webarena/11": {"family": "webarena/11", "rollouts": 8, "success_rate": 0.0,
                                     "groups": {"all_success": 0, "all_fail": 1, "mixed": 0}}},
    }
    m = cur.build_manifest(screened, run="t", created="2026-11-24", trainable=("miniwob", "webarena"))
    wa = [t for t in m["tasks"] if t["env"] == "webarena"][0]
    assert wa["status"] == "dropped_no_variance"
    assert m["summary"]["webarena"]["train"] == 0
    assert m["reallocated_from"]["webarena"] == 0.15


def test_unscreened_candidates_are_listed_but_never_trained():
    m = cur.build_manifest(
        {"miniwob": {"browsergym/miniwob.a": {"family": "a", "rollouts": 8, "success_rate": .5,
                                              "groups": {"all_success": 0, "all_fail": 0, "mixed": 1}}}},
        run="t", created="2026-11-24", candidates={"miniwob": ["browsergym/miniwob.new"]})
    new = [t for t in m["tasks"] if t["task"] == "browsergym/miniwob.new"][0]
    assert new["status"] == "unscreened" and new["weight"] == 0.0


def test_nothing_admitted_is_an_error_not_an_empty_manifest():
    with pytest.raises(ValueError, match="nothing to train"):
        cur.build_manifest({}, run="t", created="2026-11-24")


def test_webarena_scores_are_read_from_native_eval_results(tmp_path):
    d = tmp_path / "s2" / "11"
    d.mkdir(parents=True)
    (d / "eval_result.json").write_text(json.dumps({"score": 1.0, "status": "success"}))
    assert cur.load_webarena_scores(tmp_path) == {(11, 2): 1.0}


def test_miniwob_candidates_exclude_test_families_and_include_pending():
    manifest = {"train": [{"task_id": "browsergym/miniwob.click-widget"}],
                "test": [{"task_id": "browsergym/miniwob.click-tab"}],
                "pending_v3_rescreen": [{"family": "enter-text"}]}
    assert cur.miniwob_candidates(manifest) == ["browsergym/miniwob.click-widget",
                                                "browsergym/miniwob.enter-text"]


def test_proposed_manifest_candidates_never_include_a_test_family():
    proposed = json.loads((ROOT / "manifests/v2_miniwob_tasks.proposed.json").read_text())
    test = {e["task_id"] for e in proposed["test"]}
    assert not (set(cur.miniwob_candidates(proposed)) & test)
    official = {e["task_id"] for e in json.loads((ROOT / "manifests/v2_miniwob_tasks.json").read_text())["test"]}
    assert official == test  # frozen panel: both manifests agree
    # no train candidate is a variant of a test family (click-tab -> click-tab-2 stays out of train)
    assert not [c for c in cur.miniwob_candidates(proposed) for t in test if c.startswith(t + "-")]
    assert {"browsergym/miniwob.use-autocomplete", "browsergym/miniwob.click-menu"} <= set(
        cur.miniwob_candidates(proposed))
    assert len(cur.miniwob_candidates(proposed)) >= 7


def test_render_lists_every_task_with_its_status():
    m = cur.build_manifest(
        {"miniwob": {"browsergym/miniwob.a": {"family": "a", "rollouts": 8, "success_rate": .5,
                                              "groups": {"all_success": 0, "all_fail": 0, "mixed": 1}}}},
        run="t", created="2026-11-24")
    md = cur.render_markdown(m)
    assert "| miniwob | a | 8 | 0.50 | 0 | 0 | 1 | train |" in md
    assert "Achieved: miniwob 100%" in md


def test_webshop_graded_rewards_mixed_iff_two_distinct_values():
    ws = ([{"task_id": 0, "sample": s, "reward": r} for s, r in enumerate([0.5, 1.0] * 4)]
          + [{"task_id": 1, "sample": s, "reward": 0.67} for s in range(8)]
          + [{"task_id": 2, "sample": s, "reward": 0.0} for s in range(8)])
    out = cur.screen({"webshop": ws})["webshop"]
    assert out["webshop/goal0"]["groups"]["mixed"] == 1 and out["webshop/goal0"]["success_rate"] == 1.0
    assert out["webshop/goal1"]["groups"] == {"all_success": 1, "all_fail": 0, "mixed": 0}
    assert out["webshop/goal2"]["groups"] == {"all_success": 0, "all_fail": 1, "mixed": 0}
    m = cur.build_manifest({"webshop": out}, run="t", created="2026-11-28", trainable=("webshop",))
    status = {t["task"]: t["status"] for t in m["tasks"]}
    assert status["webshop/goal0"] == "train"
    assert status["webshop/goal1"] == status["webshop/goal2"] == "dropped_no_variance"


def test_max_success_drops_near_solved_tasks():
    g = {"all_success": 1, "all_fail": 0, "mixed": 1}
    screened = {"miniwob": {"browsergym/miniwob.easy": {"family": "easy", "rollouts": 16, "success_rate": .94, "groups": g},
                            "browsergym/miniwob.hard": {"family": "hard", "rollouts": 16, "success_rate": .5, "groups": g}}}
    m = cur.build_manifest(screened, run="t", created="2026-11-28", trainable=("miniwob",), max_success=0.9)
    status = {t["task"]: (t["status"], t["weight"]) for t in m["tasks"]}
    assert status["browsergym/miniwob.easy"] == ("dropped_easy", 0.0)
    assert status["browsergym/miniwob.hard"] == ("train", 1.0)


def test_max_success_never_drops_webshop_goals():
    from tiny_eyes.v2_curriculum import build_manifest, screen
    eps = {"webshop": [{"task_id": 7, "sample": i, "reward": r} for i, r in enumerate([0.5, 1.0] * 4)]}
    m = build_manifest(screen(eps), run="t", created="2026-11-28", trainable=("miniwob", "webshop"), max_success=0.9)
    row = next(t for t in m["tasks"] if t["env"] == "webshop")
    assert row["status"] == "train"  # bought 8/8 but graded rewards differ: still GRPO signal


def test_reweight_from_training_rollouts_keeps_mix_and_floors_constant_tasks():
    m = {"achieved_mix": {"miniwob": 0.5, "webshop": 0.5, "webarena": 0.0}, "tasks": [
        {"env": "miniwob", "task": "a", "status": "train", "weight": 0.25},
        {"env": "miniwob", "task": "b", "status": "train", "weight": 0.25},
        {"env": "webshop", "task": "w1", "status": "train", "weight": 0.25},
        {"env": "webshop", "task": "w2", "status": "train", "weight": 0.25},
        {"env": "miniwob", "task": "d", "status": "dropped_no_variance", "weight": 0.0}]}
    rows = [{"task": "a", "seed": 1, "split": "train", "reward": r} for r in (0, 1)]
    rows += [{"task": "b", "seed": 1, "split": "train", "reward": 0}] * 2
    rows += [{"task": "b", "seed": 1, "split": "train", "reward": 1, "min_global_steps": 3}] * 2  # other step: own group
    rows += [{"task": "b", "seed": 1, "split": "train", "reward": 1, "_src": "run2"}] * 2  # other run: own group
    rows += [{"task": "w1", "seed": 1, "split": "train", "reward": r} for r in (0.2, 1.0)]
    rows += [{"task": "b", "seed": 2, "split": "validation", "reward": r} for r in (0, 1)]  # ignored
    out = {t["task"]: t for t in cur.reweight(m, rows)["tasks"]}
    assert out["a"]["rollout_signal"] == "mixed 1.00" and out["b"]["rollout_signal"] == "mixed 0.00"  # 3 constant groups, none merged
    assert abs(out["a"]["weight"] - 0.5 * 1 / 1.1) < 1e-6 and abs(out["b"]["weight"] - 0.5 * 0.1 / 1.1) < 1e-6  # 1 : floor
    assert out["w1"]["rollout_signal"] == "mixed 1.00 perfect" and out["w2"]["rollout_signal"] == "unseen"
    assert abs(out["w1"]["weight"] - 0.4) < 1e-6 and abs(out["w2"]["weight"] - 0.1) < 1e-6  # 1*2 : 0.5
    assert out["d"]["weight"] == 0.0 and m["tasks"][0]["weight"] == 0.25  # input untouched
    again = {t["task"]: t for t in cur.reweight(cur.reweight(m, rows), rows)["tasks"]}
    assert all(abs(again[k]["weight"] - out[k]["weight"]) < 1e-6 for k in out)  # passes do not compound


def test_miniwob_weights_follow_learnability_p_times_one_minus_p():
    mixed = {"all_success": 0, "all_fail": 0, "mixed": 2}
    screened = {"miniwob": {f"browsergym/miniwob.{f}": {"family": f, "rollouts": 16, "success_rate": p,
                                                       "groups": mixed} for f, p in (("half", .5), ("easy", .875))}}
    m = cur.build_manifest(screened, run="t", created="2026-12-08", trainable=("miniwob",))
    w = {t["family"]: t["weight"] for t in m["tasks"]}
    assert w["half"] / w["easy"] == pytest.approx(.25 / (.875 * .125), rel=1e-3)
    assert w["half"] + w["easy"] == pytest.approx(1.0, abs=1e-4)
