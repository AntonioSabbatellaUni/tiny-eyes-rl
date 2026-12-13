"""Frozen-eval table: per-suite normalisation, metrics, n/a handling and the base/step10/step20 layout."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path


from tiny_eyes import v2_eval_table as ev

ROOT = Path(__file__).resolve().parents[1]


def test_miniwob_row_counts_invalid_replies_tokens_and_infra_errors_separately():
    ok = {"actions": [{"kind": "native_bid", "generated_tokens": 6},
                      {"kind": "invalid", "generated_tokens": 10}],
          "result": {"reward": 1.0}, "duration_s": 4.0}
    infra = {"actions": [], "result": {"reward": 0.0, "error": "EnvError: x"}, "duration_s": 0.5}
    s = ev.summarize([ev.miniwob_episode(ok), ev.miniwob_episode(infra)])
    assert s["episodes"] == 2 and s["completed"] == 1       # the env error is not a completed task
    assert s["success_rate"] == 1.0
    assert s["invalid_per_episode"] == 1.0 and s["tokens_per_task"] == 16 and s["latency_per_task"] == 4.0


def test_webshop_uses_top_level_invalid_count_and_reward():
    rec = {"reward": 0.5, "invalid": 2, "terminal_reason": "purchase", "duration_s": 20.0,
           "decisions": [{"generated_tokens": 5}, {"generated_tokens": 7}]}
    e = ev.webshop_episode(rec)
    assert e.success and e.completed and e.invalid == 2 and e.tokens == 12 and e.latency_s == 20.0


def test_webarena_needs_a_native_score_to_count_as_completed():
    rec = {"invalid": 0, "decisions": [{"generated_tokens": 80}], "duration_s": 9.0}
    assert ev.webarena_episode(rec, 1.0).success
    unscored = ev.webarena_episode(rec, None)
    assert not unscored.completed and not unscored.success
    assert ev.summarize([unscored])["success_rate"] is None  # nothing completed: n/a, not 0


def test_daytoday_reports_tokens_and_invalid_as_not_recorded_and_excludes_infra_tags():
    ok = ev.daytoday_episode({"success": True, "tag": "ok", "decisions": 4, "wall_s": 30.0})
    infra = ev.daytoday_episode({"success": False, "tag": "runner-error", "decisions": 0, "wall_s": 1.0})
    s = ev.summarize([ok, infra])
    assert s["completed"] == 1 and s["success_rate"] == 1.0
    assert s["tokens_per_task"] is None and s["invalid_per_episode"] is None


def test_outages_and_overflows_are_unscored():
    summary = ev.summarize([ev.webshop_episode({"infra_error": "offline"}),
                            ev.miniwob_episode({"infra_error": True, "result": {"reward": 0}}),
                            ev.daytoday_episode({"tag": "context-overflow"})])
    assert summary["completed"] == 0 and summary["context_overflow"] == 1


def test_a_row_without_a_numeric_reward_is_not_completed():
    eps = [ev.miniwob_episode({"result": {"reward": None}}), ev.miniwob_episode({"result": {}}),
           ev.webshop_episode({"reward": None, "terminal_reason": "purchased"}),
           ev.miniwob_episode({"result": {"reward": 0.0}})]
    assert [e.completed for e in eps] == [False, False, False, True]


def test_a_missing_value_is_never_reported_as_zero():
    s = ev.summarize([ev.Episode(True, True, None, 3, None, 2.0)])
    assert s["tokens_per_task"] is None and s["invalid_per_episode"] is None
    md = ev.table({"base": {"daytoday_test": s}})
    assert "inv n/a" in md and "· tok n/a ·" in md


def test_table_has_base_step10_step20_and_names_every_skipped_suite():
    s = ev.summarize([ev.Episode(True, True, 0, 4, 100, 3.0), ev.Episode(False, True, 1, 5, 120, 5.0)])
    results = {"base": {"miniwob_test": s}, "step10": {"miniwob_test": s}}
    skipped = {"base": {"webshop_heldout": "no held-out goals in manifests/v2_webshop_tasks.json"},
               "step20": {"webshop_heldout": "no held-out goals"}}
    md = ev.table(results, skipped)
    header = [line for line in md.splitlines() if line.startswith("| suite")][0]
    assert header == "| suite | base | step10 | step20 |"
    row = [line for line in md.splitlines() if line.startswith("| miniwob_test")][0]
    assert "50.0% (2/2)" in row and "inv 0.50" in row and "tok 110" in row
    assert "not run: no held-out goals in manifests" in md
    assert "| webarena_heldout | not run" in md  # no output and no reason: still shown, never 0


def test_eval_table_cli_builds_the_three_columns_from_a_label_tree(tmp_path):
    spec = importlib.util.spec_from_file_location("eval_table", ROOT / "scripts/v2/eval_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = tmp_path / "run"
    for label, reward in (("base", 0.0), ("step10", 1.0), ("step20", 1.0)):
        d = root / label
        d.mkdir(parents=True)
        row = {"actions": [{"kind": "native_bid", "generated_tokens": 6}], "result": {"reward": reward},
               "duration_s": 2.0}
        (d / "miniwob_test.jsonl").write_text(json.dumps(row) + "\n")
    (root / "step20" / "webshop_heldout.skipped.json").write_text(json.dumps({"reason": "no held-out"}))
    out = tmp_path / "table.md"
    assert mod.main(["--run", "run", "--root", str(root), "--out", str(out)]) == 0
    text = out.read_text()
    assert "| miniwob_test | 0.0% (1/1)" in text and "100.0% (1/1)" in text
    assert "not run: no held-out" in text
    data = json.loads(out.with_suffix(".json").read_text())
    assert data["results"]["step10"]["miniwob_test"]["success_rate"] == 1.0


def test_webarena_scores_feed_the_table_from_the_label_directory(tmp_path):
    spec = importlib.util.spec_from_file_location("eval_table", ROOT / "scripts/v2/eval_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = tmp_path / "base"
    (d / "webarena_eval" / "s0" / "11").mkdir(parents=True)
    (d / "webarena_eval" / "s0" / "11" / "eval_result.json").write_text(json.dumps({"score": 1.0}))
    (d / "webarena_heldout.jsonl").write_text(json.dumps(
        {"task_id": 11, "sample": 0, "invalid": 0, "decisions": [{"generated_tokens": 5}],
         "duration_s": 3.0}) + "\n")
    eps = mod.suite_episodes(d, "base")
    assert eps["webarena_heldout"][0].success


def test_miniwob_context_overflow_leaves_the_denominator_and_is_counted():
    ok = {"actions": [], "result": {"reward": 1.0}, "duration_s": 1.0}
    over = {"actions": [], "result": {"type": "result", "reward": 0.0, "terminated": False,
                                      "truncated": True, "context_overflow": True}}
    s = ev.summarize([ev.miniwob_episode(ok), ev.miniwob_episode(over)])
    assert s["success_rate"] == 1.0 and s["completed"] == 1 and s["context_overflow"] == 1
    assert "(1/2, 1 context_overflow)" in ev.cell(s, None)


def test_webshop_context_overflow_is_counted():
    over = {"reward": 0.0, "terminal_reason": "error", "decisions": [], "invalid": 0, "context_overflow": True}
    s = ev.summarize([ev.webshop_episode({"reward": 1.0, "terminal_reason": "purchased", "decisions": []}),
                      ev.webshop_episode(over)])
    assert s["completed"] == 1 and s["context_overflow"] == 1


def test_paired_reliability_requires_all_trials_and_perfect_shop(tmp_path):
    import pytest
    spec = importlib.util.spec_from_file_location("rel", ROOT / "scripts/v2/reliability.py")
    rel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rel)
    path = tmp_path / "rows.jsonl"

    def panel(values, **extra):
        path.write_text("".join(json.dumps(dict(split="validation", sample=i, task_id=7,
                                                temperature=.8, reward=r, sample_seed=i, **extra)) + "\n"
                                for i, r in enumerate(values)))
        return rel.read_panel([path], "webshop", 3, 1)

    result = rel.compare(panel([1, .5, 0]), panel([1, 1, 1]))
    assert result["paired_all"] == {"win": 1}
    assert result["control"]["pass_all"] == 0 and result["control"]["pass_any"] == 1
    assert result["control"]["mean_reward"] == .5
    with pytest.raises(ValueError, match="expected"):
        panel([1, 1])
    for key, value in (("transport", "remote"), ("top_p", .9), ("generator", "local_hf")):
        with pytest.raises(ValueError, match="incompatible protocols"):
            rel.compare(panel([1, 1, 1]), panel([1, 1, 1], **{key: value}))
    click = {"kind": "native_bid"}
    prefix = [{**click, "injected": True}] * 2
    for moves, expected in [([{}, {}], 0), ([{}, click], 3)]:
        rows, _ = panel([1, 1, 1], fault="repeat-focus", actions=prefix + moves)
        assert rel.summarize(rows)["valid_action_within_two"] == expected
