"""select_teacher_records: clean finishes only, grounded answers when the judge did not confirm, unique ids."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("sel", Path(__file__).parents[1] / "scripts/v2/select_teacher_records.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)

TASK = {"id": "gen001", "split": "train", "site": "www.example-tables.org", "kind": "answer",
        "start_url": "https://www.example-tables.org/", "goal": "Find the density of steel.",
        "check": {"type": "normalized", "expected": "7850"}}


def rec(**kw):
    base = {"task_id": "gen001", "run": "s1", "outcome": "agent finished", "invalid": 0, "action_errors": 0,
            "answer": "7850", "messages": [{"role": "user", "content": "Steel density 7850"}]}
    return {**base, **kw}


def write(tmp, name, rows):
    p = tmp / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def test_select_keeps_clean_grounded_and_renames(tmp_path):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"tasks": [TASK, {**TASK, "id": "gen002", "goal": "Find the density of iron."},
                                              {**TASK, "id": "gen003", "goal": "Find the density of lead."}]}))
    recs = write(tmp_path, "r.jsonl", [rec(), rec(task_id="gen002", answer="9999"),
                                       rec(task_id="gen003", invalid=1)])
    judged = write(tmp_path, "j.jsonl", [{"run": "s1", "task_id": t, "checker": True, "judge": False}
                                         for t in ("gen001", "gen002", "gen003")])
    records, tasks, reasons = sel.select([("c1", str(manifest), judged, [recs])])
    assert [r["task"] for r in records] == ["live/c1-gen001"] and records[0]["reward"] == 1.0
    assert tasks[0]["id"] == "c1-gen001"
    assert reasons == {"judge did not confirm and the answer is in no recorded page": 1, "not a clean finish": 1}


def test_escaped_icon_glyph_is_refused():
    assert sel.ODD.search("\\ue801 NOAA on YouTube") and not sel.ODD.search("NOAA on YouTube")


def test_grounding_and_judge_use_actual_decision_pages():
    from tiny_eyes.v2_obs import history_summary
    from tiny_eyes.v2_policy import user_message
    from tiny_eyes.v2_propose import judge_evidence

    summary = {"role": "user", "content": history_summary("https://example.org", "", "answer 7850")}
    last = {"role": "tool", "content": user_message("Is the density 7850?", "Home")}
    record = rec(messages=[summary, last])
    assert not sel.grounded(record)
    assert "7850" not in judge_evidence(record, ["7850"])

    assert not sel.grounded(rec(answer="one", messages=[last]))
    lookup = {"role": "tool", "content": "Steel 7850"}
    assert "Steel 7850" in judge_evidence(rec(messages=[summary, lookup, last]), ["7850"])

    page = {"role": "user", "content": [{"type": "text", "text": user_message("Find density", "Steel 7850")}]}
    record["decision_chats"] = [{"messages": [page]}, {"messages": [summary, last]}]
    assert sel.grounded(record)
    evidence = judge_evidence(record, ["7850"])
    assert evidence.count("7850") == 1 and "Steel 7850" in evidence and "Home" in evidence
