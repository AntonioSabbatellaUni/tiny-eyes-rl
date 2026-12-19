import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_sft_data", ROOT / "scripts/v2/build_sft_data.py")
sft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sft)

TOOL = {"type": "function", "function": {"name": "click", "parameters": {"type": "object"}}}
CALL = "<think>\nok\n</think>\n\n<tool_call>\n<function=click>\n<parameter=bid>\n[{bid}]\n</parameter>\n</function>\n</tool_call>"


def _traj(task: str, seed: int, reward: float, bid: int = 20) -> dict:
    text = ("<|im_start|>system\n# Tools\n\n<tools>\n" + json.dumps(TOOL) + "\n</tools>\n\nboilerplate\n</IMPORTANT>\n\n"
            "You are a browser task agent.<|im_end|>\n<|im_start|>user\nGoal: g\n[20] button<|im_end|>\n"
            f"<|im_start|>assistant\n{CALL.format(bid=bid)}<|im_end|>\n"
            "<|im_start|>user\n<tool_response>\nAction executed.\n\nGoal: g\n</tool_response><|im_end|>\n"
            f"<|im_start|>assistant\n{CALL.format(bid=bid)}<|im_end|>")
    return {"task": task, "seed": seed, "split": "train", "reward": reward, "text": text}


def test_build_keeps_only_successful_train_episodes(tmp_path):
    shop_goal = json.loads((ROOT / "manifests/v2_webshop_tasks.json").read_text())["train"][0]["task_id"]
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "Goal"}]},
            {"role": "assistant", "content": CALL.format(bid=3)}]
    recs = [
        _traj("browsergym/miniwob.click-widget", 1, 1.0),
        _traj("browsergym/miniwob.click-widget", 2, 1.0),             # same replies: duplicate
        _traj("browsergym/miniwob.click-widget", 3, 1.0, bid=21),     # second distinct: kept
        _traj("browsergym/miniwob.click-widget", 4, 1.0, bid=22),     # third distinct: capped
        _traj("browsergym/miniwob.enter-text-2", 5, 0.0),             # failure
        _traj("browsergym/miniwob.click-tab", 6, 1.0),                # test family
        _traj("browsergym/miniwob.click-dialog", 7, 1.0),             # validation family
        _traj("browsergym/miniwob.enter-text-2", 300_001, 1.0),       # dev seed of the val panel
        {**_traj("browsergym/miniwob.guess-number", 8, 1.0), "text": "<|vision_start|>"},  # image
        {**_traj("browsergym/miniwob.guess-number", 9, 1.0, bid=30), "text": _traj("t", 9, 1, bid=30)["text"].replace(
            "</think>\n\n<tool_call>", "</think>more thought\n\n<tool_call>", 1)},  # forced-close spill
        {"task": "browsergym/miniwob.phone-book", "seed": 1000, "result": {"reward": 1.0},
         "messages": msgs, "tools": [TOOL]},                             # miniwob_screen.py
        {"env": "webshop-small", "task_id": shop_goal, "reward": 1.0, "messages": msgs, "tools": [TOOL]},
        {"env": "webshop-small", "task_id": shop_goal, "reward": 0.8, "messages": msgs[:2] + [
            {"role": "assistant", "content": CALL.format(bid=4)}], "tools": [TOOL]},   # not perfect
        {"env": "webshop-small", "task_id": 0, "reward": 1.0, "messages": msgs, "tools": [TOOL]},  # test goal
        {"env": "webshop-small", "task_id": shop_goal, "split": "generalization_test", "reward": 1.0,
         "messages": msgs, "tools": [TOOL]},                             # train id, conflicting split
        _traj("browsergym/miniwob.use-autocomplete-nodelay", 10, 1.0),  # variant in no split
    ]
    path = tmp_path / "in.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    rows = sft.build([str(path)], per_family=2)
    assert [r["task"] for r in rows] == ["browsergym/miniwob.click-widget", "browsergym/miniwob.click-widget",
                                         "browsergym/miniwob.phone-book", f"webshop/goal{shop_goal}"]
    first = rows[0]
    assert first["tools"] == [TOOL]
    assert [m["role"] for m in first["messages"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert first["messages"][0]["content"] == "You are a browser task agent."
    assert first["messages"][3]["content"] == "Action executed.\n\nGoal: g"
    assert first["messages"][2]["content"] == CALL.format(bid=20)
    assert rows[2]["messages"][1] == {"role": "user", "content": "Goal"}
    assert len(sft.build([str(path)], per_family=2, min_webshop=0.5)) == 5


def test_build_keeps_image_episodes_only_with_pixels(tmp_path):
    def rec(seed, image, bid):
        return {"task": "browsergym/miniwob.phone-book", "seed": seed, "result": {"reward": 1.0}, "tools": [TOOL],
                "messages": [{"role": "system", "content": "sys"},
                             {"role": "user", "content": [image, {"type": "text", "text": "Goal"}]},
                             {"role": "assistant", "content": CALL.format(bid=bid)}]}
    pixels = {"type": "image", "png_b64": "iVBORw0KGgo="}
    path = tmp_path / "in.jsonl"
    path.write_text(json.dumps(rec(1, pixels, 1)) + "\n" + json.dumps(rec(2, {"type": "image"}, 2)) + "\n")
    rows = sft.build([str(path)])
    assert len(rows) == 1 and rows[0]["messages"][1]["content"] == [pixels, {"type": "text", "text": "Goal"}]


def test_balanced_batch_has_distinct_seeds_and_does_not_backfill_shortages():
    import pytest
    from collections import Counter
    recovery = [dict(task=f"train{i%4}", seed=i, fault="stale-click") for i in range(32)]
    teacher = [dict(task=f"teacher{i%4}", seed=i, fault=None) for i in range(32)]
    shop = [dict(task=f"webshop/goal{i}", seed=None, fault=None) for i in range(32)]
    rows = sft.balanced_batch(recovery, teacher, shop)
    assert Counter(r["cohort"] for r in rows) == {"teacher": 32, "shop": 32, "recovery": 32}
    with pytest.raises(ValueError, match="31/32"):
        sft.balanced_batch(recovery[:-1] + [recovery[0]], teacher, shop)


def test_repeated_focus_requires_unchanged_page_and_masks_both_clicks():
    clicks = [CALL.format(bid=i) for i in (17, 17, 18)]
    steps = [{"reply": reply, "action": f"click('{bid}')", "injected": i < 2}
             for i, (bid, reply) in enumerate(zip((17, 17, 18), clicks))]
    record = {"task": "browsergym/miniwob.use-autocomplete", "seed": 7200,
              "messages": [{"role": "assistant", "content": reply} for reply in clicks],
              "tools": [TOOL], "actions": steps, "fault": "repeat-focus", "result": {"reward": 1}}
    assert sft.normalize(record, "test") is None
    steps[1]["unchanged"] = True
    assert sft.normalize(record, "test")["mask_assistant"] == [0, 1]
    steps[1]["rejected"] = True
    assert sft.normalize(record, "test") is None
    steps[1]["rejected"] = False
    del steps[0]["action"]
    assert sft.normalize(record, "test") is None


def test_contrast_sft_skips_open_rows_when_first_page_is_not_the_bought_item(tmp_path):
    def url(path):
        return {"role": "tool", "content": f"Current URL: http://shop/{path}"}

    claim = "<think>\nThe goal is reached.\n</think>\n\n" + CALL.format(bid=5)
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "Goal: Buy one product that matches this instruction: red shoes\nCurrent URL: http://shop/search"},
            {"role": "assistant", "content": CALL.format(bid=1)}, url("item_page/s/AAA/q"),
            {"role": "assistant", "content": CALL.format(bid=2)}, url("search_results/s/q"),
            {"role": "assistant", "content": CALL.format(bid=3)}, url("item_page/s/BBB/q"),
            {"role": "assistant", "content": claim}, url("item_page/s/BBB/q?options"),
            {"role": "assistant", "content": CALL.format(bid=6)}]
    row = {"messages": msgs, "tools": [TOOL], "task": "webshop/goal3", "reward": 1.0, "source": "s", "split": "train"}
    assert sft.stop_cut(row)[2] == "BBB" and sft.stop_cut(row, bought=False)[2] == "AAA"
    sft.contrast_sft([row], [], set(), tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert [r["cohort"] for r in rows] == ["buy_contrast", "buy_contrast"]  # no open rows on an unverified page
    for r in rows:
        last = r["messages"][-1]["content"]
        assert sft.DONE not in last and "reached" not in last  # contrast rows never stop or claim the goal

    # bought item opened first: open rows appear; a held-out goal gives eval rows only
    del msgs[3:7]
    rows_ok = {**row, "messages": msgs}
    sft.contrast_sft([rows_ok, {**rows_ok, "task": "webshop/goal4"}], [], {"webshop/goal4"}, tmp_path)
    train = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    evals = [json.loads(line) for line in (tmp_path / "stop_eval.jsonl").read_text().splitlines()]
    assert sorted(r["cohort"] for r in train) == ["buy_contrast", "buy_contrast", "open_continue", "open_stop"]
    assert all(r["task"] == "webshop/goal3" for r in train)
    assert [e["kind"] for e in evals] == ["open_product", "open_search", "buy_product"]
    for r in train:
        assert r["mask_assistant"] == list(range(sum(m["role"] == "assistant" for m in r["messages"]) - 1))


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
ANSWER = "<think>\nfound\n</think>\n\n<tool_call>\n<function=answer>\n<parameter=text>\nCanberra\n</parameter>\n</function>\n</tool_call>"
DONE = "<think>\nthere\n</think>\n\n<tool_call>\n<function=done>\n</function>\n</tool_call>"


def _live_episode(tid: str, last: str, *, split: str = "train", reward: float = 1.0) -> dict:
    """A two-decision live episode through AnswerCapture + chat_record, as daytoday_bench --record-messages."""
    import base64
    from tiny_eyes.v2_daytoday import AnswerCapture, chat_record

    class Inner:
        tools = None

        def __init__(self):
            self.replies = [CALL.format(bid=20), last]

        def generate(self, messages, *, max_new_tokens, seed):
            return self.replies.pop(0)

    capture = AnswerCapture(Inner(), enable_thinking=True, answer_task=last == ANSWER)
    capture.tools = [TOOL]
    history = [{"role": "user", "content": [{"type": "image", "png": base64.b64decode(PNG)},
                                            {"type": "text", "text": "Goal: g\n[20] link"}]}]
    for _ in range(2):  # as run_episode in tools mode: system + history, raw reply appended
        returned = capture.generate([{"role": "system", "content": "sys"}, *history], max_new_tokens=8, seed=0)
        history += [{"role": "assistant", "content": returned},
                    {"role": "tool", "content": "Action executed.\n\nGoal: g\n[20] link"}]
    assert (returned == DONE) == (last == DONE)  # an answer reaches the loop as done()
    return {"task_id": tid, "task": f"live/{tid}", "split": split, "reward": reward, "error": None,
            "messages": chat_record(capture.messages), "tools": capture.tools,
            "decision_chats": [{"messages": chat_record(d["messages"]), "reply": d["reply"]}
                               for d in capture.decisions]}


def test_live_records_round_trip_and_only_train_manifest_ids(tmp_path):
    live = tmp_path / "live.json"
    live.write_text(json.dumps({"tasks": [{"id": "tr01", "split": "train"}, {"id": "tr02", "split": "train"},
                                          {"id": "d01", "split": "train"}]}))
    path = tmp_path / "live.jsonl"
    recs = [_live_episode("tr01", DONE), _live_episode("tr02", ANSWER),
            _live_episode("tr01", ANSWER, reward=0.0),  # failure
            _live_episode("d01", DONE, split="dev"), _live_episode("d01", DONE),  # bench ids, even with reward 1
            _live_episode("t01", DONE, split="test"), _live_episode("tr09", DONE)]  # not in the allowlist
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    rows = sft.build([str(path)], live_manifest=live)
    assert [r["task"] for r in rows] == ["live/tr01"] * 2 + ["live/tr02"] * 2  # one row per decision
    for row in rows:
        assert row["split"] == "train" and row["reward"] == 1.0
        assert row["messages"][1]["content"][0] == {"type": "image", "png_b64": PNG}
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant"]
    assert rows[0]["mask_assistant"] == []
    assert [m["role"] for m in rows[1]["messages"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert rows[1]["mask_assistant"] == [0]  # only the final reply is supervised
    assert rows[1]["messages"][-1]["content"] == DONE and rows[1]["tools"] == [TOOL]
    assert rows[3]["messages"][-1]["content"] == ANSWER  # the model's own answer call, not done()
    assert [t["function"]["name"] for t in rows[3]["tools"]] == ["click", "answer"]
    assert sft.build([str(path)], live_manifest=tmp_path / "absent.json") == []
    # live records carry no per-decision evidence (actions are strings): best-of skips them instead of crashing
    bench = [{**r, "actions": ["click('20')", "done()"], "decisions": 2} for r in recs]  # as daytoday_bench stores them
    path.write_text("".join(json.dumps(r) + "\n" for r in bench))
    assert sft.build([str(path)], live_manifest=live, best_of=True) == []


def test_live_decision_rows_never_show_their_target_and_old_records_are_skipped(tmp_path):
    live = tmp_path / "live.json"
    live.write_text(json.dumps({"tasks": [{"id": "tr01", "split": "train"}]}))
    replies = [CALL.format(bid=b) for b in (20, 21, 22)]
    chats, history = [], [{"role": "user", "content": "Goal: g\n[20] link"}]
    for i, reply in enumerate(replies):  # as the episode: earlier pages become "action taken" summaries
        chats.append({"messages": [{"role": "system", "content": "sys"}, *history], "reply": reply})
        history = [{"role": "user", "content": f"[earlier page omitted: u; action taken: {reply}]"},
                   {"role": "user", "content": f"Goal: g\n[{21 + i}] link"}]
    rec = {"task": "live/tr01", "split": "train", "reward": 1.0, "tools": [TOOL], "decision_chats": chats,
           "messages": [*chats[-1]["messages"], {"role": "assistant", "content": replies[-1]}]}
    path = tmp_path / "live.jsonl"
    path.write_text(json.dumps(rec) + "\n")
    rows = sft.build([str(path)], live_manifest=live)
    assert [r["messages"][-1]["content"] for r in rows] == replies
    for row in rows:
        target = row["messages"][-1]["content"]
        assert all(target not in json.dumps(m["content"]) for m in row["messages"][:-1])
    old = {k: v for k, v in rec.items() if k != "decision_chats"}
    path.write_text(json.dumps(old) + "\n")
    assert sft.build([str(path)], live_manifest=live) == []


def test_real_live_train_manifest_allowlist():
    live = sft.live_train()  # manifests/v2_live_train_tasks.json
    assert "live/tr01" in live and "live/d01" not in live
    row = {"task": "live/tr01", "split": "train", "reward": 1.0}
    assert sft.keep(row, set(), set(), 1.0, live)
    assert not sft.keep({**row, "task": "live/d01"}, set(), set(), 1.0, live)


def test_teacher_topk_is_carried_per_assistant_turn_only_when_recorded():
    shop_goal = json.loads((ROOT / "manifests/v2_webshop_tasks.json").read_text())["train"][0]["task_id"]
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Goal"},
            {"role": "assistant", "content": CALL.format(bid=3)}]
    rec = {"env": "webshop-small", "task_id": shop_goal, "reward": 1.0, "messages": msgs, "tools": [TOOL],
           "decisions": [{"reply": CALL.format(bid=3)}]}
    assert "teacher_topk" not in sft.normalize(rec, "x")
    topk = [[[7, [[7, -0.1]]]], [[8, [[8, -0.2]]]]]
    rec["decisions"][0]["teacher_topk"] = topk
    assert sft.normalize(rec, "x")["teacher_topk"] == [topk]
    del rec["decisions"]
    assert "teacher_topk" not in sft.normalize({**rec, "actions": 1}, "x")  # daytoday: an action count


def test_live_decision_rows_keep_repeated_replies_and_cap_by_episode(tmp_path):
    live = tmp_path / "live.json"
    live.write_text(json.dumps({"tasks": [{"id": "tr01", "split": "train"}]}))
    reply = CALL.format(bid=20)  # the same click on 12 different pages
    chats = [{"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": f"Goal: g\npage {i}"}],
              "reply": reply} for i in range(12)]
    rec = {"task": "live/tr01", "split": "train", "reward": 1.0, "tools": [TOOL], "decision_chats": chats}
    path = tmp_path / "live.jsonl"
    path.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n")
    rows = sft.build([str(path)], per_family=1, live_manifest=live)
    assert len(rows) == 12  # one whole episode (the duplicate episode adds nothing)


def test_live_decision_rows_skip_forced_closes_and_resample_records(tmp_path):
    live = tmp_path / "live.json"
    live.write_text(json.dumps({"tasks": [{"id": "tr01", "split": "train"}]}))
    chats = [{"messages": [{"role": "user", "content": f"Goal: g\npage {i}"}], "reply": CALL.format(bid=20 + i),
              "forced_close": i == 1} for i in range(3)]
    rec = {"task": "live/tr01", "split": "train", "reward": 1.0, "tools": [TOOL], "decision_chats": chats}
    path = tmp_path / "live.jsonl"
    path.write_text(json.dumps(rec) + "\n")
    assert [r["messages"][-1]["content"] for r in sft.build([str(path)], live_manifest=live)] == [
        CALL.format(bid=20), CALL.format(bid=22)]
    path.write_text(json.dumps({**rec, "harness": "resample"}) + "\n")
    assert sft.build([str(path)], live_manifest=live) == []
