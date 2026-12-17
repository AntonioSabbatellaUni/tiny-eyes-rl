"""Day-to-day benchmark: manifest validity, automatic checkers, answer capture, failure tags.

Pure tests: no browser, no model, no network (the manifest is read from disk).
"""
import pytest

from tiny_eyes.v2_daytoday import (MANIFEST, ANSWER_SUFFIX, AnswerCapture, answer_matches,
                                   goal_text,
                                   is_blocked, judge, load_manifest, normalize, tasks_for,
                                   url_matches, validate_manifest)


@pytest.fixture(scope="module")
def manifest():
    return load_manifest()


def by_id(manifest, tid):
    return next(t for t in manifest["tasks"] if t["id"] == tid)


# --- manifest -------------------------------------------------------------------------------

def test_manifest_is_valid(manifest):
    assert validate_manifest(manifest) == []


def test_split_sizes_and_sites(manifest):
    assert len(tasks_for(manifest, "dev")) == 20
    assert len(tasks_for(manifest, "test")) == 10
    assert len({t["site"] for t in manifest["tasks"]}) >= 10


def test_test_ids_are_the_t_series(manifest):
    assert [t["id"] for t in tasks_for(manifest, "test")] == [f"t{i:02d}" for i in range(1, 11)]


def test_every_task_has_one_automatic_check(manifest):
    for task in manifest["tasks"]:
        want = "url" if task["kind"] == "navigation" else {"normalized", "regex"}
        kinds = {task["check"]["type"]}
        assert kinds == {"url"} if task["kind"] == "navigation" else kinds <= want


def test_validate_flags_bad_manifest(manifest):
    broken = {"tasks": [dict(manifest["tasks"][0], split="prod")] + manifest["tasks"][1:]}
    errors = validate_manifest(broken)
    assert any("bad split" in e for e in errors)
    assert any("split must be 20 dev + 10 test" in e for e in errors)


def test_validate_flags_wrong_task_count(manifest):
    errors = validate_manifest({"tasks": manifest["tasks"][:29]})
    assert any("expected 30 tasks, found 29" in e for e in errors)


def test_live_train_manifest_is_valid_and_disjoint_from_the_frozen_sites(manifest):
    train = load_manifest(MANIFEST.parent / "v2_live_train_tasks.json")
    assert validate_manifest(train) == []
    assert not {t["site"] for t in train["tasks"]} & {t["site"] for t in manifest["tasks"]}
    assert validate_manifest({"tasks": train["tasks"]})  # no train flag: frozen rules apply


def test_train_manifest_rejects_dev_tasks(manifest):
    errors = validate_manifest({"split": "train", "tasks": manifest["tasks"][:3]})
    assert any("train tasks only" in e for e in errors)


def test_goal_text_suffix_only_for_answer_tasks(manifest):
    answer = by_id(manifest, "d02")
    nav = by_id(manifest, "d04")
    assert goal_text(answer).endswith(ANSWER_SUFFIX)
    assert "send_msg_to_user" in goal_text(answer)
    assert goal_text(nav) == nav["goal"]


# --- normalisation and answer matching -------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("  Canberra. ", "canberra"),
    ("“Canberra”", "canberra"),
    ("Hello   World", "hello world"),
    (None, ""),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_normalized_match_accepts_case_and_trailing_period():
    check = {"type": "normalized", "expected": "Canberra"}
    assert answer_matches(check, "canberra.")
    assert answer_matches(check, " CANBERRA ")
    assert not answer_matches(check, "Canberra, Australia")
    assert not answer_matches(check, "")
    assert not answer_matches(check, None)


def test_normalized_match_keeps_punctuation_inside_the_answer():
    check = {"type": "normalized", "expected": "BERT: Pre-training of Deep Bidirectional "
                                              "Transformers for Language Understanding"}
    assert answer_matches(check, "BERT: Pre-training of Deep Bidirectional Transformers "
                                 "for Language Understanding")
    assert not answer_matches(check, "BERT")


@pytest.mark.parametrize("answer, ok", [
    ("BSD-3-Clause", True), ("bsd-3-clause license", True), ("MIT", False),
])
def test_regex_license(answer, ok):
    check = {"type": "regex", "pattern": "bsd-3-clause( license)?"}
    assert answer_matches(check, answer) is ok


@pytest.mark.parametrize("answer, ok", [
    ("v3.1.3", True), ("3.1.3", True), ("release 3.1.3", False), ("3.1", False),
])
def test_regex_version(answer, ok):
    assert answer_matches({"type": "regex", "pattern": r"v?\d+\.\d+\.\d+"}, answer) is ok


@pytest.mark.parametrize("answer, ok", [
    ("£51.77", True), ("51.77", False), ("£51.7", False),
])
def test_regex_price(answer, ok):
    assert answer_matches({"type": "regex", "pattern": r"£51\.77"}, answer) is ok


@pytest.mark.parametrize("answer, ok", [
    ("math.isclose(a, b, *, rel_tol=1e-09, abs_tol=0.0)", True),
    ("isclose(a,b,*,rel_tol=1e-09,abs_tol=0.0)", True),
    ("math.isclose(a, b, rel_tol=1e-09)", False),
])
def test_regex_signature_allows_spacing_and_prefix(answer, ok):
    pattern = r"(math\.)?isclose\(a, ?b, ?\*, ?rel_tol ?= ?1e-09, ?abs_tol ?= ?0\.0\)"
    assert answer_matches({"type": "regex", "pattern": pattern}, answer) is ok


def test_answer_check_type_mismatch_raises():
    with pytest.raises(ValueError):
        answer_matches({"type": "url", "pattern": "x"}, "x")


def test_url_match_is_search_on_final_url():
    check = {"type": "url", "pattern": r"^https://en\.wikipedia\.org/wiki/Eiffel_Tower"}
    assert url_matches(check, "https://en.wikipedia.org/wiki/Eiffel_Tower")
    assert not url_matches(check, "https://en.wikipedia.org/wiki/Main_Page")
    assert not url_matches(check, None)


def test_url_match_rejects_answer_check():
    with pytest.raises(ValueError):
        url_matches({"type": "normalized", "expected": "x"}, "https://x")


# --- answer capture ---------------------------------------------------------------------------

class FakeInner:
    def __init__(self, replies):
        self.replies = list(replies)
        self.last_prompt_tokens = 0
        self.last_user_tokens = 0
        self.calls = 0

    def generate(self, messages, *, max_new_tokens, seed):
        self.calls += 1
        self.last_prompt_tokens = 100 + self.calls
        self.last_user_tokens = 40
        return self.replies.pop(0)


def test_capture_turns_send_msg_into_done_and_keeps_the_answer():
    capture = AnswerCapture(FakeInner(["send_msg_to_user('Canberra')"]))
    assert capture.generate([], max_new_tokens=8, seed=0) == "done()"
    assert capture.answer == "Canberra"
    assert capture.prompt_tokens == [101]
    assert capture.user_tokens == [40]


def test_capture_passes_action_replies_through_unchanged():
    raw = "<think>\nlook</think>click('12')"
    capture = AnswerCapture(FakeInner([raw]))
    assert capture.generate([], max_new_tokens=8, seed=0) == raw
    assert capture.answer is None


def test_capture_keeps_apostrophes_in_the_answer():
    capture = AnswerCapture(FakeInner(["send_msg_to_user('Don't stop')"]))
    capture.generate([], max_new_tokens=8, seed=0)
    assert capture.answer == "Don't stop"


def test_capture_takes_the_first_answer_line_in_a_multi_line_reply():
    capture = AnswerCapture(FakeInner(["click('3')\nsend_msg_to_user('42')"]))
    assert capture.generate([], max_new_tokens=8, seed=0) == "done()"
    assert capture.answer == "42"


# --- blocked pages -----------------------------------------------------------------------------

@pytest.mark.parametrize("url, title, blocked", [
    ("https://example.org/", "Just a moment...", True),
    ("https://duckduckgo.com/static-pages/home-error/418.html", "DuckDuckGo", True),
    ("https://en.wikipedia.org/wiki/Alan_Turing", "Alan Turing - Wikipedia", False),
])
def test_is_blocked(url, title, blocked):
    assert is_blocked(url, title) is blocked


# --- judging and failure tags -----------------------------------------------------------------

def answer_task(manifest):
    return by_id(manifest, "d02")  # normalized "Canberra"


def nav_task(manifest):
    return by_id(manifest, "d04")  # url ^https://en.wikipedia.org/wiki/Eiffel_Tower


def test_judge_answer_ok(manifest):
    v = judge(answer_task(manifest), answer="Canberra", final_url="https://x", final_title="x",
              outcome="agent finished", invalid=0, action_errors=0)
    assert v["success"] and v["tag"] == "ok" and v["done"]


def test_judge_wrong_answer(manifest):
    v = judge(answer_task(manifest), answer="Sydney", final_url="https://x", final_title="x",
              outcome="agent finished", invalid=0, action_errors=0)
    assert not v["success"] and v["tag"] == "wrong-answer"


def test_judge_done_without_answer(manifest):
    v = judge(answer_task(manifest), answer=None, final_url="https://x", final_title="x",
              outcome="agent finished", invalid=0, action_errors=0)
    assert v["tag"] == "done-without-answer"


def test_judge_answer_task_step_limit(manifest):
    v = judge(answer_task(manifest), answer=None, final_url="https://x", final_title="x",
              outcome="step limit", invalid=0, action_errors=0)
    assert v["tag"] == "step-limit"


def test_judge_navigation_ok_even_without_done(manifest):
    v = judge(nav_task(manifest), answer=None,
              final_url="https://en.wikipedia.org/wiki/Eiffel_Tower", final_title="x",
              outcome="step limit", invalid=0, action_errors=0)
    assert v["success"] and v["tag"] == "ok" and not v["done"]


def test_judge_navigation_premature_done(manifest):
    v = judge(nav_task(manifest), answer=None, final_url="https://en.wikipedia.org/wiki/Main_Page",
              final_title="x", outcome="agent finished", invalid=0, action_errors=0)
    assert v["tag"] == "premature-done"


def test_judge_navigation_step_limit_wrong_page_and_visited_target(manifest):
    v = judge(nav_task(manifest), answer=None, final_url="https://en.wikipedia.org/wiki/Main_Page",
              final_title="x", outcome="step limit", invalid=0, action_errors=0,
              urls_seen=["https://en.wikipedia.org/wiki/Main_Page",
                         "https://en.wikipedia.org/wiki/Eiffel_Tower"])
    assert v["tag"] == "step-limit-wrong-page"
    assert v["visited_target"] is True


def test_judge_site_blocked_takes_precedence(manifest):
    v = judge(answer_task(manifest), answer=None, final_url="https://x", final_title="Just a moment...",
              outcome="step limit", invalid=0, action_errors=0)
    assert v["tag"] == "site-blocked"


def test_judge_stuck_and_stopped(manifest):
    stuck = judge(answer_task(manifest), answer=None, final_url="https://x", final_title="x",
                  outcome="stuck: click('5') issued 3 times in a row", invalid=0, action_errors=0)
    stopped = judge(answer_task(manifest), answer=None, final_url="https://x", final_title="x",
                    outcome="stopped", invalid=0, action_errors=0)
    assert stuck["tag"] == "stuck-repeat"
    assert stopped["tag"] == "stopped"


def test_judge_secondary_tags(manifest):
    v = judge(answer_task(manifest), answer=None, final_url="https://x", final_title="x",
              outcome="step limit", invalid=3, action_errors=4)
    assert v["secondary"] == ["invalid-replies", "action-errors"]


def test_capture_accepts_double_quoted_answers():
    capture = AnswerCapture(FakeInner(['send_msg_to_user("Canberra")']))
    assert capture.generate([], max_new_tokens=8, seed=0) == "done()"
    assert capture.answer == "Canberra"


def test_capture_double_quoted_answer_with_apostrophe():
    capture = AnswerCapture(FakeInner(['send_msg_to_user("Don\'t stop")']))
    capture.generate([], max_new_tokens=8, seed=0)
    assert capture.answer == "Don't stop"


def test_native_answer_is_local_and_schemas_reach_client():
    from types import SimpleNamespace
    from tiny_eyes.v2_policy import tool_call_to_action
    from tiny_eyes.v2_demo.generate import split_thinking
    reply = "<think>x</think><tool_call><function=answer><parameter=text>Bern</parameter></function></tool_call>"
    gen = SimpleNamespace(client=SimpleNamespace(), generate=lambda *a, **kw: reply)
    capture = AnswerCapture(gen, answer_task=True, enable_thinking=True)
    capture.tools = []
    assert gen.client.tools[0]["function"]["name"] == "answer"
    raw = capture.generate([], max_new_tokens=512, seed=0)
    assert capture.answer == "Bern" and tool_call_to_action(split_thinking(raw, True)[1]) == "done()"
    nav = AnswerCapture(gen, enable_thinking=True)
    nav.tools = []
    assert not gen.client.tools and nav.generate([], max_new_tokens=512, seed=0) == reply
    assert nav.answer is None


def test_capture_forwards_temperature_for_the_resample_harness():
    inner = FakeInner([])
    inner.temperature = 0.0
    capture = AnswerCapture(inner)
    capture.temperature = 0.8
    assert inner.temperature == capture.temperature == 0.8


def test_capture_records_the_last_prompt_and_the_original_answer_reply():
    capture = AnswerCapture(FakeInner(["send_msg_to_user('Canberra')<|im_end|>"]))
    prompt = [{"role": "user", "content": "Goal"}]
    assert capture.generate(prompt, max_new_tokens=8, seed=0) == "done()"
    assert capture.messages == [*prompt, {"role": "assistant", "content": "send_msg_to_user('Canberra')"}]
