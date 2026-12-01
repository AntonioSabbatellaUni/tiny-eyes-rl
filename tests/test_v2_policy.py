import ast

from tiny_eyes.v2_policy import (CHAT_STOP_TOKENS, PROMPT_VERSION, SYSTEM, parse_reply,
                                 reject_reason, select_action, user_message, WEBSHOP_FORMS)
from tiny_eyes.v2_rollouts import webshop_request


TREE = "RootWebArea\n\t[12] button 'Submit'\n\t[13] textbox ''"


def test_frozen_prompt_has_safe_single_action_contract():
    assert PROMPT_VERSION == "browsergym-bid-v4"
    assert "exactly ONE" in SYSTEM
    assert "get_screenshot()" in SYSTEM


def test_prompt_example_does_not_contain_a_copyable_tree_line():
    # v1 showed "[97] button 'Save' has BID 97; call click('97')" and the model echoed
    # tree lines such as "[24] button 'Submit' has BID 24; click('24')" back as replies.
    assert "has BID" not in SYSTEM
    assert "[97] button" not in SYSTEM


def test_generation_stops_on_chat_turn_end():
    assert "<|im_end|>" in CHAT_STOP_TOKENS
    assert "<|endoftext|>" in CHAT_STOP_TOKENS


def test_parse_one_native_action_and_special_tools():
    assert parse_reply("click('12')", TREE) == "click('12')"
    assert parse_reply("fill('13', 'Ada')", TREE) == "fill('13', 'Ada')"
    assert parse_reply("get_screenshot()", TREE) == "get_screenshot()"
    assert parse_reply("done()", TREE) == "done()"


def test_fill_text_with_apostrophe_is_normalised_to_valid_python():
    els = {"13": {"role": "searchbox", "target": "/search"}}
    for reply in ("fill('13', 'women's sweaters')", "fill('13', \"women's sweaters\")",
                  "fill('13', 'women\\'s sweaters')"):
        action = parse_reply(reply, TREE)
        assert action == 'fill(\'13\', "women\'s sweaters")'
        assert ast.literal_eval(action[action.index(",") + 1:-1].strip()) == "women's sweaters"
        assert webshop_request(action, els)["search"] == "women's sweaters"
    assert webshop_request('fill(\'13\', "\\x")', els) is None  # bad escape: refused, no crash
    for reply in ("fill('13', 'a'); click('12')", "fill('13','a') click('12')"):
        assert parse_reply(reply, TREE) is None


def test_reject_stale_unknown_malformed_and_multiaction_replies():
    for reply in (
        "click('99')", "click('BID')", "click('12'); click('13')",
        "click('12')\nclick('13')", "Here: click('12')", "eval('x')",
    ):
        assert parse_reply(reply, TREE) is None


def test_reject_reason_names_the_fix():
    assert reject_reason("  ", TREE) == "empty reply: write exactly one call"
    assert reject_reason("Here: click('12')", TREE).startswith("not one permitted call; allowed forms: click(")
    assert reject_reason("hi", TREE, WEBSHOP_FORMS).endswith("click('BID'), fill('BID', 'text')")
    assert reject_reason("click('99')", TREE) == "BID '99' is not in the current tree; valid BIDs: [12, 13]"


def test_user_message_surfaces_last_action_error():
    msg = user_message("Click Submit", TREE, "http://example.test", "stale BID")
    assert "stale BID" in msg
    assert "http://example.test" in msg


def test_echoed_tree_line_or_turn_continuation_is_rejected():
    for reply in (
        "[12] button 'Submit' has BID 12; click('12')",
        "[12] button 'Submit'",
        "click('12')\nuser\n[13] textbox ''",
    ):
        assert parse_reply(reply, TREE) is None


def test_select_first_valid_call_and_report_remaining_lines_as_dropped():
    reply = "focus('13')\nfill('13', 'Ada')\nclick('12')"
    assert select_action(reply, TREE) == ("focus('13')", ["fill('13', 'Ada')", "click('12')"])


def test_invalid_leading_lines_are_skipped_before_first_valid_call():
    assert select_action("click('99')\nclick('12')", TREE) == ("click('12')", ["click('99')"])


def test_turn_continuation_lines_are_dropped_not_executed():
    action, dropped = select_action("click('12')\nuser\n[13] textbox ''", TREE)
    assert action == "click('12')"
    assert dropped == ["user", "[13] textbox ''"]


def test_screenshot_request_wins_when_it_is_the_first_valid_line():
    assert select_action("get_screenshot()\nclick('12')", TREE) == (
        "get_screenshot()", ["click('12')"])


def test_no_valid_line_returns_none_and_keeps_every_line():
    assert select_action("Here: click('12')\neval('x')", TREE) == (
        None, ["Here: click('12')", "eval('x')"])


def test_single_line_multiaction_is_still_rejected():
    assert select_action("click('12'); click('13')", TREE) == (
        None, ["click('12'); click('13')"])
