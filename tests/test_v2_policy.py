from tiny_eyes.v2_policy import CHAT_STOP_TOKENS, PROMPT_VERSION, SYSTEM, parse_reply, user_message


TREE = "RootWebArea\n\t[12] button 'Submit'\n\t[13] textbox ''"


def test_frozen_prompt_has_safe_single_action_contract():
    assert PROMPT_VERSION == "browsergym-bid-v2"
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


def test_reject_stale_unknown_malformed_and_multiaction_replies():
    for reply in (
        "click('99')", "click('BID')", "click('12'); click('13')",
        "click('12')\nclick('13')", "Here: click('12')", "eval('x')",
    ):
        assert parse_reply(reply, TREE) is None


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
