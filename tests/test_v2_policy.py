from tiny_eyes.v2_policy import PROMPT_VERSION, SYSTEM, parse_reply, user_message


TREE = "RootWebArea\n\t[12] button 'Submit'\n\t[13] textbox ''"


def test_frozen_prompt_has_safe_single_action_contract():
    assert PROMPT_VERSION == "browsergym-bid-v1"
    assert "exactly ONE" in SYSTEM
    assert "get_screenshot()" in SYSTEM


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
