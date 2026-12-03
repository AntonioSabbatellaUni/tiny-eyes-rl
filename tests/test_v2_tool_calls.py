import os
import subprocess
import sys

import tiny_eyes.v2_policy as policy
from tiny_eyes.v2_policy import parse_reply, tool_call_to_action

TREE = "RootWebArea\n\t[12] button 'Submit'\n\t[13] textbox ''\n\t[14] combobox 'Size'"


def call(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def test_each_tool_call_converts_to_the_text_action():
    for name in ("click", "dblclick", "clear", "focus", "hover"):
        assert tool_call_to_action(call(name, bid="12")) == f"{name}('12')"
    assert tool_call_to_action(call("press", bid="13", key="Enter")) == "press('13', 'Enter')"
    assert tool_call_to_action(call("select_option", bid="14", value="M")) == "select_option('14', 'M')"
    assert tool_call_to_action(call("done")) == "done()"
    assert tool_call_to_action(call("get_screenshot")) == "get_screenshot()"


def test_fill_with_quotes_round_trips_through_the_existing_parser():
    for text in ("a'b", 'say "hi"', "it's \"x\"", "plain"):
        action = tool_call_to_action(call("fill", bid="13", text=text))
        assert parse_reply(action, TREE) == action
        assert eval(action.removeprefix("fill"))[1] == text  # noqa: S307 - literal tuple


def test_first_call_wins_and_malformed_calls_are_rejected():
    reply = "thinking aloud\n" + call("click", bid="12") + call("click", bid="13")
    assert tool_call_to_action(reply) == "click('12')"
    assert tool_call_to_action("click('12')") is None
    assert tool_call_to_action("<tool_call>\n<function=click>\n<parameter=bid>\n12") is None
    assert tool_call_to_action(call("fill", bid="13")) is None
    assert tool_call_to_action(call("press", bid="13")) is None
    assert parse_reply(tool_call_to_action(call("click", bid="99")), TREE) is None
    assert parse_reply(tool_call_to_action(call("click", bid="12'); x('")), TREE) is None


def test_default_mode_is_unchanged():
    assert not policy.TOOLS_MODE and policy.PROMPT_VERSION == "browsergym-bid-v4"
    assert "Allowed action forms" in policy.SYSTEM
    assert policy.select_action(call("click", bid="12"), TREE)[0] is None


def test_tools_mode_prompt_select_action_and_budget():
    code = ("from tiny_eyes import v2_policy as p, v2_model_client as c; "
            "print(p.PROMPT_VERSION, c.ACTION_TOKENS, 'Allowed' in p.SYSTEM, 'Call exactly one tool' in p.SYSTEM, "
            f"p.select_action({call('fill', bid='13', text=chr(39))!r}, {TREE!r}))")
    env = {**os.environ, "TINY_EYES_ACTION_FORMAT": "tools"}
    env["PILOT_ACTION_TOKENS"] = "48"  # pilot.env value: tools mode still gets its 128 floor
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "browsergym-bid-v4-tools 128 False True " + repr(("fill('13', \"'\")", []))
