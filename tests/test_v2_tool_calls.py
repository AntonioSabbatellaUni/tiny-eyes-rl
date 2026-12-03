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
    assert tool_call_to_action(call("click", bid="[12]")) == "click('12')"  # bid copied with brackets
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
            "print(p.PROMPT_VERSION, c.ACTION_TOKENS, 'Allowed' in p.SYSTEM, 'call exactly ONE of the provided tools' in p.SYSTEM, "
            f"p.select_action({call('fill', bid='13', text=chr(39))!r}, {TREE!r}))")
    env = {**os.environ, "TINY_EYES_ACTION_FORMAT": "tools"}
    env["PILOT_ACTION_TOKENS"] = "48"  # pilot.env value: tools mode still gets its 128 floor
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "browsergym-bid-v4-tools 128 False True " + repr(("fill('13', \"'\")", []))


_CLIENT_CHECK = """
from tiny_eyes import v2_model_client as c
from tiny_eyes.v2_prompt_variants import system_prompt
bodies = []
def fake(method, path, body=None):
    bodies.append(body)
    text = "plan</think>" if len(bodies) == 1 else "<tool_call>"
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
m = c.ModelClient("http://x", model="m", api_key="k")
m._request, m._vllm = fake, True
m.chat([{"role": "system", "content": system_prompt("none")}, {"role": "user", "content": "g"}],
       enable_thinking=True)
print([(b["tool_choice"], len(b["tools"])) for b in bodies])
m.tool_names, bodies[:] = {"click", "fill", "done"}, []
m.chat([{"role": "system", "content": system_prompt("on_demand")}, {"role": "user", "content": "g"}],
       enable_thinking=True)
print(sorted(t["function"]["name"] for t in bodies[0]["tools"]))
m._vllm = False
try:
    m.chat([{"role": "user", "content": "g"}], enable_thinking=True)
except RuntimeError as e:
    print("guard:", e)
"""


def test_tools_mode_sends_tools_on_both_vllm_calls_and_refuses_other_paths():
    env = {**os.environ, "TINY_EYES_ACTION_FORMAT": "tools"}
    out = subprocess.run([sys.executable, "-c", _CLIENT_CHECK], env=env, capture_output=True,
                         text=True, check=True).stdout.splitlines()
    # AXTree-only prompt offers no screenshot: 9 tools on the think and on the continue call
    assert out[0] == "[('none', 9), ('none', 9)]"
    assert out[1] == "['click', 'done', 'fill']"  # WebShop: only the actions it supports
    assert out[2].startswith("guard: TINY_EYES_ACTION_FORMAT=tools needs thinking on")


def test_tools_prompts_never_ask_for_action_strings():
    code = ("from tiny_eyes.v2_prompt_variants import system_prompt as s; "
            "print(all('get_screenshot()' not in s(p) and 'BrowserGym BID action' not in s(p) "
            "for p in ('none', 'on_demand', 'initial+on_demand')), 'get_screenshot' in s('none'))")
    env = {**os.environ, "TINY_EYES_ACTION_FORMAT": "tools"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True False"
