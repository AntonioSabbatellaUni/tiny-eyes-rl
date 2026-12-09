import os
import subprocess
import sys

import pytest

import tiny_eyes.v2_policy as policy
from tiny_eyes.v2_policy import parse_reply, tool_call_to_action

TREE = "RootWebArea\n\t[12] button 'Submit'\n\t[13] textbox ''\n\t[14] combobox 'Size'"


def call(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def test_each_tool_call_converts_to_the_text_action():
    assert tool_call_to_action(call("click", bid="[12]")) == "click('12')"  # bid copied with brackets
    for name in ("click", "clear", "focus", "hover"):
        assert tool_call_to_action(call(name, bid="12")) == f"{name}('12')"
    assert tool_call_to_action(call("dblclick", bid="12")) is None  # not offered as a tool
    assert tool_call_to_action(call("press", bid="13", key="Enter")) == "press('13', 'Enter')"
    assert tool_call_to_action(call("select_option", bid="14", value="M")) == "select_option('14', 'M')"
    assert tool_call_to_action(call("done")) == "done()"
    assert tool_call_to_action(call("get_screenshot")) == "get_screenshot()"


def test_fill_with_quotes_round_trips_through_the_existing_parser():
    for text in ("a'b", 'say "hi"', "it's \"x\"", "plain"):
        action = tool_call_to_action(call("fill", bid="13", text=text))
        assert parse_reply(action, TREE) == action
        assert eval(action.removeprefix("fill"))[1] == text  # noqa: S307 - literal tuple


def test_exactly_one_complete_call_with_schema_params_and_malformed_calls_are_rejected():
    assert tool_call_to_action("thinking aloud\n" + call("click", bid="12")) == "click('12')"
    assert tool_call_to_action(call("click", bid="12") + call("click", bid="13")) is None
    assert tool_call_to_action(call("click", bid="12").removesuffix("</tool_call>")) is None
    assert tool_call_to_action(call("click", bid="12", text="x")) is None  # not in click's schema
    assert tool_call_to_action(call("done", bid="12")) is None
    assert tool_call_to_action(call("navigate", bid="12")) is None
    assert tool_call_to_action(call("click", bid="12").replace("</parameter>", "")) is None
    assert tool_call_to_action("click('12')") is None
    assert tool_call_to_action("<tool_call>\n<function=click>\n<parameter=bid>\n12") is None
    assert tool_call_to_action(call("fill", bid="13")) is None
    assert tool_call_to_action(call("press", bid="13")) is None
    assert parse_reply(tool_call_to_action(call("click", bid="99")), TREE) is None
    assert tool_call_to_action(call("click", bid="12'); x('")) is None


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
from tiny_eyes.v2_prompt_variants import tool_contract
m.tools, bodies[:] = tool_contract("webshop", "none")[1], []
m.chat([{"role": "system", "content": system_prompt("on_demand")}, {"role": "user", "content": "g"}],
       enable_thinking=True)
print([t["function"]["name"] for t in bodies[0]["tools"]])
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
    # AXTree-only prompt offers no screenshot: 8 tools on the think and on the continue call
    assert out[0] == "[('none', 8), ('none', 8)]"
    assert out[1] == "['click', 'fill', 'done', 'read_element', 'find_text']"  # tool_contract's list
    assert out[2].startswith("guard: TINY_EYES_ACTION_FORMAT=tools needs thinking on")


def test_tools_prompts_never_ask_for_action_strings():
    code = ("from tiny_eyes.v2_prompt_variants import system_prompt as s; "
            "print(all('get_screenshot()' not in s(p) and 'BrowserGym BID action' not in s(p) "
            "for p in ('none', 'on_demand', 'initial+on_demand')), 'get_screenshot' in s('none'))")
    env = {**os.environ, "TINY_EYES_ACTION_FORMAT": "tools"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True False"


def test_values_round_trip_or_are_refused():
    for text in ("Women's", "a\"b'c", "x')", "it's"):
        action = tool_call_to_action(call("fill", bid="13", text=text))
        assert parse_reply(action, TREE) == action and eval(action.removeprefix("fill"))[1] == text  # noqa: S307
    for text in ("a\\b", "line1\nline2"):  # backslash and newline cannot round-trip: refused
        assert tool_call_to_action(call("fill", bid="13", text=text)) is None
    for name, key in (("press", "key"), ("select_option", "value")):
        action = tool_call_to_action(call(name, bid="14", **{key: 'Size "M"'}))
        assert parse_reply(action, TREE) == action and eval(action.removeprefix(name))[1] == 'Size "M"'  # noqa: S307
        for bad in ("Women's", "a\\b", "a\nb"):
            assert tool_call_to_action(call(name, bid="14", **{key: bad})) is None


def test_observation_tools_convert():
    assert tool_call_to_action(call("read_element", bid="[12]")) == "read_element('12')"
    assert tool_call_to_action(call("read_element", bid="12", offset="5")) == "read_element('12', 5, 500)"
    assert tool_call_to_action(call("read_element", bid="12", offset="0", limit="200")) == "read_element('12', 0, 200)"
    assert tool_call_to_action(call("read_element", bid="12", limit="-1")) is None
    assert tool_call_to_action(call("find_text", query="Women's")) == "find_text(\"Women's\")"
    assert tool_call_to_action(call("find_text", query="size")) == "find_text('size')"
    assert tool_call_to_action(call("find_text", query="a'b\"c")) is None
    for q in ("Women's", "size"):
        action = tool_call_to_action(call("find_text", query=q))
        assert parse_reply(action, TREE) == action and policy.parse_observation_call(action)["query"] == q
    action = tool_call_to_action(call("read_element", bid="12", offset="5"))
    assert parse_reply(action, TREE) == action


# sha256[:16] of _environment_prompt(policy, env) before the tool contract (main 91346b4)
_TEXT_PROMPTS = {("webshop", p): "5c1a91d82276abeb" for p in ("none", "on_demand", "initial+on_demand")} | {
    ("miniwob", "none"): "6e593611710d10b1", ("miniwob", "on_demand"): "906ba66f3d1e9dc8",
    ("miniwob", "initial+on_demand"): "34df0b84d544d544"}


def test_text_mode_contract_is_byte_identical_and_offers_no_tools():
    import hashlib

    from tiny_eyes.v2_prompt_variants import tool_contract
    for (env, pol), digest in _TEXT_PROMPTS.items():
        prompt, tools = tool_contract(env, pol)
        assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == digest and tools == []


def test_tools_mode_contract_tool_lists_and_prompts():
    code = ("from tiny_eyes.v2_prompt_variants import tool_contract as t; "
            "[print(e, p, [x['function']['name'] for x in t(e, p)[1]], 'reply' in t(e, p)[0], "
            "'read_element' in t(e, p)[0]) for e in ('webshop', 'miniwob') for p in ('none', 'on_demand')]")
    env = {**os.environ, "TINY_EYES_ACTION_FORMAT": "tools"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    acts = "'click', 'fill', 'clear', 'focus', 'hover', 'press', 'select_option', 'done', "
    assert out.stdout.splitlines() == [
        "webshop none ['click', 'fill', 'done', 'read_element', 'find_text'] False True",
        "webshop on_demand ['click', 'fill', 'done', 'read_element', 'find_text'] False True",
        f"miniwob none [{acts}'read_element', 'find_text'] False True",
        f"miniwob on_demand [{acts}'read_element', 'find_text', 'get_screenshot', 'click_xy'] False True"]


def test_converter_rejects_unicode_digits_and_unsafe_bids():
    assert tool_call_to_action(call("read_element", bid="12", offset="²")) is None
    assert tool_call_to_action(call("click", bid="1'); click('2")) is None


def test_click_xy_converts_executes_and_rejects_out_of_viewport(monkeypatch):
    from unittest.mock import MagicMock

    from tiny_eyes import v2_env_server as S

    monkeypatch.setattr(policy, "TOOLS_MODE", True)
    action = tool_call_to_action(call("click_xy", x="40", y="200"))
    assert action == "mouse_click(40, 200)" and parse_reply(action, TREE) == action
    page = MagicMock(_bgym_scale_factor=1.0)
    from browsergym.core.action.base import execute_python_code
    execute_python_code(S._to_code(S.check_action(action, frozenset())), page,
                        send_message_to_user=None, report_infeasible_instructions=None)
    page.mouse.click.assert_called_once_with(40.0, 200.0, button="left")

    out = tool_call_to_action(call("click_xy", x="400", y="10"))
    assert parse_reply(out, TREE) is None
    assert "outside the screenshot" in policy.reject_reason(out, TREE)
    assert tool_call_to_action(call("click_xy", x="1.5", y="2")) is None  # ints only
    with pytest.raises(S.ActionRejected):
        S.check_action(out, frozenset())


def test_click_xy_maps_screenshot_pixels_to_css_pixels():
    from unittest.mock import MagicMock

    from browsergym.core.action.base import execute_python_code

    from tiny_eyes import v2_env_server as S

    page = MagicMock()
    page.evaluate.return_value = 332  # innerWidth; a 498 px wide screenshot (DPR 2 BrowserGym) = 1.5x
    S.set_click_scale(page, 498)
    execute_python_code(S._to_code("mouse_click(150, 30)"), page,
                        send_message_to_user=None, report_infeasible_instructions=None)
    page.mouse.click.assert_called_once_with(100.0, 20.0, button="left")
