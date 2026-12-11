"""The MiniWoB and WebShop eval scripts: tools mode uses the training contract (prompt, tools,
turn shape); both modes execute only validated actions."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLICK = "<tool_call>\n<function=click>\n<parameter=bid>\n{}\n</parameter>\n</function>\n</tool_call>"

_MINIWOB = """
import importlib.util, json, sys
sys.path.insert(0, {tests!r})
from v2_fakes import pool_server
from tiny_eyes.v2_policy import TOOLS_MODE
from tiny_eyes.v2_prompt_variants import system_prompt, tool_contract
spec = importlib.util.spec_from_file_location("screen", {script!r})
screen = importlib.util.module_from_spec(spec); spec.loader.exec_module(screen)
replies, seen = {replies!r}, {{}}
def fake_http_generator(url, name, tokens, temperature, thinking, tools=None):
    seen["tools"] = tools
    def generate(messages, seed=None):
        seen["messages"] = messages
        return replies.pop(0), 1, 0, False
    return generate, "stub"
screen._http_generator = fake_http_generator
with pool_server(token="t") as (url, _b, _p):
    import os; os.environ["TINY_EYES_V2_ENV_TOKEN"] = "t"
    screen._run(None, {out!r}, 1, [7], 4, 8, ["browsergym/miniwob.click-button"], env_url=url,
                screenshot_policy="on_demand", model_url="http://model", stale_probe={probe!r})
system, tools = tool_contract("miniwob", "on_demand") if TOOLS_MODE else (system_prompt("on_demand"), None)
msgs = seen["messages"]
print(json.dumps({{"system_ok": msgs[0]["content"] == system,
                  "tools": [t["function"]["name"] for t in seen["tools"]] if seen["tools"] else None,
                  "want_tools": [t["function"]["name"] for t in tools] if tools else None,
                  "roles": [m["role"] for m in msgs]}}))
"""


def _miniwob(tmp_path, replies, tools_mode, probe=False):
    out = tmp_path / "screen.jsonl"
    code = _MINIWOB.format(tests=str(ROOT / "tests"), script=str(ROOT / "scripts/v2/miniwob_screen.py"),
                           replies=replies, out=str(out), probe=probe)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
           "TINY_EYES_ACTION_FORMAT": "tools" if tools_mode else "text", "TINY_EYES_V2_OBS_HISTORY": "full"}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr[-2000:]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    return json.loads(proc.stdout.strip().splitlines()[-1]), rows


def test_miniwob_tools_mode_uses_the_training_contract_and_never_executes_plain_text(tmp_path):
    stale_read = "<tool_call>\n<function=read_element>\n<parameter=bid>\n99\n</parameter>\n</function>\n</tool_call>"
    seen, rows = _miniwob(tmp_path, ["click('12')", stale_read, CLICK.format(12)], tools_mode=True)
    assert seen["system_ok"] and seen["tools"] == seen["want_tools"] and "read_element" in seen["tools"]
    # one user turn, then the raw reply + one tool turn (feedback + observation) per action
    assert seen["roles"] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    (row,) = rows
    assert [a["kind"] for a in row["actions"]] == ["invalid", "invalid", "native_bid"]
    assert row["result"]["reward"] == 1.0  # the plain click('12') was not executed: the call was
    assert row["eval_protocol"] == "v2-2026-12-11"


def test_stale_probe_is_rejected_and_masked_in_sft(tmp_path):
    _, (row,) = _miniwob(tmp_path, ["<think>ok</think>" + CLICK.format(12)], True, probe=True)
    assert row["actions"][0]["injected"] and row["actions"][0]["rejected"]
    assert row["result"]["reward"] == 1
    output = tmp_path / "sft.jsonl"
    subprocess.run([sys.executable, "scripts/v2/build_sft_data.py", str(output),
                    str(tmp_path / "screen.jsonl"), "--best-of"], cwd=ROOT, check=True)
    assert json.loads(output.read_text())["mask_assistant"] == [0]


def test_miniwob_text_mode_prompt_unchanged_and_stale_read_element_does_not_crash(tmp_path):
    seen, rows = _miniwob(tmp_path, ["read_element('99')", "click('12')"], tools_mode=False)
    assert seen["system_ok"] and seen["tools"] is None
    assert seen["roles"] == ["system", "user", "assistant", "tool", "user"]
    (row,) = rows
    assert [a["kind"] for a in row["actions"]] == ["invalid", "native_bid"]
    assert row["actions"][0]["rejected"] is True and row["result"]["reward"] == 1.0


_WEBSHOP = """
import importlib.util, json, sys
from tiny_eyes.v2_prompt_variants import tool_contract
spec = importlib.util.spec_from_file_location("ws", {script!r})
ws = importlib.util.module_from_spec(spec); spec.loader.exec_module(ws)
clicked = []
ws.http = lambda method, url, data=None: ("bought" if clicked else "page", url, None)
ws.instruction_of = lambda page: "a red shirt"
ws.render_webshop = lambda page, url: ("[5] button 'Buy Now'", {{"5": None}})
ws.webshop_request = lambda action, elements: clicked.append(action) or {{"method": "GET", "target": "/x", "search": None}}
ws.reward_of = lambda page: 1.0 if page == "bought" else None
replies, seen = {replies!r}, []
def sampler(messages, seed):
    seen.append(messages)
    return replies.pop(0), 1, 1
ep = ws.run_episode("http://ws", 0, 0, 0, sampler, 4)
msgs = seen[-1]
print(json.dumps({{"system": msgs[0]["content"], "want": tool_contract("webshop", "none")[0] if ws.TOOLS_MODE else ws.SYSTEM,
                  "tools": [t["function"]["name"] for t in ws.TOOLS] if ws.TOOLS else None,
                  "want_tools": [t["function"]["name"] for t in tool_contract("webshop", "none")[1]],
                  "roles": [m["role"] for m in msgs], "kinds": [d["kind"] for d in ep["decisions"]],
                  "clicked": clicked, "reward": ep["reward"]}}))
"""


def _webshop(replies, tools_mode):
    code = _WEBSHOP.format(script=str(ROOT / "scripts/v2/webshop_rollouts.py"), replies=replies)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
           "TINY_EYES_ACTION_FORMAT": "tools" if tools_mode else "text"}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_webshop_tools_mode_uses_the_training_contract():
    find = "<tool_call>\n<function=find_text>\n<parameter=query>\nBuy\n</parameter>\n</function>\n</tool_call>"
    out = _webshop(["click('5')", find, CLICK.format(5)], tools_mode=True)
    assert out["system"] == out["want"] and out["tools"] == out["want_tools"]
    assert out["tools"] == ["click", "fill", "done", "read_element", "find_text"]
    assert out["kinds"] == ["invalid", "observation_tool", "click"] and out["clicked"] == ["click('5')"]
    assert out["roles"] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert out["reward"] == 1.0


def test_webshop_text_mode_prompt_unchanged():
    out = _webshop(["click('5')"], tools_mode=False)
    assert out["system"] == out["want"] and out["tools"] is None
    assert out["roles"] == ["system", "user"] and out["kinds"] == ["click"]


_HIDDEN = """
import importlib.util, json, types
from tiny_eyes.v2_policy import BID_ERROR
spec = importlib.util.spec_from_file_location("ws", {script!r})
ws = importlib.util.module_from_spec(spec); spec.loader.exec_module(ws)
clicked = []
ws.http = lambda method, url, data=None: ("bought" if clicked else "page", url, None)
ws.instruction_of = lambda page: "a red shirt"
ws.render_webshop = lambda page, url: ("[5] searchbox\\n[7] button 'Buy Now'", {{"5": None, "7": None}})
index = types.SimpleNamespace(run_tool=lambda call: "[7] button 'Buy Now'")
ws.compress_observation = lambda tree: types.SimpleNamespace(text="[5] searchbox", index=index)
ws.webshop_request = lambda action, elements: clicked.append(action) or {{"method": "GET", "target": "/x", "search": None}}
ws.reward_of = lambda page: 1.0 if page == "bought" else None
replies, seen = {replies!r}, []
def sampler(messages, seed):
    seen.append(messages)
    return replies.pop(0), 1, 1
ep = ws.run_episode("http://ws", 0, 0, 0, sampler, 5)
print(json.dumps({{"tool_turn": seen[-1][-1]["content"], "bid_error": BID_ERROR, "clicked": clicked,
                  "kinds": [d["kind"] for d in ep["decisions"]], "reward": ep["reward"]}}))
"""


def test_webshop_tools_mode_keeps_find_text_results_after_a_rejection_and_uses_training_feedback():
    find = "<tool_call>\n<function=find_text>\n<parameter=query>\nBuy\n</parameter>\n</function>\n</tool_call>"
    code = _HIDDEN.format(script=str(ROOT / "scripts/v2/webshop_rollouts.py"),
                          replies=[find, "<tool_call>\n<function=click>", CLICK.format(7)])
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "TINY_EYES_ACTION_FORMAT": "tools"}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["kinds"] == ["observation_tool", "invalid", "click"] and out["clicked"] == ["click('7')"]
    assert out["reward"] == 1.0  # [7] came only from find_text and survived the rejection
    # training's tools-mode feedback: BID_ERROR, then the observation with reject_reason's error line
    assert out["tool_turn"].startswith(out["bid_error"] + "\n\n")
    assert "not one permitted call; allowed forms: exactly one complete <tool_call> of a provided tool" \
        in out["tool_turn"]


def test_docker_worker_gets_the_action_format_and_history():
    code = ("import importlib.util, json; spec = importlib.util.spec_from_file_location("
            f"'s', {str(ROOT / 'scripts/v2/miniwob_screen.py')!r}); m = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(m); print(json.dumps(m._docker_command()))")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "TINY_EYES_ACTION_FORMAT": "tools",
           "TINY_EYES_V2_OBS_HISTORY": "full"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    cmd = json.loads(out.stdout.splitlines()[-1])
    assert "TINY_EYES_ACTION_FORMAT=tools" in cmd and "TINY_EYES_V2_OBS_HISTORY=full" in cmd
