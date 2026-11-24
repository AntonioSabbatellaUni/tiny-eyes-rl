"""Correctness checks for the v2 agent loop without CUDA, verl, or a browser.

verl is replaced by a small stand-in whose CT helpers keep the same contract as the pinned veRL
ones: sampled tokens get mask 1, everything we append (observations, tool output, image
placeholders) gets mask 0. The environment is a scripted fake with the worker's message contract.
"""
from __future__ import annotations

import base64
import importlib.util
import io
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from tiny_eyes.train.episode import EnvError
from v2_fakes import pool_server

ROOT = Path(__file__).resolve().parents[1]
LOOP_PATH = ROOT / "src/tiny_eyes/train/v2_agent_loop.py"
IMAGE_TOKEN = 9999          # stand-in for the processor's image pad token
PER_IMAGE = 160             # placeholder tokens per screenshot (the smoke gate measured 160)
TREE = "RootWebArea\n\t[12] button 'Submit'\n\t[13] textbox ''"
OBS = {"type": "observation", "goal": "Click Submit.", "tree": TREE, "url": "http://t.test",
       "step": 0, "terminal": False}


def _png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class FakeTokenizer:
    im_end = 1

    def convert_tokens_to_ids(self, token: str) -> int:
        assert token == "<|im_end|>"
        return self.im_end

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True) -> str:
        return "".join(chr(i) for i in ids if i != self.im_end)


def _render(tok: FakeTokenizer, message: dict) -> list[int]:
    content = message["content"]
    if isinstance(content, str):
        return tok.encode(f"<{message['role']}>{content}")
    ids: list[int] = []
    for part in content:
        if part["type"] == "text":
            ids += tok.encode(part["text"])
        elif part["type"] == "image":
            ids += [IMAGE_TOKEN] * PER_IMAGE
    return ids


class _AgentLoopBase:
    """Stand-in for verl's AgentLoopBase, with the CT contract the loop relies on."""

    def __init__(self, *args, **kwargs):
        self.rollout_config = SimpleNamespace(response_length=kwargs.get("response_length", 4096))
        self.tokenizer = FakeTokenizer()
        self.server_manager = None

    async def ct_build_initial_tokens(self, messages):
        ids: list[int] = []
        for message in messages:
            ids += _render(self.tokenizer, message)
        return ids

    async def ct_merge_assistant_token(self, prompt_ids, gen_ids, response_mask,
                                       response_logprobs, assistant_logprobs=None):
        merged = SimpleNamespace(token_ids=prompt_ids + gen_ids)
        mask = response_mask + [1] * len(gen_ids)
        if response_logprobs is None:
            return merged, mask, None
        return merged, mask, response_logprobs + (assistant_logprobs or [0.0] * len(gen_ids))

    async def ct_merge_context_msg(self, previous, messages, prompt_ids, response_mask,
                                   response_logprobs):
        delta: list[int] = []
        for message in messages[len(previous):]:
            delta += _render(self.tokenizer, message)
        merged = SimpleNamespace(token_ids=prompt_ids + delta)
        mask = response_mask + [0] * len(delta)
        if response_logprobs is None:
            return merged, mask, None
        return merged, mask, response_logprobs + [0.0] * len(delta)


@pytest.fixture
def loop_mod(monkeypatch):
    """Load v2_agent_loop.py against the stand-in verl modules (never touches a real verl)."""
    base = types.ModuleType("verl.experimental.agent_loop.agent_loop")
    base.AgentLoopBase = _AgentLoopBase
    base.AgentLoopOutput = lambda **kwargs: SimpleNamespace(**kwargs)
    base.register = lambda name: (lambda cls: cls)
    for name in ("verl", "verl.experimental", "verl.experimental.agent_loop"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "verl.experimental.agent_loop.agent_loop", base)
    name = "v2_agent_loop_under_test"
    spec = importlib.util.spec_from_file_location(name, LOOP_PATH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


class ScriptedServer:
    """Replays the policy's replies and records what each generate call was given."""

    def __init__(self, replies):
        self.tok = FakeTokenizer()
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.generated: list[int] = []

    async def generate(self, request_id, prompt_ids, sampling_params, image_data=None):
        reply = self.replies.pop(0) if self.replies else "done()"
        ids = self.tok.encode(reply) + [self.tok.im_end]
        ids = ids[: sampling_params["max_tokens"]]
        self.calls.append({"images": 0 if not image_data else len(image_data),
                           "max_tokens": sampling_params["max_tokens"]})
        self.generated += ids
        return SimpleNamespace(token_ids=ids, log_probs=[-0.5] * len(ids), extra_fields={})


class ScriptedEnv:
    """Worker-contract fake: click('12') succeeds with native reward 1.0."""

    transport = "local"

    def __init__(self):
        self.payloads: list[dict] = []
        self.closed = False

    async def reset(self, task, seed):
        self.payloads.append({"kind": "reset", "task": task, "seed": seed})
        return [OBS]

    async def request(self, payload):
        self.payloads.append(payload)
        kind = payload["kind"]
        if kind == "screenshot":
            return [{"type": "screenshot", "png": _png_b64(), "width": 8, "height": 8}, OBS]
        if kind == "stop":
            return [{"type": "result", "reward": 0.0, "terminated": False, "truncated": True,
                     "terminal_reason": "policy_timeout"}]
        action = payload["action"]
        if action == "done()":
            return [{"type": "result", "reward": 0.0, "terminated": False, "truncated": True}]
        if action == "click('12')":
            return [{"type": "result", "reward": 1.0, "terminated": True, "truncated": False}]
        return [{"type": "action_error", "error": "unsafe_or_invalid"}, OBS]

    async def close(self):
        self.closed = True

    @property
    def screenshots(self):
        return [p for p in self.payloads if p.get("kind") == "screenshot"]


def _run(loop_mod, monkeypatch, replies, policy="optional", max_screenshots=4,
         response_length=4096, max_turns=8):
    env = ScriptedEnv()

    async def fake_open_env(**kwargs):
        return env

    monkeypatch.setattr(loop_mod, "open_env", fake_open_env)
    loop = loop_mod.TinyEyesV2AgentLoop(response_length=response_length, max_turns=max_turns,
                                        max_new_tokens=128, max_screenshots=max_screenshots,
                                        screenshot_policy=policy, task="browsergym/miniwob.click-button")
    server = ScriptedServer(replies)
    loop.server_manager = server
    return _drive(loop), server, env


def _drive(loop):
    import asyncio

    return asyncio.run(loop.run({}, extra_info={"task": "browsergym/miniwob.click-button",
                                                "seed": 42}))


def _trained(out):
    return [t for t, m in zip(out.response_ids, out.response_mask) if m]


def test_mask_covers_only_sampled_tokens(loop_mod, monkeypatch):
    out, server, env = _run(loop_mod, monkeypatch, ["click('99')", "click('12')"])
    assert _trained(out) == server.generated
    assert IMAGE_TOKEN not in _trained(out)
    assert len(out.response_mask) == len(out.response_ids)
    assert out.reward_score == 1.0


def test_logprob_length_equals_mask_length(loop_mod, monkeypatch):
    out, _, _ = _run(loop_mod, monkeypatch, ["click('99')", "get_screenshot()", "click('12')"])
    assert out.response_logprobs is not None
    assert len(out.response_logprobs) == len(out.response_mask) == len(out.response_ids)
    sampled = [lp for lp, m in zip(out.response_logprobs, out.response_mask) if m]
    assert all(lp == -0.5 for lp in sampled)
    assert all(lp == 0.0 for lp, m in zip(out.response_logprobs, out.response_mask) if not m)


def test_native_reward_propagates_from_terminal_result(loop_mod, monkeypatch):
    out, _, env = _run(loop_mod, monkeypatch, ["click('12')"])
    assert out.reward_score == 1.0
    assert out.extra_fields["reward_provenance"] == "native BrowserGym worker"
    assert env.closed


def test_stop_without_success_is_native_zero(loop_mod, monkeypatch):
    out, _, env = _run(loop_mod, monkeypatch, ["click('99')"] * 3, max_turns=3)
    assert out.reward_score == 0.0
    assert env.payloads[-1]["kind"] == "stop"


def test_screenshot_pixels_reach_the_model_only_after_the_request(loop_mod, monkeypatch):
    out, server, env = _run(loop_mod, monkeypatch,
                            ["click('99')", "get_screenshot()", "click('12')"])
    # generate calls: no image before the request, one image afterwards
    assert [c["images"] for c in server.calls] == [0, 0, 1]
    assert len(env.screenshots) == 1
    assert out.extra_fields["screenshots_delivered"] == 1
    image_positions = [i for i, t in enumerate(out.response_ids) if t == IMAGE_TOKEN]
    assert len(image_positions) == PER_IMAGE
    assert not any(out.response_mask[i] for i in image_positions)
    assert len(out.multi_modal_data["images"]) == 1


def test_no_screenshot_tokens_without_a_request(loop_mod, monkeypatch):
    out, server, env = _run(loop_mod, monkeypatch, ["click('99')", "click('12')"])
    assert env.screenshots == []
    assert all(c["images"] == 0 for c in server.calls)
    assert IMAGE_TOKEN not in out.response_ids
    assert out.multi_modal_data == {}


def test_screenshot_request_is_rejected_when_policy_is_off(loop_mod, monkeypatch):
    out, server, env = _run(loop_mod, monkeypatch, ["get_screenshot()", "click('12')"],
                            policy="off", max_screenshots=0)
    assert env.screenshots == []
    assert all(c["images"] == 0 for c in server.calls)
    assert out.extra_fields["invalid_actions"] == 1
    assert out.reward_score == 1.0
    assert IMAGE_TOKEN not in out.response_ids


def test_screenshot_budget_is_enforced_with_feedback(loop_mod, monkeypatch):
    out, _, env = _run(loop_mod, monkeypatch,
                       ["get_screenshot()", "get_screenshot()", "click('12')"], max_screenshots=1)
    assert len(env.screenshots) == 1
    assert out.extra_fields["screenshots_delivered"] == 1
    assert out.extra_fields["invalid_actions"] == 1
    assert out.reward_score == 1.0


def test_context_overflow_stops_cleanly_instead_of_crashing(loop_mod, monkeypatch):
    out, _, env = _run(loop_mod, monkeypatch, ["click('99')"] * 5, response_length=40)
    assert len(out.response_mask) <= 40
    assert len(out.response_logprobs) == len(out.response_mask)
    assert env.payloads[-1]["kind"] == "stop"
    assert out.reward_score == 0.0


def test_worker_error_is_an_infra_failure_not_a_zero_reward(loop_mod, monkeypatch):
    class Broken(ScriptedEnv):
        async def request(self, payload):
            if payload["kind"] == "stop":
                return [{"type": "result", "error": "ValueError: boom"}]
            return await super().request(payload)

    env = Broken()

    async def fake_open_env(**kwargs):
        return env

    monkeypatch.setattr(loop_mod, "open_env", fake_open_env)
    loop = loop_mod.TinyEyesV2AgentLoop(response_length=4096, max_turns=1, max_new_tokens=128,
                                        max_screenshots=0, screenshot_policy="off")
    loop.server_manager = ScriptedServer(["click('99')"])
    with pytest.raises(EnvError, match="boom"):
        _drive(loop)
    assert env.closed


def test_policy_gets_the_variant_system_prompt(loop_mod, monkeypatch):
    seen = []
    real = loop_mod.system_prompt

    def spy(screenshots):
        seen.append(screenshots)
        return real(screenshots)

    monkeypatch.setattr(loop_mod, "system_prompt", spy)
    _run(loop_mod, monkeypatch, ["click('12')"], policy="off", max_screenshots=0)
    _run(loop_mod, monkeypatch, ["click('12')"], policy="optional")
    assert seen == [False, True]


def test_unknown_screenshot_policy_is_refused(loop_mod):
    with pytest.raises(ValueError, match="unknown screenshot policy"):
        loop_mod.TinyEyesV2AgentLoop(screenshot_policy="always")


def test_loop_runs_end_to_end_against_the_real_env_pool(loop_mod, monkeypatch):
    """Remote flag on: the loop talks to tiny_eyes.v2_env_server (fake browser) over HTTP."""
    with pool_server(token="s3cret") as (url, browser, _):
        monkeypatch.setenv("TINY_EYES_V2_ENV_URL", url)
        monkeypatch.setenv("TINY_EYES_V2_ENV_TOKEN", "s3cret")
        loop = loop_mod.TinyEyesV2AgentLoop(response_length=4096, max_turns=8, max_new_tokens=128,
                                            max_screenshots=4, screenshot_policy="optional")
        server = ScriptedServer(["click('99')", "get_screenshot()", "click('12')"])
        loop.server_manager = server
        out = _drive(loop)
    assert out.reward_score == 1.0
    assert out.extra_fields["env_transport"] == "remote"
    assert [c["images"] for c in server.calls] == [0, 0, 1]
    assert _trained(out) == server.generated
    assert len(out.multi_modal_data["images"]) == 1
    assert browser.slots == {}  # the lease was released at the end of the episode
