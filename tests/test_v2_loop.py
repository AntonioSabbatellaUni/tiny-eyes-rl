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
    think_end = 2
    endoftext = 3

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|im_end|>": self.im_end, "</think>": self.think_end,
                "<|endoftext|>": self.endoftext}[token]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        specials = {"<|im_end|>": self.im_end, "</think>": self.think_end,
                    "<|endoftext|>": self.endoftext}
        while text:
            special = next((tag for tag in specials if text.startswith(tag)), None)
            if special:
                ids.append(specials[special])
                text = text[len(special):]
            else:
                ids.append(ord(text[0]))
                text = text[1:]
        return ids

    def decode(self, ids, skip_special_tokens=True) -> str:
        special_text = {self.im_end: "<|im_end|>", self.think_end: "</think>",
                        self.endoftext: "<|endoftext|>"}
        out = []
        for token in ids:
            if token in special_text:
                if not skip_special_tokens or token == self.think_end:
                    out.append(special_text[token])
            else:
                out.append(chr(token))
        return "".join(out)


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

    async def ct_build_initial_tokens(self, messages, *, images=None, tools=None):
        embedded = [part["image"] for message in messages
                    if isinstance(message["content"], list) for part in message["content"]
                    if part["type"] == "image"]
        assert embedded == (images or []), "Initial image must reach veRL's tokenizer"
        ids: list[int] = []
        if tools:  # the Qwen3.5 template's tools block
            ids += self.tokenizer.encode("# Tools " + " ".join(t["function"]["name"] for t in tools))
        for message in messages:
            ids += _render(self.tokenizer, message)
        self.rendered_tools = tools
        return ids

    async def ct_merge_assistant_token(self, prompt_ids, gen_ids, response_mask,
                                       response_logprobs, assistant_logprobs=None):
        merged = SimpleNamespace(token_ids=prompt_ids + gen_ids)
        mask = response_mask + [1] * len(gen_ids)
        if response_logprobs is None:
            return merged, mask, None
        return merged, mask, response_logprobs + (assistant_logprobs or [0.0] * len(gen_ids))

    async def ct_merge_context_msg(self, previous, messages, prompt_ids, response_mask,
                                   response_logprobs, tools=None):
        self.merged_tools = tools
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
        if isinstance(reply, tuple):
            reply, append_end = reply
        else:
            append_end = True
        ids = self.tok.encode(reply) + ([self.tok.im_end] if append_end else [])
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

    async def reset(self, task, seed, split="train"):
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
         response_length=4096, max_turns=8, enable_thinking=False, max_new_tokens=128, split="train", env_type=None, env=None):
    env = env or ScriptedEnv()

    async def fake_open_env(**kwargs):
        return env

    monkeypatch.setattr(loop_mod, "open_env", fake_open_env)
    loop = loop_mod.TinyEyesV2AgentLoop(response_length=response_length, max_turns=max_turns,
                                        max_new_tokens=max_new_tokens, enable_thinking=enable_thinking,
                                        max_screenshots=max_screenshots,
                                        screenshot_policy=policy, task="browsergym/miniwob.click-button")
    server = ScriptedServer(replies)
    loop.server_manager = server
    return _drive(loop, split, env_type), server, env


def _drive(loop, split="train", env_type=None):
    import asyncio

    extra = {"task": "browsergym/miniwob.click-button", "seed": 42, "split": split}
    if env_type:
        extra["env_type"] = env_type
    return asyncio.run(loop.run({}, extra_info=extra))


def _trained(out):
    return [t for t, m in zip(out.response_ids, out.response_mask) if m]


def test_mask_covers_only_sampled_tokens(loop_mod, monkeypatch):
    out, server, env = _run(loop_mod, monkeypatch, ["click('99')", "click('12')"])
    assert _trained(out) == server.generated
    assert IMAGE_TOKEN not in _trained(out)
    assert len(out.response_mask) == len(out.response_ids)
    assert out.reward_score == 1.0


def test_action_is_parsed_only_after_think_close(loop_mod, monkeypatch):
    # The thought contains a valid-looking stale action, but only the action segment may run.
    out, _, env = _run(loop_mod, monkeypatch, ["click('99')", "click('12')"],
                       enable_thinking=True, max_new_tokens=11)
    assert out.reward_score == 1.0
    assert [p.get("action") for p in env.payloads if p.get("kind") == "action"] == ["click('12')"]
    assert out.extra_fields["invalid_actions"] == 0
    assert out.metrics["thinking_tokens"] == 11
    assert out.metrics["truncated_thinking_decisions"] == 1
    assert out.metrics["forced_close_share"] == 1.0
    close_positions = [i for i, token in enumerate(out.response_ids)
                       if token == FakeTokenizer.think_end]
    assert len(close_positions) == 1 and out.response_mask[close_positions[0]] == 0


def test_think_end_mask_matches_v1_three_endings(loop_mod, monkeypatch):
    # Sampled close, stop-token stripped by the backend, and forced close after budget/EOS.
    sampled, _, _ = _run(loop_mod, monkeypatch,
                         [("reason</think>", False), "click('12')"],
                         enable_thinking=True, max_new_tokens=32)
    stripped, _, _ = _run(loop_mod, monkeypatch, [("reason", False), "click('12')"],
                          enable_thinking=True, max_new_tokens=32)
    forced, _, _ = _run(loop_mod, monkeypatch, ["reason", "click('12')"],
                         enable_thinking=True, max_new_tokens=32)

    def close_mask(out):
        i = out.response_ids.index(FakeTokenizer.think_end)
        return out.response_mask[i]

    assert close_mask(sampled) == 1
    assert close_mask(stripped) == 0  # no logprob for a reconstructed delimiter
    assert close_mask(forced) == 0
    assert sampled.metrics["forced_close_share"] == 0
    assert stripped.metrics["forced_close_share"] == 0
    assert forced.metrics["forced_close_share"] == 1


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


def test_webshop_native_reward_and_action_mask_propagate_through_loop(loop_mod, monkeypatch):
    import json
    import asyncio


    index = json.loads((ROOT / "manifests/v2_webshop_tasks.json").read_text())["train"][0]["task_id"]
    task = f"webshop/goal{index}"
    with pool_server(token="s3cret") as (url, _, _):
        monkeypatch.setenv("TINY_EYES_V2_ENV_URL", url)
        monkeypatch.setenv("TINY_EYES_V2_ENV_TOKEN", "s3cret")
        loop = loop_mod.TinyEyesV2AgentLoop(response_length=4096, max_turns=4, max_new_tokens=128,
                                            max_screenshots=0, screenshot_policy="none")
        server = ScriptedServer(["click('12')"])
        loop.server_manager = server
        out = asyncio.run(loop.run({}, extra_info={"task": task, "env_type": "webshop",
                                                   "split": "train", "seed": 42}))
    assert out.reward_score == 0.375
    assert out.extra_fields["reward_provenance"] == "native WebShop purchase reward"
    assert _trained(out) == server.generated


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


def test_invalid_penalty_shapes_train_reward_only(loop_mod, monkeypatch):
    out, _, _ = _run(loop_mod, monkeypatch, ["junk"] * 2 + ["click('12')"])
    assert out.reward_score == 1.0  # default 0: unchanged
    monkeypatch.setenv("TINY_EYES_V2_INVALID_PENALTY", "0.05")
    out, _, _ = _run(loop_mod, monkeypatch, ["junk"] * 2 + ["click('12')"])
    assert out.extra_fields["invalid_actions"] == 2
    assert out.extra_fields["native_reward"] == 1.0 and abs(out.reward_score - 0.9) < 1e-9
    out, _, _ = _run(loop_mod, monkeypatch, ["junk"] * 6 + ["click('12')"], max_turns=8)
    assert abs(out.reward_score - 0.8) < 1e-9  # 6 * 0.05 = 0.3, capped at 0.2
    out, _, _ = _run(loop_mod, monkeypatch, ["junk"] * 3, max_turns=3)
    assert out.extra_fields["native_reward"] == 0.0 and abs(out.reward_score + 0.15) < 1e-9
    out, _, _ = _run(loop_mod, monkeypatch, ["junk"] * 2 + ["click('12')"], split="validation")
    assert out.reward_score == 1.0  # validation rollouts are never shaped


def test_repeat_penalty_charges_failed_episodes_only(loop_mod, monkeypatch):
    monkeypatch.setenv("TINY_EYES_V2_REPEAT_PENALTY", "0.04")
    out, _, _ = _run(loop_mod, monkeypatch, ["click('13')"] * 4, max_turns=4)
    assert out.extra_fields["repeat_actions"] == 2  # the 3rd and 4th identical click
    assert out.extra_fields["agent_done_fail"] == 0  # turn limit, not the agent's own done()
    assert abs(out.reward_score + 0.08) < 1e-9
    out, _, _ = _run(loop_mod, monkeypatch, ["click('13')"] * 3 + ["click('12')"])
    assert out.extra_fields["repeat_actions"] == 0 and out.reward_score == 1.0  # successes are never charged
    out, _, _ = _run(loop_mod, monkeypatch, ["click('13')"] * 4, max_turns=4, split="validation")
    assert out.reward_score == 0.0


def test_done_penalty_charges_agent_ended_failures_once(loop_mod, monkeypatch):
    out, _, _ = _run(loop_mod, monkeypatch, ["done()"])
    assert out.extra_fields["agent_done_fail"] == 1 and out.reward_score == 0.0  # default 0
    monkeypatch.setenv("TINY_EYES_V2_DONE_PENALTY", "0.1")
    monkeypatch.setenv("TINY_EYES_V2_INVALID_PENALTY", "0.05")
    out, _, _ = _run(loop_mod, monkeypatch, ["junk", "done()"])
    assert abs(out.reward_score + 0.15) < 1e-9
    out, _, _ = _run(loop_mod, monkeypatch, ["junk"] * 3 + ["done()"])
    assert abs(out.reward_score + 0.2) < 1e-9  # 0.15 + 0.1, capped at 0.2
    assert out.extra_fields["native_reward"] == 0.0


def test_empty_reply_penalty_is_charged_once_per_train_episode(loop_mod, monkeypatch):
    out, _, _ = _run(loop_mod, monkeypatch, [""] * 2 + ["click('12')"])
    assert out.extra_fields["empty_replies"] == 2 and out.reward_score == 1.0  # default 0
    monkeypatch.setenv("TINY_EYES_V2_EMPTY_PENALTY", "0.05")
    out, _, _ = _run(loop_mod, monkeypatch, [""] * 2 + ["click('12')"])
    assert out.extra_fields["invalid_actions"] == 2  # empty replies are invalid actions too
    assert abs(out.reward_score - 0.95) < 1e-9  # charged once, not per empty reply
    out, _, _ = _run(loop_mod, monkeypatch, ["junk", "click('12')"])
    assert out.extra_fields["empty_replies"] == 0 and out.reward_score == 1.0
    monkeypatch.setenv("TINY_EYES_V2_INVALID_PENALTY", "0.05")
    out, _, _ = _run(loop_mod, monkeypatch, [""] * 4 + ["click('12')"], max_turns=6)
    assert abs(out.reward_score - 0.8) < 1e-9  # 4 * 0.05 + 0.05 = 0.25, capped at 0.2
    out, _, _ = _run(loop_mod, monkeypatch, [""] + ["click('12')"], split="validation")
    assert out.reward_score == 1.0


def test_perfect_webshop_bonus_shapes_train_reward_only(loop_mod, monkeypatch):
    out, _, _ = _run(loop_mod, monkeypatch, ["click('12')"], env_type="webshop")
    assert out.reward_score == 1.0  # default 0: unchanged
    monkeypatch.setenv("TINY_EYES_V2_PERFECT_BONUS", "0.5")
    out, _, _ = _run(loop_mod, monkeypatch, ["click('12')"], env_type="webshop")
    assert out.extra_fields["native_reward"] == 1.0 and abs(out.reward_score - 1.5) < 1e-9
    out, _, _ = _run(loop_mod, monkeypatch, ["click('12')"])
    assert out.reward_score == 1.0  # miniwob: no bonus
    out, _, _ = _run(loop_mod, monkeypatch, ["click('12')"], env_type="webshop", split="validation")
    assert out.reward_score == 1.0  # eval never shaped


def test_empty_streak_stops_the_episode_like_a_turn_limit(loop_mod, monkeypatch):
    monkeypatch.setattr(loop_mod, "MAX_EMPTY_STREAK", 2)
    out, server, env = _run(loop_mod, monkeypatch, ["", "", "click('12')"])
    assert env.payloads[-1] == {"kind": "stop"} and len(server.calls) == 2
    assert out.extra_fields["empty_replies"] == 2 and out.reward_score == 0.0
    out, _, env = _run(loop_mod, monkeypatch, ["", "junk", "", "click('12')"])
    assert out.reward_score == 1.0  # a non-empty reply resets the streak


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


def test_overflow_rolls_back_undelivered_image(loop_mod, monkeypatch):
    out, _, _ = _run(loop_mod, monkeypatch, ["get_screenshot()"], response_length=40)
    assert not out.multi_modal_data
    assert out.extra_fields["screenshots_delivered"] == 0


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


def test_transport_and_infra_retries_have_separate_budgets_and_fresh_leases(loop_mod, monkeypatch):
    """Lease fails, then the tunnel drops mid-episode, then the browser is lost twice: the episode
    still completes on a fresh lease with only the last attempt's tokens trained."""
    plan = ["lease", "mid", "infra", "infra", "ok"]
    envs = []

    class Flaky(ScriptedEnv):
        def __init__(self, fail):
            super().__init__()
            self.fail = fail

        async def request(self, payload):
            if self.fail == "mid" and len(self.payloads) == 1:  # one step goes through, then the tunnel dies
                self.payloads.append(payload)
                return [{"type": "action_error", "error": "unsafe_or_invalid"}, OBS]
            if self.fail == "mid":
                raise loop_mod._TransportError("env pool POST step failed: ConnectionResetError")
            if self.fail == "infra":
                raise loop_mod.EnvInfraError("browser lost")
            return await super().request(payload)

    async def flaky_open_env(**kwargs):
        fail = plan.pop(0)
        if fail == "lease":
            raise loop_mod._TransportError("env pool POST /leases failed: ConnectionResetError")
        envs.append(Flaky(fail))
        return envs[-1]

    async def no_sleep(_):
        return None

    monkeypatch.setattr(loop_mod, "open_env", flaky_open_env)
    monkeypatch.setattr(loop_mod, "_sleep", no_sleep)
    monkeypatch.setattr(loop_mod, "ENV_RESTARTS", 2)
    loop = loop_mod.TinyEyesV2AgentLoop(response_length=4096, max_turns=4, max_new_tokens=128,
                                        max_screenshots=0, screenshot_policy="off")
    server = ScriptedServer(["click('12')"] * 5)
    loop.server_manager = server
    out = _drive(loop)
    assert out.extra_fields["env_restarts"] == 2
    assert out.extra_fields["env_transport_retries"] == 2
    assert all(e.closed for e in envs)
    assert _trained(out) == server.tok.encode("click('12')") + [server.tok.im_end]

    monkeypatch.setattr(loop_mod, "ENV_TRANSPORT_WAIT_S", 0.0)
    plan[:] = ["lease"]
    with pytest.raises(loop_mod._TransportError):
        _drive(loop)


def test_policy_gets_the_variant_system_prompt(loop_mod, monkeypatch):
    seen = []
    import tiny_eyes.v2_prompt_variants as variants
    real = variants.system_prompt

    def spy(policy):
        seen.append(policy)
        return real(policy)

    monkeypatch.setattr(variants, "system_prompt", spy)
    _run(loop_mod, monkeypatch, ["click('12')"], policy="off", max_screenshots=0)
    _run(loop_mod, monkeypatch, ["click('12')"], policy="optional")
    _run(loop_mod, monkeypatch, ["click('12')"], policy="initial+on_demand")
    assert seen == ["none", "on_demand", "initial+on_demand"]


def test_webshop_prompt_is_generic_and_only_lists_its_supported_action_set(loop_mod):
    prompt = loop_mod._environment_prompt("initial+on_demand", "webshop")
    assert "BrowserGym" not in prompt
    assert "get_screenshot()" not in prompt
    assert "Allowed action forms: click('BID'), fill('BID', 'text')." in prompt
    assert "select_option" not in prompt and "hover('BID')" not in prompt


def test_unknown_screenshot_policy_is_refused(loop_mod):
    with pytest.raises(ValueError, match="unknown screenshot policy"):
        loop_mod.TinyEyesV2AgentLoop(screenshot_policy="always")


def test_policy_names_and_legacy_aliases_resolve(loop_mod):
    assert loop_mod.resolve_policy("none") == loop_mod.resolve_policy("off") == "none"
    assert loop_mod.resolve_policy("on_demand") == loop_mod.resolve_policy("optional") == "on_demand"
    assert loop_mod.resolve_policy("initial+on_demand") == "initial+on_demand"
    with pytest.raises(ValueError, match="unknown screenshot policy"):
        loop_mod.resolve_policy("initial")


def test_initial_policy_needs_budget_for_its_own_screenshot(loop_mod, monkeypatch):
    with pytest.raises(ValueError, match="max_screenshots"):
        loop_mod.TinyEyesV2AgentLoop(screenshot_policy="initial+on_demand", max_screenshots=0)
    # an episode can override the policy, but not the zero budget of this loop
    loop = loop_mod.TinyEyesV2AgentLoop(max_screenshots=0, screenshot_policy="none")
    loop.server_manager = ScriptedServer(["click('12')"])
    monkeypatch.setattr(loop_mod, "open_env", _async_returning(ScriptedEnv()))
    with pytest.raises(ValueError, match="max_screenshots"):
        _drive_with_info(loop, {"screenshot_policy": "initial+on_demand"})


def _async_returning(value):
    async def fake(**kwargs):
        return value
    return fake


def _drive_with_info(loop, extra):
    import asyncio

    return asyncio.run(loop.run({}, extra_info={"task": "browsergym/miniwob.click-button",
                                                "seed": 42, **extra}))


def test_initial_screenshot_is_in_the_first_prompt_and_never_trained(loop_mod, monkeypatch):
    out, server, env = _run(loop_mod, monkeypatch, ["click('99')", "click('12')"],
                            policy="initial+on_demand", max_screenshots=4)
    # the screenshot is requested right after reset, before any model call
    assert env.payloads[0]["kind"] == "reset" and env.payloads[1] == {"kind": "screenshot"}
    assert len(env.screenshots) == 1
    # image tokens are in the first prompt (what the policy saw first), not in the response
    assert out.prompt_ids.count(IMAGE_TOKEN) == PER_IMAGE
    assert IMAGE_TOKEN not in out.response_ids
    assert IMAGE_TOKEN not in _trained(out)
    assert _trained(out) == server.generated
    # every generate call gets the image, because the prompt that vLLM sees contains its pads
    assert [c["images"] for c in server.calls] == [1, 1]
    assert len(out.multi_modal_data["images"]) == 1
    assert out.extra_fields["initial_screenshot"] is True
    assert out.extra_fields["screenshots_delivered"] == 1
    assert out.extra_fields["screenshot_requests"] == 1
    assert out.reward_score == 1.0


def test_no_initial_screenshot_without_the_initial_policy(loop_mod, monkeypatch):
    out, _, env = _run(loop_mod, monkeypatch, ["click('12')"], policy="optional")
    assert env.screenshots == []
    assert out.extra_fields["initial_screenshot"] is False
    assert IMAGE_TOKEN not in out.prompt_ids


def test_axtree_variant_takes_no_initial_screenshot(loop_mod, monkeypatch):
    out, _, env = _run(loop_mod, monkeypatch, ["click('12')"], policy="none", max_screenshots=0)
    assert env.screenshots == [] and out.multi_modal_data == {}


def test_initial_screenshot_counts_against_the_budget(loop_mod, monkeypatch):
    out, _, env = _run(loop_mod, monkeypatch, ["get_screenshot()", "click('12')"],
                       policy="initial+on_demand", max_screenshots=1)
    assert len(env.screenshots) == 1                      # only the initial one was taken
    assert out.extra_fields["screenshot_requests"] == 1
    assert out.extra_fields["invalid_actions"] == 1       # the on-demand request was over budget
    assert out.reward_score == 1.0


def test_on_demand_screenshots_follow_the_initial_one_within_budget(loop_mod, monkeypatch):
    out, _, env = _run(loop_mod, monkeypatch,
                            ["get_screenshot()", "get_screenshot()", "click('12')"],
                            policy="initial+on_demand", max_screenshots=3)
    assert len(env.screenshots) == 3                      # 1 initial + 2 requested
    assert out.extra_fields["screenshots_delivered"] == 3
    assert out.extra_fields["invalid_actions"] == 0
    assert len(out.multi_modal_data["images"]) == 3
    assert IMAGE_TOKEN not in _trained(out)


def test_failed_initial_screenshot_is_an_infra_error_not_a_zero(loop_mod, monkeypatch):
    class NoPixels(ScriptedEnv):
        async def request(self, payload):
            if payload["kind"] == "screenshot":
                return [{"type": "screenshot", "error": "browser busy"}, OBS]
            return await super().request(payload)

    env = NoPixels()

    async def fake_open_env(**kwargs):
        return env

    monkeypatch.setattr(loop_mod, "open_env", fake_open_env)
    loop = loop_mod.TinyEyesV2AgentLoop(response_length=4096, max_turns=2, max_new_tokens=128,
                                        max_screenshots=4, screenshot_policy="initial+on_demand")
    loop.server_manager = ScriptedServer(["click('12')"])
    with pytest.raises(EnvError, match="initial screenshot unavailable: browser busy"):
        _drive(loop)
    assert env.closed


def test_initial_policy_end_to_end_against_the_real_env_pool(loop_mod, monkeypatch):
    """Initial + on-demand over HTTP: the image is requested right after reset, then once more."""
    with pool_server(token="s3cret") as (url, browser, _):
        monkeypatch.setenv("TINY_EYES_V2_ENV_URL", url)
        monkeypatch.setenv("TINY_EYES_V2_ENV_TOKEN", "s3cret")
        loop = loop_mod.TinyEyesV2AgentLoop(response_length=4096, max_turns=8, max_new_tokens=128,
                                            max_screenshots=4, screenshot_policy="initial+on_demand")
        server = ScriptedServer(["click('99')", "get_screenshot()", "click('12')"])
        loop.server_manager = server
        out = _drive(loop)
    assert out.reward_score == 1.0
    # the requested image stays in the context, so the third call carries both
    assert [c["images"] for c in server.calls] == [1, 1, 2]
    assert _trained(out) == server.generated
    assert out.extra_fields["screenshots_delivered"] == 2
    assert browser.slots == {}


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


def test_start_jitter_sleeps_once_before_the_first_attempt(loop_mod, monkeypatch):
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr(loop_mod, "_sleep", fake_sleep)
    monkeypatch.setattr(loop_mod, "START_JITTER_S", 0.0)
    _run(loop_mod, monkeypatch, ["click('12')"])
    assert slept == []  # 0 = off
    monkeypatch.setattr(loop_mod, "START_JITTER_S", 8.0)
    _run(loop_mod, monkeypatch, ["click('12')"])
    assert len(slept) == 1 and 0 <= slept[0] <= 8.0


def test_trajectory_jsonl_has_episode_fields(loop_mod, monkeypatch, tmp_path):
    import json
    import os

    monkeypatch.setenv("TINY_EYES_V2_TRAJ_DIR", str(tmp_path))
    out, _, _ = _run(loop_mod, monkeypatch, ["click('99')", "click('12')"])
    out2, _, _ = _run(loop_mod, monkeypatch, ["click('99')", "click('12')"])
    lines = (tmp_path / f"traj_{os.getpid()}.jsonl").read_text().splitlines()
    assert len(lines) == 2  # append mode: one line per episode
    rec = json.loads(lines[0])
    assert rec["task"] == "browsergym/miniwob.click-button" and rec["seed"] == 42
    assert rec["reward"] == out.reward_score and rec["num_turns"] == out.num_turns
    assert rec["actions"] == out.extra_fields["actions"] and rec["invalid_actions"] == out.extra_fields["invalid_actions"]
    for k in ("thinking_tokens", "thinking_tokens_per_decision", "forced_close_share"):
        assert rec[k] == out.extra_fields[k]
    assert "click('12')" in rec["text"]
    assert rec["final_page"] is None  # ScriptedEnv keeps no post-action page
    assert "min_global_steps" in rec and "max_global_steps" in rec  # per-step post-mortems
    assert rec["t_end"] >= rec["t_start"] > 0 and rec["env_s"] >= 0 and rec["gen_s"] >= 0
    assert len(rec["turn_times"]) == 1 and all(g >= 0 and e >= 0 for g, e in rec["turn_times"])  # click(99) is rejected locally
    # an unwritable dir must not fail the rollout (diagnostics only)
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    monkeypatch.setenv("TINY_EYES_V2_TRAJ_DIR", str(blocker / "sub"))
    out3, _, _ = _run(loop_mod, monkeypatch, ["click('99')", "click('12')"])
    assert out3.reward_score == out.reward_score


def test_sampled_trajectory_screenshots_are_logging_only(loop_mod, monkeypatch, tmp_path):
    import json
    import os

    replies = ["click('13')", "get_screenshot()", "click('12')"]
    runs = {}
    for frac in ("0", "1"):
        monkeypatch.setenv("TINY_EYES_V2_TRAJ_DIR", str(tmp_path / frac))
        monkeypatch.setenv("TINY_EYES_V2_TRAJ_SCREENSHOTS", frac)
        runs[frac] = _run(loop_mod, monkeypatch, replies)
        rec = json.loads((tmp_path / frac / f"traj_{os.getpid()}.jsonl").read_text())
        runs[frac] += (rec,)
    (off, _, env_off, rec_off), (on, _, _, rec_on) = runs["0"], runs["1"]
    assert rec_off["screenshots"] == [] and len(env_off.screenshots) == 1  # only the policy's own request
    assert [s["turn"] for s in rec_on["screenshots"]] == [0, 1]  # reset + after the executed click('13')
    assert Image.open(io.BytesIO(base64.b64decode(rec_on["screenshots"][0]["webp_b64"]))).format == "WEBP"
    assert on.prompt_ids == off.prompt_ids and on.response_ids == off.response_ids
    assert on.response_mask == off.response_mask and len(on.multi_modal_data["images"]) == 1
    for k in ("screenshot_requests", "screenshots_delivered"):
        assert on.extra_fields[k] == off.extra_fields[k] == 1
    real_decode = loop_mod._decode_png  # a broken log screenshot is skipped, never fails the episode

    def flaky(shot, what):
        if what == "log screenshot":
            raise ValueError("bad png")
        return real_decode(shot, what)

    monkeypatch.setattr(loop_mod, "_decode_png", flaky)
    monkeypatch.setenv("TINY_EYES_V2_TRAJ_DIR", str(tmp_path / "flaky"))
    out, _, _ = _run(loop_mod, monkeypatch, replies)
    rec = json.loads((tmp_path / "flaky" / f"traj_{os.getpid()}.jsonl").read_text())
    assert rec["screenshots"] == [] and out.reward_score == on.reward_score


def test_trajectory_logs_the_page_after_the_ending_action(loop_mod, monkeypatch, tmp_path):
    import json
    import os

    class PageEnv(ScriptedEnv):  # like RemoteEnv: .obs holds the page after the last action
        async def request(self, payload):
            if payload.get("action") == "click('12')":
                self.obs = {"url": "https://x/done", "axtree": "[1] heading 'Thanks'"}
            return await super().request(payload)

    monkeypatch.setenv("TINY_EYES_V2_TRAJ_DIR", str(tmp_path))
    _run(loop_mod, monkeypatch, ["click('12')"], env=PageEnv())
    rec = json.loads((tmp_path / f"traj_{os.getpid()}.jsonl").read_text())
    assert rec["final_page"] == {"url": "https://x/done", "tree": "[1] heading 'Thanks'"}


def test_action_only_reply_with_stripped_terminator_never_overflows(loop_mod, monkeypatch):
    # The first prompt is context (not in the response): 6 tokens leave room for click('99') +
    # <|im_end|> only if the sample keeps one slot for the terminator the backend strips.
    out, server, _ = _run(loop_mod, monkeypatch, [("click('99')", False)] * 3,
                          response_length=12, max_new_tokens=64)
    assert len(out.response_mask) <= 12
    assert server.calls[0]["max_tokens"] == 11


class StepLimitEnv(ScriptedEnv):
    async def request(self, payload):
        if payload.get("kind") == "action" and payload["action"] == "click('13')":
            self.payloads.append(payload)
            return [{"type": "action_error", "error": "unsafe_or_invalid"},
                    {"type": "result", "reward": 0.0, "terminated": False, "truncated": True}]
        return await super().request(payload)


def test_action_error_at_the_step_limit_counts_and_stays_truncated(loop_mod, monkeypatch):
    monkeypatch.setenv("PILOT_MASK_TRUNCATED", "1")
    env = StepLimitEnv()
    out, _, _ = _run(loop_mod, monkeypatch, ["click('13')"], env=env)
    assert out.extra_fields["invalid_actions"] == 1
    assert not any(out.response_mask)  # truncated: masked like a turn-limit stop
    assert not any(p.get("kind") == "stop" for p in env.payloads)  # the env's result is kept, no extra stop


@pytest.fixture
def tools_mod(monkeypatch):
    """The loop with TINY_EYES_ACTION_FORMAT=tools (import-time flag: reload, restore after)."""
    import importlib

    import tiny_eyes.v2_policy as policy
    import tiny_eyes.v2_prompt_variants as variants

    monkeypatch.setenv("TINY_EYES_ACTION_FORMAT", "tools")
    importlib.reload(policy)
    importlib.reload(variants)
    base = types.ModuleType("verl.experimental.agent_loop.agent_loop")
    base.AgentLoopBase = _AgentLoopBase
    base.AgentLoopOutput = lambda **kwargs: SimpleNamespace(**kwargs)
    base.register = lambda name: (lambda cls: cls)
    for name in ("verl", "verl.experimental", "verl.experimental.agent_loop"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "verl.experimental.agent_loop.agent_loop", base)
    spec = importlib.util.spec_from_file_location("v2_agent_loop_tools", LOOP_PATH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "v2_agent_loop_tools", module)
    spec.loader.exec_module(module)
    yield module
    monkeypatch.delenv("TINY_EYES_ACTION_FORMAT")
    importlib.reload(policy)
    importlib.reload(variants)


def _call(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class WebShopEnv(ScriptedEnv):
    async def reset(self, task, seed, split="train"):
        self.payloads.append({"kind": "reset", "task": task, "seed": seed})
        return [{**OBS, "goal": "Buy it."}]


@pytest.mark.parametrize("env_type", ["miniwob", "webshop"])
def test_tools_mode_episode(tools_mod, monkeypatch, env_type, tmp_path):
    import json
    import os

    monkeypatch.setenv("TINY_EYES_V2_TRAJ_DIR", str(tmp_path))
    replies = [("t</think>", False), "click('12')",                      # text action: not a tool call
               ("t</think>", False), _call("click", bid="99") + "<tool_call>",  # malformed
               "t", _call("click", bid="13"),                           # forced close, env action_error
               ("t</think>", False), (_call("click", bid="12"), False)]  # native click, stripped <|im_end|>
    out, server, env = _run(loop_mod=tools_mod, monkeypatch=monkeypatch, replies=replies, enable_thinking=True,
                            max_new_tokens=32, policy="none", env_type=env_type,
                            env=WebShopEnv() if env_type == "webshop" else None)
    assert out.reward_score == 1.0 and out.extra_fields["invalid_actions"] == 3
    assert [p["action"] for p in env.payloads if p.get("kind") == "action"] == ["click('13')", "click('12')"]
    text = FakeTokenizer().decode(out.prompt_ids + out.response_ids, skip_special_tokens=False)
    assert text.startswith("# Tools click ") and "get_screenshot" not in text.split("<system>")[0]
    assert _call("click", bid="12") in text  # raw call kept in history
    assert "<tool_call> of a provided tool" in text and "allowed forms: click(" not in text  # tools-mode reject text
    assert text.count("<user>") == 1  # only the first observation; later: feedback + observation = one tool turn
    assert text.count("<tool>") == 3 and "Action executed." not in text
    assert server.calls[1]["max_tokens"] >= 128  # tools floor over the 48 default
    # inserted delimiters (forced </think>, appended <|im_end|>) are context; sampled tokens trained
    closes = [m for t, m in zip(out.response_ids, out.response_mask) if t == FakeTokenizer.think_end]
    assert closes == [1, 1, 0, 1]  # the forced close is not trained
    assert out.response_ids[-1] == FakeTokenizer.im_end and out.response_mask[-1] == 0  # appended
    assert out.response_logprobs[-2] == -0.5  # sampled tokens keep their logprobs
    assert len(out.response_logprobs) == len(out.response_mask)
    rec = json.loads((tmp_path / f"traj_{os.getpid()}.jsonl").read_text())
    assert rec["action_format"] == "tools" and rec["prompt_version"].endswith("-tools-xy")
    assert rec["action_tokens"] >= 128 and "click" in rec["tool_names"]
    assert ("fill" in rec["tool_names"]) and (("hover" in rec["tool_names"]) == (env_type == "miniwob"))


def test_text_mode_has_no_tools_and_two_feedback_turns(loop_mod, monkeypatch, tmp_path):
    import json
    import os

    monkeypatch.setenv("TINY_EYES_V2_TRAJ_DIR", str(tmp_path))
    out, _, _ = _run(loop_mod, monkeypatch, ["click('99')", "click('12')"])
    text = FakeTokenizer().decode(out.prompt_ids + out.response_ids, skip_special_tokens=False)
    assert "# Tools" not in text and text.count("<tool>") == 1 and text.count("<user>") == 2
    rec = json.loads((tmp_path / f"traj_{os.getpid()}.jsonl").read_text())
    assert rec["action_format"] == "text" and rec["tool_names"] == [] and rec["action_tokens"] == 48
