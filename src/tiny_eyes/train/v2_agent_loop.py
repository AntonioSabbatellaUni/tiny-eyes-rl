"""veRL agent loop for the BrowserGym BID pilot: AXTree-only, or AXTree + screenshots.

verl glue only. Token and mask bookkeeping goes through the pinned veRL CT helpers
(ct_build_initial_tokens / ct_merge_assistant_token / ct_merge_context_msg), so image
placeholders and observation tokens are context (mask 0) and only sampled tokens are trained.
Environment I/O lives in tiny_eyes.train.v2_env (local worker, or remote URL behind
TINY_EYES_V2_ENV_URL).

Observation tools (read_element, find_text) are decisions: they run on the env without changing
the page, and their text is context (mask 0), like every observation. The BIDs the policy may
name are those of the current observation plus the output of its tool calls since then.

Screenshot policies (SPEC_V2 §4.3, owner decision 24/11 evening):
  none               no pixels ever; a get_screenshot() request is rejected as an invalid action.
  on_demand          pixels only after the policy's own get_screenshot() reply.
  initial+on_demand  one screenshot with the FIRST observation of every episode, then on_demand.
Every screenshot, the initial one included, counts against `max_screenshots` per episode.
Legacy names stay accepted: off = none, optional = on_demand, required = on_demand that must
deliver exactly one image.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import random
import time
import zlib
from dataclasses import dataclass, field
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register

from tiny_eyes.train.episode import EnvError
from tiny_eyes.train.v2_env import EnvInfraError, _TransportError, open_env
from tiny_eyes.v2_obs import resolve_history
from tiny_eyes.v2_policy import (ALLOWED_FORMS, BID_ERROR, PROMPT_VERSION, SCREENSHOT_BUDGET_ERROR,
                                 SCREENSHOT_OFF_ERROR, TOOL_FORMS,
                                 TOOLS_MODE, WEBSHOP_FORMS,
                                 parse_observation_call,
                                 parse_reply, reject_reason, tool_call_to_action, user_message)
from tiny_eyes.v2_prompt_variants import tool_contract

logger = logging.getLogger(__name__)
_sleep = asyncio.sleep  # patched in tests
# End the episode (as a turn-limit stop) after this many consecutive empty replies; 0 = off.
MAX_EMPTY_STREAK = int(os.environ.get("TINY_EYES_V2_MAX_EMPTY_STREAK", "0"))
ENV_RESTARTS = int(os.environ.get("TINY_EYES_V2_ENV_RESTARTS", "2"))
# Transport failures (tunnel down) retry on a time budget instead, so a tunnel heal keeps the step.
INVALID_PENALTY_CAP = 0.2  # shaped reward >= native - 0.2 (native min is 0, so >= -0.2)
ENV_TRANSPORT_WAIT_S = float(os.environ.get("TINY_EYES_V2_ENV_TRANSPORT_WAIT_S", "180"))
# Random 0..N s delay before an episode's first lease, so a GRPO step's episodes don't all hit the pool at once.
START_JITTER_S = float(os.environ.get("TINY_EYES_V2_START_JITTER_S", "0"))

DEFAULT_TASK = "browsergym/miniwob.click-button"
POLICY_ALIASES = {"none": "none", "off": "none", "on_demand": "on_demand",
                  "optional": "on_demand", "required": "on_demand",
                  "initial+on_demand": "initial+on_demand"}


def resolve_policy(name: str) -> str:
    if name not in POLICY_ALIASES:
        raise ValueError(f"unknown screenshot policy: {name}")
    return POLICY_ALIASES[name]


def _decode_png(shot: dict, what: str):
    from PIL import Image

    if "png" not in shot:
        raise EnvError(f"{what} unavailable: {shot.get('error', 'no image in the reply')}")
    raw = base64.b64decode(shot["png"], validate=True)
    return Image.open(io.BytesIO(raw)).convert("RGB")


async def _log_screenshot(env, shots: list[dict], turn: int) -> None:
    """Logging only: a small WebP of the page into the trajectory record, never into the model context."""
    try:
        image = _decode_png((await env.request({"kind": "screenshot"}))[0], "log screenshot")
        image.thumbnail((640, 640))
        buf = io.BytesIO()
        image.save(buf, "WEBP", quality=50)
        shots.append({"turn": turn, "webp_b64": base64.b64encode(buf.getvalue()).decode()})
    except (_TransportError, EnvInfraError):
        raise  # a lost pool or lease goes to run()'s retry/restart, not silently on
    except Exception as err:  # noqa: BLE001  a missing image must never fail the episode
        logger.warning("log screenshot skipped: %s", err)


def _user_content(obs: dict, image=None, error: str | None = None):
    """Text, or (for the first message of an initial+on_demand episode) image then text."""
    text = _user_prompt(obs, error)
    if image is None:
        return text
    return [{"type": "image", "image": image}, {"type": "text", "text": text}]


@dataclass
class _Traj:
    prompt_ids: list[int]
    messages: list[dict]
    response_mask: list[int] = field(default_factory=list)
    response_logprobs: list[float] = field(default_factory=list)
    image_data: list = field(default_factory=list)
    tools: list[dict] = field(default_factory=list)  # tools mode: rendered by the chat template


def _observation(msgs: list[dict]) -> dict:
    last = msgs[-1]
    if last.get("type") != "observation":
        detail = str(last.get("error") or last.get("type"))[:300]
        raise EnvError(f"expected a BrowserGym observation, got: {detail}")
    return last


@register("tiny_eyes_v2")
class TinyEyesV2AgentLoop(AgentLoopBase):
    # Appended user/tool turns go through ct_merge_context_msg, including image-bearing messages.
    merges_context_messages = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length = int(self.rollout_config.response_length)
        self.max_turns = int(kwargs.get("max_turns", os.getenv("TINY_EYES_V2_MAX_TURNS", "12")))
        self.max_new_tokens = int(kwargs.get("max_new_tokens", 128))
        # tools mode: a <tool_call> needs >= 128 tokens (same floor as the eval's ACTION_TOKENS)
        self.action_tokens = max(int(kwargs.get("action_tokens", 48)), 128 if TOOLS_MODE else 0)
        thinking = kwargs.get("enable_thinking", os.getenv("PILOT_ENABLE_THINKING", "false"))
        self.enable_thinking = str(thinking).lower() in {"1", "true", "yes"}
        self.max_screenshots = int(kwargs.get("max_screenshots", 1))
        self.screenshot_policy = kwargs.get("screenshot_policy", "on_demand")
        if resolve_policy(self.screenshot_policy) == "initial+on_demand" and self.max_screenshots < 1:
            raise ValueError("initial+on_demand needs max_screenshots >= 1 (the initial one counts)")
        self.task = kwargs.get("task", DEFAULT_TASK)
        # Trajectory history. Only "full" runs: "latest" must replace earlier observation tokens, which
        # needs a token-level rebuild of the prompt (not in this loop yet; see docs/V2_OBS_COMPRESSION.md).
        self.obs_history = resolve_history(kwargs.get("obs_history", os.getenv("TINY_EYES_V2_OBS_HISTORY", "full")))
        if self.obs_history != "full":
            raise NotImplementedError("obs_history='latest' is not wired into the token-level training loop yet")

    async def _merge_assistant(self, st: _Traj, generated) -> None:
        merged, st.response_mask, logprobs = await self.ct_merge_assistant_token(
            st.prompt_ids, list(generated.token_ids), st.response_mask,
            st.response_logprobs if st.response_logprobs
            else (None if not generated.log_probs else []),
            assistant_logprobs=generated.log_probs if generated.log_probs else None,
        )
        st.prompt_ids = merged.token_ids
        if logprobs is not None:
            st.response_logprobs = logprobs

    @staticmethod
    def _append_tokens(st: _Traj, ids: list[int], mask: int) -> None:
        st.prompt_ids.extend(ids)
        st.response_mask.extend([mask] * len(ids))
        if st.response_logprobs:
            st.response_logprobs.extend([0.0] * len(ids))

    def _append_context_tokens(self, st: _Traj, ids: list[int]) -> None:
        self._append_tokens(st, ids, 0)

    async def _merge_context(self, st: _Traj, previous: list[dict]) -> bool:
        """Add the messages appended since `previous`. False (state reverted) on overflow."""
        saved = (list(st.prompt_ids), list(st.response_mask), list(st.response_logprobs))
        merged, mask, logprobs = await self.ct_merge_context_msg(
            previous, st.messages, st.prompt_ids, st.response_mask,
            st.response_logprobs if st.response_logprobs else None,
            **({"tools": st.tools} if st.tools else {}),
        )
        if len(mask) > self.response_length:
            st.prompt_ids, st.response_mask, st.response_logprobs = saved
            return False
        st.prompt_ids = merged.token_ids
        st.response_mask = list(mask)
        if logprobs is not None:
            st.response_logprobs = list(logprobs)
        return True

    @staticmethod
    def _feedback(st: _Traj, tool_content, user_text: str) -> None:
        """Action feedback then the new observation. Tools mode: one "tool" turn, because the Qwen3.5
        template drops the previous thought when a plain user turn follows."""
        if not TOOLS_MODE:
            st.messages += [{"role": "tool", "content": tool_content}, {"role": "user", "content": user_text}]
        elif isinstance(tool_content, str):
            st.messages.append({"role": "tool", "content": f"{tool_content}\n\n{user_text}"})
        else:
            st.messages.append({"role": "tool", "content": [*tool_content, {"type": "text", "text": user_text}]})

    async def run(self, sampling_params: dict, **kwargs) -> AgentLoopOutput:
        """Restart the whole episode (new lease, same task/seed, current weights) when the pool
        loses the browser; only the completed attempt reaches the trainer, so GRPO groups stay 8/8."""
        restarts, transport_retries, first_fail, delay = 0, 0, None, 2.0
        if START_JITTER_S > 0:  # first attempt only: restarts and retries go straight back to the pool
            await _sleep(random.uniform(0, START_JITTER_S))
        while True:
            try:  # each attempt opens a new lease and releases it in _run_attempt's finally
                out = await self._run_attempt(sampling_params, **kwargs)
            except _TransportError as err:
                now = time.monotonic()
                first_fail = first_fail or now
                left = ENV_TRANSPORT_WAIT_S - (now - first_fail)
                if left <= 0:
                    raise
                pause = min(delay * random.uniform(0.75, 1.25), left)
                logger.warning("env pool unreachable, retrying in %.0fs (%.0fs left): %s",
                               pause, left, err)
                await _sleep(pause)
                delay = min(delay * 2, 30.0)
                transport_retries += 1
                continue
            except EnvInfraError as err:
                if restarts >= ENV_RESTARTS:
                    raise
                restarts += 1
                logger.warning("env infra failure, restarting episode (%d/%d): %s",
                               restarts, ENV_RESTARTS, err)
                continue
            out.extra_fields["env_restarts"] = restarts
            out.extra_fields["env_transport_retries"] = transport_retries
            return out

    async def _run_attempt(self, sampling_params: dict, **kwargs) -> AgentLoopOutput:
        from PIL import Image

        info = kwargs.get("extra_info") or {}
        task = info.get("task", self.task)
        env_type = info.get("env_type", "webshop" if task.startswith("webshop/") else "miniwob")
        split = info.get("split", "train")
        seed = int(info["seed"])
        raw_policy = info.get("screenshot_policy", self.screenshot_policy)
        policy = resolve_policy(raw_policy)
        screenshots = policy != "none" and env_type != "webshop"
        initial = policy == "initial+on_demand" and env_type != "webshop"
        if initial and self.max_screenshots < 1:  # an episode may override the policy, not the budget
            raise ValueError("initial+on_demand needs max_screenshots >= 1 (the initial one counts)")
        request_id = uuid4().hex
        t_start = time.time()
        env = await open_env()
        # Logging only: seconds waiting on env requests and on generation. turn_times has one [gen, env]
        # entry per env action request (locally rejected replies fold into the next one), so it can be
        # shorter than num_turns; screenshots and the final stop count only in env_s.
        timing = {"env": 0.0, "gen": 0.0, "turn_env": 0.0, "turn_gen": 0.0}
        turn_times: list[list[float]] = []

        def _timed_env(call):
            async def wrapped(*args, **kw):
                t0 = time.monotonic()
                try:
                    return await call(*args, **kw)
                finally:
                    dt = time.monotonic() - t0
                    timing["env"] += dt
                    timing["turn_env"] += dt
                    if args and isinstance(args[0], dict) and args[0].get("kind") == "action":
                        turn_times.append([round(timing["turn_gen"], 2), round(timing["turn_env"], 2)])
                        timing["turn_gen"] = timing["turn_env"] = 0.0
            return wrapped

        env.reset, env.request = _timed_env(env.reset), _timed_env(env.request)
        st: _Traj | None = None
        result: dict | None = None
        final_page: dict | None = None
        reward = 0.0
        invalid_actions = 0
        empty_replies = 0  # no action text at all (also counted in invalid_actions)
        empty_streak = 0
        forms = WEBSHOP_FORMS if env_type == "webshop" else ALLOWED_FORMS  # for reject_reason
        if TOOLS_MODE:  # never point a tools-mode policy back to the text forms
            forms = TOOL_FORMS
        screenshot_requests = 0
        screenshots_delivered = 0
        thinking_tokens = 0
        forced_closes = 0
        decisions = 0
        # Deterministic per task/seed (all GRPO rollouts of a prompt are sampled together).
        log_shots = env_type != "webshop" and zlib.crc32(f"{task}:{seed}".encode()) / 2**32 < float(
            os.getenv("TINY_EYES_V2_TRAJ_SCREENSHOTS", "0"))
        traj_screenshots: list[dict] = []
        actions: list[dict] = []
        extra: dict = {}
        shot = None  # (w, h) of the screenshot the model saw of the current page: click_xy bounds
        step_limit = False  # an env result that truncated the episode (step limit), not a task ending
        try:
            obs = _observation(await env.reset(task, seed, split))
            first_image = None
            if initial:  # the automatic screenshot: counted as a request and as a delivered image
                shot_msgs = await env.request({"kind": "screenshot"})
                obs = _observation(shot_msgs)
                first_image = _decode_png(shot_msgs[0], "initial screenshot")
                shot = first_image.size
                screenshot_requests += 1
                screenshots_delivered += 1
            if log_shots:
                await _log_screenshot(env, traj_screenshots, 0)
            system, tools = tool_contract(env_type, policy)
            st = _Traj(prompt_ids=[], messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": _user_content(obs, first_image)},
            ], image_data=[first_image] if first_image is not None else [], tools=tools)
            # veRL expands initial image placeholders only from the explicit images argument.
            st.prompt_ids = await self.ct_build_initial_tokens(
                st.messages, images=st.image_data or None, **({"tools": tools} if tools else {})
            )
            think_end_ids = self.tokenizer.encode("</think>")
            newline_ids = self.tokenizer.encode("\n\n")
            if self.enable_thinking and len(think_end_ids) != 1:
                raise ValueError("Qwen3.5 </think> must be a single token for budget forcing")
            im_end_ids = self.tokenizer.encode("<|im_end|>")
            eos_ids = set(im_end_ids + self.tokenizer.encode("<|endoftext|>"))
            im_end_id = im_end_ids[-1]

            tool_context: list[str] = []  # tool outputs since the current observation

            async def sample(max_tokens: int, stop_ids: list[int]):
                params = {**sampling_params, "max_tokens": max_tokens,
                          "stop_token_ids": list(set(
                              (sampling_params.get("stop_token_ids") or []) + stop_ids))}
                t0 = time.monotonic()
                generated = await self.server_manager.generate(
                    request_id=request_id, prompt_ids=st.prompt_ids, sampling_params=params,
                    image_data=st.image_data or None,
                )
                dt = time.monotonic() - t0
                timing["gen"] += dt
                timing["turn_gen"] += dt
                for key, value in (generated.extra_fields or {}).items():
                    if key == "min_global_steps" and key in extra:
                        value = min(value, extra[key])
                    elif key == "max_global_steps" and key in extra:
                        value = max(value, extra[key])
                    extra[key] = value
                await self._merge_assistant(st, generated)
                return generated

            for turn in range(self.max_turns):
                reserved = ((self.max_new_tokens + self.action_tokens + len(think_end_ids)
                             + len(newline_ids) + len(im_end_ids)) if self.enable_thinking
                            else self.max_new_tokens + len(im_end_ids))
                remaining = self.response_length - len(st.response_mask)
                if ((self.enable_thinking and remaining < reserved)
                        or (not self.enable_thinking and remaining <= 0)):
                    break
                decisions += 1
                assistant_ids: list[int] = []
                if self.enable_thinking:
                    thought = await sample(self.max_new_tokens, think_end_ids + list(eos_ids))
                    thought_ids = list(thought.token_ids)
                    natural = thought_ids[-len(think_end_ids):] == think_end_ids
                    if not natural and 0 < len(thought_ids) < self.max_new_tokens \
                            and thought_ids[-1] not in eos_ids:
                        # The consumed delimiter has no rollout log probability.
                        self._append_context_tokens(st, think_end_ids)
                        thought_ids += think_end_ids
                        natural = True  # some backends consume the matched stop token
                    elif not natural:
                        while thought_ids and thought_ids[-1] in eos_ids:
                            thought_ids.pop()
                        trim = len(thought.token_ids) - len(thought_ids)
                        if trim:
                            st.prompt_ids = st.prompt_ids[:-trim]
                            st.response_mask = st.response_mask[:-trim]
                            if st.response_logprobs:
                                st.response_logprobs = st.response_logprobs[:-trim]
                        self._append_context_tokens(st, think_end_ids)
                        thought_ids += think_end_ids
                        forced_closes += 1
                    thinking_tokens += max(0, len(thought_ids) - len(think_end_ids))
                    assistant_ids.extend(thought_ids)
                    self._append_context_tokens(st, newline_ids)
                    assistant_ids.extend(newline_ids)
                    action = await sample(self.action_tokens, [im_end_id])
                else:
                    # keep room for an <|im_end|> the backend may strip (appended below)
                    budget = min(self.max_new_tokens, remaining - len(im_end_ids))
                    if budget <= 0:
                        break
                    action = await sample(budget, [im_end_id])
                action_ids = list(action.token_ids)
                action_content_ids = list(action_ids)
                while action_content_ids and action_content_ids[-1] in eos_ids:
                    action_content_ids.pop()
                assistant_ids.extend(action_content_ids)
                if action_ids[-len(im_end_ids):] != im_end_ids:
                    self._append_context_tokens(st, im_end_ids)
                reply = self.tokenizer.decode(action_ids, skip_special_tokens=True).strip()
                if TOOLS_MODE:  # history keeps the raw <tool_call>; dispatch uses its text action
                    raw = self.tokenizer.decode(action_content_ids, skip_special_tokens=False).strip()
                    reply = tool_call_to_action(raw) or ("<invalid tool call>" if raw else "")
                empty_streak = 0 if reply else empty_streak
                full_reply = self.tokenizer.decode(assistant_ids, skip_special_tokens=False)
                # Keep generated IDs in the trajectory as sampled. veRL CT appends those IDs,
                # then suffix-diffs this message history; Qwen3.5 may re-render old <think> blocks.
                st.messages.append({"role": "assistant", "content": full_reply})
                previous = list(st.messages)
                tree = "\n".join([obs.get("tree", ""), *tool_context])

                if reply == "get_screenshot()" and screenshots:
                    if screenshot_requests >= self.max_screenshots:
                        invalid_actions += 1
                        self._feedback(st, SCREENSHOT_BUDGET_ERROR, _user_prompt(obs, SCREENSHOT_BUDGET_ERROR))
                        if not await self._merge_context(st, previous):
                            break
                        continue
                    screenshot_requests += 1
                    shot_msgs = await env.request({"kind": "screenshot"})
                    resp = shot_msgs[0]  # `shot` stays the last delivered size unless a new image arrives
                    obs = _observation(shot_msgs)
                    if "png" in resp:
                        raw = base64.b64decode(resp["png"], validate=True)
                        image = Image.open(io.BytesIO(raw)).convert("RGB")
                        st.image_data.append(image)
                        shot = image.size
                        screenshots_delivered += 1
                        self._feedback(st, [{"type": "text", "text": "Requested screenshot."},
                                            {"type": "image", "image": image}], _user_prompt(obs))
                    else:
                        self._feedback(st, str(resp.get("error", "unavailable")), _user_prompt(obs))
                    tool_context.clear()
                    actions.append({"kind": "screenshot", "turn": turn})
                    if not await self._merge_context(st, previous):
                        if "png" in resp:  # rollback the image along with its placeholder tokens
                            st.image_data.pop()
                            screenshots_delivered -= 1
                        break
                    continue

                if parse_observation_call(reply) is not None:  # read_element / find_text
                    parsed = _parse_safe_reply(reply, tree)
                    if parsed is None:
                        invalid_actions += 1
                        self._feedback(st, BID_ERROR, _user_prompt(obs, reject_reason(reply, tree, forms)))
                        if not await self._merge_context(st, previous):
                            break
                        continue
                    msgs = await env.request({"kind": "action", "action": parsed})
                    actions.append({"kind": "observation_tool", "action": parsed, "turn": turn})
                    text = str(msgs[-1].get("text", msgs[-1].get("tool_result", "")))
                    tool_context.append(text)
                    st.messages.append({"role": "tool", "content": text})
                    if not await self._merge_context(st, previous):
                        break
                    continue

                if reply == "done()":
                    msgs = await env.request({"kind": "action", "action": "done()"})
                    actions.append({"kind": "done", "turn": turn})
                    result = msgs[-1]
                    break

                if reply == "get_screenshot()":  # screenshots disabled for this run
                    parsed, error = None, SCREENSHOT_OFF_ERROR
                else:
                    parsed, error = parse_reply(reply, tree, shot), BID_ERROR
                if parsed is None:
                    invalid_actions += 1
                    empty_replies += not reply
                    empty_streak += not reply
                    if MAX_EMPTY_STREAK and empty_streak >= MAX_EMPTY_STREAK:
                        break  # recovery after empties is rare: stop like a turn limit
                    self._feedback(st, error, _user_prompt(
                        obs, reject_reason(reply, tree, forms, shot) if error == BID_ERROR else error))
                    if not await self._merge_context(st, previous):
                        break
                    continue

                msgs = await env.request({"kind": "action", "action": parsed})
                kind = "click_xy" if parsed.startswith("mouse_click") else "native_bid"
                actions.append({"kind": kind, "action": parsed, "turn": turn})
                shot = None  # the page may have changed: a new click_xy needs a new screenshot
                final = msgs[-1]
                action_error = any(m.get("type") == "action_error" for m in msgs)
                invalid_actions += action_error  # also when the step limit ends the episode
                if final.get("type") == "result":
                    result = final
                    step_limit = bool(final.get("truncated")) and not final.get("terminated")
                    reward = float(final.get("reward", 0.0))
                    # The page after a rewarded episode-ending action (RemoteEnv keeps it; the model
                    # never sees it), so successful episodes can later teach done() on that page.
                    # None otherwise: done()/stop endings, zero reward, local transport.
                    page = getattr(env, "obs", None)
                    if reward > 0 and isinstance(page, dict):
                        final_page = {"url": page.get("url", ""),
                                      "tree": page.get("axtree", page.get("tree", ""))}
                    break
                obs = _observation(msgs)
                tool_context.clear()
                if log_shots:
                    await _log_screenshot(env, traj_screenshots, turn + 1)
                self._feedback(st, BID_ERROR if action_error else "Action executed.",
                               _user_prompt(obs, "unsafe_or_invalid" if action_error else None))
                if not await self._merge_context(st, previous):
                    break

            truncated = result is None
            if truncated:  # budget, overflow or turn limit: a native stop, no more actions
                result = (await env.request({"kind": "stop"}))[-1]
            truncated = truncated or step_limit  # the env's own step limit: keep its result, mask as truncated
            if result.get("type") != "result":
                raise EnvError(f"expected a terminal result, got {result.get('type')}")
            if result.get("error"):
                raise EnvError(f"BrowserGym worker error: {result['error']}")
            reward = float(result.get("reward", reward))
            if raw_policy == "required" and env_type != "webshop" and screenshots_delivered != 1:
                raise RuntimeError("expected one policy-requested image to reach the model, "
                                   f"got {screenshots_delivered}")

            if truncated and os.getenv("PILOT_MASK_TRUNCATED", "0") == "1":
                st.response_mask = [0] * len(st.response_mask)  # reward still counts in the GRPO group baseline
            native_reward = reward
            # Shaping (train rows only; make_dataset.py tags val rows split="validation"): each invalid action
            # (unparseable/unsafe reply, rejected screenshot, env action_error) costs
            # TINY_EYES_V2_INVALID_PENALTY; an episode with any empty reply also costs
            # TINY_EYES_V2_EMPTY_PENALTY, once (v2pilot6 learned empty "<think></think>" replies and
            # repeated them to the end; std-normalised GRPO makes the size matter little, and a
            # per-reply charge would reward quitting early).
            # Failed episodes (native < 1) also pay TINY_EYES_V2_REPEAT_PENALTY per action that is the
            # 3rd+ identical action string within the last 5 decisions (no page-progress signal here),
            # and TINY_EYES_V2_DONE_PENALTY once when the agent ended the episode itself (done()/
            # send_msg_to_user), not the step limit or a stop.
            # Total capped at INVALID_PENALTY_CAP. Defaults 0 = native.
            failed = native_reward < 1
            moves = [a.get("action", a["kind"]) for a in actions]
            repeat_actions = sum(moves[max(0, i - 4):i + 1].count(m) >= 3
                                 for i, m in enumerate(moves)) if failed else 0
            last = actions[-1] if actions and not truncated else {}
            agent_done_fail = int(failed and (last.get("kind") == "done"
                                              or str(last.get("action", "")).startswith("send_msg_to_user")))
            penalty = min(INVALID_PENALTY_CAP,
                          float(os.getenv("TINY_EYES_V2_INVALID_PENALTY", "0")) * invalid_actions
                          + float(os.getenv("TINY_EYES_V2_EMPTY_PENALTY", "0")) * (empty_replies > 0)
                          + float(os.getenv("TINY_EYES_V2_REPEAT_PENALTY", "0")) * repeat_actions
                          + float(os.getenv("TINY_EYES_V2_DONE_PENALTY", "0")) * agent_done_fail
                          ) if split == "train" else 0.0
            # TINY_EYES_V2_PERFECT_BONUS (default 0): train-only bonus for a perfect WebShop purchase
            # (native >= 0.999), so groups with one exact-options buy get a stronger signal.
            if split == "train" and env_type == "webshop" and native_reward >= 0.999:
                penalty -= float(os.getenv("TINY_EYES_V2_PERFECT_BONUS", "0"))
            reward = native_reward - penalty
            n = len(st.response_mask)
            if n > self.response_length:  # cannot happen: overflow is reverted in _merge_context
                raise ValueError(f"response mask {n} exceeds response_length {self.response_length}")
            prompt_out = st.prompt_ids[:-n] if n else st.prompt_ids
            response_out = st.prompt_ids[-n:] if n else []
            thinking = {"thinking_tokens": float(thinking_tokens),
                        "thinking_tokens_per_decision": thinking_tokens / max(1, decisions),
                        "truncated_thinking_decisions": float(forced_closes),
                        "forced_close_share": forced_closes / max(1, decisions)}
            write_trajectory(os.environ.get("TINY_EYES_V2_TRAJ_DIR"), {
                "task": task, "seed": seed, "split": split, "env_type": env_type,
                # weight version(s) that generated the episode = the GRPO step, for per-step post-mortems
                "min_global_steps": extra.get("min_global_steps"), "max_global_steps": extra.get("max_global_steps"),
                "reward": native_reward, "shaped_reward": reward, "num_turns": len(actions) * 2 + 1, "actions": actions,
                "invalid_actions": invalid_actions, "empty_replies": empty_replies, **thinking,
                "repeat_actions": repeat_actions, "agent_done_fail": agent_done_fail,
                "screenshots": traj_screenshots, "final_page": final_page,
                "t_start": t_start, "t_end": time.time(), "env_s": round(timing["env"], 2),
                "gen_s": round(timing["gen"], 2), "turn_times": turn_times,
                "action_format": "tools" if TOOLS_MODE else "text", "prompt_version": PROMPT_VERSION,
                "tool_names": [t["function"]["name"] for t in st.tools], "action_tokens": self.action_tokens,
                "text": self.tokenizer.decode(st.prompt_ids, skip_special_tokens=False)})
            return AgentLoopOutput(
                prompt_ids=prompt_out,
                response_ids=response_out,
                response_mask=st.response_mask,
                response_logprobs=st.response_logprobs if st.response_logprobs else None,
                multi_modal_data={"images": st.image_data} if st.image_data else {},
                num_turns=len(actions) * 2 + 1,
                reward_score=reward,
                metrics=thinking,  # veRL's AgentLoopMetrics drops these keys; they reach extra_fields
                extra_fields={**extra, **thinking, "task": task, "seed": seed, "actions": actions,
                              "invalid_actions": invalid_actions, "empty_replies": empty_replies,
                              "repeat_actions": repeat_actions, "agent_done_fail": agent_done_fail,
                              "native_reward": native_reward,
                              "screenshot_policy": policy,
                              "initial_screenshot": first_image is not None,
                              "screenshot_requests": screenshot_requests,
                              "screenshots_delivered": screenshots_delivered,
                              "env_transport": env.transport,
                              "env_type": env_type, "split": split,
                              "reward_provenance": ("native WebShop purchase reward" if env_type == "webshop"
                                                    else "native BrowserGym worker")},
            )
        finally:
            await env.close()


def write_trajectory(out_dir: str | None, record: dict) -> None:
    """Append one episode as a jsonl line to <out_dir>/traj_<pid>.jsonl (one file per worker: no locks)."""
    if not out_dir:
        return
    try:  # diagnostics only: a full disk or a bad value must never fail the rollout
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"traj_{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception as err:  # noqa: BLE001
        logger.warning("trajectory not saved: %s", err)


def _parse_safe_reply(reply: str, tree: str) -> str | None:
    return parse_reply(reply, tree)


def _environment_prompt(policy: str, env_type: str) -> str:
    return tool_contract(env_type, policy)[0]


def _user_prompt(obs: dict, error: str | None = None) -> str:
    return user_message(obs["goal"], obs.get("tree", ""), obs.get("url", ""), error)
