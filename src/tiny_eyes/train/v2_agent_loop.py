"""veRL agent loop for the BrowserGym BID + explicitly requested screenshot pilot.

This uses the pinned veRL Continuous Token helpers for assistant/context merging so response
masks and multimodal processor inputs follow veRL's native multimodal tool path.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shlex
from pathlib import Path
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register

from tiny_eyes.train.episode import EnvError

REPO = Path(__file__).resolve().parents[3]
SCREEN = REPO / "scripts/v2/miniwob_screen.py"
DEFAULT_TASK = "browsergym/miniwob.click-button"


def _worker_command() -> list[str]:
    """Select a local env Python or an isolated Docker worker; never silently use trainer Python."""
    custom = os.environ.get("TINY_EYES_V2_WORKER_CMD")
    if custom:
        return shlex.split(custom)
    py = os.environ.get("TINY_EYES_V2_ENV_PYTHON")
    if py:
        return [py, str(SCREEN), "--browser-worker"]
    image = os.environ.get("TINY_EYES_V2_DOCKER_IMAGE", "tiny-eyes-env")
    return ["docker", "run", "--rm", "-i", "--network", "none",
            "-e", "PYTHONPATH=/repo/src", "-v", f"{REPO}:/repo:ro", "-w", "/repo", image,
            "python", "scripts/v2/miniwob_screen.py", "--browser-worker"]


async def _read_json(reader: asyncio.StreamReader) -> dict:
    line = await asyncio.wait_for(reader.readline(), timeout=180)
    if not line:
        raise EnvError("BrowserGym worker exited without a response")
    return json.loads(line)


@register("tiny_eyes_v2")
class TinyEyesV2AgentLoop(AgentLoopBase):
    # Appended user/tool turns go through ct_merge_context_msg, including image-bearing messages.
    merges_context_messages = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length = int(self.rollout_config.response_length)
        self.max_turns = int(kwargs.get("max_turns", os.getenv("TINY_EYES_V2_MAX_TURNS", "12")))
        self.max_new_tokens = int(kwargs.get("max_new_tokens", 128))
        self.max_screenshots = int(kwargs.get("max_screenshots", 1))
        self.screenshot_policy = kwargs.get("screenshot_policy", "optional")
        if self.screenshot_policy not in {"off", "optional", "required"}:
            raise ValueError(f"unknown screenshot policy: {self.screenshot_policy}")
        self.task = kwargs.get("task", DEFAULT_TASK)

    async def run(self, sampling_params: dict, **kwargs) -> AgentLoopOutput:
        from PIL import Image

        info = kwargs.get("extra_info") or {}
        task = info.get("task", self.task)
        seed = int(info["seed"])
        screenshot_policy = info.get("screenshot_policy", self.screenshot_policy)
        process = await asyncio.create_subprocess_exec(
            *_worker_command(), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, limit=16 * 1024 * 1024,
        )
        assert process.stdin is not None and process.stdout is not None
        writer, reader = process.stdin, process.stdout
        stderr_task = asyncio.create_task(process.stderr.read(64 * 1024)) if process.stderr else None
        response_ids: list[int] = []
        response_mask: list[int] = []
        response_logprobs: list[float] = []
        image_data: list = []
        messages: list[dict] = []
        metrics: dict = {}
        extra: dict = {}
        reward = 0.0
        invalid_actions = 0
        screenshot_requests = 0
        screenshots_delivered = 0
        actions: list[dict] = []
        request_id = uuid4().hex

        async def send(payload: dict) -> dict:
            writer.write((json.dumps(payload) + "\n").encode())
            await writer.drain()
            return await _read_json(reader)

        try:
            obs = await send({"task": task, "seed": seed})
            if obs.get("type") != "observation":
                raise EnvError(f"BrowserGym reset failed: {obs}")

            from tiny_eyes.v2_policy import SYSTEM
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": _user_prompt(obs)},
            ]
            prompt_ids = await self.ct_build_initial_tokens(messages)
            im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

            for turn in range(self.max_turns):
                params = {
                    **sampling_params,
                    "max_tokens": min(self.max_new_tokens,
                                      self.response_length - len(response_mask)),
                    "stop_token_ids": list(set((sampling_params.get("stop_token_ids") or [])
                                                + [im_end_id])),
                }
                if params["max_tokens"] <= 0:
                    break
                generated = await self.server_manager.generate(
                    request_id=request_id, prompt_ids=prompt_ids, sampling_params=params,
                    image_data=image_data or None,
                )
                for key, value in (generated.extra_fields or {}).items():
                    if key == "min_global_steps" and key in extra:
                        value = min(value, extra[key])
                    elif key == "max_global_steps" and key in extra:
                        value = max(value, extra[key])
                    extra[key] = value

                merged, response_mask, response_logprobs_or_none = await self.ct_merge_assistant_token(
                    prompt_ids, list(generated.token_ids), response_mask,
                    response_logprobs if response_logprobs else (None if not generated.log_probs else []),
                    assistant_logprobs=generated.log_probs if generated.log_probs else None,
                )
                prompt_ids = merged.token_ids
                if response_logprobs_or_none is not None:
                    response_logprobs = response_logprobs_or_none
                response_ids = prompt_ids[-len(response_mask):] if response_mask else []
                reply = self.tokenizer.decode(generated.token_ids, skip_special_tokens=True).strip()
                messages.append({"role": "assistant", "content": reply})

                if reply == "get_screenshot()":
                    if screenshot_policy == "off":
                        raise RuntimeError("policy requested a screenshot while screenshot_policy=off")
                    screenshot_requests += 1
                    if screenshot_requests > self.max_screenshots:
                        break
                    previous = list(messages)
                    shot = await send({"kind": "screenshot"})
                    if "png" in shot:
                        raw = base64.b64decode(shot["png"], validate=True)
                        image = Image.open(io.BytesIO(raw)).convert("RGB")
                        image_data.append(image)
                        screenshots_delivered += 1
                        messages.append({"role": "tool", "content": [
                            {"type": "text", "text": "Requested screenshot."},
                            {"type": "image", "image": image},
                        ]})
                    else:
                        messages.append({"role": "tool", "content": shot.get("error", "unavailable")})
                    obs = await _read_json(reader)
                    if obs.get("type") != "observation":
                        raise EnvError(f"expected observation after screenshot, got {obs}")
                    messages.append({"role": "user", "content": _user_prompt(obs)})
                    merged, response_mask, updated_logprobs = await self.ct_merge_context_msg(
                        previous, messages, prompt_ids, response_mask,
                        response_logprobs if response_logprobs else None,
                    )
                    prompt_ids = merged.token_ids
                    if updated_logprobs is not None:
                        response_logprobs = updated_logprobs
                    actions.append({"kind": "screenshot", "turn": turn})
                    continue

                if reply == "done()":
                    result = await send({"kind": "action", "action": "done()"})
                    actions.append({"kind": "done", "turn": turn})
                    break

                parsed = _parse_safe_reply(reply, obs.get("tree", ""))
                if parsed is None:
                    invalid_actions += 1
                    previous = list(messages)
                    messages.append({"role": "tool", "content":
                                     "Rejected invalid/stale BID action."})
                    messages.append({"role": "user", "content": _user_prompt(
                        obs, "unsafe_or_invalid")})
                    merged, response_mask, updated_logprobs = await self.ct_merge_context_msg(
                        previous, messages, prompt_ids, response_mask,
                        response_logprobs if response_logprobs else None,
                    )
                    prompt_ids = merged.token_ids
                    if updated_logprobs is not None:
                        response_logprobs = updated_logprobs
                    continue

                previous = list(messages)
                action_result = await send({"kind": "action", "action": parsed})
                actions.append({"kind": "native_bid", "action": parsed, "turn": turn})
                if action_result.get("type") == "action_error":
                    invalid_actions += 1
                    messages.append({"role": "tool", "content":
                                     "Rejected invalid/stale BID action."})
                    obs = await _read_json(reader)
                elif action_result.get("type") == "result":
                    result = action_result
                    reward = float(result.get("reward", 0.0))
                    break
                else:
                    obs = action_result
                if obs.get("type") != "observation":
                    raise EnvError(f"unexpected action response: {obs}")
                if action_result.get("type") != "action_error":
                    messages.append({"role": "tool", "content": "Action executed."})
                messages.append({"role": "user", "content": _user_prompt(
                    obs, "unsafe_or_invalid" if action_result.get("type") == "action_error" else None)})
                merged, response_mask, updated_logprobs = await self.ct_merge_context_msg(
                    previous, messages, prompt_ids, response_mask,
                    response_logprobs if response_logprobs else None,
                )
                prompt_ids = merged.token_ids
                if updated_logprobs is not None:
                    response_logprobs = updated_logprobs
            else:
                result = await send({"kind": "stop"})

            if "result" not in locals():
                result = await send({"kind": "stop"})
            if result.get("error"):
                raise EnvError(f"BrowserGym worker error: {result['error']}")
            if screenshot_policy == "required" and screenshots_delivered != 1:
                raise RuntimeError("expected one policy-requested image to reach the model, "
                                   f"got {screenshots_delivered}")
            if result.get("type") == "result":
                reward = float(result.get("reward", reward))

            n = len(response_mask)
            if n > self.response_length:
                # Never truncate image-bearing context tokens: that can desynchronize image data.
                raise ValueError(f"trajectory response mask length {n} exceeds configured "
                                 f"response_length {self.response_length}")
            prompt_out = prompt_ids[:-n] if n else prompt_ids
            response_out = prompt_ids[-n:] if n else []
            return AgentLoopOutput(
                prompt_ids=prompt_out,
                response_ids=response_out,
                response_mask=response_mask,
                response_logprobs=response_logprobs if response_logprobs else None,
                multi_modal_data={"images": image_data} if image_data else {},
                num_turns=len(actions) * 2 + 1,
                reward_score=reward,
                metrics=metrics,
                extra_fields={**extra, "task": task, "seed": seed, "actions": actions,
                              "invalid_actions": invalid_actions,
                              "screenshot_requests": screenshot_requests,
                              "screenshots_delivered": screenshots_delivered,
                              "reward_provenance": "native BrowserGym worker"},
            )
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            if process.returncode is None:
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=10)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
            if stderr_task:
                stderr = await stderr_task
                if process.returncode not in (0, -15, -9) and stderr:
                    raise EnvError(f"BrowserGym worker exited {process.returncode}: "
                                   f"{stderr.decode(errors='replace')[-2000:]}")


def _system_prompt() -> str:
    from tiny_eyes.v2_policy import SYSTEM
    return SYSTEM


def _parse_safe_reply(reply: str, tree: str) -> str | None:
    from tiny_eyes.v2_policy import parse_reply
    return parse_reply(reply, tree)


def _user_prompt(obs: dict, error: str | None = None) -> str:
    from tiny_eyes.v2_policy import user_message
    return user_message(obs["goal"], obs.get("tree", ""), obs.get("url", ""), error)
