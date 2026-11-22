"""verl agent loop: one MiniWoB episode = one trajectory (multi-turn, env via HTTP).

Registered as "tiny_eyes_agent". Each dataset row carries extra_info {task, seed, variant, fmt}.
Env workers are leased from the pool service (tiny_eyes.pool) at $TINY_EYES_POOL.
"""
import asyncio
import json
import os
import urllib.request
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register

from tiny_eyes.train.episode import EnvError, EpisodeConfig, HttpEnv, run_episode

POOL = os.environ.get("TINY_EYES_POOL", "http://127.0.0.1:8900")


def _pool(path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(POOL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=700) as r:
        return json.load(r)


@register("tiny_eyes_agent")
class TinyEyesAgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length = self.rollout_config.response_length
        cfg = self.rollout_config.get("custom", {}) or {}
        env = os.environ
        self.think_budget = int(cfg.get("think_budget", env.get("TINY_EYES_THINK_BUDGET", 512)))
        self.max_turns = int(cfg.get("max_turns", env.get("TINY_EYES_MAX_TURNS", 6)))

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        info = kwargs.get("extra_info") or {}
        request_id = uuid4().hex
        server_fields: dict = {}  # weight versions (min/max_global_steps) verl needs per trajectory

        async def generate(ids: list[int], max_tokens: int, stop_ids: list[int]) -> list[int]:
            params = {**sampling_params, "max_tokens": max_tokens, "stop_token_ids": stop_ids}
            out = await self.server_manager.generate(request_id=request_id, prompt_ids=ids,
                                                     sampling_params=params)
            for k, v in (out.extra_fields or {}).items():
                if k == "min_global_steps" and server_fields.get(k) is not None:
                    v = min(v, server_fields[k])
                elif k == "max_global_steps" and server_fields.get(k) is not None:
                    v = max(v, server_fields[k])
                server_fields[k] = v
            return list(out.token_ids)

        for attempt in range(3):  # a broken worker must not fail the whole GRPO group
            url = (await asyncio.to_thread(_pool, "/lease"))["url"]
            env = HttpEnv(url)
            try:
                first = await env.reset(info["task"], int(info["seed"]))
                break
            except EnvError:
                await asyncio.to_thread(_pool, "/release", {"url": url})
                if attempt == 2:
                    raise
        try:
            cfg = EpisodeConfig(think_budget=self.think_budget, max_turns=self.max_turns,
                                max_response_tokens=self.response_length,
                                variant=int(info.get("variant", 0)), fmt=int(info.get("fmt", 0)),
                                seed=int(info["seed"]))
            ep = await run_episode(generate, env, self.tokenizer, first["goal"], first["obs"], cfg)
        finally:
            await asyncio.to_thread(_pool, "/release", {"url": url})

        n = self.response_length
        return AgentLoopOutput(
            prompt_ids=ep.prompt_ids,
            response_ids=ep.response_ids[:n],
            response_mask=ep.response_mask[:n],
            reward_score=ep.reward,
            num_turns=2 * ep.turns,
            metrics={},
            extra_fields={**server_fields, "task": info["task"], "turns": ep.turns,
                          "natural_finish": ep.natural_finishes,
                          "invalid_actions": ep.invalid_actions, "zooms": ep.zooms},
        )
