"""One multi-turn episode as a single token sequence for RL (framework-agnostic).

Layout (mask 1 = sampled by the policy and trained on, 0 = context we inserted):

  prompt:   <system><user: goal + obs><assistant>\\n<think>\\n
  turn k:   [thinking ...]                                   mask 1 (exactly the sampled ids)
            [</think>]                                       mask 1 if sampled, 0 if forced by the budget
            [\\n\\n]                                           mask 0 (always inserted by us)
            [action line ... <|im_end|>]                      mask 1 (im_end added with mask 0 if missing)
            [\\n<user: result + new obs><assistant><think>\\n]  mask 0 (env observation)

`generate(ids, max_tokens, stop_token_ids) -> list[int]` is injected (verl server or a fake).
"""
import json
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from tiny_eyes.policy import extract_actions
from tiny_eyes.prompt import chat_prompt, user_message

Generate = Callable[[list[int], int, list[int]], Awaitable[list[int]]]


@dataclass
class EpisodeConfig:
    think_budget: int = 512
    action_tokens: int = 48
    max_turns: int = 6
    max_response_tokens: int = 4096
    variant: int = 0
    fmt: int = 0
    seed: int | None = None


@dataclass
class Episode:
    prompt_ids: list[int]
    response_ids: list[int] = field(default_factory=list)
    response_mask: list[int] = field(default_factory=list)
    reward: float = 0.0
    turns: int = 0
    natural_finishes: int = 0
    invalid_actions: int = 0
    zooms: int = 0
    log: list[dict] = field(default_factory=list)

    def add(self, ids: list[int], mask: int):
        self.response_ids += ids
        self.response_mask += [mask] * len(ids)


def _add_thought(ep: Episode, thought: list[int], budget: int, think_end: list[int],
                 eos: set[int]) -> bool:
    """Append a thinking segment so that mask 1 marks only tokens the policy sampled.

    - ends with </think>: sampled close, all mask 1;
    - stopped before the budget, not on EOS: the server stopped on </think> without returning
      it, so the model did sample it -> add it with mask 1;
    - otherwise (budget hit, or EOS inside thinking): forced close -> </think> with mask 0;
      a trailing EOS is dropped (we never continue after it, so it must not be trained).
    Returns whether the model closed the thought itself.
    """
    n = len(think_end)
    if thought[-n:] == think_end:
        ep.add(thought, 1)
        return True
    if 0 < len(thought) < budget and thought[-1] not in eos:
        ep.add(thought, 1)
        ep.add(think_end, 1)
        return True
    while thought and thought[-1] in eos:
        thought = thought[:-1]
    ep.add(thought, 1)
    ep.add(think_end, 0)
    return False


async def run_episode(generate: Generate, env, tok, goal: str, obs: str, cfg: EpisodeConfig) -> Episode:
    """`env` has async step(action, same_reply) -> dict(obs, reward, done, error); `tok` has encode/decode."""
    think_end = tok.encode("</think>")
    im_end = tok.encode("<|im_end|>")
    eos = {im_end[-1], *tok.encode("<|endoftext|>")[-1:]}
    newline2 = tok.encode("\n\n")
    ep = Episode(prompt_ids=tok.encode(chat_prompt(goal, obs, [], cfg.variant, cfg.fmt, cfg.seed)))
    history: list[str] = []
    for _ in range(cfg.max_turns):
        if len(ep.response_ids) + cfg.think_budget + cfg.action_tokens > cfg.max_response_tokens:
            break
        ep.turns += 1
        ctx = ep.prompt_ids + ep.response_ids
        thought = await generate(ctx, cfg.think_budget, think_end) if cfg.think_budget else []
        natural = _add_thought(ep, thought, cfg.think_budget, think_end, eos)
        ep.add(newline2, 0)
        ep.natural_finishes += natural
        answer = await generate(ep.prompt_ids + ep.response_ids, cfg.action_tokens, im_end)
        ep.add(answer, 1)
        if answer[-len(im_end):] != im_end:
            ep.add(im_end, 0)
        text = tok.decode(answer).split("\n")[0]
        actions = extract_actions(text)
        if not actions:
            history.append(f"(unparsable reply: {text[:40]!r})")
        done, result_obs = False, obs
        for j, a in enumerate(actions):
            r = await env.step(a, same_reply=j > 0)
            ep.invalid_actions += bool(r.get("error"))
            ep.zooms += a.startswith("zoom(")
            history.append(a + (f"  -> error: {r['error']}" if r.get("error") else ""))
            ep.reward = max(ep.reward, float(r.get("reward", 0.0)))
            result_obs, done = r["obs"], bool(r.get("done"))
            if r.get("error") or done:
                break
        ep.log.append({"obs": obs, "thought_tokens": len(thought), "natural": natural,
                       "answer": text, "actions": actions,
                       "errors": [h for h in history[-len(actions):] if "-> error" in h] if actions else []})
        if done:
            break
        obs = result_obs
        nxt = user_message(goal, obs, history, cfg.fmt)
        ep.add(tok.encode(f"\n<|im_start|>user\n{nxt}<|im_end|>\n<|im_start|>assistant\n<think>\n"), 0)
    return ep


class EnvError(RuntimeError):
    """The env worker failed (browser crash, etc.), as opposed to an invalid action."""


class HttpEnv:
    """Async client for one leased env worker (tiny_eyes.server)."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    async def _post(self, path: str, body: dict) -> dict:
        import asyncio
        import urllib.error
        import urllib.request

        def call():
            req = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:  # the server puts the exception in the body
                raise EnvError(f"{path} -> {e.code}: {e.read().decode()[:300]}") from e
        return await asyncio.to_thread(call)

    async def reset(self, task: str, seed: int) -> dict:
        return await self._post("/reset", {"task": task, "seed": seed})

    async def step(self, action: str, same_reply: bool = False) -> dict:
        """Env-side failures become an action error (wasted step), not a crashed rollout."""
        try:
            return await self._post("/step", {"action": action, "same_reply": same_reply})
        except EnvError as e:
            return {"obs": "", "reward": 0.0, "done": True, "error": f"env failure: {e}"}
