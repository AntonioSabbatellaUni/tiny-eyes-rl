"""One free-URL episode: frozen v2 prompt, native BID actions, screenshots only on request.

The loop is pure logic over three collaborators, so the unit tests can drive it with fakes:
``generator.generate(messages, max_new_tokens=, seed=) -> str``,
``browser`` with observe() / step(action) / screenshot_png() / probe() and
``trajectory`` (TrajectoryWriter). Events go to ``emit(kind, **data)``.

Prompt rules (v2 training contract):
* the system prompt and user message come from tiny_eyes.v2_policy, unchanged;
* the accessibility tree is sent every turn; past turns keep only their text, not the tree;
* a screenshot is attached to exactly one model call: the one right after get_screenshot().
"""
from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from tiny_eyes.v2_demo.generate import split_thinking
from tiny_eyes.v2_policy import PROMPT_VERSION, SYSTEM, parse_reply, user_message

MAX_SCREENSHOTS = 4       # per episode; further requests are answered with text only
HISTORY_TURNS = 4         # past (user, assistant) pairs kept in the prompt
REPEAT_LIMIT = 3          # the same action this many times in a row ends the episode
OMITTED_TREE = "[accessibility tree omitted; see the current observation]"

Emit = Callable[..., None]


@dataclass(frozen=True)
class EpisodeConfig:
    url: str
    goal: str
    run_id: str
    model: str = ""
    max_steps: int = 12
    max_new_tokens: int = 256
    seed: int = 0

    def __post_init__(self):
        if urlsplit(self.url).scheme not in ("http", "https") or not urlsplit(self.url).hostname:
            raise ValueError("Enter an HTTP(S) URL")
        if not self.goal.strip() or len(self.goal) > 4000:
            raise ValueError("Enter a goal (up to 4000 characters)")
        if not 1 <= self.max_steps <= 50:
            raise ValueError("max_steps must be between 1 and 50")
        if not 1 <= self.max_new_tokens <= 2048:
            raise ValueError("max_new_tokens must be between 1 and 2048")


def _past_turn(goal: str, url: str, error: str | None, reply: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": user_message(goal, OMITTED_TREE, url, error)},
            {"role": "assistant", "content": reply}]


def _observed(obs) -> dict[str, Any]:
    return {"url": obs.url, "title": obs.title, "ax_lines": obs.ax_lines,
            "ax_chars": len(obs.tree)}


def run_episode(cfg: EpisodeConfig, generator, browser, *, emit: Emit,
                stop: threading.Event, trajectory) -> dict[str, Any]:
    started = time.perf_counter()
    summary: dict[str, Any] = {"outcome": None, "steps": 0, "actions": 0, "invalid": 0,
                               "screenshots": 0}
    obs = browser.observe()
    emit("observation", step=0, **_observed(obs))
    history: list[dict[str, Any]] = []
    pending_png: bytes | None = None
    prompt_error: str | None = None
    last_action, repeats = None, 0

    for step in range(1, cfg.max_steps + 1):
        if stop.is_set():
            summary["outcome"] = "stopped"
            break
        content: list[dict[str, Any]] = [
            {"type": "text", "text": user_message(cfg.goal, obs.tree, obs.url, prompt_error)}]
        if pending_png is not None:
            content.append({"type": "image", "png": pending_png})
            pending_png = None
        messages = [{"role": "system", "content": SYSTEM}, *history[-2 * HISTORY_TURNS:],
                    {"role": "user", "content": content}]
        emit("status", step=step, text="thinking…")
        began = time.perf_counter()
        raw = generator.generate(messages, max_new_tokens=cfg.max_new_tokens,
                                 seed=cfg.seed * 1000 + step)
        llm_s = time.perf_counter() - began
        thinking, reply = split_thinking(raw)
        action = parse_reply(reply, obs.tree)
        summary["steps"] = step
        if stop.is_set():
            summary["outcome"] = "stopped"
            break
        record: dict[str, Any] = {"type": "step", "step": step, **_observed(obs),
                                  "tree": obs.tree, "thinking": thinking, "reply": reply,
                                  "action": action, "prompt_error": prompt_error,
                                  "llm_s": round(llm_s, 3), "screenshot": None,
                                  "action_error": None}
        emit("decision", step=step, thinking=thinking, reply=reply, action=action,
             valid=action is not None, llm_s=llm_s, **_observed(obs))

        if action is None:
            summary["invalid"] += 1
            history.extend(_past_turn(cfg.goal, obs.url, prompt_error, reply))
            prompt_error = (f"reply {reply[:120]!r} is not one permitted call with a BID "
                            "from the current tree")
        elif action == "get_screenshot()":
            history.extend(_past_turn(cfg.goal, obs.url, prompt_error, reply))
            if summary["screenshots"] >= MAX_SCREENSHOTS:
                prompt_error = (f"screenshot limit ({MAX_SCREENSHOTS}) reached; "
                                "choose a page action")
            else:
                png = browser.screenshot_png()
                summary["screenshots"] += 1
                record["screenshot"] = trajectory.save_png(step, png)
                emit("screenshot", step=step, bytes=len(png),
                     image=base64.b64encode(png).decode())
                pending_png, prompt_error = png, None
        elif action == "done()":
            history.extend(_past_turn(cfg.goal, obs.url, prompt_error, reply))
            summary["outcome"] = "agent finished"
        else:
            repeats = repeats + 1 if action == last_action else 1
            last_action = action
            if repeats >= REPEAT_LIMIT:
                summary["outcome"] = f"stuck: {action} issued {REPEAT_LIMIT} times in a row"
                record["action_error"] = "not executed: repeat limit"
            else:
                before = obs.url
                obs = browser.step(action)
                summary["actions"] += 1
                record["action_error"] = obs.error or None
                history.extend(_past_turn(cfg.goal, before, prompt_error, reply))
                prompt_error = obs.error or None
                emit("observation", step=step, action=action, error=obs.error or None,
                     **_observed(obs))

        trajectory.write(record)
        emit("step", step=step, action=action, valid=action is not None,
             screenshot=record["screenshot"], action_error=record["action_error"])
        if summary["outcome"]:
            break
    else:
        summary["outcome"] = "step limit"

    probe = browser.probe()
    summary.update(final_url=probe["url"], final_title=probe["title"],
                   wob_reward=probe["wob_reward"],
                   seconds=round(time.perf_counter() - started, 3))
    trajectory.write({"type": "outcome", "run_id": cfg.run_id, **summary})
    emit("outcome", **summary)
    return summary


def run_free_url(cfg: EpisodeConfig, generator, *, emit: Emit, stop: threading.Event,
                 trajectory_root: str | Path, chromium_path: str | None = None) -> dict[str, Any]:
    """Open the page through BrowserGym, run the episode, always close the browser."""
    from tiny_eyes.v2_demo.browser import BrowserSession, find_chromium
    from tiny_eyes.v2_demo.trajectory import TrajectoryWriter

    trajectory = TrajectoryWriter(trajectory_root, cfg.run_id)
    trajectory.write({"type": "start", "run_id": cfg.run_id, "url": cfg.url, "goal": cfg.goal,
                      "model": cfg.model, "max_steps": cfg.max_steps,
                      "max_new_tokens": cfg.max_new_tokens, "seed": cfg.seed,
                      "prompt_version": PROMPT_VERSION})
    browser = BrowserSession(cfg.url, cfg.goal, chromium_path=chromium_path or find_chromium())
    try:
        return run_episode(cfg, generator, browser, emit=emit, stop=stop, trajectory=trajectory)
    finally:
        browser.close()
