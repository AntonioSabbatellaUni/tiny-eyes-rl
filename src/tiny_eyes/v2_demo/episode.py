"""One free-URL episode: v2 prompt, native BID actions, screenshots per screenshot_policy.

The loop is pure logic over three collaborators, so the unit tests can drive it with fakes:
``generator.generate(messages, max_new_tokens=, seed=) -> str``,
``browser`` with observe() / step(action) / screenshot_png() / probe() and
``trajectory`` (TrajectoryWriter). Events go to ``emit(kind, **data)``.

Prompt rules (v2 training contract):
* the system prompt and user message come from tiny_eyes.v2_policy, unchanged;
* the accessibility tree is sent every turn; past turns keep only their text, not the tree;
* screenshot_policy initial+on_demand (default, owner decision 24/11 evening): one screenshot
  is attached to the first model call, the initial observation; on_demand: a screenshot is
  attached to exactly one model call, the one right after get_screenshot().
  Every screenshot counts against MAX_SCREENSHOTS, the initial one included.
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
from tiny_eyes.v2_obs import history_summary
from tiny_eyes.v2_policy import PROMPT_VERSION, parse_observation_call, parse_reply, user_message
from tiny_eyes.v2_prompt_variants import system_prompt

MAX_SCREENSHOTS = 4       # per episode, initial one included; further requests get text only
SCREENSHOT_POLICIES = ("none", "on_demand", "initial+on_demand")
HISTORY_TURNS = 4         # past (user, assistant) pairs kept in the prompt
REPEAT_LIMIT = 3          # the same action this many times in a row ends the episode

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
    screenshot_policy: str = "initial+on_demand"
    task: str = ""

    def __post_init__(self):
        if self.screenshot_policy not in SCREENSHOT_POLICIES:
            raise ValueError(f"screenshot_policy must be one of {SCREENSHOT_POLICIES}")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be between 0 and 4294967295")
        if self.task:
            miniwob = self.task.startswith("browsergym/miniwob.") and self.task.split(".", 1)[1].replace("-", "").isalnum()
            webshop = self.task.startswith("webshop/goal") and self.task.removeprefix("webshop/goal").isdigit()
            if not (miniwob or webshop):
                raise ValueError("Enter a BrowserGym MiniWoB task id or webshop/goalN")
            if webshop and self.screenshot_policy != "none":
                raise ValueError("WebShop uses the AXTree-only screenshot policy")
        else:
            if urlsplit(self.url).scheme not in ("http", "https") or not urlsplit(self.url).hostname:
                raise ValueError("Enter an HTTP(S) URL")
            if not self.goal.strip() or len(self.goal) > 4000:
                raise ValueError("Enter a goal (up to 4000 characters)")
        if not 1 <= self.max_steps <= 50:
            raise ValueError("max_steps must be between 1 and 50")
        if not 1 <= self.max_new_tokens <= 2048:
            raise ValueError("max_new_tokens must be between 1 and 2048")


def _past_turn(goal: str, url: str, error: str | None, reply: str) -> list[dict[str, Any]]:
    """An earlier turn: the observation becomes one summary line (url + action), never the tree."""
    return [{"role": "user", "content": history_summary(url, "", reply.strip())},
            {"role": "assistant", "content": reply}]


def _observed(obs) -> dict[str, Any]:
    return {"url": obs.url, "title": obs.title, "ax_lines": obs.ax_lines,
            "ax_chars": len(obs.tree)}


def run_episode(cfg: EpisodeConfig, generator, browser, *, emit: Emit,
                stop: threading.Event, trajectory) -> dict[str, Any]:
    started = time.perf_counter()
    summary: dict[str, Any] = {"outcome": None, "steps": 0, "actions": 0, "invalid": 0,
                               "screenshots": 0}
    display_screenshot = getattr(browser, "display_screenshot", None)
    obs = browser.observe()
    goal = getattr(browser, "goal", cfg.goal)
    emit("observation", step=0, **_observed(obs))
    system = system_prompt(cfg.screenshot_policy)
    history: list[dict[str, Any]] = []
    pending_png: bytes | None = None
    pending_initial = False
    prompt_error: str | None = None
    last_action, repeats = None, 0
    if cfg.screenshot_policy == "initial+on_demand":
        pending_png = browser.screenshot_png()
        pending_initial = True
        summary["screenshots"] += 1
        path = trajectory.save_png(0, pending_png)
        trajectory.write({"type": "initial_screenshot", "step": 0, "screenshot": path})
        emit("screenshot", step=0, initial=True, bytes=len(pending_png),
             image=base64.b64encode(pending_png).decode())

    tool_outputs: list[str] = []  # read_element / find_text results for the current observation
    for step in range(1, cfg.max_steps + 1):
        if stop.is_set():
            summary["outcome"] = "stopped"
            break
        shown = user_message(goal, obs.tree, obs.url, prompt_error)
        if tool_outputs:
            shown += "Observation tool results:\n" + "\n".join(tool_outputs) + "\n"
        text = {"type": "text", "text": shown}
        content: list[dict[str, Any]] = [text]
        if pending_png is not None:  # training order: the initial image comes before the text
            image = {"type": "image", "png": pending_png}
            content = [image, text] if pending_initial else [text, image]
            pending_png, pending_initial = None, False
        messages = [{"role": "system", "content": system}, *history[-2 * HISTORY_TURNS:],
                    {"role": "user", "content": content}]
        emit("status", step=step, text="thinking…")
        began = time.perf_counter()
        raw = generator.generate(messages, max_new_tokens=cfg.max_new_tokens,
                                 seed=cfg.seed * 1000 + step)
        llm_s = time.perf_counter() - began
        thinking, reply = split_thinking(raw)
        action = parse_reply(reply, "\n".join([obs.tree, *tool_outputs]))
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

        executed, display = False, {}
        if action is not None and parse_observation_call(action) is not None:
            call = parse_observation_call(action)
            tool_outputs.append(obs.index.run_tool(call))  # no page change, no browser step
            history.extend(_past_turn(goal, obs.url, prompt_error, reply))
            prompt_error = None
        elif action is None:
            summary["invalid"] += 1
            history.extend(_past_turn(goal, obs.url, prompt_error, reply))
            prompt_error = (f"reply {reply[:120]!r} is not one permitted call with a BID "
                            "from the current tree")
        elif action == "get_screenshot()":
            history.extend(_past_turn(goal, obs.url, prompt_error, reply))
            if cfg.screenshot_policy == "none":
                prompt_error = "screenshots are unavailable for this task; choose a page action"
            elif summary["screenshots"] >= MAX_SCREENSHOTS:
                prompt_error = (f"screenshot limit ({MAX_SCREENSHOTS}) reached; "
                                "choose a page action")
            else:
                png = browser.screenshot_png()
                summary["screenshots"] += 1
                record["screenshot"] = trajectory.save_png(step, png)
                emit("screenshot", step=step, bytes=len(png),
                     image=base64.b64encode(png).decode())
                pending_png, prompt_error = png, None
                tool_outputs = []
        elif action == "done()":
            history.extend(_past_turn(goal, obs.url, prompt_error, reply))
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
                tool_outputs = []
                summary["actions"] += 1
                executed = True
                if display_screenshot:
                    try:
                        jpeg = display_screenshot()
                        display = {"image": base64.b64encode(jpeg).decode(), "mime": "image/jpeg"}
                    except Exception as exc:  # display failures must not interrupt the episode
                        display = {"image_error": str(exc)}
                record["action_error"] = obs.error or None
                history.extend(_past_turn(goal, before, prompt_error, reply))
                prompt_error = obs.error or None
                emit("observation", step=step, action=action, error=obs.error or None,
                     **_observed(obs))

        trajectory.write(record)
        emit("step", step=step, action=action, valid=action is not None,
             reply=reply, executed=executed, screenshot=record["screenshot"],
             action_error=record["action_error"], **display)
        if getattr(browser, "done", False):
            summary["outcome"] = getattr(browser, "terminal_outcome", "task complete")
            break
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
    from tiny_eyes.v2_demo.browser import (BrowserSession, MiniWoBSession,
                                           RemoteMiniWoBSession, RemoteWebShopSession,
                                           find_chromium)
    from tiny_eyes.v2_demo.trajectory import TrajectoryWriter

    trajectory = TrajectoryWriter(trajectory_root, cfg.run_id)
    trajectory.write({"type": "start", "run_id": cfg.run_id, "url": cfg.url, "goal": cfg.goal,
                      "task": cfg.task,
                      "model": cfg.model, "max_steps": cfg.max_steps,
                      "max_new_tokens": cfg.max_new_tokens, "seed": cfg.seed,
                      "prompt_version": PROMPT_VERSION})
    if cfg.task.startswith("webshop/"):
        browser = RemoteWebShopSession(cfg.task, cfg.seed)
    elif cfg.task:
        import os
        browser = (RemoteMiniWoBSession(cfg.task, cfg.seed)
                   if os.environ.get("TINY_EYES_V2_ENV_URL") else
                   MiniWoBSession(cfg.task, cfg.seed, chromium_path=chromium_path or find_chromium()))
    else:
        browser = BrowserSession(cfg.url, cfg.goal, seed=cfg.seed,
                                 chromium_path=chromium_path or find_chromium())
    try:
        return run_episode(cfg, generator, browser, emit=emit, stop=stop, trajectory=trajectory)
    finally:
        browser.close()
