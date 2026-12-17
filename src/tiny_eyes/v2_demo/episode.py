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
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from tiny_eyes.v2_demo.generate import split_thinking
from tiny_eyes.v2_model_client import ModelServerError
from tiny_eyes.v2_obs import cap_history, page_history
from tiny_eyes.v2_policy import (BID_ERROR, CHAT_STOP_TOKENS, PROMPT_VERSION,
                                 SCREENSHOT_BUDGET_ERROR, TOOLS_MODE, parse_observation_call,
                                 parse_reply, recovery_hint, tool_call_to_action, tool_reject_reason,
                                 user_message)
from tiny_eyes.v2_prompt_variants import system_prompt, tool_contract

MAX_SCREENSHOTS = 4       # per episode, initial one included; further requests get text only
SCREENSHOT_POLICIES = ("on_demand", "initial+on_demand")
HISTORY_TURNS = 4         # past (user, assistant) pairs kept in the prompt
REPEAT_LIMIT = 3          # the same action this many times in a row ends the episode
HISTORY_CHAR_BUDGET = 16_000  # tools mode: above this, older observations become one-line summaries.
# 16k chars of history + a ~12k-char new page + system/tools + one image + the reply stays under vLLM's 16384 tokens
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
    screenshot_policy: str = "initial+on_demand"
    enable_thinking: bool = False
    stop_on_noop_repeat: bool = False  # demo only: repeating a click that changed nothing on the page ends the episode

    def __post_init__(self):
        if self.screenshot_policy not in SCREENSHOT_POLICIES:
            raise ValueError(f"screenshot_policy must be one of {SCREENSHOT_POLICIES}")
        if urlsplit(self.url).scheme not in ("http", "https") or not urlsplit(self.url).hostname:
            raise ValueError("Enter an HTTP(S) URL")
        if not self.goal.strip() or len(self.goal) > 4000:
            raise ValueError("Enter a goal (up to 4000 characters)")
        if not 1 <= self.max_steps <= 50:
            raise ValueError("max_steps must be between 1 and 50")
        if not 1 <= self.max_new_tokens <= 2048:
            raise ValueError("max_new_tokens must be between 1 and 2048")


def _past_turn(goal: str, url: str, error: str | None, reply: str) -> list[dict[str, Any]]:
    if TOOLS_MODE:  # the raw reply is already in history; feedback goes in the next tool turn
        return []
    return [{"role": "user", "content": user_message(goal, OMITTED_TREE, url, error)},
            {"role": "assistant", "content": reply}]


def _observed(obs) -> dict[str, Any]:
    return {"url": obs.url, "title": obs.title, "ax_lines": obs.ax_lines,
            "ax_chars": len(obs.tree)}


def _props(line: str) -> str:
    """A tree line without its quoted name/value, so only properties like `focused` remain."""
    return re.sub(r"'[^']*'|\"[^\"]*\"", "", line)


def _progress_cue(action: str, before: str, previous_tree: str, obs) -> str | None:
    """progress harness: feedback for a click that worked but moved nothing, from the shown tree only."""
    bid = re.fullmatch(r"click\('([\w-]+)'\)", action)
    pattern = rf"(?m)^[ \t]*\[{re.escape(bid.group(1))}\][ \t]*([\w-]+)([^\n]*)" if bid else None
    shown = re.findall(pattern, previous_tree) if bid else []
    after = re.findall(pattern, obs.tree) if bid else []
    if len(shown) != 1 or len(after) > 1:  # ambiguous or unknown target: no cue
        return None
    role, label = shown[0]
    if role in ("searchbox", "textbox") and not re.search(r"\bdisabled\b", _props(label)) and (
            obs.focused == bid.group(1) or (after and re.search(r"\bfocused\b", _props(after[0][1])))):
        return "The search field is focused. If you need to enter text, use fill."
    url = re.search(r"\burl='([^']*)'", label)
    unfocused = [re.sub(r",[ \t]*focused\b", "", tree) for tree in (previous_tree, obs.tree)]
    if role == "link" and url and url.group(1) == before == obs.url and unfocused[0] == unfocused[1]:
        return "This link points here. Check whether the goal is met. Otherwise try find_text or a different control."
    return None


def _png_size(png: bytes) -> tuple[int, int]:
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")  # PNG IHDR


def run_episode(cfg: EpisodeConfig, generator, browser, *, emit: Emit,
                stop: threading.Event, trajectory) -> dict[str, Any]:
    started = time.perf_counter()
    summary: dict[str, Any] = {"outcome": None, "steps": 0, "actions": 0, "invalid": 0,
                               "screenshots": 0, "thinking_token_counts": [],
                               "forced_close_decisions": 0}
    mode = os.getenv("TINY_EYES_RELIABILITY", "legacy")
    if mode not in {"legacy", "recovery", "history", "progress", "resample"} or (mode != "legacy" and not TOOLS_MODE):
        raise ValueError("Use legacy or select tools mode for recovery/history/progress/resample")
    recovery = mode != "legacy"
    summary.update(harness=mode, blocked_repeats=0, action_errors=0, lookups=0)
    if mode == "resample":
        if not hasattr(generator, "temperature"):  # the local HF generator has fixed sampling
            raise ValueError("resample needs a generator with a settable temperature (remote model server)")
        summary.update(resampled=0, resample_changed=0)
    page_start = 0
    new_page = False
    attempts = []
    uncertain = set()
    obs = browser.observe()
    shot = None  # (w, h) of the screenshot the model saw of the current page: click_xy bounds
    emit("observation", step=0, **_observed(obs))
    system = system_prompt(cfg.screenshot_policy)
    # TINY_EYES_ACTION_FORMAT=tools: the training/eval contract. The full history is kept (raw
    # <tool_call> replies; each action's feedback + the next observation in one "tool" turn).
    feedback: Any = None
    tool_context: list[str] = []  # read_element/find_text results since the last observation
    if TOOLS_MODE:
        system, generator.tools = tool_contract("miniwob", cfg.screenshot_policy)
    history: list[dict[str, Any]] = []
    pending_png: bytes | None = None
    pending_initial = False
    prompt_error: str | None = None
    last_action, repeats = None, 0
    noop = False  # the last executed action left URL and title unchanged
    if cfg.screenshot_policy == "initial+on_demand":
        pending_png = browser.screenshot_png()
        shot = _png_size(pending_png)
        pending_initial = True
        summary["screenshots"] += 1
        path = trajectory.save_png(0, pending_png)
        trajectory.write({"type": "initial_screenshot", "step": 0, "screenshot": path})
        emit("screenshot", step=0, initial=True, bytes=len(pending_png),
             image=base64.b64encode(pending_png).decode())

    for step in range(1, cfg.max_steps + 1):
        if stop.is_set():
            summary["outcome"] = "stopped"
            break
        text = {"type": "text", "text": user_message(cfg.goal, obs.tree, obs.url, prompt_error)}
        content: list[dict[str, Any]] = [text]
        if pending_png is not None:  # training order: the initial image comes before the text
            image = {"type": "image", "png": pending_png}
            content = [image, text] if pending_initial else [text, image]
            pending_png, pending_initial = None, False
        if TOOLS_MODE:
            if not history:
                history.append({"role": "user", "content": content})
            elif feedback is not None:  # as training: feedback, any image, then the observation
                if new_page:
                    page_start = len(history)
                images = [part for part in content if part["type"] == "image"]
                if mode == "history" and not new_page and not images:
                    detail = f" {prompt_error}" if prompt_error and prompt_error != feedback else ""
                    history.append({"role": "tool", "content": feedback + detail})
                else:
                    history.append({"role": "tool", "content": [
                        {"type": "text", "text": feedback}, *images, text] if images
                        else f"{feedback}\n\n{text['text']}"})
            new_page = False
            feedback = None
            # Full history as in training (MiniWoB fits); long real pages would overflow
            # max_model_len, so then keep only the newest observation in full.
            if mode == "history":
                shown = page_history(history, page_start, HISTORY_CHAR_BUDGET)
            else:
                size = sum(len(str(m["content"])) for m in history)
                shown = history if size <= HISTORY_CHAR_BUDGET else cap_history(history, "latest")
            messages = [{"role": "system", "content": system}, *shown]
        else:
            messages = [{"role": "system", "content": system}, *history[-2 * HISTORY_TURNS:],
                        {"role": "user", "content": content}]
        if step == 1 and hasattr(generator, "wait_ready"):  # remote endpoint may be cold
            where = " on Modal" if "modal.run" in generator.base_url else ""
            generator.wait_ready(lambda elapsed, attempt, error: emit(
                "status", step=step, text=f"Waiting for vLLM to start{where} (cold start) · "
                f"{elapsed:.0f} s elapsed · {generator.model} at {generator.base_url} · "
                f"probe {attempt}: {error}" + (" (see GPU light / Modal logs)" if where else "")), stop=stop)
            if stop.is_set():  # Stop pressed while waiting: never send the completion request
                summary["outcome"] = "stopped"
                break
        emit("status", step=step, text="thinking…")
        began = time.perf_counter()
        try:
            raw = generator.generate(messages, max_new_tokens=cfg.max_new_tokens,
                                     seed=cfg.seed * 1000 + step)
        except ModelServerError as exc:
            if exc.status != 400 or "maximum context length" not in str(exc):
                raise
            summary["outcome"] = "prompt too long for the model's context window"
            break
        llm_s = time.perf_counter() - began
        thinking, reply = split_thinking(raw, cfg.enable_thinking)
        thinking_tokens = int(getattr(generator, "last_thinking_tokens", 0))
        forced_close = bool(getattr(generator, "last_forced_close", False))
        summary["thinking_token_counts"].append(thinking_tokens)
        summary["forced_close_decisions"] += int(forced_close)
        if TOOLS_MODE:  # as training: the whole generation (thought + call) once per decision
            tool_tree = "\n".join([obs.tree, *tool_context])  # BIDs found by find_text count
            action = tool_call_to_action(reply)
            action = parse_reply(action, tool_tree, shot) if action else None
            if mode == "resample" and action is not None and action == last_action:
                # would be the 2nd identical action in a row: sample the same prompt for another one
                summary["resampled"] += 1
                temperature = generator.temperature
                generator.temperature = 0.8
                try:
                    for k in range(1, 4):
                        alt_raw = generator.generate(messages, max_new_tokens=cfg.max_new_tokens,
                                                     seed=(cfg.seed * 1000 + step) * 10 + k)
                        alt_thinking, alt_reply = split_thinking(alt_raw, cfg.enable_thinking)
                        alt = tool_call_to_action(alt_reply)
                        alt = parse_reply(alt, tool_tree, shot) if alt else None
                        if alt is not None and alt != action:
                            summary["resample_changed"] += 1
                            raw, thinking, reply, action = alt_raw, alt_thinking, alt_reply, alt
                            break
                finally:
                    generator.temperature = temperature
            full = raw
            for token in CHAT_STOP_TOKENS:
                full = full.split(token, 1)[0]
            history.append({"role": "assistant", "content": full.strip()})
        else:
            action = parse_reply(reply, obs.tree)
        summary["steps"] = step
        if stop.is_set():
            summary["outcome"] = "stopped"
            break
        record: dict[str, Any] = {"type": "step", "step": step, **_observed(obs),
                                  "tree": obs.tree, "thinking": thinking, "reply": reply,
                                  "thinking_tokens": thinking_tokens,
                                  "forced_close": forced_close,
                                  "action": action, "prompt_error": prompt_error,
                                  "llm_s": round(llm_s, 3), "screenshot": None,
                                  "action_error": None}
        emit("decision", step=step, thinking=thinking, reply=reply, action=action,
             thinking_tokens=thinking_tokens, forced_close=forced_close,
             valid=action is not None, llm_s=llm_s, **_observed(obs))

        blocked = False
        if recovery and action != "done()":
            key = (action is None, action or tool_call_to_action(reply) or reply.strip())
            check = (not action or parse_observation_call(action) is not None
                     or action == "get_screenshot()" or (obs.url, action) in uncertain)
            if check:
                attempts = [*attempts[-3:], key]
            cycle = len(attempts) == 4 and attempts[:2] == attempts[2:]
            if (obs.url, action) in uncertain or (check and attempts.count(key) >= 2):
                blocked = True
                summary["blocked_repeats"] += 1
                summary["invalid"] += 1
                feedback = prompt_error = ("No new result. Inspect the current controls or change the "
                                           "query or offset. Do not repeat the previous action.")
                record["blocked"] = True
                emit("blocked", step=step, action=action, reason=feedback)
                if cycle or attempts.count(key) >= REPEAT_LIMIT:
                    summary["outcome"] = "stuck: repeated attempts without progress"
        if blocked:
            pass
        elif action is None:
            summary["invalid"] += 1
            history.extend(_past_turn(cfg.goal, obs.url, prompt_error, reply))
            if TOOLS_MODE:  # as training: generic tool feedback, the reason in the observation
                feedback, prompt_error = BID_ERROR, tool_reject_reason(reply, tool_tree, shot)
                if recovery:
                    prompt_error = recovery_hint(reply, obs.tree, obs.focused, prompt_error)
            else:
                prompt_error = (f"reply {reply[:120]!r} is not one permitted call with a BID "
                                "from the current tree")
        elif TOOLS_MODE and (call := parse_observation_call(action)) is not None:
            # read_element / find_text: no page change; the result is its own tool turn
            summary["lookups"] += 1
            result = obs.index.run_tool(call)
            tool_context.append(result)
            history.append({"role": "tool", "content": result})
            record["tool_result"] = result
            emit("observation", step=step, action=action, error=None, tool_result=result,
                 **_observed(obs))
        elif action == "get_screenshot()":
            history.extend(_past_turn(cfg.goal, obs.url, prompt_error, reply))
            if TOOLS_MODE and summary["screenshots"] >= MAX_SCREENSHOTS:  # as training
                summary["invalid"] += 1
                feedback = prompt_error = SCREENSHOT_BUDGET_ERROR
            elif summary["screenshots"] >= MAX_SCREENSHOTS:
                prompt_error = (f"screenshot limit ({MAX_SCREENSHOTS}) reached; "
                                "choose a page action")
            else:
                png = browser.screenshot_png()
                summary["screenshots"] += 1
                tool_context = []
                record["screenshot"] = trajectory.save_png(step, png)
                emit("screenshot", step=step, bytes=len(png),
                     image=base64.b64encode(png).decode())
                new_page = True
                pending_png, prompt_error = png, None
                shot = _png_size(png)
                feedback = "Requested screenshot."
        elif action == "done()":
            history.extend(_past_turn(cfg.goal, obs.url, prompt_error, reply))
            summary["outcome"] = "agent finished"
        else:
            repeats = repeats + 1 if action == last_action else 1
            last_action = action
            if cfg.stop_on_noop_repeat and repeats > 1 and noop and action.startswith("click("):
                summary["outcome"] = f"stuck: {action} changed nothing; your turn"
                record["action_error"] = "not executed: no change after the identical click"
            elif repeats >= REPEAT_LIMIT:
                summary["outcome"] = f"stuck: {action} issued {REPEAT_LIMIT} times in a row"
                record["action_error"] = "not executed: repeat limit"
            else:
                new_page = True
                before, previous_tree, focus = obs.url, obs.tree, obs.focused
                state = (obs.url, obs.title, obs.tree, obs.focused)
                obs = browser.step(action)
                noop = (obs.url, obs.title, obs.tree, obs.focused) == state  # a "Next" that only redraws is progress
                error = obs.error
                if error:
                    summary["action_errors"] += 1
                timeout = recovery and "timeout" in (error or "").lower()
                if timeout:
                    uncertain.add((before, action))
                    if before == obs.url:
                        obs = browser.refresh()
                if recovery:
                    attempts.clear()
                    if before != obs.url or previous_tree != obs.tree or focus != obs.focused:
                        last_action, repeats = None, 0
                shot = None
                summary["actions"] += 1
                record["action_error"] = error or None
                history.extend(_past_turn(cfg.goal, before, prompt_error, reply))
                prompt_error = obs.error or None
                if TOOLS_MODE:  # as training: generic wording; the step log keeps the real error
                    prompt_error = "unsafe_or_invalid" if obs.error else None
                    feedback = BID_ERROR if obs.error else "Action executed."
                    if mode == "progress" and not error:  # error and timeout feedback keep precedence
                        feedback = _progress_cue(action, before, previous_tree, obs) or feedback
                    if recovery and error and not timeout:
                        feedback = "Browser action failed. Check the current target and state."
                        prompt_error = "Action unavailable"
                    if timeout:
                        prompt_error = None
                        feedback = ("Address changed after timeout. Inspect the destination before proceeding."
                                    if before != obs.url else
                                    "Outcome unknown after timeout. Check the current state. Do not resubmit.")
                        record["timeout_state"] = "navigated" if before != obs.url else "unknown"
                    tool_context = []
                emit("observation", step=step, action=action, error=error or None,
                     **_observed(obs))
                emit("view", step=step,  # viewer-only thumbnail; the model does not get it
                     image=base64.b64encode(browser.view_jpeg()).decode())

        trajectory.write(record)
        emit("step", step=step, action=action, valid=action is not None,
             screenshot=record["screenshot"], action_error=record["action_error"])
        if summary["outcome"]:
            break
    else:
        summary["outcome"] = "step limit"

    probe = browser.probe()
    summary.update(final_url=probe["url"], final_title=probe["title"],
                   thinking_tokens=sum(summary["thinking_token_counts"]),
                   thinking_tokens_per_decision=(
                       sum(summary["thinking_token_counts"]) / len(summary["thinking_token_counts"])
                       if summary["thinking_token_counts"] else 0),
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
                      "prompt_version": PROMPT_VERSION, "harness": os.getenv("TINY_EYES_RELIABILITY", "legacy"),
                      "enable_thinking": cfg.enable_thinking})
    browser = BrowserSession(cfg.url, cfg.goal, chromium_path=chromium_path or find_chromium())
    try:
        return run_episode(cfg, generator, browser, emit=emit, stop=stop, trajectory=trajectory)
    finally:
        browser.close()
