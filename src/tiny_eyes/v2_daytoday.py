"""Day-to-day live-web benchmark (v2): manifest validation, automatic checkers, failure tags.

Pure logic (no browser, no model, no network) so the unit tests run in the tiny-eyes-env image.

* Answer tasks: the frozen v2 grammar has no answer action. The runner appends ANSWER_SUFFIX to
  the goal, and AnswerCapture wraps the generator: a reply ``send_msg_to_user('<answer>')`` is
  captured and handed to the unchanged episode loop as ``done()``.
* Navigation tasks: no answer; success is the episode's final URL matching the task pattern.
"""
from __future__ import annotations

import base64
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from tiny_eyes.v2_demo.generate import split_thinking
from tiny_eyes.v2_policy import CHAT_STOP_TOKENS

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifests" / "v2_daytoday_tasks.json"
ANSWER_SUFFIX = ("\nWhen you have the final answer, reply with exactly "
                 "send_msg_to_user('<answer>') and nothing else.")
KINDS = ("answer", "navigation")
SPLITS = ("dev", "test")
REQUIRED = ("id", "split", "site", "start_url", "goal", "kind", "answer_type", "check")
# Substrings of the final URL or title that mean the site served a bot/challenge/error page.
BLOCK_MARKERS = ("just a moment", "access denied", "attention required", "captcha",
                 "403 forbidden", "are you a robot", "verify you are human",
                 "client challenge", "unusual traffic", "/home-error/")


_FINAL_ANY = re.compile(r"\s*send_msg_to_user\((['\"])(.*)\1\)\s*")


def final_answer(reply: str) -> str | None:
    """Answer inside a send_msg_to_user line; single or double quotes (the model uses both)."""
    for line in reply.splitlines():
        m = _FINAL_ANY.fullmatch(line)
        if m:
            return m.group(2)
    return None


def load_manifest(path: str | Path = MANIFEST) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _localhost_http(url: str) -> bool:
    """http://localhost:PORT/... with no userinfo (self-hosted train sites)."""
    from urllib.parse import urlparse

    p = urlparse(url)
    try:
        return (p.scheme == "http" and p.hostname == "localhost" and p.port is not None
                and p.username is None and p.password is None)
    except ValueError:
        return False


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    """Return a list of problems; an empty list means the manifest is usable.

    A manifest with top-level ``"split": "train"`` (live train tasks) skips the frozen
    30 = 20 dev + 10 test counts and the >= 10 sites rule, must hold train tasks only, and may
    start on self-hosted http://localhost:PORT sites.
    """
    errors: list[str] = []
    tasks = manifest.get("tasks", [])
    train = manifest.get("split") == "train"
    ids = [t.get("id") for t in tasks]
    if len(set(ids)) != len(ids):
        errors.append("task ids are not unique")
    splits = [t.get("split") for t in tasks]
    if train:
        if not tasks or set(splits) != {"train"}:
            errors.append("train manifest must hold train tasks only")
    elif len(tasks) != 30:
        errors.append(f"expected 30 tasks, found {len(tasks)}")
    if not train and (splits.count("dev") != 20 or splits.count("test") != 10):
        errors.append(f"split must be 20 dev + 10 test, found {splits.count('dev')} dev, "
                      f"{splits.count('test')} test")
    sites = {t.get("site") for t in tasks}
    if not train and len(sites) < 10:
        errors.append(f"need at least 10 sites, found {len(sites)}")
    for task in tasks:
        tid = task.get("id", "?")
        missing = [k for k in REQUIRED if k not in task]
        if missing:
            errors.append(f"{tid}: missing {missing}")
            continue
        if task["split"] not in (("train",) if train else SPLITS):
            errors.append(f"{tid}: bad split {task['split']!r}")
        if task["kind"] not in KINDS:
            errors.append(f"{tid}: bad kind {task['kind']!r}")
        if not (task["start_url"].startswith("https://") or (train and _localhost_http(task["start_url"]))):
            errors.append(f"{tid}: start_url must be https (train: or http://localhost:PORT)")
        check = task["check"]
        if task["kind"] == "answer" and check.get("type") not in ("normalized", "regex"):
            errors.append(f"{tid}: answer check must be normalized or regex")
        if task["kind"] == "navigation" and check.get("type") != "url":
            errors.append(f"{tid}: navigation check must be url")
        if check.get("type") == "regex" or check.get("type") == "url":
            try:
                re.compile(check["pattern"])
            except (KeyError, re.error) as exc:
                errors.append(f"{tid}: bad pattern ({exc})")
        if check.get("type") == "normalized" and not check.get("expected"):
            errors.append(f"{tid}: normalized check needs expected")
    return errors


def tasks_for(manifest: dict[str, Any], split: str = "all") -> list[dict[str, Any]]:
    return [t for t in manifest["tasks"] if split == "all" or t["split"] == split]


def goal_text(task: dict[str, Any]) -> str:
    return task["goal"] + (ANSWER_SUFFIX if task["kind"] == "answer" else "")


def normalize(text: str | None) -> str:
    """Case, Unicode form, whitespace, surrounding quotes and one trailing period are ignored."""
    text = unicodedata.normalize("NFKC", text or "")
    text = " ".join(text.split()).strip().strip("\"'`“”‘’").strip()
    if text.endswith("."):
        text = text[:-1].rstrip()
    return text.casefold()


def answer_matches(check: dict[str, Any], answer: str | None) -> bool:
    if answer is None:
        return False
    if check["type"] == "normalized":
        return normalize(answer) == normalize(check["expected"])
    if check["type"] == "regex":
        return re.fullmatch(check["pattern"], normalize(answer), flags=re.IGNORECASE) is not None
    raise ValueError(f"not an answer check: {check['type']!r}")


def url_matches(check: dict[str, Any], final_url: str | None) -> bool:
    if check["type"] != "url":
        raise ValueError(f"not a url check: {check['type']!r}")
    return re.search(check["pattern"], final_url or "") is not None


def is_blocked(final_url: str | None, final_title: str | None) -> bool:
    text = f"{final_url or ''} {final_title or ''}".casefold()
    return any(marker in text for marker in BLOCK_MARKERS)


ANSWER_TOOL = {"type": "function", "function": {
    "name": "answer", "description": "Finish with the requested answer only.",
    "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                   "required": ["text"]}}}
_NATIVE_ANSWER = re.compile(
    r"<tool_call>\s*<function=answer>\s*<parameter=text>([^<>]{1,1000})"
    r"</parameter>\s*</function>\s*</tool_call>")


class AnswerCapture:
    """Generator wrapper: a send_msg_to_user('<answer>') reply becomes done() for the episode.

    ``inner.generate(messages, max_new_tokens=, seed=)`` is called unchanged for every other
    reply. ``inner`` may expose ``last_prompt_tokens`` / ``last_user_tokens`` (set per call).
    """

    def __init__(self, inner, *, enable_thinking: bool = False, answer_task: bool = False):
        self.answer_task = answer_task
        self.native = False
        self.inner = inner
        self.enable_thinking = enable_thinking
        self.answer: str | None = None
        self.replies: list[str] = []
        self.prompt_tokens: list[int] = []
        self.user_tokens: list[int] = []
        self.thinking_tokens: list[int] = []
        self.forced_close_decisions = 0
        self.messages: list[dict] = []  # the last prompt + the original last reply (an answer call stays)
        self.decisions: list[dict] = []  # per call: the exact prompt sent and the original reply

    @property
    def temperature(self):  # resample harness mode reads and sets the inner sampling temperature
        return self.inner.temperature

    @temperature.setter
    def temperature(self, value):
        self.inner.temperature = value

    @property
    def tools(self):
        return getattr(getattr(self.inner, "client", self.inner), "tools", None)

    @tools.setter
    def tools(self, schemas):
        self.native = True
        # RemoteGenerator passes its ModelClient the request. Local rendering uses inner.tools.
        target = getattr(self.inner, "client", self.inner)
        target.tools = [*schemas, ANSWER_TOOL] if self.answer_task else schemas

    def generate(self, messages, *, max_new_tokens: int, seed: int) -> str:
        raw = self.inner.generate(messages, max_new_tokens=max_new_tokens, seed=seed)
        thought_tokens = int(getattr(self.inner, "last_thinking_tokens", 0))
        forced_close = bool(getattr(self.inner, "last_forced_close", False))
        self.thinking_tokens.append(thought_tokens)
        self.forced_close_decisions += int(forced_close)
        self.last_thinking_tokens = thought_tokens
        self.last_forced_close = forced_close
        if hasattr(self.inner, "last_prompt_tokens"):
            self.prompt_tokens.append(self.inner.last_prompt_tokens)
            self.user_tokens.append(self.inner.last_user_tokens)
        _, reply = split_thinking(raw, self.enable_thinking)
        self.replies.append(reply[:400])
        full = raw
        for token in CHAT_STOP_TOKENS:  # as the episode's history
            full = full.split(token, 1)[0]
        self.messages = [*messages, {"role": "assistant", "content": full.strip()}]
        self.decisions.append({"messages": list(messages), "reply": full.strip(), "forced_close": forced_close})
        if self.native:
            match = _NATIVE_ANSWER.fullmatch(reply) if self.answer_task else None
            if match and match[1].strip():
                self.answer = match[1].strip()
                return raw[:raw.rindex(reply)] + "<tool_call><function=done></function></tool_call>"
            return raw
        answer = final_answer(reply)
        if answer is not None:
            self.answer = answer
            return "done()"
        return raw


def chat_record(messages: list[dict]) -> list[dict]:
    """Episode messages -> JSON-safe messages: image parts carry png_b64, as in WebShop/MiniWoB records."""
    return [{**m, "content": m["content"] if isinstance(m["content"], str) else [
        {"type": "image", "png_b64": base64.b64encode(p["png"]).decode()} if p["type"] == "image" else p
        for p in m["content"]]} for m in messages]


def judge(task: dict[str, Any], *, answer: str | None, final_url: str | None,
          final_title: str | None, outcome: str | None, invalid: int, action_errors: int,
          urls_seen: list[str] | None = None) -> dict[str, Any]:
    """Success flag, one primary failure tag, secondary tags and a visited-target flag."""
    done = outcome == "agent finished"
    if task["kind"] == "answer":
        success = answer_matches(task["check"], answer)
    else:
        success = url_matches(task["check"], final_url)
    if success:
        tag = "ok"
    elif is_blocked(final_url, final_title):
        tag = "site-blocked"
    elif (outcome or "").startswith("stuck"):
        tag = "stuck-repeat"
    elif outcome == "stopped":
        tag = "stopped"
    elif task["kind"] == "answer":
        if answer is not None:
            tag = "wrong-answer"
        elif done:
            tag = "done-without-answer"
        else:
            tag = "step-limit"
    else:
        tag = "premature-done" if done else "step-limit-wrong-page"
    secondary = []
    if invalid >= 3:
        secondary.append("invalid-replies")
    if action_errors >= 3:
        secondary.append("action-errors")
    visited_target = task["kind"] == "navigation" and not success and any(
        url_matches(task["check"], url) for url in (urls_seen or []))
    return {"success": success, "tag": tag, "secondary": secondary,
            "visited_target": visited_target, "done": done}
