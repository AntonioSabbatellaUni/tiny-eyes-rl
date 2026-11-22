"""LLM policy over an OpenAI-compatible /completions endpoint with a thinking budget.

Budget forcing ("forced" mode, for backends without a native budget such as LM Studio):
  1. think up to `budget` tokens (stop at </think>)
  2. if cut by the budget, extend to the end of the current sentence (max +20%)
  3. close </think> ourselves, then generate one action line
"""
import json
import re
import time
import urllib.request
from dataclasses import dataclass

ACTION_NAMES = ("click_text", "click_xy", "click", "fill", "type", "press", "scroll", "zoom", "done")
_START = re.compile(r"\b(" + "|".join(ACTION_NAMES) + r")\(")


MAX_ACTIONS = 3


def extract_actions(text: str, max_n: int = MAX_ACTIONS) -> list[str]:
    """Up to `max_n` well-formed action calls, in order (e.g. 'fill(3, "Bob"); click(1)')."""
    out, pos = [], 0
    while len(out) < max_n:
        a = extract_action(text[pos:])
        if a is None:
            break
        out.append(a)
        pos += text[pos:].index(a) + len(a)
    return out


def extract_action(text: str) -> str | None:
    """First well-formed action call in `text` (quote-aware paren matching)."""
    m = _START.search(text)
    if not m:
        return None
    depth, quote, i = 0, None, m.end() - 1
    for j in range(i, len(text)):
        c = text[j]
        if quote:
            if c == "\\":
                continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[m.start():j + 1]
    return None


@dataclass
class Decision:
    actions: list[str]  # empty if the model produced no parsable action
    raw: str
    thinking: str
    think_tokens: int
    natural_finish: bool  # closed </think> on its own within the budget
    seconds: float


class LLMPolicy:
    def __init__(self, base_url: str, model: str, budget: int = 512, temperature: float = 0.6):
        self.url = base_url.rstrip("/") + "/completions"
        self.model, self.budget, self.temperature = model, budget, temperature

    def _complete(self, prompt: str, max_tokens: int, stop: list[str]) -> tuple[str, int, str]:
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "stop": stop,
                "temperature": self.temperature, "top_p": 0.95, "top_k": 20}
        req = urllib.request.Request(self.url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=300))
        ch = r["choices"][0]
        return ch["text"], r["usage"]["completion_tokens"], ch.get("finish_reason") or ""

    def act(self, prompt: str) -> Decision:
        t = time.time()
        thinking, n, natural = "", 0, True
        if self.budget > 0:
            thinking, n, reason = self._complete(prompt, self.budget, ["</think>"])
            natural = reason == "stop" and n < self.budget
            if not natural:  # cut cleanly at the end of the sentence
                tail, m, _ = self._complete(prompt + thinking, max(8, self.budget // 5),
                                            [". ", ".\n", "\n\n", "</think>"])
                thinking, n = thinking + tail + ("." if tail and not tail.endswith(".") else ""), n + m
        answer, _, _ = self._complete(prompt + thinking + "\n</think>\n\n", 48, ["<|im_end|>", "\n"])
        return Decision(extract_actions(answer), answer.strip(), thinking, n, natural, time.time() - t)
