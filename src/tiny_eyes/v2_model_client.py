"""Stdlib client for the v2 model server (tiny_eyes.v2_model_server), used by the drivers' --model-url.

Two adapters match the interfaces the drivers already call, so only the sampler construction changes:

* ``RemoteSampler(client)(messages, seed) -> (reply, generated_tokens, prompt_tokens)`` is the
  rollout_model.Sampler contract (temperature 0.8, top_p 0.95, 128 new tokens by default).
* ``RemoteGenerator(client).generate(messages, max_new_tokens=, seed=) -> str`` is the
  v2_demo / daytoday generator contract; ``temperature=0`` gives greedy decoding.

Messages keep the local shape: content is a str or a list of parts, where an image part is either
``{"type": "image", "image": <PIL.Image>}`` (miniwob_screen) or ``{"type": "image", "png": bytes}``
(v2_demo). Both are sent as base64 PNG data URIs. PIL is only imported when a PIL image is sent.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from tiny_eyes.v2_policy import CHAT_STOP_TOKENS, TOOLS, TOOLS_MODE

TOKEN_ENV = "TINY_EYES_MODEL_TOKEN"
# action segment after the thought. A native XML tool call is longer (a fill is ~60 tokens), so
# tools mode gets at least 128 even when configs/v2/pilot.env sets 48.
ACTION_TOKENS = max(int(os.environ.get("PILOT_ACTION_TOKENS", "48")), 128 if TOOLS_MODE else 0)
THINKING_ENV = "PILOT_ENABLE_THINKING"
# Offline KD: >0 asks vLLM for the top-K logprobs of every generated token (scripts/v2/sft_train.py --kd-alpha)
TEACHER_TOPK_ENV = "TINY_EYES_TEACHER_TOPK"


def _tid(token: str) -> int:
    return int(token.split(":", 1)[1])


def _topk_segment(choice: dict) -> list:
    """vLLM choice logprobs (token ids as "token_id:N") -> [[id, [[id, logprob], ...]], ...] per token."""
    return [[_tid(e["token"]), [[_tid(t["token"]), round(t["logprob"], 4)] for t in e["top_logprobs"]]]
            for e in (choice.get("logprobs") or {}).get("content") or []]


def _thinking_default() -> bool:
    return os.environ.get(THINKING_ENV, "false").lower() in {"1", "true", "yes"}


@dataclass
class Choice:
    text: str
    finish_reason: str
    generated_tokens: int
    thinking_tokens: int = 0
    forced_close: bool = False
    teacher_topk: list | None = None  # TINY_EYES_TEACHER_TOPK set: one _topk_segment per request


@dataclass
class ChatResult:
    choices: list[Choice]
    prompt_tokens: int


class ModelServerError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"model server HTTP {status}: {message}")
        self.status = status

    @property
    def context_overflow(self) -> bool:
        """vLLM's 400 for a prompt longer than the model's context: the episode, not the server, failed."""
        return self.status == 400 and "maximum context length" in str(self)


def _png_bytes(image: Any) -> bytes:
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    buffer = BytesIO()
    image.save(buffer, format="PNG")  # PIL image
    return buffer.getvalue()


def to_wire(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Local message shape -> OpenAI chat messages with data-URI image parts."""
    wire = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            wire.append({"role": message["role"], "content": content})
            continue
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image":
                raw = part["png"] if "png" in part else _png_bytes(part["image"])
                encoded = base64.b64encode(raw).decode()
                parts.append({"type": "image_url",
                              "image_url": {"url": f"data:image/png;base64,{encoded}"}})
            else:
                raise ValueError(f"unknown content part: {part['type']!r}")
        wire.append({"role": message["role"], "content": parts})
    return wire


class ModelClient:
    """One endpoint, one served model. Calls are synchronous; the server queues them."""

    def __init__(self, base_url: str, *, model: str | None = None, api_key: str | None = None,
                 timeout: float = 900.0, connect_retries: int = 3) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[: -len("/v1")]
        self.tools: list[dict] | None = None  # tools mode: send exactly these (tool_contract's list)
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.connect_retries = connect_retries
        self._vllm: bool | None = None

    def _request(self, method: str, path: str, body: dict | None = None,
                 timeout: float | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.base_url + path, data=data, headers=headers,
                                         method=method)
        for attempt in range(self.connect_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:300]
                if exc.code == 503 and attempt < self.connect_retries:
                    time.sleep(5 * (attempt + 1))  # queue full: back off, then retry
                    continue
                raise ModelServerError(exc.code, detail) from exc
            except (urllib.error.URLError, ConnectionError) as exc:
                # Refused or reset (tunnel blip, server restarting): retry; a timeout is not retried.
                if attempt < self.connect_retries and not isinstance(exc, TimeoutError):
                    time.sleep(5 * (attempt + 1))
                    continue
                raise
        raise AssertionError("unreachable")

    def health(self) -> dict:
        return self._request("GET", "/health", timeout=10)

    def models(self) -> list[str]:
        return [m["id"] for m in self._request("GET", "/v1/models", timeout=10)["data"]]

    def _is_vllm(self) -> bool:
        if self._vllm is None:
            # full timeout: the first call may wait for a cold start (e.g. a Modal container)
            data = self._request("GET", "/v1/models")["data"]
            self._vllm = any(m.get("owned_by") == "vllm" for m in data)
        return self._vllm

    def served_model(self) -> str:
        if self.model is None:
            self.model = self.models()[0]
        return self.model

    def chat(self, messages: list[dict[str, Any]], *, max_tokens: int | None = None,
             temperature: float = 0.8, top_p: float = 0.95, n: int = 1,
             seed: int | None = None, stop: list[str] | None = None,
             enable_thinking: bool | None = None) -> ChatResult:
        thinking = _thinking_default() if enable_thinking is None else enable_thinking
        if max_tokens is None:
            max_tokens = int(os.environ.get("PILOT_MAX_NEW_TOKENS",
                                           "512" if thinking else "128"))
        body: dict[str, Any] = {
            "model": self.served_model(), "messages": to_wire(messages), "stream": False,
            "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p, "n": n,
            "enable_thinking": thinking,
        }
        if seed is not None:
            body["seed"] = int(seed)
        if stop:
            body["stop"] = list(stop)
        if topk := int(os.environ.get(TEACHER_TOPK_ENV, "0")):
            body.update(logprobs=True, top_logprobs=topk, return_tokens_as_token_ids=True)
        if thinking and self._is_vllm():
            return self._chat_vllm_thinking(body)
        if TOOLS_MODE:  # only the vLLM thinking path sends the tool schemas
            raise RuntimeError("TINY_EYES_ACTION_FORMAT=tools needs thinking on and a vLLM server")
        data = self._request("POST", "/v1/chat/completions", body)
        # vLLM (OpenAI schema) has no per-choice generated_tokens: with one choice, usage is exact
        completion_fallback = int((data.get("usage") or {}).get("completion_tokens", 0)) \
            if len(data["choices"]) == 1 else 0
        choices = [Choice(text=c["message"]["content"] or "", finish_reason=c["finish_reason"],
                          generated_tokens=int(c["generated_tokens"]) if "generated_tokens" in c
                          else completion_fallback,
                          thinking_tokens=int(c.get("thinking_tokens", 0)),
                          forced_close=bool(c.get("forced_close", False)),
                          teacher_topk=[_topk_segment(c)] if topk else None)
                   for c in sorted(data["choices"], key=lambda c: c["index"])]
        return ChatResult(choices=choices, prompt_tokens=int(data["usage"]["prompt_tokens"]))


    def _chat_vllm_thinking(self, body: dict[str, Any]) -> ChatResult:
        """Budget forcing on plain vLLM, as in the training loop and our model server.

        vLLM ignores the top-level enable_thinking (it reads chat_template_kwargs) and has no
        thought budget, so: think up to max_tokens (stop at </think>), close the thought if the
        budget ran out, then continue the same assistant turn for at most ACTION_TOKENS.
        """
        if body["n"] != 1:
            raise ValueError("vLLM thinking needs n=1")
        stop = body.pop("stop", None)
        body.pop("enable_thinking")
        body.update(chat_template_kwargs={"enable_thinking": True}, skip_special_tokens=False)
        if TOOLS_MODE:  # rendered by the template; "none" keeps the raw <tool_call> in content
            system = str(body["messages"][0].get("content", ""))
            body.update(tool_choice="none", tools=self.tools if self.tools is not None else [
                t for t in TOOLS  # no screenshot tool when the prompt offers none
                if t["function"]["name"] not in {"get_screenshot", "click_xy"} or "get_screenshot" in system])
        think = self._request("POST", "/v1/chat/completions",
                              {**body, "stop": ["</think>"], "include_stop_str_in_output": True})
        text = think["choices"][0]["message"]["content"] or ""
        natural = "</think>" in text or think["choices"][0].get("stop_reason") == "</think>"
        thought = text.split("</think>", 1)[0].replace("<think>", "")
        for token in CHAT_STOP_TOKENS:  # an eos inside the thought would cut the action
            thought = thought.split(token, 1)[0]
        thought = thought.strip()
        think_tokens = int(think["usage"]["completion_tokens"])
        prefix = f"<think>\n{thought}\n</think>\n\n"
        act = self._request("POST", "/v1/chat/completions", {
            **body, "max_tokens": ACTION_TOKENS, "continue_final_message": True,
            "add_generation_prompt": False,
            "messages": body["messages"] + [{"role": "assistant", "content": prefix}],
            **({"stop": stop} if stop else {})})
        a = act["choices"][0]
        return ChatResult(choices=[Choice(
            text=prefix + (a["message"]["content"] or "").strip(), finish_reason=a["finish_reason"],
            generated_tokens=think_tokens + int(act["usage"]["completion_tokens"]),
            thinking_tokens=think_tokens - int(natural), forced_close=not natural,
            teacher_topk=[_topk_segment(think["choices"][0]), _topk_segment(a)]
            if body.get("logprobs") else None)],
            prompt_tokens=int(think["usage"]["prompt_tokens"]))


class RemoteSampler:
    """rollout_model.Sampler contract over the server: __call__(messages, seed) -> (reply, gen, prompt)."""

    def __init__(self, client: ModelClient, *, max_new_tokens: int | None = None,
                 temperature: float = 0.8, top_p: float = 0.95,
                 enable_thinking: bool | None = None) -> None:
        self.client = client
        self.max_new_tokens, self.temperature, self.top_p = max_new_tokens, temperature, top_p
        self.enable_thinking = enable_thinking
        self.last_thinking_tokens = 0
        self.last_forced_close = False

    def __call__(self, messages: list[dict[str, Any]], seed: int) -> tuple[str, int, int]:
        result = self.client.chat(messages, max_tokens=self.max_new_tokens,
                                  temperature=self.temperature, top_p=self.top_p, seed=seed,
                                  enable_thinking=self.enable_thinking)
        choice = result.choices[0]
        self.last_thinking_tokens = choice.thinking_tokens
        self.last_forced_close = choice.forced_close
        self.last_teacher_topk = choice.teacher_topk
        return choice.text.strip(), choice.generated_tokens, result.prompt_tokens


class RemoteGenerator:
    """v2_demo generator contract over the server: generate(messages, max_new_tokens=, seed=) -> str.

    The raw text keeps any <think>...</think> block, as the local HFGenerator does; the episode loop
    splits it with v2_demo.generate.split_thinking.
    """

    def __init__(self, client: ModelClient, *, temperature: float = 0.8, top_p: float = 0.95,
                 enable_thinking: bool | None = None) -> None:
        self.client = client
        self.temperature, self.top_p, self.enable_thinking = temperature, top_p, enable_thinking
        self.name = client.base_url
        self.last_thinking_tokens = 0
        self.last_forced_close = False

    def generate(self, messages: list[dict[str, Any]], *, max_new_tokens: int, seed: int) -> str:
        result = self.client.chat(messages, max_tokens=max_new_tokens,
                                  temperature=self.temperature, top_p=self.top_p, seed=seed,
                                  enable_thinking=self.enable_thinking)
        choice = result.choices[0]
        self.last_thinking_tokens = choice.thinking_tokens
        self.last_forced_close = choice.forced_close
        self.last_teacher_topk = choice.teacher_topk
        return choice.text


def api_key_from_env() -> str | None:
    """The server's bearer token, from TINY_EYES_MODEL_TOKEN (never a command-line argument)."""
    return os.environ.get(TOKEN_ENV) or None
