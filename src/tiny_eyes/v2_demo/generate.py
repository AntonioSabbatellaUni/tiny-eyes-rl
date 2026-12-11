"""Inference backends for the v2 demo.

Two interchangeable backends behind one call, ``generate(messages, max_new_tokens, seed)``:

* ``HFGenerator`` loads a local Hugging Face checkpoint with transformers (MPS or CPU); used
  on the M5 for development.
* ``OpenAIGenerator`` talks to any OpenAI-compatible ``/v1/chat/completions`` endpoint, for
  example a llama.cpp or vLLM server.

Messages use one internal shape: ``{"role": str, "content": str | list[part]}`` where a part
is ``{"type": "text", "text": str}`` or ``{"type": "image", "png": bytes}``. Images are only
ever placed in a message by the episode loop, after the model asked for get_screenshot().
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.request
from typing import Any

from tiny_eyes.v2_model_client import ModelClient, RemoteGenerator
from tiny_eyes.v2_policy import CHAT_STOP_TOKENS, TOOLS_MODE

ACTION_TOKENS = 128 if TOOLS_MODE else 48  # a native <tool_call> is longer (as v2_model_client)


def split_thinking(text: str, enabled: bool = False) -> tuple[str, str]:
    """Return (thinking, reply), never treating an unfinished thought as an action."""
    for token in CHAT_STOP_TOKENS:
        text = text.split(token, 1)[0]
    if "</think>" in text:
        thinking, reply = text.split("</think>", 1)
        return thinking.replace("<think>", "").strip(), reply.strip()
    if enabled:
        return text.replace("<think>", "").strip(), ""
    return "", text.strip()


class HFGenerator:
    """Local transformers checkpoint. Imports torch lazily so tests need no ML stack."""

    sampling = {"do_sample": True, "temperature": 0.8, "top_p": 0.95}

    def __init__(self, model_dir: str, *, device: str = "auto", enable_thinking: bool = False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if device == "auto":
            device = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
        self.name, self.device, self.enable_thinking = str(model_dir), device, enable_thinking
        self.torch = torch
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=dtype, local_files_only=True).to(device).eval()
        self.tools: list[dict] | None = None  # tools mode: set by the episode (tool_contract)
        self.stop_ids = sorted({self.processor.tokenizer.convert_tokens_to_ids(t)
                                for t in CHAT_STOP_TOKENS})

    def generate(self, messages: list[dict[str, Any]], *, max_new_tokens: int, seed: int) -> str:
        from io import BytesIO

        from PIL import Image

        hf_messages = [_hf_message(m, Image, BytesIO) for m in messages]
        batch = self.processor.apply_chat_template(
            hf_messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=self.enable_thinking, tools=self.tools,
        ).to(self.model.device)
        self.torch.manual_seed(seed)
        if self.device == "mps":
            self.torch.mps.manual_seed(seed)
        self.last_prompt_tokens = int(batch.input_ids.shape[1])
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else "".join(p.get("text", "") for p in content)
        self.last_user_tokens = len(self.processor.tokenizer.encode(text, add_special_tokens=False))
        if self.enable_thinking:
            tokenizer = self.processor.tokenizer
            think_end = tokenizer.encode("</think>", add_special_tokens=False)
            newline = tokenizer.encode("\n\n", add_special_tokens=False)
            if len(think_end) != 1:
                raise RuntimeError("Qwen3.5 </think> must be a single token for budget forcing")
            with self.torch.inference_mode():
                thought_out = self.model.generate(
                    **batch, **self.sampling,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=sorted(set(self.stop_ids + think_end)))
            thought_ids = thought_out[0, batch.input_ids.shape[1]:].tolist()
            natural = thought_ids[-len(think_end):] == think_end
            if not natural and 0 < len(thought_ids) < max_new_tokens \
                    and thought_ids[-1] not in self.stop_ids:
                thought_ids += think_end  # some backends consume the matched stop token
                natural = True
            elif not natural:
                while thought_ids and thought_ids[-1] in self.stop_ids:
                    thought_ids.pop()
            self.last_thinking_tokens = max(
                0, len(thought_ids) - (len(think_end) if natural else 0))
            self.last_forced_close = not natural
            if self.last_forced_close:
                thought_ids += think_end
            continuation = self.torch.tensor(
                [thought_ids + newline], device=batch.input_ids.device,
                dtype=batch.input_ids.dtype)
            action_batch = dict(batch)
            action_batch["input_ids"] = self.torch.cat((batch.input_ids, continuation), dim=1)
            action_batch["attention_mask"] = self.torch.ones_like(action_batch["input_ids"])
            if "mm_token_type_ids" in batch:
                token_types = batch["mm_token_type_ids"]
                text_types = token_types.new_zeros(continuation.shape)
                action_batch["mm_token_type_ids"] = self.torch.cat((token_types, text_types), dim=1)
            with self.torch.inference_mode():
                action_out = self.model.generate(
                    **action_batch, **self.sampling,
                    max_new_tokens=ACTION_TOKENS, eos_token_id=self.stop_ids)
            action_ids = action_out[0, action_batch["input_ids"].shape[1]:].tolist()
            return self.processor.decode(thought_ids + newline + action_ids,
                                         skip_special_tokens=False)
        with self.torch.inference_mode():
            out = self.model.generate(**batch, **self.sampling,
                                      max_new_tokens=max_new_tokens, eos_token_id=self.stop_ids)
        self.last_thinking_tokens = 0
        self.last_forced_close = False
        # Keep special tokens: <think> tags and the stop token are needed by split_thinking.
        return self.processor.decode(out[0, batch.input_ids.shape[1]:], skip_special_tokens=False)


def _hf_message(message: dict[str, Any], image_cls, bytes_io) -> dict[str, Any]:
    content = message["content"]
    if isinstance(content, str):
        return {"role": message["role"], "content": content}
    parts = []
    for part in content:
        if part["type"] == "text":
            parts.append({"type": "text", "text": part["text"]})
        elif part["type"] == "image":
            image = image_cls.open(bytes_io(part["png"])).convert("RGB")
            parts.append({"type": "image", "image": image})
        else:
            raise ValueError(f"Unknown content part: {part['type']}")
    return {"role": message["role"], "content": parts}


class OpenAIGenerator:
    """OpenAI-compatible chat endpoint (llama.cpp server, vLLM, ...). stdlib HTTP only."""

    def __init__(self, base_url: str, model: str, *, enable_thinking: bool = False,
                 api_key: str | None = None, timeout: float = 600):
        self.name = base_url
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.enable_thinking = enable_thinking
        # The v2 model server (local or Modal) needs its bearer token; read it from the env.
        self.api_key = api_key or os.environ.get("TINY_EYES_MODEL_TOKEN")
        self.timeout = timeout
        self.remote: RemoteGenerator | None = None
        self.tools: list[dict] | None = None  # tools mode: set by the episode (tool_contract)

    def wait_ready(self, on_wait, *, stop=None, interval: float = 5, limit: float = 900) -> None:
        """Poll GET <base>/models until it answers 200, calling on_wait(elapsed_s, attempt, error)
        while it does not (cold start: Modal is booting the container and vLLM)."""
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        began, attempt = time.monotonic(), 0
        while not (stop and stop.is_set()):
            attempt += 1
            try:
                request = urllib.request.Request(self.base_url + "/models", headers=headers)
                left = max(1.0, limit - (time.monotonic() - began))
                with urllib.request.urlopen(request, timeout=min(30.0, left)):
                    return
            except Exception as exc:  # 503/404 while booting, connect refused, timeout
                error = getattr(exc, "code", None) or type(exc).__name__
            elapsed = time.monotonic() - began
            if elapsed > limit:
                return  # give up waiting; the generate call reports the real error
            on_wait(elapsed, attempt, error)
            stop.wait(interval) if stop else time.sleep(interval)  # Stop ends the wait at once

    def generate(self, messages: list[dict[str, Any]], *, max_new_tokens: int, seed: int) -> str:
        if self.enable_thinking or TOOLS_MODE:  # tools: ModelClient sends them (vLLM + thinking)
            # Thought budget = max_new_tokens, then </think> and a short action: the v2 model server
            # does it itself, plain vLLM needs ModelClient's two-call budget forcing.
            if self.remote is None:
                self.remote = RemoteGenerator(
                    ModelClient(self.base_url, model=self.model, api_key=self.api_key,
                                timeout=self.timeout), enable_thinking=self.enable_thinking)
            self.remote.client.tools = self.tools  # per run: the screenshot policy can change
            text = self.remote.generate(messages, max_new_tokens=max_new_tokens, seed=seed)
            self.last_thinking_tokens = self.remote.last_thinking_tokens
            self.last_forced_close = self.remote.last_forced_close
            return text
        body = {
            "model": self.model,
            "messages": [_openai_message(m) for m in messages],
            "max_tokens": max_new_tokens,
            "temperature": 0.8,
            "top_p": 0.95,
            "seed": seed,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.base_url + "/chat/completions",
                                         data=json.dumps(body).encode(), headers=headers,
                                         method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.load(response)
        return data["choices"][0]["message"].get("content") or ""


def _openai_message(message: dict[str, Any]) -> dict[str, Any]:
    content = message["content"]
    if isinstance(content, str):
        return {"role": message["role"], "content": content}
    parts = []
    for part in content:
        if part["type"] == "text":
            parts.append({"type": "text", "text": part["text"]})
        elif part["type"] == "image":
            encoded = base64.b64encode(part["png"]).decode()
            parts.append({"type": "image_url",
                          "image_url": {"url": f"data:image/png;base64,{encoded}"}})
        else:
            raise ValueError(f"Unknown content part: {part['type']}")
    return {"role": message["role"], "content": parts}
