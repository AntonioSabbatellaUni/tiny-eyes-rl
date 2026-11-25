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
import urllib.request
from typing import Any

from tiny_eyes.v2_policy import CHAT_STOP_TOKENS


def split_thinking(text: str) -> tuple[str, str]:
    """Return (thinking, reply) from raw model output, cutting at the chat stop tokens."""
    for token in CHAT_STOP_TOKENS:
        text = text.split(token, 1)[0]
    if "</think>" in text:
        thinking, reply = text.split("</think>", 1)
        return thinking.replace("<think>", "").strip(), reply.strip()
    return "", text.strip()


class HFGenerator:
    """Local transformers checkpoint. Imports torch lazily so tests need no ML stack."""

    def __init__(self, model_dir: str, *, device: str = "auto", enable_thinking: bool = False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.name, self.device, self.enable_thinking = str(model_dir), device, enable_thinking
        self.greedy = False
        self.torch = torch
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=dtype, local_files_only=True).to(device).eval()
        self.stop_ids = sorted({self.processor.tokenizer.convert_tokens_to_ids(t)
                                for t in CHAT_STOP_TOKENS})

    def generate(self, messages: list[dict[str, Any]], *, max_new_tokens: int, seed: int) -> str:
        from io import BytesIO

        from PIL import Image

        hf_messages = [_hf_message(m, Image, BytesIO) for m in messages]
        batch = self.processor.apply_chat_template(
            hf_messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=self.enable_thinking,
        ).to(self.model.device)
        self.torch.manual_seed(seed)
        if self.device == "mps":
            self.torch.mps.manual_seed(seed)
        with self.torch.inference_mode():
            out = self.model.generate(**batch, do_sample=not self.greedy, temperature=0.8, top_p=0.95,
                                      max_new_tokens=max_new_tokens, eos_token_id=self.stop_ids)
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
        self.api_key = api_key
        self.timeout = timeout
        self.greedy = False

    def generate(self, messages: list[dict[str, Any]], *, max_new_tokens: int, seed: int) -> str:
        body = {
            "model": self.model,
            "messages": [_openai_message(m) for m in messages],
            "max_tokens": max_new_tokens,
            "temperature": 0 if self.greedy else 0.8,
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
