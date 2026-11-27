"""OpenAI-compatible model server for the v2 pipeline: one process, one checkpoint, one device.

Run on the M5 (the only process that holds a model). Default engine: MLX (mlx-vlm, weights converted
from the checkpoint with mlx_vlm.convert, see docs/V2_MODEL_SERVER.md). ``--engine hf`` keeps the
transformers-on-MPS reference path:

    PYTHONPATH=src HF_HUB_OFFLINE=1 \\
      runs/v2-mlx/venv/bin/python -m tiny_eyes.v2_model_server --checkpoint runs/v2-smoke/hf

Endpoints: POST /v1/chat/completions, GET /v1/models, GET /health.

* Requests go through one FIFO queue served by a single worker thread, so the model never runs
  two generate calls at once. A request with n > 1 is one generate call with num_return_sequences=n:
  n samples of one prompt share one forward pass.
* Messages are OpenAI chat messages. Image parts are data URIs (``data:image/png;base64,...``),
  decoded here and passed to the processor exactly as the local HF path passes its PIL images.
* Decoding matches the local drivers: stop at the first <|im_end|>/<|endoftext|> token (and at any
  extra ``stop`` string), then decode with special tokens dropped. Thinking tags are not special
  tokens in this checkpoint, so ``<think>...</think>`` survives for split_thinking().
* Extension fields (not in the OpenAI schema): request ``seed`` (torch seed before sampling, so a
  seeded call reproduces a seeded local call), ``chat_template_kwargs.enable_thinking``, and per
  choice ``generated_tokens`` (counted like the local drivers: including the stop token).

The HF stack is imported lazily so the request parsing and the HTTP layer can be unit-tested
without torch (see tests/test_v2_model_server.py).
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hmac
import json
import os
import queue
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tiny_eyes.v2_policy import CHAT_STOP_TOKENS

DEFAULT_CHECKPOINT = "runs/v2-smoke/hf"
DEFAULT_PORT = 8100
MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_STOP_STRINGS = 4
MAX_N = 8
ACTION_TOKENS = 48
_DATA_URI = re.compile(r"^data:(image/(?:png|jpeg|webp));base64,([A-Za-z0-9+/=\s]+)$")


class RequestError(ValueError):
    """A request the server refuses; ``status`` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 400, code: str = "invalid_request") -> None:
        super().__init__(message)
        self.status, self.code = status, code


@dataclass
class ChatRequest:
    messages: list[dict[str, Any]]  # text parts {"type","text"}; image parts {"type","image_bytes"}
    max_tokens: int = 128
    temperature: float = 0.8
    top_p: float = 0.95
    n: int = 1
    stop: list[str] = field(default_factory=list)
    seed: int | None = None
    enable_thinking: bool = False


@dataclass
class Completion:
    text: str
    finish_reason: str
    generated_tokens: int
    prompt_tokens: int
    thinking_tokens: int = 0
    forced_close: bool = False


def default_served_name(checkpoint: str) -> str:
    """runs/v2-smoke/hf -> v2-smoke/hf; the last two path parts identify a checkpoint."""
    return "/".join(Path(checkpoint.rstrip("/")).parts[-2:])


def _number(body: dict, key: str, default, kind, low, high):
    value = body.get(key, default)
    if value is None:
        return default
    accepted = (int, float) if kind is float else (int,)
    if isinstance(value, bool) or not isinstance(value, accepted):
        raise RequestError(f"{key} must be a {kind.__name__}")
    if not low <= value <= high:
        raise RequestError(f"{key} must be between {low} and {high}")
    return value


def _parse_messages(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise RequestError("messages must be a non-empty list")
    messages = []
    for message in raw:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise RequestError("each message needs a string role")
        content = message.get("content")
        if isinstance(content, str):
            messages.append({"role": message["role"], "content": content})
            continue
        if not isinstance(content, list):
            raise RequestError("message content must be a string or a list of parts")
        parts = []
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text" and isinstance(part.get("text"), str):
                parts.append({"type": "text", "text": part["text"]})
            elif kind == "image_url" and isinstance(part.get("image_url"), dict):
                parts.append({"type": "image", "image_bytes": _decode_image(part["image_url"])})
            else:
                raise RequestError(f"unsupported content part: {kind!r}")
        messages.append({"role": message["role"], "content": parts})
    return messages


def _decode_image(image_url: dict) -> bytes:
    match = _DATA_URI.match(str(image_url.get("url", "")))
    if not match:
        raise RequestError("image_url must be a base64 data URI (image/png, image/jpeg, image/webp)")
    try:
        data = base64.b64decode(re.sub(r"\s", "", match.group(2)), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RequestError("image data is not valid base64") from exc
    if not data:
        raise RequestError("image data is empty")
    return data


def parse_chat_request(body: Any, *, max_tokens_cap: int) -> ChatRequest:
    """Validate an OpenAI-style chat body. Raises RequestError; never touches the model.

    The ``model`` field is not checked: one process serves one checkpoint, and callers (the demo's
    NAME=URL registry, for one) use their own label. /v1/models reports the served id.
    """
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    if body.get("stream"):
        raise RequestError("streaming is not supported by this server", code="unsupported")
    stop = body.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or len(stop) > MAX_STOP_STRINGS or not all(
            isinstance(s, str) and 0 < len(s) <= 64 for s in stop):
        raise RequestError(f"stop must be up to {MAX_STOP_STRINGS} strings of 1-64 characters")
    kwargs = body.get("chat_template_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise RequestError("chat_template_kwargs must be an object")
    env_thinking = os.environ.get("PILOT_ENABLE_THINKING", "false").lower() in {
        "1", "true", "yes"
    }
    thinking = body.get("enable_thinking", kwargs.get("enable_thinking", env_thinking))
    if not isinstance(thinking, bool):
        raise RequestError("enable_thinking must be a boolean")
    default_tokens = min(int(os.environ.get(
        "PILOT_MAX_NEW_TOKENS", "512" if thinking else "128")), max_tokens_cap)
    max_tokens = _number(body, "max_tokens", default_tokens, int, 1, max_tokens_cap)
    return ChatRequest(
        messages=_parse_messages(body.get("messages")),
        max_tokens=max_tokens,
        temperature=float(_number(body, "temperature", 0.8, float, 0.0, 2.0)),
        top_p=float(_number(body, "top_p", 0.95, float, 1e-6, 1.0)),
        n=_number(body, "n", 1, int, 1, MAX_N),
        stop=list(stop),
        seed=_number(body, "seed", None, int, 0, 2**63 - 1),
        enable_thinking=thinking,
    )


class HFEngine:
    """The one loaded checkpoint. Only the worker thread calls ``generate``."""

    def __init__(self, checkpoint: str, *, device: str = "auto") -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if device == "auto":
            device = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
        self.torch, self.device, self.checkpoint = torch, device, checkpoint
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            checkpoint, dtype=dtype, local_files_only=True).to(device).eval()
        self.tokenizer = self.processor.tokenizer
        self.stop_ids = {self.tokenizer.convert_tokens_to_ids(t) for t in CHAT_STOP_TOKENS}

    def generate(self, req: ChatRequest) -> list[Completion]:
        from io import BytesIO

        from PIL import Image

        messages = []
        for message in req.messages:
            content = message["content"]
            if isinstance(content, str):
                messages.append({"role": message["role"], "content": content})
                continue
            parts = []
            for part in content:
                if part["type"] == "text":
                    parts.append({"type": "text", "text": part["text"]})
                else:
                    image = Image.open(BytesIO(part["image_bytes"])).convert("RGB")
                    parts.append({"type": "image", "image": image})
            messages.append({"role": message["role"], "content": parts})
        batch = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=req.enable_thinking,
        ).to(self.model.device)
        prompt_tokens = int(batch.input_ids.shape[1])
        if req.enable_thinking:
            return [self._generate_thinking(batch, req, prompt_tokens,
                                            None if req.seed is None else req.seed + i)
                    for i in range(req.n)]
        if req.seed is not None:
            self._seed(req.seed)
        out = self._generate(batch, req.max_tokens, req, self.stop_ids, req.n)
        return [self._finish(row[prompt_tokens:].tolist(), req.stop, prompt_tokens) for row in out]

    def _seed(self, seed: int) -> None:
        self.torch.manual_seed(seed)
        if self.device == "mps":
            self.torch.mps.manual_seed(seed)

    def _generate(self, batch, max_tokens: int, req: ChatRequest, stop_ids, n: int = 1):
        gen = {"max_new_tokens": max_tokens, "eos_token_id": sorted(set(stop_ids)),
               "num_return_sequences": n}
        if req.temperature > 0:
            gen.update(do_sample=True, temperature=req.temperature, top_p=req.top_p)
        else:
            gen.update(do_sample=False)
        if req.stop:
            gen.update(stop_strings=req.stop, tokenizer=self.tokenizer)
        with self.torch.inference_mode():
            return self.model.generate(**batch, **gen)

    def _generate_thinking(self, batch, req: ChatRequest, prompt_tokens: int,
                           seed: int | None) -> Completion:
        think_end = self.tokenizer.encode("</think>", add_special_tokens=False)
        newline = self.tokenizer.encode("\n\n", add_special_tokens=False)
        if len(think_end) != 1:
            raise RuntimeError("Qwen3.5 </think> must be a single token for budget forcing")
        if seed is not None:
            self._seed(seed)
        thought_out = self._generate(batch, req.max_tokens, req,
                                     [*self.stop_ids, think_end[0]])[0]
        thought_ids = thought_out[prompt_tokens:].tolist()
        natural = thought_ids[-len(think_end):] == think_end
        if not natural and 0 < len(thought_ids) < req.max_tokens \
                and thought_ids[-1] not in self.stop_ids:
            thought_ids += think_end
            natural = True  # some backends consume the matched stop token
        elif not natural:
            while thought_ids and thought_ids[-1] in self.stop_ids:
                thought_ids.pop()
        thinking_tokens = max(0, len(thought_ids) - (len(think_end) if natural else 0))
        forced_close = not natural
        if forced_close:
            thought_ids += think_end
        extension = self.torch.tensor([thought_ids + newline], device=batch.input_ids.device,
                                      dtype=batch.input_ids.dtype)
        continued = dict(batch)
        continued["input_ids"] = self.torch.cat((batch.input_ids, extension), dim=1)
        continued["attention_mask"] = self.torch.ones_like(continued["input_ids"])
        if "mm_token_type_ids" in batch:  # image prompts: the thought tokens are text (type 0)
            token_types = batch["mm_token_type_ids"]
            continued["mm_token_type_ids"] = self.torch.cat(
                (token_types, token_types.new_zeros(extension.shape)), dim=1)
        action_out = self._generate(continued, ACTION_TOKENS, req, self.stop_ids)[0]
        action_ids = action_out[continued["input_ids"].shape[1]:].tolist()
        text = self.tokenizer.decode(thought_ids + newline + action_ids, skip_special_tokens=False)
        for stop in req.stop:
            text = text.split(stop, 1)[0]
        finish_reason = "stop" if action_ids and action_ids[-1] in self.stop_ids else "length"
        return Completion(text=text.strip(), finish_reason=finish_reason,
                          generated_tokens=len(thought_out[prompt_tokens:]) + len(action_ids),
                          prompt_tokens=prompt_tokens, thinking_tokens=thinking_tokens,
                          forced_close=forced_close)

    def _finish(self, ids: list[int], stop_strings: list[str], prompt_tokens: int) -> Completion:
        cut, finish, counted = len(ids), "length", len(ids)
        for index, token in enumerate(ids):
            if token in self.stop_ids:
                cut, finish, counted = index, "stop", index + 1
                break
        text = self.tokenizer.decode(ids[:cut], skip_special_tokens=True)
        for stop in stop_strings:
            at = text.find(stop)
            if at >= 0:
                text, finish = text[:at], "stop"
        return Completion(text=text.strip(), finish_reason=finish,
                          generated_tokens=counted, prompt_tokens=prompt_tokens)


def _template_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[bytes]]:
    """Wire messages -> mlx-vlm template messages (image parts become placeholders) and image bytes."""
    out, images = [], []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            out.append({"role": message["role"], "content": content})
            continue
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            else:
                parts.append({"type": "image"})
                images.append(part["image_bytes"])
        out.append({"role": message["role"], "content": parts})
    return out, images


def default_mlx_path(checkpoint: str) -> str:
    """Where the bf16 MLX conversion of a checkpoint lives: runs/v2-mlx/models/<last two parts>-bf16."""
    return f"runs/v2-mlx/models/{'-'.join(Path(checkpoint.rstrip('/')).parts[-2:])}-bf16"


class MLXEngine:
    """Apple MLX via mlx-vlm (runs/v2-mlx/venv). Same contract as HFEngine.

    Weights come from the converted directory (mlx_vlm.convert of the same checkpoint, bf16, no
    quantization). Prompt rendering and image preprocessing use the source checkpoint's processor
    files, which are the same files the HF engine uses. The converted directory's own processor
    metadata does not load in transformers, so it is not used.
    """

    device = "mlx"

    def __init__(self, checkpoint: str, *, mlx_path: str) -> None:
        import json

        import mlx.core as mx
        from mlx_vlm.utils import load_model
        from transformers import AutoProcessor

        from mlx_vlm.utils import load_processor

        self.mx = mx
        self.checkpoint, self.mlx_path = checkpoint, mlx_path
        # the processor exactly as mlx_vlm builds it (streaming detokenizer, stop criteria)
        tokenizer = AutoProcessor.from_pretrained(checkpoint, local_files_only=True).tokenizer
        self.stop_ids = sorted({tokenizer.convert_tokens_to_ids(t) for t in CHAT_STOP_TOKENS})
        self.processor = load_processor(Path(checkpoint), eos_token_ids=self.stop_ids)
        self.tokenizer = self.processor.tokenizer
        self.config = json.loads((Path(mlx_path) / "config.json").read_text())
        self.model = load_model(Path(mlx_path))

    def generate(self, req: ChatRequest) -> list[Completion]:
        from io import BytesIO

        from mlx_vlm.prompt_utils import apply_chat_template
        from PIL import Image

        template, raw_images = _template_messages(req.messages)
        prompt = apply_chat_template(self.processor, self.config, template,
                                     add_generation_prompt=True, num_images=len(raw_images),
                                     enable_thinking=req.enable_thinking)
        images = [Image.open(BytesIO(data)).convert("RGB") for data in raw_images]
        return [self._sample(prompt, images or None, req,
                             None if req.seed is None else req.seed + index)
                for index in range(req.n)]

    def _sample(self, prompt: str, images, req: ChatRequest, seed: int | None) -> Completion:

        if seed is not None:
            self.mx.random.seed(seed)
        if req.enable_thinking:
            think_end = self.tokenizer.encode("</think>", add_special_tokens=False)
            newline = self.tokenizer.encode("\n\n", add_special_tokens=False)
            if len(think_end) != 1:
                raise RuntimeError("Qwen3.5 </think> must be a single token for budget forcing")
            thought = self._stream(prompt, images, req, req.max_tokens,
                                   [*self.stop_ids, think_end[0]])
            thought_ids = list(thought.token_ids or [])
            natural = thought_ids[-len(think_end):] == think_end
            if not natural and 0 < len(thought_ids) < req.max_tokens \
                    and thought_ids[-1] not in self.stop_ids:
                thought_ids += think_end  # mlx-vlm may consume its matched stop token
                natural = True
            elif not natural:
                while thought_ids and thought_ids[-1] in self.stop_ids:
                    thought_ids.pop()
            thinking_tokens = max(0, len(thought_ids) - (len(think_end) if natural else 0))
            forced_close = not natural
            close_ids = thought_ids[-len(think_end):] if natural else think_end
            content_ids = thought_ids[:-len(think_end)] if natural else thought_ids
            thought_text = self.tokenizer.decode(content_ids, skip_special_tokens=False)
            close_text = self.tokenizer.decode(close_ids, skip_special_tokens=False)
            separator = self.tokenizer.decode(newline, skip_special_tokens=False)
            action = self._stream(prompt + thought_text + close_text + separator, images, req,
                                  ACTION_TOKENS, self.stop_ids)
            action_ids = list(action.token_ids or [])
            action_content = action_ids
            while action_content and action_content[-1] in self.stop_ids:
                action_content.pop()
            action_text = self.tokenizer.decode(action_content, skip_special_tokens=False)
            for stop in req.stop:
                action_text = action_text.split(stop, 1)[0]
            return Completion(text=f"{thought_text}{close_text}{separator}{action_text}".strip(),
                              finish_reason=action.finish_reason or "length",
                              generated_tokens=len(thought_ids) + len(action_ids),
                              prompt_tokens=thought.prompt_tokens,
                              thinking_tokens=thinking_tokens, forced_close=forced_close)

        result = self._stream(prompt, images, req, req.max_tokens, self.stop_ids)
        ids = list(result.token_ids or [])
        while ids and ids[-1] in self.stop_ids:
            ids.pop()
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        for stop in [*CHAT_STOP_TOKENS, *req.stop]:
            text = text.split(stop, 1)[0]
        return Completion(text=text.strip(), finish_reason=result.finish_reason or "length",
                          generated_tokens=result.generation_tokens,
                          prompt_tokens=result.prompt_tokens)

    def _stream(self, prompt: str, images, req: ChatRequest, max_tokens: int,
                eos_tokens: list[int]):
        from mlx_vlm import stream_generate

        kwargs: dict[str, Any] = {"max_tokens": max_tokens,
                                  "enable_thinking": req.enable_thinking,
                                  "temperature": req.temperature}
        if req.temperature > 0:
            kwargs["top_p"] = req.top_p
        last = None
        criteria = self.tokenizer.stopping_criteria
        previous = list(criteria.eos_token_ids)
        criteria.reset(eos_tokens)
        try:
            for result in stream_generate(self.model, self.processor, prompt, image=images, **kwargs):
                last = result
        finally:
            criteria.reset(previous)
        if last is None:
            raise RuntimeError("mlx-vlm returned no generation result")
        return last


class _Job:
    def __init__(self, req: ChatRequest) -> None:
        self.req = req
        self.done = threading.Event()
        self.cancelled = False
        self.result: list[Completion] | None = None
        self.error: BaseException | None = None


class Scheduler:
    """FIFO queue drained by one thread: requests are served strictly one at a time."""

    def __init__(self, engine, *, max_queue: int = 32) -> None:
        self.engine = engine
        self._queue: queue.Queue[_Job] = queue.Queue(maxsize=max_queue)
        self._thread = threading.Thread(target=self._loop, name="model-worker", daemon=True)
        self._thread.start()

    def depth(self) -> int:
        return self._queue.qsize()

    def submit(self, req: ChatRequest, timeout: float) -> list[Completion]:
        job = _Job(req)
        try:
            self._queue.put_nowait(job)
        except queue.Full as exc:
            raise RequestError("queue full, retry later", status=503, code="queue_full") from exc
        if not job.done.wait(timeout):
            job.cancelled = True  # skipped if still queued; a running call finishes and is dropped
            raise RequestError("generation timed out", status=504, code="timeout")
        if job.error is not None:
            raise RequestError(f"generation failed: {type(job.error).__name__}: {job.error}",
                               status=500, code="generation_failed")
        assert job.result is not None
        return job.result

    def _loop(self) -> None:
        while True:
            job = self._queue.get()
            if job.cancelled:
                continue
            try:
                job.result = self.engine.generate(job.req)
            except BaseException as exc:  # noqa: BLE001 - reported to the waiting request
                job.error = exc
            finally:
                job.done.set()


class ServerState:
    def __init__(self, engine, scheduler: Scheduler, *, served_name: str, token: str | None,
                 max_tokens_cap: int, request_timeout: float) -> None:
        self.engine, self.scheduler = engine, scheduler
        self.served_name, self.token = served_name, token
        self.max_tokens_cap, self.request_timeout = max_tokens_cap, request_timeout
        self.started = time.time()
        self.served = 0
        self.errors = 0
        self._lock = threading.Lock()

    def count(self, ok: bool) -> None:
        with self._lock:
            self.served += int(ok)
            self.errors += int(not ok)

    def authorized(self, header: str | None) -> bool:
        if not self.token:
            return True
        scheme, _, value = (header or "").partition(" ")
        return scheme == "Bearer" and hmac.compare_digest(value.strip(), self.token)


def make_handler(state: ServerState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "tiny-eyes-model/1"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # request lines only: no bodies, no prompts
            print(f"{time.strftime('%H:%M:%S')} {self.address_string()} {fmt % args}",
                  file=sys.stderr, flush=True)

        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status: int, message: str, code: str) -> None:
            # Some error paths answer before reading the body; closing keeps keep-alive sane.
            self.close_connection = True
            self._send(status, {"error": {"message": message, "type": code, "code": status}})

        def _auth_ok(self) -> bool:
            if state.authorized(self.headers.get("Authorization")):
                return True
            self._error(401, "missing or wrong bearer token", "unauthorized")
            return False

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": state.served_name,
                                 "device": getattr(state.engine, "device", "?"),
                                 "queue_depth": state.scheduler.depth(),
                                 "served": state.served, "errors": state.errors,
                                 "uptime_s": round(time.time() - state.started, 1)})
            elif self.path == "/v1/models":
                if self._auth_ok():
                    self._send(200, {"object": "list", "data": [
                        {"id": state.served_name, "object": "model", "owned_by": "tiny-eyes",
                         "max_tokens": state.max_tokens_cap}]})
            else:
                self._error(404, "not found", "not_found")

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                return self._error(404, "not found", "not_found")
            if not self._auth_ok():
                return None
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY_BYTES:
                    raise RequestError("body must be 1 byte to 32 MB")
                body = json.loads(self.rfile.read(length))
                req = parse_chat_request(body, max_tokens_cap=state.max_tokens_cap)
                completions = state.scheduler.submit(req, state.request_timeout)
            except RequestError as exc:
                state.count(False)
                return self._error(exc.status, str(exc), exc.code)
            except json.JSONDecodeError:
                state.count(False)
                return self._error(400, "body is not valid JSON", "invalid_json")
            state.count(True)
            usage_completion = sum(c.generated_tokens for c in completions)
            self._send(200, {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}", "object": "chat.completion",
                "created": int(time.time()), "model": state.served_name,
                "choices": [{"index": i, "message": {"role": "assistant", "content": c.text},
                             "finish_reason": c.finish_reason,
                             "generated_tokens": c.generated_tokens,
                             "thinking_tokens": c.thinking_tokens,
                             "forced_close": c.forced_close}
                            for i, c in enumerate(completions)],
                "usage": {"prompt_tokens": completions[0].prompt_tokens,
                          "completion_tokens": usage_completion,
                          "total_tokens": completions[0].prompt_tokens + usage_completion},
            })

    return Handler


def build_server(engine, *, host: str, port: int, served_name: str, token: str | None,
                 max_tokens_cap: int = 512, max_queue: int = 32,
                 request_timeout: float = 900.0) -> ThreadingHTTPServer:
    state = ServerState(engine, Scheduler(engine, max_queue=max_queue), served_name=served_name,
                        token=token, max_tokens_cap=max_tokens_cap,
                        request_timeout=request_timeout)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    server.daemon_threads = True
    server.state = state  # type: ignore[attr-defined]
    return server


def read_token(path: str | None) -> str | None:
    if not path:
        return None
    text = Path(path).read_text().strip()
    return text or None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                        help="local HF checkpoint directory (one per process; restart to switch)")
    parser.add_argument("--model-name", default=None,
                        help="id clients send and /v1/models reports (default: last two path parts)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--engine", choices=["mlx", "hf"], default="mlx",
                        help="mlx (default, mlx-vlm on the converted weights) or hf (transformers "
                             "on MPS/CPU, the slower reference path)")
    parser.add_argument("--mlx-path", default=None,
                        help="MLX conversion of --checkpoint (default: runs/v2-mlx/models/<name>-bf16)")
    parser.add_argument("--device", default="auto", help="hf engine only: auto | mps | cpu")
    parser.add_argument("--token-file", default=None,
                        help="if set and non-empty, /v1/* requires 'Authorization: Bearer <token>'")
    parser.add_argument("--max-tokens-cap", type=int, default=512)
    parser.add_argument("--max-queue", type=int, default=32)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    args = parser.parse_args(argv)
    served = args.model_name or default_served_name(args.checkpoint)
    token = read_token(args.token_file)
    print(f"loading {args.checkpoint} as {served!r} ({args.engine}) ...", file=sys.stderr, flush=True)
    if args.engine == "mlx":
        engine = MLXEngine(args.checkpoint, mlx_path=args.mlx_path or default_mlx_path(args.checkpoint))
    else:
        engine = HFEngine(args.checkpoint, device=args.device)
    server = build_server(engine, host=args.host, port=args.port, served_name=served,
                          token=token, max_tokens_cap=args.max_tokens_cap,
                          max_queue=args.max_queue, request_timeout=args.request_timeout)
    print(f"serving {served!r} on {args.host}:{args.port} device={engine.device} "
          f"auth={'bearer' if token else 'off'}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
