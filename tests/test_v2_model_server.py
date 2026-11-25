"""Model server contract without a model: request parsing, the serial queue, auth, the HTTP surface,
and the token cut. The HF engine is replaced by a fake; torch is never imported."""
from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from tiny_eyes.v2_model_server import (Completion, HFEngine, RequestError, Scheduler,
                                       _template_messages, build_server, default_mlx_path,
                                       default_served_name, parse_chat_request)

PNG = b"\x89PNG\r\n\x1a\nfake-png-bytes"
DATA_URI = "data:image/png;base64," + base64.b64encode(PNG).decode()


class FakeEngine:
    device = "fake"

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.seen: list = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def generate(self, req):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            self.seen.append(req)
            texts = []
            images = []
            for message in req.messages:
                content = message["content"]
                if isinstance(content, str):
                    texts.append(content)
                    continue
                for part in content:
                    if part["type"] == "text":
                        texts.append(part["text"])
                    else:
                        images.append(part["image_bytes"])
            body = f"seed={req.seed} images={len(images)} bytes_ok={images == [PNG] * len(images)}"
            return [Completion(text=f"{body} #{i} last={texts[-1][:20]!r}", finish_reason="stop",
                               generated_tokens=3 + i, prompt_tokens=7,
                               thinking_tokens=7 if req.enable_thinking else 0,
                               forced_close=req.enable_thinking) for i in range(req.n)]
        finally:
            with self._lock:
                self.active -= 1


@pytest.fixture
def served():
    """A live server on an ephemeral port over a FakeEngine; yields (base_url, engine, token)."""
    engine = FakeEngine()
    token = "secret-token"
    server = build_server(engine, host="127.0.0.1", port=0, served_name="v2-smoke/hf",
                          token=token, max_tokens_cap=64)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", engine, token
    finally:
        server.shutdown()
        server.server_close()


def _post(base: str, body: dict, token: str | None = None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(base + "/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def _chat_body(**extra):
    body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}
    body.update(extra)
    return body


# --- request parsing -------------------------------------------------------------------------


def test_defaults_match_the_local_drivers(monkeypatch):
    monkeypatch.delenv("PILOT_ENABLE_THINKING", raising=False)
    req = parse_chat_request(_chat_body(), max_tokens_cap=512)
    assert (req.temperature, req.top_p, req.n, req.seed, req.enable_thinking) == (0.8, 0.95, 1, None, False)
    assert req.stop == [] and req.max_tokens == 8


def test_image_part_is_decoded_to_bytes():
    body = _chat_body(messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": DATA_URI}},
        {"type": "text", "text": "what is shown?"}]}])
    part = parse_chat_request(body, max_tokens_cap=512).messages[0]["content"][0]
    assert part == {"type": "image", "image_bytes": PNG}


@pytest.mark.parametrize("url", ["https://example.com/a.png", "data:text/plain;base64,AAAA",
                                 "data:image/png;base64,@@@@"])
def test_bad_image_urls_are_refused(url):
    body = _chat_body(messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}]}])
    with pytest.raises(RequestError):
        parse_chat_request(body, max_tokens_cap=512)


@pytest.mark.parametrize("patch", [
    {"stream": True}, {"max_tokens": 0}, {"max_tokens": 9999}, {"temperature": "hot"},
    {"temperature": True}, {"top_p": 0}, {"n": 0}, {"n": 9}, {"stop": ["x"] * 5},
    {"stop": [""]}, {"messages": []}, {"messages": [{"role": "user", "content": 3}]},
    {"messages": [{"content": "no role"}]}, {"seed": -1}, {"enable_thinking": "yes"},
])
def test_invalid_fields_are_refused(patch):
    with pytest.raises(RequestError):
        parse_chat_request(_chat_body(**patch), max_tokens_cap=64)


def test_thinking_flag_accepted_top_level_or_in_template_kwargs():
    assert parse_chat_request(_chat_body(enable_thinking=True), max_tokens_cap=64).enable_thinking
    body = _chat_body(chat_template_kwargs={"enable_thinking": True})
    assert parse_chat_request(body, max_tokens_cap=64).enable_thinking


def test_server_uses_shared_thinking_default_when_request_omits_it(monkeypatch):
    monkeypatch.delenv("PILOT_MAX_NEW_TOKENS", raising=False)
    monkeypatch.setenv("PILOT_ENABLE_THINKING", "true")
    assert parse_chat_request(_chat_body(), max_tokens_cap=64).enable_thinking
    assert not parse_chat_request(_chat_body(enable_thinking=False), max_tokens_cap=64).enable_thinking
    body = _chat_body()
    body.pop("max_tokens")
    assert parse_chat_request(body, max_tokens_cap=512).max_tokens == 512


def test_model_field_is_not_enforced():
    # one process serves one checkpoint; the demo sends its own label
    assert parse_chat_request(_chat_body(model="qwen3.5-0.8b"), max_tokens_cap=64).max_tokens == 8


def test_integer_temperature_is_accepted():
    assert parse_chat_request(_chat_body(temperature=0), max_tokens_cap=64).temperature == 0.0


def test_default_served_name_keeps_last_two_parts():
    assert default_served_name("runs/v2-smoke/hf") == "v2-smoke/hf"
    assert default_served_name("/abs/runs/weights/qwen-x/") == "weights/qwen-x"


# --- token cut (HFEngine._finish with a fake tokenizer; no torch) ------------------------------


class _Tok:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(65 + i) if i < 26 else "" for i in ids)


def _engine_stub():
    engine = HFEngine.__new__(HFEngine)  # skip __init__: it loads the checkpoint
    engine.tokenizer = _Tok()
    engine.stop_ids = {99}
    return engine


def test_finish_cuts_at_stop_token_and_counts_it():
    # ids 0..=A, 1=B ... 99 is the stop token; the stop token counts, what follows does not
    out = _engine_stub()._finish([0, 1, 99, 2, 3], [], prompt_tokens=5)
    assert (out.text, out.finish_reason, out.generated_tokens, out.prompt_tokens) == ("AB", "stop", 3, 5)


def test_finish_without_stop_is_length():
    out = _engine_stub()._finish([0, 1, 2], [], prompt_tokens=5)
    assert (out.text, out.finish_reason, out.generated_tokens) == ("ABC", "length", 3)


def test_finish_cuts_at_extra_stop_string():
    out = _engine_stub()._finish([0, 1, 2, 3], ["C"], prompt_tokens=1)
    assert (out.text, out.finish_reason) == ("AB", "stop")


# --- serial queue ----------------------------------------------------------------------------


def test_requests_never_overlap_in_the_engine():
    engine = FakeEngine(delay=0.05)
    sched = Scheduler(engine, max_queue=16)
    results: list = []

    def call(i):
        req = parse_chat_request(_chat_body(seed=i), max_tokens_cap=64)
        results.append((i, sched.submit(req, timeout=10)[0].text))

    threads = [threading.Thread(target=call, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert engine.max_active == 1
    assert sorted(i for i, _ in results) == list(range(6))


def test_full_queue_refuses_with_503():
    engine = FakeEngine(delay=0.5)
    sched = Scheduler(engine, max_queue=1)
    req = parse_chat_request(_chat_body(), max_tokens_cap=64)
    first = threading.Thread(target=lambda: sched.submit(req, timeout=10))
    first.start()
    time.sleep(0.1)  # worker takes job 1; the queue is now empty
    second = threading.Thread(target=lambda: sched.submit(req, timeout=10))
    second.start()
    time.sleep(0.1)  # job 2 sits in the queue
    with pytest.raises(RequestError) as info:
        sched.submit(req, timeout=10)
    assert info.value.status == 503
    first.join()
    second.join()


# --- HTTP surface ----------------------------------------------------------------------------


def test_health_and_models_need_no_token_for_health(served):
    base, _, _ = served
    with urllib.request.urlopen(base + "/health", timeout=5) as r:
        health = json.load(r)
    assert health["status"] == "ok" and health["model"] == "v2-smoke/hf"
    assert health["queue_depth"] == 0


def test_models_requires_the_token(served):
    base, _, token = served
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(base + "/v1/models", timeout=5)
    assert info.value.code == 401
    request = urllib.request.Request(base + "/v1/models",
                                     headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=5) as r:
        assert json.load(r)["data"][0]["id"] == "v2-smoke/hf"


def test_chat_completion_shape_and_seed_and_images(served):
    base, engine, token = served
    body = _chat_body(seed=1234, messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": DATA_URI}},
        {"type": "text", "text": "click the button"}]}])
    data = _post(base, body, token)
    assert data["object"] == "chat.completion" and data["model"] == "v2-smoke/hf"
    choice = data["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert "seed=1234 images=1 bytes_ok=True" in choice["message"]["content"]
    assert choice["finish_reason"] == "stop" and choice["generated_tokens"] == 3
    assert choice["thinking_tokens"] == 0 and choice["forced_close"] is False
    assert data["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    assert engine.seen[-1].seed == 1234


def test_chat_completion_exposes_thinking_metrics(served):
    base, _, token = served
    choice = _post(base, _chat_body(enable_thinking=True), token)["choices"][0]
    assert choice["thinking_tokens"] == 7 and choice["forced_close"] is True


def test_n_samples_come_back_as_choices_in_order(served):
    base, _, token = served
    data = _post(base, _chat_body(n=3), token)
    assert [c["index"] for c in data["choices"]] == [0, 1, 2]
    assert [c["generated_tokens"] for c in data["choices"]] == [3, 4, 5]
    assert data["usage"]["completion_tokens"] == 12


def test_wrong_token_is_refused(served):
    base, _, _ = served
    with pytest.raises(urllib.error.HTTPError) as info:
        _post(base, _chat_body(), token="nope")
    assert info.value.code == 401


def test_bad_json_and_unknown_path(served):
    base, _, token = served
    request = urllib.request.Request(base + "/v1/chat/completions", data=b"{not json",
                                     headers={"Authorization": f"Bearer {token}"})
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(request, timeout=5)
    assert info.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(base + "/v1/nope", timeout=5)
    assert info.value.code == 404


def test_server_without_token_accepts_anonymous_calls():
    engine = FakeEngine()
    server = build_server(engine, host="127.0.0.1", port=0, served_name="x/y", token=None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        data = _post(f"http://127.0.0.1:{server.server_address[1]}", _chat_body())
        assert data["choices"][0]["message"]["content"].startswith("seed=None")
    finally:
        server.shutdown()
        server.server_close()


def test_template_messages_keep_roles_and_turn_images_into_placeholders():
    wire = parse_chat_request(_chat_body(messages=[
        {"role": "system", "content": "sys"},
        {"role": "tool", "content": [{"type": "text", "text": "shot"},
                                     {"type": "image_url", "image_url": {"url": DATA_URI}}]},
        {"role": "user", "content": [{"type": "text", "text": "go"}]}]), max_tokens_cap=64).messages
    template, images = _template_messages(wire)
    assert template == [
        {"role": "system", "content": "sys"},
        {"role": "tool", "content": [{"type": "text", "text": "shot"}, {"type": "image"}]},
        {"role": "user", "content": [{"type": "text", "text": "go"}]}]
    assert images == [PNG]


def test_default_mlx_path_follows_the_checkpoint_name():
    assert default_mlx_path("runs/v2-smoke/hf") == "runs/v2-mlx/models/v2-smoke-hf-bf16"
    assert default_mlx_path("runs/weights/qwen-x/") == "runs/v2-mlx/models/weights-qwen-x-bf16"
