"""Client <-> server contract on localhost (fake engine, no model): the adapters the drivers use."""
from __future__ import annotations

import base64
import threading

import pytest

from test_v2_model_server import PNG, FakeEngine
from tiny_eyes.v2_demo.generate import OpenAIGenerator
from tiny_eyes.v2_model_client import (ModelClient, RemoteGenerator, RemoteSampler,
                                       api_key_from_env, to_wire)
from tiny_eyes.v2_model_server import build_server

TOKEN = "client-test-token"


@pytest.fixture
def live():
    engine = FakeEngine()
    server = build_server(engine, host="127.0.0.1", port=0, served_name="v2-smoke/hf",
                          token=TOKEN, max_tokens_cap=512)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", engine
    finally:
        server.shutdown()
        server.server_close()


def test_to_wire_sends_bytes_and_text_parts_as_data_uris():
    messages = [{"role": "system", "content": "sys"},
                {"role": "tool", "content": [{"type": "text", "text": "Requested screenshot."},
                                             {"type": "image", "png": PNG}]},
                {"role": "user", "content": [{"type": "text", "text": "go"}]}]
    wire = to_wire(messages)
    assert wire[0] == {"role": "system", "content": "sys"}
    assert wire[1]["role"] == "tool"  # roles pass through, as the local path passes them
    image = wire[1]["content"][1]
    assert image["type"] == "image_url"
    assert image["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert wire[2]["content"] == [{"type": "text", "text": "go"}]


def test_to_wire_accepts_pil_images():
    Image = pytest.importorskip("PIL.Image")
    image = Image.new("RGB", (4, 3), "white")
    wire = to_wire([{"role": "user", "content": [{"type": "image", "image": image}]}])
    url = wire[0]["content"][0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    decoded = base64.b64decode(url.split(",", 1)[1])
    assert decoded[:8] == b"\x89PNG\r\n\x1a\n"


def test_remote_sampler_contract_and_seed(live):
    base, engine = live
    sampler = RemoteSampler(ModelClient(base, api_key=TOKEN))
    reply, gen_tokens, prompt_tokens = sampler(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], seed=4200997)
    assert reply.startswith("seed=4200997")
    assert (gen_tokens, prompt_tokens) == (3, 7)
    assert engine.seen[-1].temperature == 0.8 and engine.seen[-1].top_p == 0.95
    assert engine.seen[-1].max_tokens == 128 and engine.seen[-1].enable_thinking is False


def test_remote_sampler_uses_shared_thinking_switch_and_explicit_override(live, monkeypatch):
    base, engine = live
    client = ModelClient(base, api_key=TOKEN)
    monkeypatch.delenv("PILOT_MAX_NEW_TOKENS", raising=False)
    monkeypatch.setenv("PILOT_ENABLE_THINKING", "true")
    RemoteSampler(client)([{"role": "user", "content": "think"}], seed=1)
    assert engine.seen[-1].enable_thinking is True and engine.seen[-1].max_tokens == 512
    assert client.chat([{"role": "user", "content": "metadata"}],
                       enable_thinking=True).choices[0].thinking_tokens == 7
    sampler = RemoteSampler(client, enable_thinking=True)
    sampler([{"role": "user", "content": "stats"}], seed=3)
    assert sampler.last_thinking_tokens == 7 and sampler.last_forced_close
    RemoteSampler(client, enable_thinking=False)([{"role": "user", "content": "off"}], seed=2)
    assert engine.seen[-1].enable_thinking is False and engine.seen[-1].max_tokens == 128


def test_model_is_discovered_when_not_given(live):
    base, _ = live
    client = ModelClient(base, api_key=TOKEN)
    assert client.served_model() == "v2-smoke/hf"


def test_wrong_token_surfaces_as_model_server_error(live):
    from tiny_eyes.v2_model_client import ModelServerError

    base, _ = live
    with pytest.raises(ModelServerError) as info:
        ModelClient(base, api_key="bad").chat([{"role": "user", "content": "x"}])
    assert info.value.status == 401


def test_remote_generator_greedy_and_thinking_flag(live):
    base, engine = live
    generator = RemoteGenerator(ModelClient(base, api_key=TOKEN), temperature=0.0, top_p=1.0,
                                enable_thinking=True)
    text = generator.generate([{"role": "user", "content": "x"}], max_new_tokens=32, seed=5)
    assert text.startswith("seed=5")
    assert engine.seen[-1].temperature == 0.0 and engine.seen[-1].enable_thinking is True


def test_v2_demo_openai_generator_works_against_the_server(live):
    # the demo's --model NAME=http://.../v1 path, unchanged; its label is not the served id
    base, engine = live
    generator = OpenAIGenerator(base + "/v1", "qwen3.5-0.8b", api_key=TOKEN)
    text = generator.generate([{"role": "user", "content": [
        {"type": "image", "png": PNG}, {"type": "text", "text": "where?"}]}],
        max_new_tokens=64, seed=77)
    assert "seed=77 images=1 bytes_ok=True" in text
    assert engine.seen[-1].max_tokens == 64 and engine.seen[-1].seed == 77


def test_api_key_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("TINY_EYES_MODEL_TOKEN", raising=False)
    assert api_key_from_env() is None
    monkeypatch.setenv("TINY_EYES_MODEL_TOKEN", "abc")
    assert api_key_from_env() == "abc"


def test_client_base_url_accepts_v1_suffix():
    assert ModelClient("http://h:8100/v1/").base_url == "http://h:8100"
    assert ModelClient("http://h:8100").base_url == "http://h:8100"


def test_vllm_thinking_is_budget_forced_in_two_calls(monkeypatch):
    """Plain vLLM ignores top-level enable_thinking: think (stop at </think>), close, then act."""
    calls = []

    def fake(self, method, path, body=None, timeout=None):
        if path == "/v1/models":
            return {"data": [{"id": "init", "owned_by": "vllm"}]}
        calls.append(body)
        if len(calls) == 1:  # budget ran out: no </think>
            return {"choices": [{"message": {"content": "look at 12"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 512}}
        return {"choices": [{"message": {"content": "click('12')"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 560, "completion_tokens": 5}}

    monkeypatch.setattr(ModelClient, "_request", fake)
    result = ModelClient("http://box/v1", model="init").chat(
        [{"role": "user", "content": "go"}], max_tokens=512, enable_thinking=True)
    think, act = calls
    assert think["chat_template_kwargs"] == {"enable_thinking": True} and think["stop"] == ["</think>"]
    assert "enable_thinking" not in think and think["max_tokens"] == 512
    assert act["continue_final_message"] and not act["add_generation_prompt"] and act["max_tokens"] == 48
    assert act["messages"][-1] == {"role": "assistant", "content": "<think>\nlook at 12\n</think>\n\n"}
    c = result.choices[0]
    assert c.text.endswith("</think>\n\nclick('12')") and c.forced_close and c.thinking_tokens == 512
    assert c.generated_tokens == 517 and result.prompt_tokens == 40


def test_vllm_thinking_drops_an_eos_inside_the_thought(monkeypatch):
    replies = iter([
        {"choices": [{"message": {"content": "hmm<|im_end|>"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 9, "completion_tokens": 2}},
        {"choices": [{"message": {"content": "click('3')"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 12, "completion_tokens": 4}}])

    def fake(self, method, path, body=None, timeout=None):
        return {"data": [{"id": "m", "owned_by": "vllm"}]} if path == "/v1/models" else next(replies)

    monkeypatch.setattr(ModelClient, "_request", fake)
    from tiny_eyes.v2_demo.generate import split_thinking
    text = ModelClient("http://box", model="m").chat([{"role": "user", "content": "go"}],
                                                     enable_thinking=True).choices[0].text
    assert split_thinking(text, True) == ("hmm", "click('3')")


def test_demo_openai_generator_budget_forces_thinking_on_vllm(monkeypatch):
    """The Modal demo serves checkpoints with vLLM: thinking must not end mid-thought."""
    seen = []
    replies = iter([
        {"choices": [{"message": {"content": "look"}, "finish_reason": "length"}],
         "usage": {"prompt_tokens": 9, "completion_tokens": 64}},
        {"choices": [{"message": {"content": "click('3')"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 80, "completion_tokens": 4}}])

    def fake(self, method, path, body=None, timeout=None):
        seen.append((self.base_url, self.api_key, body and body["model"]))
        return {"data": [{"id": "Base", "owned_by": "vllm"}]} if path == "/v1/models" else next(replies)

    monkeypatch.setattr(ModelClient, "_request", fake)
    generator = OpenAIGenerator("https://x.modal.run/base/v1", "Base", enable_thinking=True,
                                api_key=TOKEN)
    text = generator.generate([{"role": "user", "content": "go"}], max_new_tokens=64, seed=1)
    assert text.endswith("</think>\n\nclick('3')")
    assert generator.last_forced_close and generator.last_thinking_tokens == 64
    assert {s[:2] for s in seen} == {("https://x.modal.run/base", TOKEN)}
    assert [s[2] for s in seen if s[2]] == ["Base", "Base"]


def test_teacher_topk_is_requested_and_parsed_only_when_set(monkeypatch):
    calls = []
    lp = {"content": [{"token": "token_id:7", "logprob": -0.1,
                       "top_logprobs": [{"token": "token_id:7", "logprob": -0.1},
                                        {"token": "token_id:9", "logprob": -2.345678}]}]}

    def fake(self, method, path, body=None, timeout=None):
        if path == "/v1/models":
            return {"data": [{"id": "m", "owned_by": "vllm"}]}
        calls.append(body)
        return {"choices": [{"message": {"content": "x</think>"}, "finish_reason": "stop", "logprobs": lp}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1}}

    monkeypatch.setattr(ModelClient, "_request", fake)
    msgs = [{"role": "user", "content": "go"}]
    monkeypatch.delenv("TINY_EYES_TEACHER_TOPK", raising=False)
    c = ModelClient("http://box", model="m").chat(msgs, enable_thinking=True).choices[0]
    assert c.teacher_topk is None and not any("logprobs" in b for b in calls)
    calls.clear()
    monkeypatch.setenv("TINY_EYES_TEACHER_TOPK", "2")
    c = ModelClient("http://box", model="m").chat(msgs, enable_thinking=True).choices[0]
    assert all(b["logprobs"] and b["top_logprobs"] == 2 and b["return_tokens_as_token_ids"] for b in calls)
    assert c.teacher_topk == [[[7, [[7, -0.1], [9, -2.3457]]]]] * 2  # thought, then action
