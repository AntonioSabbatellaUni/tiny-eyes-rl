import base64
import importlib.util
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gkd_train", ROOT / "scripts/v2/gkd_train.py")
gkd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gkd)


def _toy(n=5, v=11, k=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, v, generator=g)
    ids = torch.stack([torch.randperm(v, generator=g)[:k] for _ in range(n)])
    mask = torch.ones(n, k, dtype=torch.bool)
    mask[0, -1] = False  # one padded entry
    return logits, ids, torch.randn(n, k, generator=g), mask


def test_topk_kl_is_nonnegative_both_directions():
    logits, ids, lps, mask = _toy()
    for reverse in (False, True):
        kl = gkd.topk_kl(logits, ids, lps, mask, reverse)
        assert kl.shape == (5,) and (kl >= -1e-6).all() and kl.sum() > 0


def test_topk_kl_is_zero_when_restricted_distributions_match():
    logits, ids, _, mask = _toy()
    teacher = torch.log_softmax(logits, -1).gather(-1, ids) + 3.0  # any shift: renormalized away
    teacher[0, -1] = 50.0  # the padded entry must be ignored
    for reverse in (False, True):
        assert gkd.topk_kl(logits, ids, teacher, mask, reverse).abs().max() < 1e-5


def test_topk_kl_gradient_flows_to_student():
    logits, ids, lps, mask = _toy()
    logits.requires_grad_(True)
    gkd.topk_kl(logits, ids, lps, mask).sum().backward()
    assert logits.grad.abs().sum() > 0


def test_teacher_request_scores_the_whole_episode(monkeypatch):
    png = base64.b64encode(b"\x89PNG fake").decode()
    row = {"tools": [{"type": "function", "function": {"name": "click"}}], "messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "image", "png_b64": png}, {"type": "text", "text": "goal"}]},
        {"role": "assistant", "content": "<think>\na\n</think>\n\n<tool_call>x</tool_call>"}]}
    sent = []

    def fake_request(self, method, path, body=None, timeout=None):
        sent.append((method, path, body))
        return {"prompt_token_ids": [1, 2, 3], "prompt_logprobs": [None, {"2": {"logprob": -0.1}}, {"3": {"logprob": -0.2}}]}

    monkeypatch.setattr(gkd.ModelClient, "_request", fake_request)
    client = gkd.ModelClient("http://t.test/v1", model="teacher")
    ids, lps = gkd.vllm_teacher(client, 20)(row)
    assert ids == [1, 2, 3] and lps[0] is None
    method, path, body = sent[0]
    assert (method, path) == ("POST", "/v1/chat/completions")
    assert body["prompt_logprobs"] == 20 and body["return_token_ids"] and body["max_tokens"] == 1
    assert body["add_generation_prompt"] is False and body["continue_final_message"] is False
    assert body["chat_template_kwargs"] == {"enable_thinking": True} and body["tool_choice"] == "none"
    assert body["messages"][-1] == row["messages"][-1]  # the student's reply is scored, not regenerated
    assert body["messages"][1]["content"][0]["image_url"]["url"] == f"data:image/png;base64,{png}"


def test_vocab_mismatch_aborts():
    class T:
        def __init__(self, v):
            self.v = v

        def get_vocab(self):
            return self.v
    gkd.check_vocab(T({"a": 0}), T({"a": 0}))
    try:
        gkd.check_vocab(T({"a": 0}), T({"a": 1}))
    except SystemExit:
        return
    raise AssertionError("mismatch not caught")


def test_dry_run_end_to_end_on_cpu():
    out = subprocess.run([sys.executable, str(ROOT / "scripts/v2/gkd_train.py"), "--dry-run", "--reverse-kl",
                          "--ce-weight", "0.1"], capture_output=True, text=True, check=True).stdout
    assert '"step": 2' in out and '"skipped": {}' in out and out.strip().endswith("dry run ok")
