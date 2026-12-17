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


class _Logits(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(logits)

    def forward(self, input_ids):
        return type("Out", (), {"logits": self.logits[None]})


def _teacher_from(lsm, shift, k=4):
    """teacher_lps[t] = top-K of the student's log-softmax at row t - shift (shift 1 = the correct alignment)."""
    return [None] + [{str(i): {"logprob": v} for v, i in zip(*(x.tolist() for x in lsm[t - shift].topk(k)))}
                     for t in range(1, len(lsm))]


def test_episode_loss_scores_token_t_with_the_logits_at_t_minus_1():
    logits = torch.randn(6, 11, generator=torch.Generator().manual_seed(1))
    lsm = torch.log_softmax(logits, -1)
    labels = [-100, -100, 3, 4, 5, -100]
    inputs = {"input_ids": torch.zeros(1, 6, dtype=torch.long)}
    _, kl, _ = gkd.episode_loss(_Logits(logits), inputs, labels, None, _teacher_from(lsm, 1), "cpu")
    assert kl < 1e-6
    _, kl, _ = gkd.episode_loss(_Logits(logits), inputs, labels, None, _teacher_from(lsm, 0), "cpu")
    assert kl > 1e-2  # a logits[t] vs logits[t-1] bug


def _fake_encode(monkeypatch):
    monkeypatch.setattr(gkd, "encode", lambda proc, row: ({"input_ids": torch.tensor([[1, 2, 3]])}, [-100, 2, 3]))


def test_preflight_aborts_on_id_mismatch(monkeypatch):
    _fake_encode(monkeypatch)
    gkd.preflight(None, lambda row: ([1, 2, 3], None), {})
    try:
        gkd.preflight(None, lambda row: ([1, 9, 3], None), {})
    except SystemExit as e:
        assert "position 1" in str(e)
        return
    raise AssertionError("mismatch not caught")


def test_train_aborts_when_the_first_10_episodes_are_skipped(monkeypatch):
    import argparse
    _fake_encode(monkeypatch)
    args = argparse.Namespace(lr=1e-3, epochs=1, grad_accum=2, seed=0, reverse_kl=False, ce_weight=0.0)
    model = torch.nn.Linear(1, 1)
    try:
        gkd.train(model, None, lambda row: ([9], None), [{}] * 12, args, "cpu")
    except SystemExit as e:
        assert "first 10" in str(e)
        return
    raise AssertionError("no early abort")


def test_train_averages_over_non_skipped_episodes_and_skips_empty_groups(monkeypatch):
    import argparse
    _fake_encode(monkeypatch)
    logits = torch.randn(3, 11, generator=torch.Generator().manual_seed(2))
    lps = _teacher_from(torch.log_softmax(logits, -1), 0)  # misaligned on purpose: non-zero gradient
    rows = [{"ok": 1}, {"ok": 0}, {"ok": 0}, {"ok": 0}]  # group 1: one kept, one skipped; group 2: all skipped
    teacher = lambda row: ([1, 2, 3] if row["ok"] else [9], lps)  # noqa: E731
    args = argparse.Namespace(lr=0.0, epochs=1, grad_accum=2, seed=0, reverse_kl=False, ce_weight=0.0)
    model = _Logits(logits.clone())
    steps = []
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self, *a, **k: steps.append(
        model.logits.grad.clone()))
    skipped = gkd.train(model, None, teacher, rows, args, "cpu")
    assert sum(skipped.values()) == 3 and len(steps) == 1  # the all-skipped group never steps
    ref = _Logits(logits.clone())
    gkd.episode_loss(ref, {"input_ids": torch.zeros(1, 3, dtype=torch.long)}, [-100, 2, 3], None, lps,
                     "cpu")[0].backward()
    torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
    assert torch.allclose(steps[0], ref.logits.grad)  # divided by 1 kept episode, not by --grad-accum 2
