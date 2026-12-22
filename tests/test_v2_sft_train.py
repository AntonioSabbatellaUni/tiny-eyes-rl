import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sft_train", ROOT / "scripts/v2/sft_train.py")
sft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sft)


def _chatml(messages, tools):
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def test_loss_spans_cover_exactly_the_assistant_turns():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "goal"},
            {"role": "assistant", "content": "<think>a</think><tool_call>x</tool_call>"},
            {"role": "tool", "content": "ok"}, {"role": "assistant", "content": "<tool_call>done</tool_call>"}]
    text, spans = sft.assistant_spans(_chatml, msgs, [])
    assert [text[a:b] for a, b in spans] == ["<think>a</think><tool_call>x</tool_call><|im_end|>",
                                            "<tool_call>done</tool_call><|im_end|>"]

    def rewrites_history(messages, tools):  # e.g. a template that drops old thinking
        out = _chatml(messages, tools)
        return out.replace("<think>a</think>", "") if len(messages) > 3 else out
    with pytest.raises(ValueError):
        sft.assistant_spans(rewrites_history, msgs, [])


def test_run_sft_box_dry_run_pulls_r10_trains_and_seals_the_export():
    out = subprocess.run(["bash", str(ROOT / "scripts/v2/run_sft_box.sh"), "--dry-run", "r12-sft",
                          "/workspace/sft.jsonl", "Antonyo/tiny-eyes-v2-v2tools-p2@step30", "--lr", "1e-4"],
                         capture_output=True, text=True, check=True).stdout
    lines = out.splitlines()
    assert "hf_checkpoint.py pull --repo-id Antonyo/tiny-eyes-v2-v2tools-p2 --revision step30" in lines[0]
    assert "rm -rf /workspace/hf_r12-sft_sft.tmp" in lines[1]
    assert ("sft_train.py --init /workspace/init_Antonyo_tiny-eyes-v2-v2tools-p2_step30 --data /workspace/sft.jsonl "
            "--out /workspace/hf_r12-sft_sft.tmp --lr 1e-4") in lines[2]
    assert "SHA256SUMS" in lines[3] and len(lines) == 4  # published only after the export is sealed


HF = Path("/Users/antoniosb/projects/tiny-eyes-rl/runs/v2-smoke/hf")


def _image_row():
    import base64
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), "white").save(buf, "PNG")
    image = {"type": "image", "png_b64": base64.b64encode(buf.getvalue()).decode()}
    return {"tools": [], "messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [image, {"type": "text", "text": "goal"}]},
        {"role": "assistant", "content": "<think>\na\n</think>\n\n<tool_call>x</tool_call>"},
        {"role": "tool", "content": [{"type": "text", "text": "Requested screenshot."}, image,
                                     {"type": "text", "text": "obs"}]},
        {"role": "assistant", "content": "<think>\nb\n</think>\n\n<tool_call>y</tool_call>"}]}


class _Tok:  # one token per character; "@" is the image placeholder
    def __call__(self, text, **_):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def convert_tokens_to_ids(self, token):
        return ord(token)


class _Proc:  # expands each "@" into 3 image tokens, like the Qwen-VL processor
    tokenizer, image_token = _Tok(), "@"
    image_processor = type("IP", (), {"merge_size": 2})

    def apply_chat_template(self, msgs, **_):
        return "".join(f"<|im_start|>{m['role']}\n" + (m["content"] if isinstance(m["content"], str) else "".join(
            "@" if p["type"] == "image" else p["text"] for p in m["content"])) + "<|im_end|>\n" for m in msgs)

    def __call__(self, text, images, **_):
        import torch
        return {"input_ids": torch.zeros(1, len(text[0]) + 2 * text[0].count("@")),
                "image_grid_thw": torch.tensor([[1, 2, 6]] * len(images))}


def test_encode_masks_image_tokens_and_non_assistant_turns():
    inputs, labels = sft.encode(_Proc(), _image_row())
    assert len(labels) == inputs["input_ids"].shape[1]
    learned = "".join(chr(i) for i in labels if i != -100)
    assert learned == ("<think>\na\n</think>\n\n<tool_call>x</tool_call><|im_end|>"
                       "<think>\nb\n</think>\n\n<tool_call>y</tool_call><|im_end|>")


def test_injected_mistake_is_context_only():
    row = _image_row()
    row["mask_assistant"] = [0]
    _, labels = sft.encode(_Proc(), row)
    learned = "".join(chr(i) for i in labels if i != -100)
    assert "<think>\na" not in learned and "<tool_call>x" not in learned and "<tool_call>y" in learned


@pytest.mark.skipif(not (HF / "preprocessor_config.json").exists(), reason="local Qwen3.5 processor missing")
def test_encode_with_the_real_processor():
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(HF, local_files_only=True)
    inputs, labels = sft.encode(processor, _image_row())
    ids = inputs["input_ids"][0].tolist()
    pad = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    assert all(lab == -100 for i, lab in zip(ids, labels) if i == pad)
    assert all(lab in (-100, i) for i, lab in zip(ids, labels))
    learned = processor.tokenizer.decode([lab for lab in labels if lab != -100])
    assert learned.count("<tool_call>") == 2 and "goal" not in learned and "obs" not in learned
    print(f"tokens={len(ids)} image={sum(i == pad for i in ids)} loss={sum(lab != -100 for lab in labels)}")


def test_kd_targets_align_segments_and_fall_back_per_turn():
    labels = [-100, 5, 6, 7, 8, -100, 5, 6, 9]
    turns = [None, 0, 0, 0, 0, None, 1, 1, 1]
    def seg(*ids):
        return [[i, [[i, -0.1], [1, -2.0]]] for i in ids]

    kd, aligned, misaligned = sft.kd_targets(labels, turns, [[seg(6, 7), seg(8)], [seg(6, 7)]])
    assert (aligned, misaligned) == (1, 1)  # turn 1 has 6, 9, not 6, 7: plain CE
    assert [p for p, _, _ in kd] == [2, 3, 4] and kd[0][1:] == ([6, 1], [-0.1, -2.0])
    assert sft.kd_targets(labels, turns, None) == ([], 0, 0)
    assert sft.kd_targets(labels, turns, [[seg(8), seg(6)]]) == ([], 0, 1)  # segments must come in order


def test_kd_loss_alpha_zero_is_ce_and_kl_pulls_toward_the_teacher():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    torch.manual_seed(0)
    logits = torch.randn(5, 11, requires_grad=True)
    labels = torch.tensor([-100, 3, 4, -100, 2])
    ce = F.cross_entropy(logits[:-1], labels[1:], ignore_index=-100)
    kd = [(2, [4, 7], [-0.2, -1.7]), (4, [2], [-0.01])]
    assert torch.equal(sft.kd_loss(logits, labels, kd, 0.0), ce)
    assert torch.equal(sft.kd_loss(logits, labels, [], 0.5), ce)
    # KL at position 2 by hand: teacher softmax over ids 4, 7 vs student renormalized on the same ids
    t = torch.tensor([-0.2, -1.7]).log_softmax(-1)
    s = logits[1, [4, 7]].log_softmax(-1)
    kl2 = (t.exp() * (t - s)).sum()
    ce_tok = F.cross_entropy(logits[:-1], labels[1:], ignore_index=-100, reduction="none")
    want = (ce_tok[0] + 0.5 * ce_tok[1] + 0.5 * kl2 + 0.5 * ce_tok[3] + 0.0) / 3  # K=1 KL is 0
    got = sft.kd_loss(logits, labels, kd, 0.5)
    assert torch.allclose(got, want)
    got.backward()
    assert torch.isfinite(logits.grad).all()


def test_encode_reports_the_turn_of_each_label():
    turns = []
    _, labels = sft.encode(_Proc(), {**_image_row(), "mask_assistant": [0]}, turns)
    assert len(turns) == len(labels) and {t for t, lab in zip(turns, labels) if lab != -100} == {1}


def test_ce_loss_matches_the_loss_on_full_logits():
    torch = pytest.importorskip("torch")
    full = torch.randn(1, 6, 11)

    class Model:
        device = torch.device("cpu")

        def __call__(self, input_ids, logits_to_keep):
            return type("Out", (), {"logits": full[:, logits_to_keep]})

    labels = [-100, -100, 4, 7, -100, 2]
    want = torch.nn.functional.cross_entropy(full[0, :-1], torch.tensor(labels[1:]), ignore_index=-100)
    got = sft.ce_loss(Model(), {"input_ids": torch.zeros(1, 6, dtype=torch.long)}, labels)
    assert torch.allclose(got, want)
