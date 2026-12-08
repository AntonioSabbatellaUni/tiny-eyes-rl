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
