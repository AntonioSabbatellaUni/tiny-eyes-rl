"""ANALYTIC memory estimate for the v2 pilot (Qwen3.5-0.8B full fine-tune, GRPO, colocated vLLM).

This is an estimate from the model shape in runs/v2-smoke/hf/config.json and the v1 observations
in docs/DIARY.md. It is not a measurement. Measure peak VRAM on the first real update before
trusting any row (the runbook lists the exact metrics to read).

    python3 scripts/v2/memory_estimate.py
"""
from __future__ import annotations

import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / "runs/v2-smoke/hf/config.json"
GB = 1e9
HEADROOM = 0.92           # keep 8 % free for allocator fragmentation and CUDA context
OVERHEAD_GB = 1.0         # CUDA context, NCCL/Ray buffers, misc
VLLM_UTIL = 0.45          # v1 gpu_memory_utilization


def shape() -> dict:
    text = json.loads(CONFIG.read_text()).get("text_config", {}) if CONFIG.exists() else {}
    return {
        "hidden": text.get("hidden_size", 1024),
        "layers": text.get("num_hidden_layers", 24),
        "vocab": text.get("vocab_size", 248320),
        "full_attn_layers": sum(1 for t in text.get("layer_types", []) if t == "full_attention") or 6,
        "kv_heads": text.get("num_key_value_heads", 2),
        "head_dim": text.get("head_dim", 256),
        "params": 0.8e9,  # total incl. vision tower, rounded
    }


def trainer_peak_gb(seq: int, offload: bool, chunked_logits: bool, s: dict | None = None) -> float:
    """Peak trainer VRAM for one sequence of `seq` tokens on a single GPU (no sharding)."""
    s = s or shape()
    P = s["params"]
    weights_fp32 = 4 * P / GB
    grads_fp32 = 4 * P / GB
    bf16_transient = 2 * P / GB                      # bf16 copy used by forward/backward
    adam_gpu = 0.0 if offload else 8 * P / GB        # AdamW m and v in fp32
    ckpt_acts = s["layers"] * seq * s["hidden"] * 2 / GB        # gradient checkpointing inputs
    layer_transient = seq * 30e3 / GB                # one recomputed layer (MLP + attention)
    rows = seq if not chunked_logits else 1024       # log-prob/entropy rows alive at once
    logits = rows * s["vocab"] * (2 + 4) / GB        # bf16 logits + fp32 upcast for log-softmax
    return weights_fp32 + grads_fp32 + bf16_transient + adam_gpu + ckpt_acts + layer_transient \
        + logits + OVERHEAD_GB


def rollout_gb(vram: float, s: dict | None = None) -> float:
    """vLLM reservation during rollout (gpu_memory_utilization share) plus trainer weights resident."""
    s = s or shape()
    return VLLM_UTIL * vram + 4 * s["params"] / GB + OVERHEAD_GB


def kv_tokens_available(vram: float, s: dict | None = None) -> int:
    """vLLM KV-cache capacity in tokens inside its reservation (hybrid model: only full-attn layers grow)."""
    s = s or shape()
    per_token = s["full_attn_layers"] * 2 * s["kv_heads"] * s["head_dim"] * 2   # K+V, bf16
    free = VLLM_UTIL * vram - 2 * s["params"] / GB - 1.5
    return int(max(free, 0) * GB / per_token)


def _fit(peak: float, vram: float) -> str:
    return "yes" if peak <= HEADROOM * vram else "NO"


def table() -> list[str]:
    s = shape()
    lines = [
        "ESTIMATE (analytic, not measured). Qwen3.5-0.8B full FT, 1 GPU, colocated vLLM at 0.45.",
        f"shape: hidden {s['hidden']}, layers {s['layers']} ({s['full_attn_layers']} full-attention),"
        f" vocab {s['vocab']}, kv_heads {s['kv_heads']}, head_dim {s['head_dim']}",
        "trainer peak = one update step alone. 'co-res' = vLLM still holding 0.45 x VRAM (if it is",
        "not released during the update). fit = peak <= 92% of VRAM. 'full' logits = all tokens at",
        "once (the v1 OOM case); 'chunked' = 1024 rows at a time.",
        "",
        f"{'seq':>5} {'optim':>8} {'logits':>8} | {'peak':>7} | {'24GB':>5} {'48GB':>5} |"
        f" {'co-res 24GB':>12} {'fit':>4} | {'co-res 48GB':>12} {'fit':>4}",
    ]
    for seq in (8192, 16384, 32768):
        for offload in (True, False):
            for chunked in (True, False):
                peak = trainer_peak_gb(seq, offload, chunked, s)
                co24 = peak + VLLM_UTIL * 24
                co48 = peak + VLLM_UTIL * 48
                lines.append(
                    f"{seq // 1024:>4}k {'offload' if offload else 'on-GPU':>8} "
                    f"{'chunked' if chunked else 'full':>8} | {peak:>6.1f}G | "
                    f"{_fit(peak, 24):>5} {_fit(peak, 48):>5} | {co24:>11.1f}G {_fit(co24, 24):>4} |"
                    f" {co48:>11.1f}G {_fit(co48, 48):>4}")
    lines += ["", "rollout phase (vLLM reserved + trainer fp32 weights resident):"]
    for vram in (24, 48):
        lines.append(f"  {vram} GB: {rollout_gb(vram, s):.1f} GB reserved; vLLM KV capacity "
                     f"~{kv_tokens_available(vram, s) / 1000:.0f}k tokens "
                     f"(12 KB/token; 32 trajectories x 16k would need 512k)")
    return lines


if __name__ == "__main__":
    print("\n".join(table()))
