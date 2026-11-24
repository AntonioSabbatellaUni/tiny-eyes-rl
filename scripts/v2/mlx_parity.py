#!/usr/bin/env python
"""HF (transformers, MPS) vs MLX (mlx-vlm) parity and speed for the v2 model server.

Two steps, run in this order:

  prompts   browser only (docker, no model): real MiniWoB observations and screenshots, built into
            the exact messages miniwob_screen.py sends (system prompt, user message, image first).
            Writes runs/v2-mlx/parity/prompts.json and the PNGs next to it.
            5 text prompts (policy on_demand: no image) + 2 screenshot prompts.

  run       one engine, greedy (temperature 0), thinking off, the server's own engine classes:
            tiny_eyes.v2_model_server.HFEngine or MLXEngine. Records every reply, plus prefill and
            decode speed on a ~3k-token text prompt (time to first token, and the rate over the
            next 63 tokens). Run once per engine, one at a time, each with its own venv:

  PYTHONPATH=src HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 \\
    runs/v2-smoke/venv/bin/python scripts/v2/mlx_parity.py run --engine hf --out runs/v2-mlx/parity/hf.jsonl
  PYTHONPATH=src HF_HUB_OFFLINE=1 \\
    runs/v2-mlx/venv/bin/python scripts/v2/mlx_parity.py run --engine mlx --out runs/v2-mlx/parity/mlx.jsonl

  python scripts/v2/mlx_parity.py compare runs/v2-mlx/parity/hf.jsonl runs/v2-mlx/parity/mlx.jsonl

The M5 runs one model process at a time: only start `run` when no other model process is up.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
PARITY = ROOT / "runs" / "v2-mlx" / "parity"

PROMPT_PLAN = [  # (task, seed, policy): 5 text prompts, then 2 with the first screenshot
    ("browsergym/miniwob.click-button", 42, "on_demand"),
    ("browsergym/miniwob.enter-text", 42, "on_demand"),
    ("browsergym/miniwob.login-user", 42, "on_demand"),
    ("browsergym/miniwob.click-dialog", 42, "on_demand"),
    ("browsergym/miniwob.form-sequence", 42, "on_demand"),
    ("browsergym/miniwob.click-button", 43, "initial+on_demand"),
    ("browsergym/miniwob.click-dialog", 43, "initial+on_demand"),
]
LONG_PROMPT_TOKENS = 3000
DECODE_TOKENS = 64


def _browser_observations() -> list[dict]:
    """One browser per prompt, through the same worker and messages as miniwob_screen.py."""
    from tiny_eyes.v2_policy import PROMPT_VERSION, user_message
    from tiny_eyes.v2_prompt_variants import system_prompt

    src = ROOT / "src" / "tiny_eyes"
    command = ["docker", "run", "--rm", "-i", "--network", "none",
               "-v", f"{ROOT / 'scripts' / 'v2' / 'miniwob_screen.py'}:/screen.py:ro",
               "-v", f"{src}:/tiny_eyes-src/tiny_eyes:ro", "-e", "PYTHONPATH=/tiny_eyes-src",
               "tiny-eyes-env", "python", "/screen.py", "--browser-worker"]
    prompts = []
    for index, (task, seed, policy) in enumerate(PROMPT_PLAN):
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            proc.stdin.write(json.dumps({"task": task, "seed": seed}) + "\n")
            proc.stdin.flush()
            obs = json.loads(proc.stdout.readline())
            assert obs["type"] == "observation", obs
            image_bytes = None
            if policy == "initial+on_demand":
                proc.stdin.write(json.dumps({"kind": "screenshot"}) + "\n")
                proc.stdin.flush()
                shot = json.loads(proc.stdout.readline())
                json.loads(proc.stdout.readline())  # observation after the screenshot
                image_bytes = base64.b64decode(shot["png"])
            user = user_message(obs["goal"], obs["tree"], obs.get("url", ""), None)
            content = [{"type": "text", "text": user}]
            if image_bytes is not None:
                content = [{"type": "image", "image_bytes": image_bytes}, *content]
            prompts.append({"id": f"p{index}", "task": task, "seed": seed, "policy": policy,
                            "prompt_version": PROMPT_VERSION,
                            "system": system_prompt(policy), "user_content": content,
                            "image_bytes": image_bytes})
        finally:
            proc.stdin.close()
            proc.wait(timeout=60)
    return prompts


def cmd_prompts() -> None:
    PARITY.mkdir(parents=True, exist_ok=True)
    prompts = _browser_observations()
    out = []
    for p in prompts:
        record = {k: p[k] for k in ("id", "task", "seed", "policy", "prompt_version", "system")}
        parts = []
        for part in p["user_content"]:
            if part["type"] == "image":
                name = f"{p['id']}.png"
                (PARITY / name).write_bytes(part["image_bytes"])
                parts.append({"type": "image", "file": name})
            else:
                parts.append(part)
        record["user_content"] = parts
        out.append(record)
    (PARITY / "prompts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {len(out)} prompts to {PARITY / 'prompts.json'}", flush=True)


def _load_prompts() -> list[dict]:
    raw = json.loads((PARITY / "prompts.json").read_text())
    for record in raw:
        content = []
        for part in record["user_content"]:
            if part["type"] == "image":
                content.append({"type": "image", "image_bytes": (PARITY / part["file"]).read_bytes()})
            else:
                content.append(part)
        record["user_content"] = content
    return raw


def _request(messages: list[dict], max_tokens: int):
    from tiny_eyes.v2_model_server import ChatRequest

    return ChatRequest(messages=messages, max_tokens=max_tokens, temperature=0.0, top_p=1.0,
                       n=1, stop=[], seed=0, enable_thinking=False)


def _long_text(tokenizer, target: int) -> str:
    # a MiniWoB-like AXTree, repeated until the prompt tokenizes to about `target` tokens
    line = "[{bid}] button 'Submit order {bid}' focusable clickable visible\n"
    text, n = "", 0
    while len(tokenizer(text, add_special_tokens=False).input_ids) < target:
        text += "".join(line.format(bid=n + i) for i in range(50))
        n += 50
    return text


def cmd_run(args) -> None:
    if args.engine == "hf":
        from tiny_eyes.v2_model_server import HFEngine

        engine = HFEngine(args.checkpoint, device="mps")
    else:
        from tiny_eyes.v2_model_server import MLXEngine

        engine = MLXEngine(args.checkpoint, mlx_path=args.mlx_path)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in _load_prompts():
        messages = [{"role": "system", "content": p["system"]},
                    {"role": "user", "content": p["user_content"]}]
        started = time.perf_counter()
        completion = engine.generate(_request(messages, 128))[0]
        rows.append({"kind": "reply", "id": p["id"], "task": p["task"], "seed": p["seed"],
                     "policy": p["policy"], "reply": completion.text,
                     "generated_tokens": completion.generated_tokens,
                     "prompt_tokens": completion.prompt_tokens,
                     "seconds": round(time.perf_counter() - started, 2)})
        print(json.dumps({k: rows[-1][k] for k in ("id", "reply", "prompt_tokens")}), flush=True)

    long_text = _long_text(engine.tokenizer, LONG_PROMPT_TOKENS)
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [{"type": "text", "text": long_text +
                                              "\nReply with the id of the first button."}]}]
    engine.generate(_request(messages, 1))  # warm-up: compile and allocate
    t0 = time.perf_counter()
    first = engine.generate(_request(messages, 1))[0]
    ttft = time.perf_counter() - t0
    t0 = time.perf_counter()
    full = engine.generate(_request(messages, DECODE_TOKENS))[0]
    total = time.perf_counter() - t0
    decode_s = max(total - ttft, 1e-9)
    rows.append({"kind": "speed", "prompt_tokens": full.prompt_tokens,
                 "prefill_tps": round(full.prompt_tokens / ttft, 1),
                 "ttft_s": round(ttft, 3), "decode_tokens": DECODE_TOKENS,
                 "decode_tps": round((full.generated_tokens - first.generated_tokens) / decode_s, 1),
                 "engine": args.engine})
    with out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps({**row, "engine": args.engine}, ensure_ascii=False) + "\n")
    print(json.dumps(rows[-1]), flush=True)


def cmd_compare(a: str, b: str) -> None:
    def load(path):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
        return {r["id"]: r for r in rows if r["kind"] == "reply"}, [r for r in rows if r["kind"] == "speed"]

    left, speed_a = load(a)
    right, speed_b = load(b)
    same = 0
    for pid in left:
        equal = left[pid]["reply"] == right[pid]["reply"]
        same += equal
        print(f"{pid} {'SAME' if equal else 'DIFF'} {left[pid]['task']} seed={left[pid]['seed']} "
              f"[{left[pid]['policy']}]\n   A: {left[pid]['reply'][:120]!r}\n   B: {right[pid]['reply'][:120]!r}")
    print(f"greedy replies identical: {same}/{len(left)}")
    for label, speed in (("A", speed_a), ("B", speed_b)):
        for s in speed:
            print(f"speed {label} ({s['engine']}): prompt {s['prompt_tokens']} tokens, prefill "
                  f"{s['prefill_tps']} tok/s (ttft {s['ttft_s']} s), decode {s['decode_tps']} tok/s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prompts")
    run = sub.add_parser("run")
    run.add_argument("--engine", choices=["hf", "mlx"], required=True)
    run.add_argument("--checkpoint", default="runs/v2-smoke/hf")
    run.add_argument("--mlx-path", default="runs/v2-mlx/models/v2-smoke-hf-bf16")
    run.add_argument("--out", required=True)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("a")
    cmp_.add_argument("b")
    args = ap.parse_args()
    if args.cmd == "prompts":
        cmd_prompts()
    elif args.cmd == "run":
        cmd_run(args)
    else:
        cmd_compare(args.a, args.b)


if __name__ == "__main__":
    main()
