"""LoRA SFT on successful episodes, loss only on assistant tokens; writes a merged HF checkpoint.

  sft_train.py --init DIR --data SFT.jsonl --out DIR [--rank 16] [--lr 5e-5] [--epochs 1]

DATA: one JSON line per episode, {"messages": [...], "tools": [...]} (scripts/v2/build_sft_data.py).
Each conversation is rendered with the init checkpoint's own processor chat template (tools, thinking
on) and its screenshots ({"type": "image", "png_b64"} parts) go through the same processor, so the SFT
input is what vLLM renders for the policy, images included. Loss tokens: every assistant turn
(<think>...</think>, the <tool_call> and the closing <|im_end|>); system, user and tool turns and all
image tokens are context only.
OUT gets the merged model + processor files, the same layout as the GRPO exports (box_vllm.sh serves it).

Why not veRL's SFT trainer: its multi-turn dataset reads tools from parquet (heterogeneous JSON
schemas do not survive the struct column) and its output needs a separate merge; this script is the
whole stage in one process on one GPU (0.8B + rank-16 LoRA, batch 1 + accumulation).
"""
from __future__ import annotations

import argparse
from collections import Counter
import base64
import io
import json
import random
import shutil
from pathlib import Path


def assistant_spans(render, messages: list[dict], tools: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    """(full text, [(start, end) char span of each assistant turn incl. its <|im_end|>]).

    render(messages, tools) -> str is the chat template. A prefix that does not render as a string
    prefix of the full text (the template rewrites history) raises ValueError.
    """
    text = render(messages, tools)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        upto = render(messages[: i + 1], tools)
        end = upto.rindex("<|im_end|>") + len("<|im_end|>")
        start = upto.rindex("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")
        if not text.startswith(upto[:end]):
            raise ValueError(f"turn {i}: chat template prefix mismatch")
        spans.append((start, end))
    return text, spans


def encode(processor, row: dict, turns: list | None = None) -> tuple[dict, list[int]]:
    """One SFT row -> (processor outputs, labels) with labels -100 outside the assistant turns.

    A ``turns`` list gets, per label, the assistant turn index it supervises (None elsewhere).

    The labels come from the text before image expansion; each <|image_pad|> placeholder then
    becomes as many -100 labels as the processor expands it into (grid t*h*w / merge_size**2)."""
    from PIL import Image

    images, messages = [], []
    for m in row["messages"]:
        if isinstance(m["content"], list):
            parts = []
            for p in m["content"]:
                if p["type"] == "image":
                    images.append(Image.open(io.BytesIO(base64.b64decode(p["png_b64"]))).convert("RGB"))
                    p = {"type": "image", "image": images[-1]}
                parts.append(p)
            m = {**m, "content": parts}
        messages.append(m)
    tok = processor.tokenizer

    def render(msgs, tools):
        return processor.apply_chat_template(msgs, tools=tools or None, tokenize=False, enable_thinking=True)

    text, spans = assistant_spans(render, messages, row.get("tools"))
    masked = set(row.get("mask_assistant", []))
    if not masked.issubset(range(len(spans))) or len(masked) >= len(spans):
        raise ValueError("invalid assistant supervision mask")
    spans = [(i, span) for i, span in enumerate(spans) if i not in masked]
    turns = [] if turns is None else turns
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    pad = tok.convert_tokens_to_ids(processor.image_token)
    inputs = processor(text=[text], images=images or None, return_tensors="pt")
    counts = iter((inputs["image_grid_thw"].prod(-1) // processor.image_processor.merge_size ** 2).tolist()
                  if images else [])
    labels = []
    for i, (s, _) in zip(enc["input_ids"], enc["offset_mapping"]):
        if i == pad:
            n = next(counts, None)
            if n is None:
                raise ValueError("more <|image_pad|> than images")
            labels += [-100] * n
            turns += [None] * n
        else:
            turn = next((t for t, (a, b) in spans if a <= s < b), None)
            labels.append(-100 if turn is None else i)
            turns.append(turn)
    if len(labels) != inputs["input_ids"].shape[1]:
        raise ValueError("image token expansion mismatch")
    if not any(label != -100 for label in labels):
        raise ValueError("no supervised assistant tokens")
    return inputs, labels


def kd_targets(labels: list[int], turns: list, teacher: list | None) -> tuple[list, int, int]:
    """Teacher top-K per supervised label -> ([(label position, ids, logprobs)], aligned, misaligned turns).

    teacher[t] is the top-K of assistant turn t: one [[id, [[id, logprob], ...]], ...] segment per
    teacher request (thought, then action). A segment counts only when its generated ids occur
    contiguously and in order in the turn's re-tokenized labels (the template's "<think>\n" is never generated);
    if one does not, the whole turn falls back to plain CE and counts as misaligned.
    """
    out, aligned, misaligned = [], 0, 0
    for t, segments in enumerate(teacher or []):
        if not segments:
            continue
        pos = [p for p, u in enumerate(turns) if u == t]
        if not pos:  # masked turn: no loss at all
            continue
        ids, found, start = [labels[p] for p in pos], [], 0
        for seg in segments:
            gen = [e[0] for e in seg]
            at = next((k for k in range(start, len(ids) - len(gen) + 1) if ids[k:k + len(gen)] == gen), None)
            if not gen or at is None:
                break
            start = at + len(gen)
            found += [(pos[at + j], [i for i, _ in e[1]], [lp for _, lp in e[1]]) for j, e in enumerate(seg)]
        else:
            out += found
            aligned += 1
            continue
        misaligned += 1
    return out, aligned, misaligned


def kd_loss(logits, labels, kd: list, alpha: float, temp: float = 1.0):
    """(1-alpha)*CE + alpha*T^2*KL(teacher top-K renormalized || student over the same K ids) on the
    kd positions, plain CE on the other supervised tokens; mean over supervised tokens.
    logits [T, V] and labels [T] (unshifted, -100 = no loss) of one sequence; alpha=0 is the HF loss."""
    import torch
    import torch.nn.functional as F

    logits, labels = logits[:-1].float(), labels[1:]
    if not alpha or not kd:
        return F.cross_entropy(logits, labels, ignore_index=-100)
    ce = F.cross_entropy(logits, labels, ignore_index=-100, reduction="none")
    k = max(len(ids) for _, ids, _ in kd)
    at = torch.tensor([p - 1 for p, _, _ in kd], device=logits.device)  # logits[p-1] predict labels[p]
    ids = torch.tensor([i + [0] * (k - len(i)) for _, i, _ in kd], device=logits.device)
    lps = torch.tensor([[max(x, -1e4) for x in lp] + [-1e4] * (k - len(lp)) for _, _, lp in kd],
                       device=logits.device)  # -1e4 = padding; vLLM's -9999 (-inf) stays a real id with ~0 teacher mass
    student = logits[at].gather(-1, ids) / temp
    student = student.masked_fill(lps <= -1e4, -1e4).log_softmax(-1)
    teacher = (lps / temp).log_softmax(-1)
    kl = (teacher.exp() * (teacher - student)).sum(-1) * temp ** 2
    return (ce.sum() + alpha * (kl - ce[at]).sum()) / (labels != -100).sum()


def ce_loss(model, inputs, labels: list[int]):
    """The HF loss (mean CE over supervised tokens), with logits computed only where a label needs them:
    full logits are length x vocabulary and do not fit on the GPU for long episodes."""
    import torch

    pos = [t for t, label in enumerate(labels) if label != -100 and t > 0]
    keep = torch.tensor([t - 1 for t in pos], device=model.device)  # logits[t-1] predict labels[t]
    logits = model(**{n: v.to(model.device) for n, v in inputs.items()}, logits_to_keep=keep).logits[0]
    target = torch.tensor([labels[t] for t in pos], device=model.device)
    return torch.nn.functional.cross_entropy(logits.float(), target)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="HF checkpoint dir (e.g. r10 = hf_v2tools-p2_step30)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5, help="LoRA lr (default 5e-5: mid of 1e-5..1e-4)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=8192, help="longer episodes are skipped, never cut")
    ap.add_argument("--audit-only", action="store_true", help="Encode and count labels without loading model weights")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kd-alpha", type=float, default=0.0,
                    help="weight of the top-K KL to the row's teacher_topk (0 = plain CE, rows unchanged)")
    ap.add_argument("--kd-temp", type=float, default=1.0)
    args = ap.parse_args()
    if not 0 <= args.kd_alpha <= 1:
        ap.error("--kd-alpha must be in [0, 1]")
    if args.kd_temp <= 0:
        ap.error("--kd-temp must be > 0")
    if not args.audit_only and not args.out:
        ap.error("--out is required for training")

    import torch
    from transformers import AutoProcessor

    torch.manual_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.init, local_files_only=True)

    examples, skipped, loss_tokens = [], Counter(), 0  # rows only: pixels are re-encoded per step (host RAM)
    kd_turns = Counter()
    longest, longest_len = None, 0
    for line in Path(args.data).read_text().splitlines():
        row = json.loads(line)
        try:
            turns = []
            _, labels = encode(processor, row, turns)
        except ValueError as e:  # includes bad base64 (binascii.Error)
            skipped[str(e)[:80]] += 1
            continue
        if len(labels) > args.max_len:
            skipped[f"longer than --max-len {args.max_len}"] += 1
            continue
        examples.append(row)
        if len(labels) > longest_len:
            longest, longest_len = row, len(labels)
        loss_tokens += sum(x != -100 for x in labels)
        if args.kd_alpha:
            _, aligned, misaligned = kd_targets(labels, turns, row.get("teacher_topk"))
            kd_turns.update(aligned=aligned, ce_fallback=misaligned)
    if not examples:
        raise SystemExit(f"no usable episode in {args.data} (skipped: {dict(skipped)})")
    print(f"{len(examples)} episodes, {loss_tokens} loss tokens, skipped: {dict(skipped)}", flush=True)
    if args.kd_alpha:
        print(f"KD turns (alpha {args.kd_alpha}, T {args.kd_temp}): {dict(kd_turns)}", flush=True)

    if args.audit_only:
        if skipped:
            raise SystemExit("Audit found skipped rows")
        return
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(args.init, torch_dtype=torch.bfloat16,
                                                        local_files_only=True).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    total = args.epochs * len(examples) // args.grad_accum or 1
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 10)))
    model.train()
    if not args.kd_alpha:  # run the longest episode first, so an out-of-memory error shows before any training
        ce_loss(model, *encode(processor, longest)).backward()
        opt.zero_grad()
        print(f"longest episode: {longest_len} tokens, peak GPU memory "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    training_steps = Path(args.out) / "training_steps.jsonl"  # not `out`: the loop reuses that name
    training_steps.parent.mkdir(parents=True, exist_ok=True)
    training_steps.write_text("")
    step, running = 0, 0.0
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(examples)
        for k, row in enumerate(examples, 1):
            turns = []
            inputs, labels = encode(processor, row, turns)
            group = min(args.grad_accum, len(examples) - (k - 1) // args.grad_accum * args.grad_accum)
            if args.kd_alpha:
                out = model(**{n: v.cuda() for n, v in inputs.items()})
                loss = kd_loss(out.logits[0], torch.tensor(labels).cuda(),
                               kd_targets(labels, turns, row.get("teacher_topk"))[0],
                               args.kd_alpha, args.kd_temp)
            else:
                loss = ce_loss(model, inputs, labels)
            (loss / group).backward()  # the last, partial accumulation group is averaged over its own size
            running += loss.item()
            if k % args.grad_accum == 0 or k == len(examples):
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                step_lr = opt.param_groups[0]["lr"]
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                line = json.dumps({"epoch": epoch, "step": step, "loss": round(running / group, 4),
                                   "lr": step_lr, "grad_norm": round(float(grad_norm), 4)})
                print(line, flush=True)
                with training_steps.open("a") as f:
                    f.write(line + "\n")
                running = 0.0
    out = Path(args.out)
    model.merge_and_unload().save_pretrained(out, safe_serialization=True)
    processor.save_pretrained(out)
    for f in Path(args.init).glob("*preprocessor_config.json"):  # as pull_pilot.sh: the merger skips them
        shutil.copy(f, out)
    print(f"merged checkpoint -> {out}")


if __name__ == "__main__":
    main()
