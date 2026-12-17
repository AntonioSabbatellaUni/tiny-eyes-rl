"""On-policy distillation (GKD-style): LoRA on the student's OWN rollouts, scored token by token by the teacher.

PREPARED, NOT YET RUN on a GPU (only --dry-run and the unit tests have run). Runbook: docs/V2_PILOT_RUNBOOK.md §14.

  gkd_train.py --init DIR --data ROLLOUTS.jsonl [...] --teacher-url URL --teacher-tokenizer DIR --out DIR
  gkd_train.py --dry-run          # fake student, processor and teacher on CPU, no weights, no network

DATA: raw records of scripts/v2/miniwob_screen.py / webshop_rollouts.py run with --model-url = the student
(tools mode, thinking on), any reward. build_sft_data.normalize() turns them into SFT rows and drops malformed
replies; the train-split guard of build_sft_data.keep() applies (reward ignored).
Per episode: sft_train.encode() renders it with the student's chat template (loss tokens = assistant turns);
the teacher (vLLM) gets the SAME conversation on /v1/chat/completions with prompt_logprobs=K and
return_token_ids, so it returns its top-K log-probs at every prompt position. The chat endpoint is used (not
/v1/completions with token ids) because the episodes carry screenshots, which only the chat endpoint takes.
Loss per assistant token: KL(teacher top-K renormalized || student restricted to those ids) (forward; --reverse-kl
for KL(student || teacher)), plus --ce-weight x the student's CE on its own token (default 0).

Shared token ids are assumed (Qwen3.5-0.8B and Qwen3.5-35B-A3B-FP8 ship one tokenizer): startup asserts the two
vocabularies are equal, and each episode is skipped unless the teacher's prompt token ids equal the student's
(images expanded), so a template or image-processor difference never misaligns the loss.
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sft_data import held_out, keep, normalize  # noqa: E402
from sft_train import encode  # noqa: E402
from tiny_eyes.v2_model_client import ModelClient, api_key_from_env, to_wire  # noqa: E402


def topk_kl(student_logits, ids, teacher_logprobs, mask, reverse: bool = False):
    """Per-position KL over the teacher's top-K ids, both sides renormalized on that set. Returns [N] >= 0.

    student_logits [N, V]; ids, teacher_logprobs, mask [N, K] (mask False = padding: a position may carry K or
    K+1 ids, vLLM adds the actual token when it is outside the top K).
    """
    # unify with sft_train KD after both merge
    import torch

    def norm(lp):
        lp = lp.float().masked_fill(~mask, -1e9)
        return lp - lp.logsumexp(-1, keepdim=True)
    s = norm(torch.log_softmax(student_logits.float(), -1).gather(-1, ids))
    t = norm(teacher_logprobs)
    a, b = (s, t) if reverse else (t, s)
    return (a.exp() * (a - b) * mask).sum(-1)


def teacher_request(row: dict, model: str, k: int) -> dict:
    """Chat body that scores the whole episode (assistant turns included) without generating."""
    def part(p):
        return {"type": "image", "png": base64.b64decode(p["png_b64"])} if p["type"] == "image" else p
    messages = [{**m, "content": m["content"] if isinstance(m["content"], str) else [part(p) for p in m["content"]]}
                for m in row["messages"]]
    body = {"model": model, "messages": to_wire(messages), "max_tokens": 1, "temperature": 0.0,
            "add_generation_prompt": False, "continue_final_message": False, "prompt_logprobs": k,
            "return_token_ids": True, "skip_special_tokens": False,
            "chat_template_kwargs": {"enable_thinking": True}}
    if row.get("tools"):
        body.update(tools=row["tools"], tool_choice="none")  # as v2_model_client: template renders them
    return body


def vllm_teacher(client: ModelClient, k: int):
    """row -> (prompt token ids, prompt_logprobs: [None | {str(id): {"logprob": float, ...}}] per position)."""
    def score(row):
        data = client._request("POST", "/v1/chat/completions", teacher_request(row, client.served_model(), k))
        return data["prompt_token_ids"], data["prompt_logprobs"]
    return score


def episode_loss(model, inputs, labels, teacher_ids, teacher_lps, device, reverse=False, ce_weight=0.0):
    """(loss, kl, ce) on the assistant tokens; teacher_lps[t] scores token t, predicted by the logits at t-1."""
    import torch

    pos = [t for t, label in enumerate(labels) if label != -100]
    entries = [[(int(i), v["logprob"]) for i, v in teacher_lps[t].items()] for t in pos]
    width = max(map(len, entries))
    ids = torch.tensor([[i for i, _ in e] + [0] * (width - len(e)) for e in entries], device=device)
    lps = torch.tensor([[lp for _, lp in e] + [0.0] * (width - len(e)) for e in entries], device=device)
    mask = torch.tensor([[True] * len(e) + [False] * (width - len(e)) for e in entries], device=device)
    logits = model(**{n: v.to(device) for n, v in inputs.items()}).logits[0, [t - 1 for t in pos]]
    kl = topk_kl(logits, ids, lps, mask, reverse).mean()
    ce = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([labels[t] for t in pos], device=device))
    return kl + ce_weight * ce, kl.item(), ce.item()


def preflight(processor, teacher, row) -> None:
    """Score one row before loading the student: a template or image-processor mismatch would skip every episode."""
    ids, want = teacher(row)[0], encode(processor, row)[0]["input_ids"][0].tolist()
    if ids != want:
        at = next((i for i, (a, b) in enumerate(zip(ids, want)) if a != b), min(len(ids), len(want)))
        raise SystemExit(f"preflight: teacher token ids differ from the student's at position {at} "
                         f"(lengths {len(ids)} vs {len(want)}): every episode would be skipped")


def train(model, processor, teacher, rows, args, device) -> Counter:
    """Returns the skip counts; the caller saves the completed work before failing on them."""
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.epochs * len(rows) // args.grad_accum or 1
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 10)))
    model.train()
    step, done, seen, skipped, stats = 0, 0, 0, Counter(), Counter()
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(rows)
        for k, row in enumerate(rows, 1):
            inputs, labels = encode(processor, row)
            teacher_ids, teacher_lps = teacher(row)  # scored now: the online loop has one epoch per round
            seen += 1
            if teacher_ids != inputs["input_ids"][0].tolist():
                skipped["teacher/student token ids differ"] += 1
                if seen == 10 and sum(skipped.values()) == 10:
                    raise SystemExit(f"aborting: the first 10 episodes were all skipped: {dict(skipped)}")
            else:
                loss, kl, ce = episode_loss(model, inputs, labels, teacher_ids, teacher_lps, device,
                                            args.reverse_kl, args.ce_weight)
                loss.backward()  # averaged over the group's non-skipped episodes at the step
                stats.update(kl=kl, ce=ce)
                done += 1
            if (k % args.grad_accum == 0 or k == len(rows)) and done:
                for p in params:
                    if p.grad is not None:
                        p.grad /= done
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                print(json.dumps({"epoch": epoch, "step": step, "episodes": done,
                                  "kl": round(stats["kl"] / max(done, 1), 4),
                                  "ce": round(stats["ce"] / max(done, 1), 4), "skipped": dict(skipped)}), flush=True)
                done, stats = 0, Counter()
    return skipped


def check_vocab(student_tok, teacher_tok) -> None:
    if student_tok.get_vocab() != teacher_tok.get_vocab():
        raise SystemExit("student and teacher tokenizers differ: top-K ids would not mean the same tokens")


def dry_run(args) -> None:
    """End to end on CPU: char-level processor, a 2-layer toy student, a fixed random teacher."""
    import torch

    class Tok:
        def __call__(self, text, **_):
            return {"input_ids": [ord(c) % 256 for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

        def convert_tokens_to_ids(self, token):
            return -1  # no image placeholder in the fake rows

        def get_vocab(self):
            return {chr(i): i for i in range(256)}

    class Proc:
        tokenizer, image_token = Tok(), "@"

        def apply_chat_template(self, msgs, **_):
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)

        def __call__(self, text, images, **_):
            return {"input_ids": torch.tensor([self.tokenizer(text[0])["input_ids"]])}

    class Student(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Embedding(256, 32), torch.nn.Linear(32, 256))

        def forward(self, input_ids):
            return type("Out", (), {"logits": self.net(input_ids)})

    g = torch.Generator().manual_seed(0)
    table = torch.log_softmax(torch.randn(256, 256, generator=g) * 3, -1)  # teacher: next token | current char

    def teacher(row):
        ids = Proc()(text=[Proc().apply_chat_template(row["messages"])], images=None)["input_ids"][0].tolist()
        lps = [None] + [{str(i): {"logprob": v} for v, i in zip(*(x.tolist() for x in table[prev].topk(args.topk)))} for prev in ids[:-1]]
        return ids, lps

    check_vocab(Proc.tokenizer, Proc.tokenizer)
    rows = [{"tools": [], "messages": [{"role": "user", "content": f"goal {i}"},
                                       {"role": "assistant", "content": f"<think>\nt{i}\n</think>\n\n<tool_call>x</tool_call>"}]}
            for i in range(4)]
    torch.manual_seed(args.seed)
    args.grad_accum = 2
    preflight(Proc(), teacher, rows[0])
    train(Student(), Proc(), teacher, rows, args, "cpu")
    print("dry run ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", help="student HF checkpoint dir (the one the rollouts were sampled from)")
    ap.add_argument("--data", nargs="+", help="student rollout JSONL files of this round")
    ap.add_argument("--teacher-url", help="vLLM serving the teacher (token from TINY_EYES_MODEL_TOKEN)")
    ap.add_argument("--teacher-tokenizer", help="dir/repo with the teacher's tokenizer files (vocab check)")
    ap.add_argument("--out")
    ap.add_argument("--topk", type=int, default=20, help="teacher prompt_logprobs (vLLM --max-logprobs, default 20)")
    ap.add_argument("--reverse-kl", action="store_true", help="KL(student || teacher) instead of forward KL")
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=8192, help="longer episodes are skipped, never cut")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preflight", action="store_true", help="score one row on the teacher, compare ids, exit")
    args = ap.parse_args()
    if args.topk <= 0 or args.grad_accum <= 0 or args.ce_weight < 0:
        ap.error("--topk and --grad-accum must be > 0, --ce-weight >= 0")
    if args.dry_run:
        return dry_run(args)
    if not all([args.init, args.data, args.teacher_url, args.teacher_tokenizer, args.out or args.preflight]):
        ap.error("--init, --data, --teacher-url, --teacher-tokenizer and --out are required")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    torch.manual_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.init, local_files_only=True)
    check_vocab(processor.tokenizer, AutoTokenizer.from_pretrained(args.teacher_tokenizer, local_files_only=True))
    train_tasks, shop_train = held_out()
    rows, skipped = [], Counter()
    for path in args.data:
        for line in Path(path).read_text().splitlines():
            row = normalize(json.loads(line), path)
            if row is None or not keep({**row, "reward": 1.0}, train_tasks, shop_train, 0.0):  # split guard only
                skipped["unusable or not train split"] += 1
                continue
            try:
                _, labels = encode(processor, row)
            except ValueError as e:
                skipped[str(e)[:80]] += 1
                continue
            if len(labels) > args.max_len:
                skipped[f"longer than --max-len {args.max_len}"] += 1
                continue
            rows.append(row)
    if not rows:
        raise SystemExit(f"no usable episode (skipped: {dict(skipped)})")
    print(f"{len(rows)} episodes, skipped: {dict(skipped)}", flush=True)
    teacher = vllm_teacher(ModelClient(args.teacher_url, api_key=api_key_from_env()), args.topk)
    preflight(processor, teacher, rows[0])
    print("preflight ok: teacher and student token ids match", flush=True)
    if args.preflight:
        return

    model = AutoModelForImageTextToText.from_pretrained(args.init, torch_dtype=torch.bfloat16,
                                                        local_files_only=True).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(  # as sft_train.py
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    model.print_trainable_parameters()
    skipped = train(model, processor, teacher, rows, args, "cuda")
    out = Path(args.out)
    model.merge_and_unload().save_pretrained(out, safe_serialization=True)
    processor.save_pretrained(out)
    for f in Path(args.init).glob("*preprocessor_config.json"):  # as sft_train.py / pull_pilot.sh
        shutil.copy(f, out)
    print(f"merged checkpoint -> {out}")
    if sum(skipped.values()) > len(rows) * args.epochs // 10:  # after the save: completed work is kept
        raise SystemExit(f"more than 10% of episodes skipped: {dict(skipped)}")


if __name__ == "__main__":
    main()
