"""Build the SFT set from successful train-split episodes (teacher rollouts and the policy's own).

  build_sft_data.py OUT.jsonl IN.jsonl [IN.jsonl ...] [--per-family 10] [--min-webshop 1.0]

Inputs, any mix of (TINY_EYES_ACTION_FORMAT=tools only):
- GRPO agent-loop trajectories (runs/<run>/rollouts/episodes/traj_*.jsonl): "text" = the rendered
  ChatML conversation, "reward", "task", "seed";
- scripts/v2/miniwob_screen.py records: "messages" + "tools", "task", "seed", "result.reward"; image parts
  carry their pixels as {"type": "image", "png_b64": ...} (the screenshots the policy got);
- scripts/v2/webshop_rollouts.py records: "messages" + "tools", "task_id", "reward".

Kept: MiniWoB reward >= 1 on a train-side family with a train seed (< 100000: val/test/dev seeds
start at 100000/200000/300000), WebShop reward >= --min-webshop on a manifest train goal; never a
validation/test family of either MiniWoB manifest, never an episode with an image whose pixels are
missing (GRPO trajectories, older screen records) or a reply that is not one <think>...</think>
followed by exactly one <tool_call>. Duplicates
(same assistant turns) are dropped; at most --per-family episodes per task, in input order.

Output, one JSON line per episode (read by scripts/v2/sft_train.py):
  {"messages": [{"role": "system"|"user"|"assistant"|"tool", "content": str | [part, ...]}, ...],
   "tools": [<OpenAI tool schema>, ...], "task": str, "reward": float, "source": str}
A content is a list only when it holds images: [{"type": "image", "png_b64": str} | {"type": "text", "text": str}].
Assistant contents are the raw replies (<think>...</think> + one <tool_call>), the only loss tokens.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TURN = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>", re.S)
TOOL_RESPONSE = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.S)
REPLY = re.compile(r"<think>((?!</think>).)*</think>\s*<tool_call>((?!<tool_call>).)*</tool_call>\s*", re.S)
TOOLS_BLOCK = re.compile(r"<tools>\n(.*?)\n</tools>.*?</IMPORTANT>\n\n", re.S)


def held_out() -> tuple[set[str], set[str]]:
    """(MiniWoB train tasks of both manifests minus any validation/test task, WebShop train goals as webshop/goalN).

    An allowlist: a MiniWoB task in no split (e.g. an unassigned variant) is never kept."""
    train, bad = set(), set()
    for name in ("v2_miniwob_tasks.json", "v2_miniwob_tasks.proposed.json"):
        m = json.loads((ROOT / "manifests" / name).read_text())
        train |= {e["task_id"] for e in m.get("train", [])}
        bad |= {e["task_id"] for k in ("validation", "test") for e in m.get(k, [])}
    shop = json.loads((ROOT / "manifests/v2_webshop_tasks.json").read_text())
    return train - bad, {f"webshop/goal{e['task_id']}" for e in shop["train"]}


def parse_chatml(text: str) -> tuple[list[dict], list[dict]]:
    """Rendered Qwen tools-mode conversation -> (messages, tools), the inverse of the chat template."""
    messages, tools = [], []
    for role, content in TURN.findall(text):
        if role == "system" and (m := TOOLS_BLOCK.search(content)):
            tools = [json.loads(line) for line in m.group(1).splitlines() if line.strip()]
            content = content[m.end():]
        if role == "user" and content.startswith("<tool_response>"):
            messages += [{"role": "tool", "content": c} for c in TOOL_RESPONSE.findall(content)]
            continue
        messages.append({"role": role, "content": content})
    return messages, tools


def normalize(rec: dict, source: str) -> dict | None:
    """One input record -> output row (before the split/reward filter), or None if unusable."""
    if "text" in rec:
        if "<|vision_start|>" in rec["text"]:
            return None
        messages, tools = parse_chatml(rec["text"])
        task, reward = rec.get("task"), rec.get("reward")
    elif "messages" in rec:
        parts = [p for m in rec["messages"] if isinstance(m["content"], list) for p in m["content"]]
        if any(p.get("type") != "text" and not (p.get("type") == "image" and p.get("png_b64")) for p in parts):
            return None
        messages = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str)
                     or any(p["type"] == "image" for p in m["content"])
                     else "".join(p["text"] for p in m["content"])} for m in rec["messages"]]
        tools = rec.get("tools") or []
        if "task_id" in rec and "task" not in rec:  # webshop_rollouts.py
            task, reward = f"webshop/goal{rec['task_id']}", rec.get("reward")
        else:  # miniwob_screen.py
            task, reward = rec.get("task"), (rec.get("result") or {}).get("reward")
    else:
        return None
    replies = [m["content"] for m in messages if m["role"] == "assistant"]
    if not task or reward is None or not replies or not all(REPLY.fullmatch(r) for r in replies):
        return None  # every reply: one closed thought, then exactly one tool call (no forced-close spill)
    return {"messages": messages, "tools": tools, "task": task, "reward": float(reward),
            "source": source, "seed": rec.get("seed"), "split": rec.get("split")}


def keep(row: dict, train: set[str], shop_train: set[str], min_webshop: float) -> bool:
    task = row["task"]
    if task.startswith("webshop/"):  # a recorded split must agree: --indices can pair a train id with another split
        return task in shop_train and row["split"] in (None, "train") and row["reward"] >= min_webshop
    seed = row["seed"]
    return (task in train and row["split"] in (None, "train", "unassigned") and row["reward"] >= 1
            and seed is not None and 0 <= int(seed) < 100_000)


def build(paths: list[str], per_family: int = 10, min_webshop: float = 1.0) -> list[dict]:
    train, shop_train = held_out()
    out, seen, per = [], set(), Counter()
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            row = normalize(json.loads(line), str(path))
            if row is None or not keep(row, train, shop_train, min_webshop):
                continue
            key = (row["task"], json.dumps([m["content"] for m in row["messages"] if m["role"] == "assistant"]))
            if key in seen or per[row["task"]] >= per_family:
                continue
            seen.add(key)
            per[row["task"]] += 1
            row.pop("seed")
            row.pop("split")
            out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--per-family", type=int, default=10)
    ap.add_argument("--min-webshop", type=float, default=1.0, help="WebShop reward to keep (default: perfect)")
    args = ap.parse_args()
    rows = build(args.inputs, args.per_family, args.min_webshop)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} episodes, {len(Counter(r['task'] for r in rows))} tasks -> {args.out}")


if __name__ == "__main__":
    main()
