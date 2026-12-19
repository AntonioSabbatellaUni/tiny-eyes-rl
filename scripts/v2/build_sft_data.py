"""Build the SFT set from successful train-split episodes (teacher rollouts and the policy's own).

  build_sft_data.py OUT.jsonl IN.jsonl [IN.jsonl ...] [--per-family 10] [--min-webshop 1.0]

Inputs, any mix of (TINY_EYES_ACTION_FORMAT=tools only):
- GRPO agent-loop trajectories (runs/<run>/rollouts/episodes/traj_*.jsonl): "text" = the rendered
  ChatML conversation, "reward", "task", "seed";
- scripts/v2/miniwob_screen.py records: "messages" + "tools", "task", "seed", "result.reward"; image parts
  carry their pixels as {"type": "image", "png_b64": ...} (the screenshots the policy got);
- scripts/v2/webshop_rollouts.py records: "messages" + "tools", "task_id", "reward".
- scripts/v2/daytoday_bench.py --record-messages records: "decision_chats" + "tools", "task" (live/<id>), "split",
  "reward": one row per decision (its exact prompt + reply, only that reply supervised). The final "messages"
  history is never trained on (it summarizes earlier pages with the actions taken: target leakage), so
  live records without decision_chats (older format) are skipped.

Kept: MiniWoB reward >= 1 on a train-side family with a train seed (< 100000: val/test/dev seeds
start at 100000/200000/300000), WebShop reward >= --min-webshop on a manifest train goal; never a
validation/test family of either MiniWoB manifest, live (live/<id>) reward >= 1 only for an id of
the live train manifest (--live-manifest) with split "train", never a dev/test bench id (dNN/tNN), never an episode with an image whose pixels are
missing (GRPO trajectories, older screen records) or a reply that is not one <think>...</think>
followed by exactly one <tool_call>. Duplicates
(same assistant turns) are dropped; at most --per-family episodes per task, in input order.

Output, one JSON line per episode (read by scripts/v2/sft_train.py):
  {"messages": [{"role": "system"|"user"|"assistant"|"tool", "content": str | [part, ...]}, ...],
   "tools": [<OpenAI tool schema>, ...], "task": str, "reward": float, "source": str}
A content is a list only when it holds images: [{"type": "image", "png_b64": str} | {"type": "text", "text": str}].
Assistant contents are the raw replies (<think>...</think> + one <tool_call>), the only loss tokens.
Records collected with TINY_EYES_TEACHER_TOPK add "teacher_topk": one entry per assistant turn (None or
the decision's top-K segments) for sft_train.py --kd-alpha.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tiny_eyes.v2_policy import tool_call_to_action

TURN = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>", re.S)
TOOL_RESPONSE = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.S)
REPLY = re.compile(r"<think>((?!</think>).)*</think>\s*<tool_call>((?!<tool_call>).)*</tool_call>\s*", re.S)
TOOLS_BLOCK = re.compile(r"<tools>\n(.*?)\n</tools>.*?</IMPORTANT>\n\n", re.S)
LIVE_MANIFEST = ROOT / "manifests" / "v2_live_train_tasks.json"
BENCH_ID = re.compile(r"live/[dt]\d+")  # the day-to-day dev/test ids: never training data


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


def live_train(path: str | Path = LIVE_MANIFEST) -> set[str]:
    """Live train tasks as live/<id>; empty when the manifest is absent (then no live row is kept)."""
    if not Path(path).exists():
        return set()
    tasks = json.loads(Path(path).read_text())["tasks"]
    return {f"live/{t['id']}" for t in tasks if t.get("split") == "train"}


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
    result = rec.get("result") or {}
    if (rec.get("infra_error") or rec.get("error") or result.get("error")
            or result.get("context_overflow") or rec.get("context_overflow")):
        return None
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
        elif str(rec.get("task")).startswith("live/"):  # daytoday_bench.py --record-messages
            task, reward = rec["task"], rec.get("reward")
        else:  # miniwob_screen.py
            task, reward = rec.get("task"), (rec.get("result") or {}).get("reward")
    else:
        return None
    replies = [m["content"] for m in messages if m["role"] == "assistant"]
    if not task or reward is None or not replies or not all(REPLY.fullmatch(r) for r in replies):
        return None  # every reply: one closed thought, then exactly one tool call (no forced-close spill)
    mask = list(rec.get("mask_assistant", []))  # live decision rows: earlier turns masked
    if rec.get("fault"):
        steps = rec.get("actions", [])
        n = {"stale-click": 1, "repeat-focus": 2}.get(rec["fault"])
        if not n or len(steps) != len(replies) or len(steps) <= n:
            return None
        if any(not steps[i].get("injected") or steps[i].get("reply") != replies[i] for i in range(n)):
            return None
        if n == 1 and not steps[0].get("rejected"):
            return None
        if n == 2 and (not steps[1].get("unchanged") or steps[0].get("action") != steps[1].get("action")
                       or not re.fullmatch(r"click\('\d+'\)", steps[0].get("action") or "")
                       or replies[0] != replies[1]
                       or any(s.get("rejected") for s in steps[:2])):
            return None
        mask = list(range(n))
    steps = rec.get("decisions") or rec.get("actions")
    steps = steps if isinstance(steps, list) else []  # daytoday stores an action count
    teacher = [s.get("teacher_topk") if isinstance(s, dict) else None for s in steps] \
        if len(steps) == len(replies) else []
    return {"messages": messages, "tools": tools, "task": task, "reward": float(reward),
            "mask_assistant": mask, "fault": rec.get("fault"), "sample_seed": rec.get("sample_seed"),
            "prompt_version": rec.get("prompt_version"), "served_model": rec.get("served_model"),
            "source": source, "seed": rec.get("seed"), "split": rec.get("split"),
            **({"teacher_topk": teacher} if any(teacher) else {})}


def keep(row: dict, train: set[str], shop_train: set[str], min_webshop: float,
         live: set[str] = frozenset()) -> bool:
    task = row["task"]
    if task.startswith("live/"):
        return (task in live and not BENCH_ID.fullmatch(task) and row["split"] == "train"
                and row["reward"] >= 1)
    if task.startswith("webshop/"):  # a recorded split must agree: --indices can pair a train id with another split
        return task in shop_train and row["split"] in (None, "train") and row["reward"] >= min_webshop
    seed = row["seed"]
    return (task in train and row["split"] in (None, "train", "unassigned") and row["reward"] >= 1
            and seed is not None and 0 <= int(seed) < 100_000)


def build(paths: list[str], per_family: int = 10, min_webshop: float = 1.0, *,
          best_of: bool = False, live_manifest: str | Path = LIVE_MANIFEST) -> list[dict]:
    train, shop_train = held_out()
    live = live_train(live_manifest)
    out, seen, per = [], set(), Counter()
    winners = {}
    cohorts = set()
    old_live = 0
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            recs, decision_rows = [rec], False
            if str(rec.get("task")).startswith("live/"):
                old_live += "decision_chats" not in rec
                # resample harness: some calls were rejected alternates, so only the legacy harness's calls
                # are all decisions; a budget-forced close is not a reply to imitate
                recs = [] if rec.get("harness", "legacy") != "legacy" else [
                    {**rec, **_turn(d["messages"], d["reply"])} for d in rec.get("decision_chats", [])
                    if not d.get("forced_close")]
                decision_rows = True  # one episode -> many rows: the per-task cap counts episodes
            episode_counted = False
            for rec in recs:
                row = normalize(rec, str(path))
                if row is None or not keep(row, train, shop_train, min_webshop, live):
                    continue
                if best_of:
                    # Only fresh screen/rollout records carry per-decision evidence.
                    steps = rec.get("actions") or rec.get("decisions") or []
                    if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
                        continue  # live day-to-day records keep actions as strings and decisions as a count
                    replies = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
                    if len(steps) != len(replies) or not steps:
                        continue
                    if any(step.get("kind") == "invalid" or step.get("rejected") or step.get("error")
                           for step in steps[len(row["mask_assistant"]):]):
                        continue
                    actions = tuple(tool_call_to_action(r.split("</think>", 1)[1]) for r in replies)
                    if None in actions or any(a == b == c for a, b, c in zip(actions, actions[1:], actions[2:])):
                        continue
                    cohorts.add(bool(row["fault"]))
                    if len(cohorts) > 1:
                        raise ValueError("Select injected and clean cohorts separately")
                    group = (row["task"], None if row["task"].startswith("webshop/") else row["seed"])
                    rank = (len(actions), sum(map(len, replies)), str(row["sample_seed"]))
                    if group not in winners or rank < winners[group][0]:
                        winners[group] = (rank, row)
                    continue
                # decision rows: the same reply on another page is another row, so the prompt is in the key
                key = (row["task"], hashlib.sha1(json.dumps(row["messages"], sort_keys=True).encode()).hexdigest()
                       if decision_rows else json.dumps([m["content"] for m in row["messages"] if m["role"] == "assistant"]))
                if key in seen or (per[row["task"]] >= per_family and not episode_counted):
                    continue
                seen.add(key)
                if not episode_counted:
                    per[row["task"]] += 1
                    episode_counted = decision_rows
                out.append(row)
    if old_live:
        print(f"skipped {old_live} live records without decision_chats (old --record-messages format)",
              file=sys.stderr)
    for group in sorted(winners):
        _, row = winners[group]
        if per[row["task"]] < per_family:
            out.append(row)
            per[row["task"]] += 1
    return out


def balanced_batch(recoveries, teachers, shop):
    """A fixed-size experiment. Never silently backfill a weak source with easy rows."""
    rng = random.Random(0)
    result, seen, counts = [], set(), Counter()
    for name, rows in [("recovery", recoveries), ("teacher", teachers), ("shop", shop)]:
        rows = list(rows)
        rng.shuffle(rows)
        kept = 0
        for row in rows:
            task = row["task"]
            if task.startswith("webshop/") != (name == "shop"):
                continue
            if bool(row["fault"]) != (name == "recovery"):
                continue
            key = (task, row["seed"] if name != "shop" else None)
            if key in seen or counts[task] >= 12:
                continue
            seen.add(key)
            counts[task] += 1
            result.append({**row, "cohort": name})
            kept += 1
            if kept == 32:
                break
        if kept < 32:
            raise ValueError(f"{name} has {kept}/32 eligible distinct successes. Collect more before fitting.")
    return result


GOAL = re.compile(r"Goal: Buy one product that matches this instruction: (.*)")
ITEM = re.compile(r"Current URL: \S*/item_page/[^/]+/(\w+)/")
DONE = "<tool_call>\n<function=done>\n</function>\n</tool_call>"


def _text(m: dict) -> str:
    c = m["content"]
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c)


def _goal(m: dict, asin: str) -> dict:
    """Purchase goal -> navigation goal, in every message that repeats it."""
    # The ASIN alone: WebShop's synthetic instructions often name another category than the item (a tee
    # under "tuxedo shirts"), so "a product that matches this instruction" taught stops on mismatches.
    def sub(t):
        return GOAL.sub(f"Goal: Open the product page for {asin}.", t)

    c = m["content"]
    return {**m, "content": sub(c) if isinstance(c, str) else
            [{**p, "text": sub(p["text"])} if p["type"] == "text" else p for p in c]}


def stop_cut(row: dict, bought: bool = True) -> tuple[list[dict], list[dict], str, int] | None:
    """Purchase -> (prompt at the item's first page, prompt one page earlier, asin, index of that page).

    The item is the bought one (Buy Now page) or, with bought=False, the first item page opened."""
    msgs = row["messages"]
    pages = [(i, ITEM.search(_text(m))) for i, m in enumerate(msgs) if m["role"] in ("tool", "user")]
    items = [p.group(1) for _, p in pages if p][-1:] if bought else [p.group(1) for _, p in pages if p][:1]
    first = next((i for i, p in pages if p and p.group(1) == items[0]), None) if items else None
    if first is None or first < 2 or not GOAL.search(_text(msgs[1])):
        return None
    asin = items[0]
    prev = max(i for i, _ in pages if i < first)
    return ([_goal(m, asin) for m in msgs[:first + 1]], [_goal(m, asin) for m in msgs[:prev + 1]], asin, first)


def done_sft(shop: list[dict], mix: list[dict], out: Path, n_stop: int = 32, n_eval: int = 40) -> None:
    """Stop SFT rows on the goals already in the mix; a prompt-only stop eval on the other goals."""
    used = {r["task"] for r in mix}
    cuts = [(r, c) for r in shop if (c := stop_cut(r))]
    train = [(r, c) for r, c in cuts if r["task"] in used][:n_stop]
    held = [(r, c) for r, c in cuts if r["task"] not in used][:n_eval]
    if len(train) < n_stop or len(held) < n_eval:
        raise ValueError(f"{len(train)}/{n_stop} stop and {len(held)}/{n_eval} eval goals")
    stop = [{**r, "messages": c[0] + [{"role": "assistant", "content":
             f"<think>\nThe current URL is the product page for {c[2]}. The goal is reached, so the task "
             f"is finished.\n</think>\n\n{DONE}"}], "mask_assistant": [], "cohort": "stop"} for r, c in train]
    evals = [{"messages": c[i], "tools": r["tools"], "task": r["task"], "expected": label}
             for r, c in held for i, label in ((0, "stop"), (1, "continue"))]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("stop", stop), ("mix", mix + stop), ("stop_eval", evals)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{len(rows)} rows -> {out / name}.jsonl")


CLAIM = re.compile(r"goal (is |has been )?(reached|achieved|complete)|task is (finished|complete|done)|\bdone\b", re.I)


def _turn(prompt: list[dict], reply: str) -> list[dict]:
    """prompt + one supervised reply: every earlier assistant turn is masked."""
    return {"messages": prompt + [{"role": "assistant", "content": reply}],
            "mask_assistant": list(range(sum(m["role"] == "assistant" for m in prompt)))}


def contrast_sft(shop: list[dict], mix: list[dict], held: set[str], out: Path) -> None:
    """v3: open-stop / open-continue / buy-contrast rows on train goals; 3-kind stop eval on the held goals."""
    def stop(a):
        return f"<think>\nThe current URL is the product page for {a}. The goal is reached, so the task is finished.\n</think>\n\n{DONE}"

    def call(reply):
        return reply.split("</think>", 1)[1].lstrip()

    rows, evals = [], []
    for r in shop:
        base = {k: r[k] for k in ("tools", "task", "reward", "source", "split")}
        if r["task"] in held:
            if r["reward"] >= 1 and (c := stop_cut(r)):
                evals += [{**base, "messages": m, "expected": e, "kind": k, "asin": c[2]} for m, e, k in (
                    (c[0], "stop", "open_product"), (c[1], "continue", "open_search"),
                    (r["messages"][:c[3] + 1], "continue", "buy_product"))]
            continue
        c = stop_cut(r) if r["reward"] >= 1 else None
        if c and (o := stop_cut(r, bought=False)) and o[2] == c[2]:  # open rows only where the product is verified
            rows.append({**base, **_turn(o[0], stop(c[2])), "cohort": "open_stop", "asin": c[2]})
            if int(r["task"].removeprefix("webshop/goal")) % 2:  # about half, by goal id
                rows.append({**base, **_turn(o[1], f"<think>\nI will open the product page of {c[2]} to check it."
                             f"\n</think>\n\n{call(r['messages'][len(o[1])]['content'])}"),
                             "cohort": "open_continue", "asin": c[2]})
        msgs = r["messages"]
        for j in range(c[3] + 1, len(msgs)) if c else ():  # every step taken on the bought item's page
            if msgs[j]["role"] != "assistant" or not (p := ITEM.search(_text(msgs[j - 1]))) or p.group(1) != c[2]:
                continue
            reply = msgs[j]["content"]
            if CLAIM.search(reply.split("</think>", 1)[0]):
                reply = (f"<think>\nThis is the product page for {c[2]}. The goal is to buy it, "
                         f"so I take the next step.\n</think>\n\n{call(reply)}")
            rows.append({**base, **_turn(msgs[:j], reply), "cohort": "buy_contrast", "asin": c[2]})
    rows += [r for k in ("recovery", "teacher") for r in [r for r in mix if r.get("cohort") == k and r["task"] not in held][:8]]
    counts = {"train": dict(Counter(r["cohort"] for r in rows)), "eval": dict(Counter(e["kind"] for e in evals)),
              "eval_goals": len({e["task"] for e in evals})}
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", rows), ("stop_eval", evals)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
    (out / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--astra-mix", action="store_true",
                    help="Three raw inputs in order: recovery probes, teacher screen, perfect shop rollouts")
    ap.add_argument("--best-of", action="store_true", help="Shortest clean success per task and seed")
    ap.add_argument("--per-family", type=int, default=10)
    ap.add_argument("--live-manifest", default=str(LIVE_MANIFEST), help="live train task allowlist")
    ap.add_argument("--min-webshop", type=float, default=1.0, help="WebShop reward to keep (default: perfect)")
    ap.add_argument("--done-sft", action="store_true",
                    help="OUT is a dir; inputs: raw perfect shop rollouts, then an existing mix.jsonl")
    ap.add_argument("--contrast", action="store_true",
                    help="with --done-sft: v3 set; a third input, a stop_eval.jsonl, names the held-out goals")
    args = ap.parse_args()
    if args.done_sft and args.contrast:
        shop, mix, held = args.inputs
        return contrast_sft(build(shop.split(","), 2, 1.0), [json.loads(line) for line in open(mix)],  # perfect, <=2 per goal
                            {json.loads(line)["task"] for line in open(held)}, Path(args.out))
    if args.done_sft:
        shop, mix = args.inputs
        return done_sft(build([shop], 1, best_of=True), [json.loads(line) for line in open(mix)], Path(args.out))
    if args.astra_mix:
        if len(args.inputs) != 3 or args.best_of or args.min_webshop != 1.0:
            ap.error("--astra-mix requires exactly three raw sources and default reward filter")
        rows = balanced_batch(*(build([path], 12, best_of=True) for path in args.inputs))
    else:
        rows = build(args.inputs, args.per_family, args.min_webshop, best_of=args.best_of,
                     live_manifest=args.live_manifest)
    if not rows:
        raise SystemExit("No usable episodes. No output written.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} episodes, {len(Counter(r['task'] for r in rows))} tasks -> {args.out}")


if __name__ == "__main__":
    main()
