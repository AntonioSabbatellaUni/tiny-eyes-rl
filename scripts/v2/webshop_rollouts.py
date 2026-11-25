"""WebShop Small rollouts of the original Qwen3.5-0.8B under the frozen v2 prompt and parser.

Env: the tiny-eyes-webshop-small server (start it first, see results/v2/webshop_smoke.md),
driven over HTTP. Observation: render_webshop() of the page (text mode + BIDs). Actions: the
frozen parser's BID calls, mapped by webshop_request(). Reward: WebShop's native get_reward,
read from the purchase page; no purchase = 0.

Run (host, MPS model, one process at a time):
  PYTHONPATH=src HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 \
    runs/v2-smoke/venv/bin/python scripts/v2/webshop_rollouts.py \
    --base http://127.0.0.1:3300 --checkpoint runs/v2-smoke/hf
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
from pathlib import Path
from uuid import uuid4

TEMPERATURE = 0.8  # set by --temperature (eval uses 0: greedy)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_eyes.v2_policy import PROMPT_VERSION, SYSTEM, select_action, user_message  # noqa: E402
from tiny_eyes.v2_rollouts import render_webshop, webshop_request  # noqa: E402
from webshop_smoke import http, instruction_of, reward_of  # noqa: E402

MANIFEST = Path(__file__).resolve().parents[2] / "manifests" / "v2_webshop_tasks.json"
HISTORY_EXCHANGES = 3  # keep the last N (observation, reply, result) turns in the prompt


SPLITS = ("train", "validation", "generalization_test", "test")


def run_episode(base, index, sample, sample_seed, sampler, max_decisions, split="unassigned"):
    sid = f"fixed_{uuid4().hex}_{index}"
    t0 = time.time()
    page, url, _ = http("GET", f"{base}/{sid}")
    instruction = instruction_of(page)
    goal = f"Buy one product that matches this instruction: {instruction}"
    episode = {"env": "webshop-small", "task_id": index, "split": split,
               "sample": sample, "prompt_version": PROMPT_VERSION, "sample_seed": sample_seed,
               "temperature": TEMPERATURE, "top_p": 0.95, "instruction": instruction, "decisions": [],
               "invalid": 0, "reward": 0.0, "terminal_reason": None}
    history: list[dict] = []
    error = None
    for d in range(max_decisions):
        tree, elements = render_webshop(page)
        user = user_message(goal, tree, url.replace(sid, "fixed_session"), error)
        messages = [{"role": "system", "content": SYSTEM}, *history,
                    {"role": "user", "content": [{"type": "text", "text": user}]}]
        reply, gen_tokens, prompt_tokens = sampler(messages, sample_seed + d)
        action, dropped = select_action(reply, tree)
        item = {"turn": d, "reply": reply, "action": action, "dropped": dropped,
                "generated_tokens": gen_tokens, "prompt_tokens": prompt_tokens,
                "obs_chars": len(tree), "obs_tokens_est": len(tree) // 4}
        if action == "done()":
            item["kind"] = "done"
            episode["decisions"].append(item)
            episode["terminal_reason"] = "agent_done"
            break
        if action is None:
            item["kind"], result = "invalid", "unsafe_or_invalid"
        elif action == "get_screenshot()":
            item["kind"], result = "invalid", "screenshots are not available in this run"
        else:
            req = webshop_request(action, elements)
            if req is None:
                item["kind"], result = "invalid", "no WebShop action for this BID"
            elif req.get("noop"):
                item["kind"], result = "focus", "Action executed."
            else:
                item["kind"] = "search" if req["search"] else "click"
                data = {"search_query": req["search"]} if req["search"] else None
                target = urllib.parse.urljoin(base + "/", req["target"] or url)
                try:
                    page, url, _ = http(req["method"], target, data)
                    result = "Action executed."
                except urllib.error.HTTPError as exc:  # a link the server does not serve: rejected
                    item["kind"], result = "invalid", f"action_error: HTTP {exc.code}"
        episode["decisions"].append(item)
        if item["kind"] == "invalid":
            episode["invalid"] += 1
            item["error"] = error = result
        else:
            error = None
        history.extend([{"role": "user", "content": user},
                        {"role": "assistant", "content": reply},
                        {"role": "tool", "content": result}])
        history = history[-3 * HISTORY_EXCHANGES:]
        r = reward_of(page)  # only the purchase page carries WebShop's native reward
        if r is not None:
            episode["reward"] = float(r)
            episode["terminal_reason"] = "purchased"
            break
    else:
        episode["terminal_reason"] = "max_decisions"
    episode["final_url"] = url
    episode["duration_s"] = round(time.time() - t0, 2)
    return episode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default="runs/v2-smoke/hf",
                    help="local HF checkpoint (ignored with --model-url)")
    ap.add_argument("--model-url", default=None,
                    help="OpenAI-compatible model server, e.g. http://host.internal:8100/v1 "
                         "(scripts/v2/model_server_up.sh). Token from TINY_EYES_MODEL_TOKEN.")
    ap.add_argument("--model-name", default=None, help="served model id (default: discovered)")
    ap.add_argument("--base", default="http://127.0.0.1:3300")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--split", choices=SPLITS, required=True,
                    help="manifest split: train, validation, generalization_test or test")
    ap.add_argument("--indices", default="", help="comma list; default = every manifest entry of the split")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--max-decisions", type=int, default=10)
    ap.add_argument("--out", default="results/v2/webshop_rollouts.jsonl")
    ap.add_argument("--temperature", type=float, default=0.8)
    args = ap.parse_args()
    global TEMPERATURE
    TEMPERATURE = args.temperature
    manifest = json.loads(Path(args.manifest).read_text())
    indices = ([int(x) for x in args.indices.split(",")] if args.indices
               else [e["task_id"] for e in manifest[args.split]])
    from rollout_model import make_sampler
    sampler = make_sampler(args.checkpoint, model_url=args.model_url, model_name=args.model_name,
                           temperature=args.temperature)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for index in indices:
            for sample in range(args.samples):
                seed = index * 100000 + sample * 997
                ep = run_episode(args.base, index, sample, seed, sampler, args.max_decisions,
                                 args.split)
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")
                f.flush()
                print(json.dumps({"idx": index, "s": sample, "reward": ep["reward"],
                                  "why": ep["terminal_reason"], "dec": len(ep["decisions"]),
                                  "invalid": ep["invalid"]}), flush=True)


if __name__ == "__main__":
    main()
