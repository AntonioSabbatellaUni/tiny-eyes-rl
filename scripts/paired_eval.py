"""Greedy eval of one checkpoint on fixed seeds, one JSON line per episode (for paired tests).

Same episode code as training (run_episode, HttpEnv, pool leases); the policy is a vLLM
OpenAI-compatible server started separately (`vllm serve MODEL --port 8000`).

  python scripts/paired_eval.py --model /workspace/hf_pilot1_step20 --out runs/eval/step20.jsonl
  --old-ids reproduces the pre-fix id resolution for multi-action replies.
Resumable: episodes already in --out are skipped.
"""
import argparse
import asyncio
import json
import os
import time
import urllib.request

from transformers import AutoTokenizer

from tiny_eyes.prompt import sample_variant
from tiny_eyes.train.episode import EnvError, EpisodeConfig, HttpEnv, run_episode

TASKS = ["miniwob.click-button", "miniwob.click-link", "miniwob.enter-text"]


def post(url, body, timeout=700):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


class OldIds(HttpEnv):
    async def step(self, action, same_reply=False):
        return await super().step(action, False)


async def main(a):
    tok = AutoTokenizer.from_pretrained(a.model)
    served = a.served_name or a.model

    async def generate(ids, max_tokens, stop_ids):
        body = {"model": served, "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0,
                "stop_token_ids": stop_ids, "skip_special_tokens": False}
        out = await asyncio.to_thread(post, a.llm + "/v1/completions", body)
        return tok.encode(out["choices"][0]["text"], add_special_tokens=False)

    done = set()
    if os.path.exists(a.out):
        done = {(r["task"], r["seed"]) for r in map(json.loads, open(a.out))}
    s0, s1 = map(int, a.seeds.split("-"))
    todo = [(t, s) for t in a.tasks for s in range(s0, s1 + 1) if (t, s) not in done]
    print(f"{len(todo)} episodes to run ({len(done)} already done)", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    f, sem, t0, n = open(a.out, "a"), asyncio.Semaphore(a.concurrency), time.time(), [0, 0]

    async def one(task, seed):
        async with sem:
            url = (await asyncio.to_thread(lambda: json.load(urllib.request.urlopen(a.pool + "/lease", timeout=700))))["url"]
            try:
                env = (OldIds if a.old_ids else HttpEnv)(url)
                first = await env.reset(task, seed)
                variant, fmt = sample_variant(seed, True)  # held-out prompt, as in training val
                cfg = EpisodeConfig(think_budget=a.think, max_turns=6, max_response_tokens=4096,
                                    variant=variant, fmt=fmt, seed=seed)
                ep = await run_episode(generate, env, tok, first["goal"], first["obs"], cfg)
                row = {"task": task, "seed": seed, "success": ep.reward > 0, "turns": ep.turns,
                       "natural": ep.natural_finishes, "invalid": ep.invalid_actions,
                       "zooms": ep.zooms, "goal": first["goal"], "log": ep.log}
            except EnvError as e:
                row = {"task": task, "seed": seed, "success": None, "error": str(e)}
            finally:
                await asyncio.to_thread(post, a.pool + "/release", {"url": url})
            f.write(json.dumps(row) + "\n")
            f.flush()
            n[0] += 1
            n[1] += bool(row.get("success"))
            if n[0] % 20 == 0:
                print(f"{n[0]}/{len(todo)} done, {n[1]} ok, {time.time() - t0:.0f}s", flush=True)

    await asyncio.gather(*(one(t, s) for t, s in todo))
    print(f"finished {n[0]} episodes, {n[1]} ok, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF path/id (tokenizer + served model name)")
    ap.add_argument("--served-name", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--llm", default="http://127.0.0.1:8000")
    ap.add_argument("--pool", default="http://127.0.0.1:8900")
    ap.add_argument("--seeds", default="100020-100119")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--think", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=30)
    ap.add_argument("--old-ids", action="store_true")
    asyncio.run(main(ap.parse_args()))
