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
import html
from http.client import HTTPException
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from uuid import uuid4

TEMPERATURE = 0.8  # set by --temperature (eval uses 0: greedy)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_eyes.v2_obs import compress_observation  # noqa: E402
from tiny_eyes.v2_policy import (BID_ERROR, PROMPT_VERSION, SCREENSHOT_OFF_ERROR, SYSTEM,  # noqa: E402
                                 TOOLS_MODE, parse_observation_call, select_action,
                                 tool_reject_reason, user_message)
from tiny_eyes.v2_prompt_variants import tool_contract  # noqa: E402
from tiny_eyes.v2_demo.generate import split_thinking  # noqa: E402
from tiny_eyes.v2_rollouts import open_retry, render_webshop, webshop_request  # noqa: E402

MANIFEST = Path(__file__).resolve().parents[2] / "manifests" / "v2_webshop_tasks.json"
MAX_CONSECUTIVE_ERRORS = 8  # as miniwob_screen.py
INFRA_WAIT_S = float(os.environ.get("TINY_EYES_EVAL_INFRA_WAIT_S", "90"))  # per outage: covers a ~60 s tunnel drop
MAX_ATTEMPTS = 20  # hard cap per episode (each outage gets INFRA_WAIT_S, so bound the number of outages)


def is_infra(exc: Exception) -> bool:
    """Env/model transport failure or server 5xx (retry, then infra_error); anything else is the agent's."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500
    status = getattr(exc, "status", None)  # tiny_eyes.v2_model_client.ModelServerError
    if type(exc).__name__ == "ModelServerError" and isinstance(status, int):
        return status >= 500
    return isinstance(exc, (OSError, HTTPException))
HISTORY_EXCHANGES = 3  # text mode: keep the last N (observation, reply, result) turns in the prompt
# tools mode: the training contract (prompt + click/fill/done/read_element/find_text); text: frozen
SYSTEM_PROMPT, TOOLS = tool_contract("webshop", "none") if TOOLS_MODE else (SYSTEM, None)


SPLITS = ("train", "validation", "generalization_test", "test")


def http(method, url, data=None, timeout=120):
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, method=method)
    t0 = time.perf_counter()
    with open_retry(req, timeout) as r:
        page = r.read().decode("utf-8", "replace")
        final = r.geturl()
    return page, final, time.perf_counter() - t0


def instruction_of(page):
    m = re.search(r'id="instruction-text".*?<h4>.*?<br>\s*(.*?)</h4>', page, re.S)
    return html.unescape(re.sub(r"\s+", " ", m.group(1))).strip() if m else None


def reward_of(page):
    """WebShop's native reward, printed only on the purchase page."""
    m = re.search(r'id="reward">.*?<pre>\s*([-0-9.eE]+)\s*</pre>', page, re.S)
    return float(m.group(1)) if m else None


def run_episode(base, index, sample, sample_seed, sampler, max_decisions, split="unassigned",
                enable_thinking=False, started=None):
    sid = f"fixed_{uuid4().hex}_{index}"
    t0 = time.time()
    page, url, _ = http("GET", f"{base}/{sid}")
    instruction = instruction_of(page)
    goal = f"Buy one product that matches this instruction: {instruction}"
    episode = {"env": "webshop-small", "task_id": index, "split": split,
               "sample": sample, "prompt_version": PROMPT_VERSION, "sample_seed": sample_seed,
               "temperature": TEMPERATURE, "top_p": 0.95, "instruction": instruction, "decisions": [],
               "invalid": 0, "reward": 0.0, "terminal_reason": None}
    episode["thinking_token_counts"] = []
    episode["forced_close_decisions"] = 0
    history: list[dict] = []
    error = None
    result = None  # tools mode: the last action's result, sent with the next observation
    tool_context: list[str] = []  # tools mode: read_element/find_text output on this page
    for d in range(max_decisions):
        tree, elements = render_webshop(page, url)
        if TOOLS_MODE:  # as the training pool: compressed tree, observation tools on the full one
            compressed = compress_observation(tree)
            tree, obs_index = compressed.text, compressed.index
        user = user_message(goal, tree, url.replace(sid, "fixed_session"), error)
        if not TOOLS_MODE:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history,
                        {"role": "user", "content": [{"type": "text", "text": user}]}]
        else:  # as training: one user turn, then one tool turn per action (full history)
            if not history:
                history.append({"role": "user", "content": [{"type": "text", "text": user}]})
            elif result is not None:
                history.append({"role": "tool", "content": f"{result}\n\n{user}"})
            result = None
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history]
        reply, gen_tokens, prompt_tokens = sampler(messages, sample_seed + d)
        if TOOLS_MODE:  # full transcript for scripts/v2/build_sft_data.py
            episode["messages"], episode["tools"] = [*messages, {"role": "assistant", "content": reply}], TOOLS
        if started is not None:
            started.append(True)  # env and model both answered: a later outage gets a fresh retry budget
        thought_tokens = int(getattr(sampler, "last_thinking_tokens", 0))
        forced_close = bool(getattr(sampler, "last_forced_close", False))
        episode["thinking_token_counts"].append(thought_tokens)
        episode["forced_close_decisions"] += int(forced_close)
        thinking, action_reply = split_thinking(reply, enable_thinking)
        action, dropped = select_action(action_reply, "\n".join([tree, *tool_context]))
        item = {"turn": d, "reply": reply, "action": action, "dropped": dropped,
                "thinking": thinking,
                "thinking_tokens": thought_tokens, "forced_close": forced_close,
                "generated_tokens": gen_tokens, "prompt_tokens": prompt_tokens,
                "obs_chars": len(tree), "obs_tokens_est": len(tree) // 4}
        if getattr(sampler, "last_teacher_topk", None):  # TINY_EYES_TEACHER_TOPK: offline KD targets
            item["teacher_topk"] = sampler.last_teacher_topk
        call = parse_observation_call(action) if TOOLS_MODE and action else None
        if call is not None:  # read_element / find_text: no page change, result alone (as training)
            item["kind"] = "observation_tool"
            episode["decisions"].append(item)
            tool_context.append(obs_index.run_tool(call))
            history.extend([{"role": "assistant", "content": reply},
                            {"role": "tool", "content": tool_context[-1]}])
            continue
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
                    if exc.code >= 500:
                        raise  # the server failed: repeat the episode as after an outage
                    item["kind"], result = "invalid", f"action_error: HTTP {exc.code}"
        episode["decisions"].append(item)
        error = result if item["kind"] == "invalid" else None
        if TOOLS_MODE:  # the training loop's feedback; tool results last until the env answers
            if action is None:
                result, error = BID_ERROR, tool_reject_reason(action_reply, "\n".join([tree, *tool_context]))
            elif action == "get_screenshot()":
                result = error = SCREENSHOT_OFF_ERROR
            else:
                tool_context = []
                if error is not None:
                    result, error = BID_ERROR, "unsafe_or_invalid"
        if error is not None:
            episode["invalid"] += 1
            item["error"] = error
        if TOOLS_MODE:  # result goes out with the next observation; history length: see training
            history.append({"role": "assistant", "content": reply})
        else:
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
    episode["thinking_tokens"] = sum(episode["thinking_token_counts"])
    episode["forced_close_share"] = (episode["forced_close_decisions"] /
                                     max(1, len(episode["thinking_token_counts"])))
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
    ap.add_argument("--concurrency", type=int, default=1,
                    help="episodes in parallel (remote --model-url only; one sampler per thread)")
    ap.add_argument("--max-decisions", type=int, default=10)
    ap.add_argument("--out", default="results/v2/webshop_rollouts.jsonl")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--thinking", choices=["true", "false"],
                    default=os.environ.get("PILOT_ENABLE_THINKING", "false").lower())
    args = ap.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = int(os.environ.get(
            "PILOT_MAX_NEW_TOKENS", "512" if args.thinking == "true" else "128"))
    global TEMPERATURE
    TEMPERATURE = args.temperature
    manifest = json.loads(Path(args.manifest).read_text())
    indices = ([int(x) for x in args.indices.split(",")] if args.indices
               else [e["task_id"] for e in manifest[args.split]])
    if len(set(indices)) != len(indices) or set(indices) - {int(e["task_id"]) for e in manifest[args.split]}:
        raise SystemExit("--indices must be unique members of the selected split")
    enable_thinking = args.thinking == "true"
    if args.model_url:
        from tiny_eyes.v2_model_client import ModelClient, RemoteSampler, api_key_from_env

        client = ModelClient(args.model_url, model=args.model_name, api_key=api_key_from_env())
        client.tools = TOOLS  # tools mode: exactly the training tool list
        local = threading.local()  # the sampler keeps per-call stats (last_thinking_tokens)

        def get_sampler():
            if not hasattr(local, "s"):
                local.s = RemoteSampler(client, max_new_tokens=args.max_new_tokens,
                                        temperature=args.temperature, enable_thinking=enable_thinking)
            return local.s
    else:
        if args.concurrency > 1:
            raise SystemExit("--concurrency > 1 needs --model-url (the local sampler is single-threaded)")
        os.environ["PILOT_ENABLE_THINKING"] = str(enable_thinking).lower()
        from rollout_model import make_sampler

        sampler = make_sampler(args.checkpoint, model_url=None, model_name=args.model_name,
                               temperature=args.temperature)

        def get_sampler():
            return sampler
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor

    jobs = [(index, sample) for index in indices for sample in range(args.samples)]
    lock = threading.Lock()
    failures = [0]  # consecutive episode errors: a dead server or tunnel stops the run
    with out.open("w") as f:
        def one(job):
            index, sample = job
            # an infra exception (env/model server or tunnel down, 5xx; see is_infra) restarts the episode from scratch (new
            # session, same goal+seed) with backoff until INFRA_WAIT_S, then it is recorded as an infra error
            first_fail, delay = None, 2.0
            for attempt in range(MAX_ATTEMPTS):
                started = []
                try:
                    ep = run_episode(args.base, index, sample, index * 100000 + sample * 997,
                                     get_sampler(), args.max_decisions, args.split,
                                     enable_thinking=enable_thinking, started=started)
                    ep.update(enable_thinking=enable_thinking, max_new_tokens=args.max_new_tokens,
                              max_decisions=args.max_decisions, history="full" if TOOLS_MODE else "latest",
                              served_model=getattr(client, "model", args.model_name) if args.model_url else args.checkpoint)
                    break
                except Exception as exc:  # noqa: BLE001
                    if not is_infra(exc):  # an agent/parser bug is a scored failure, never hidden
                        print(json.dumps({"idx": index, "s": sample, "error": repr(exc)[:200]}), flush=True)
                        ep = {"env": "webshop-small", "task_id": index, "split": args.split, "sample": sample,
                              "reward": 0.0, "terminal_reason": "error", "decisions": [], "invalid": 0,
                              "error": f"{type(exc).__name__}: {exc}"[:200],
                              "context_overflow": bool(getattr(exc, "context_overflow", False))}
                        break
                    now = time.monotonic()
                    first_fail = None if started else first_fail  # budget per outage, not per episode
                    first_fail = first_fail or now
                    left = INFRA_WAIT_S - (now - first_fail)
                    print(json.dumps({"idx": index, "s": sample, "error": repr(exc)[:200]}), flush=True)
                    if left > 0 and attempt < MAX_ATTEMPTS - 1:
                        time.sleep(min(delay * random.uniform(0.75, 1.25), left))
                        delay = min(delay * 2, 30.0)
                        continue
                    with lock:
                        failures[0] += 1
                        f.write(json.dumps({"env": "webshop-small", "task_id": index, "split": args.split,
                                            "sample": sample, "infra_error": repr(exc)[:200]}) + "\n")
                        f.flush()
                        if failures[0] >= MAX_CONSECUTIVE_ERRORS:
                            raise SystemExit(f"{failures[0]} consecutive episode errors; last: {exc!r}")
                    return
            with lock:
                failures[0] = failures[0] + 1 if "error" in ep else 0
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")
                f.flush()
                if failures[0] >= MAX_CONSECUTIVE_ERRORS:
                    raise SystemExit(f"{failures[0]} consecutive episode errors; last: {ep['error']}")
                print(json.dumps({"idx": index, "s": sample, "reward": ep["reward"],
                                  "why": ep["terminal_reason"], "dec": len(ep["decisions"]),
                                  "invalid": ep["invalid"]}), flush=True)

        with ThreadPoolExecutor(max(1, args.concurrency)) as pool:
            list(pool.map(one, jobs))


if __name__ == "__main__":
    main()
