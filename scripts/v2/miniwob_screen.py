"""Frozen-prompt stochastic BrowserGym MiniWoB screen with on-demand screenshots.

Run with the local HF checkpoint and the existing tiny-eyes-env Docker image.
The browser worker serializes observations and actions only; screenshot pixels are
returned only in response to the model's explicit get_screenshot() request.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
_repo = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else None
sys.path.insert(0, "/tiny_eyes-src" if Path("/tiny_eyes-src").exists()
                else str(_repo / "src") if _repo else "")
from tiny_eyes.v2_policy import (CHAT_STOP_TOKENS, PROMPT_VERSION, SYSTEM, parse_reply,
                                 user_message)

# Split membership comes from the manifest so every reserved test family is refused,
# not just the ones listed in a local dict.
MANIFEST = _repo / "manifests" / "v2_miniwob_tasks.json" if _repo else None
_manifest = json.loads(MANIFEST.read_text()) if MANIFEST and MANIFEST.exists() else {}
TASK_SPLITS = {entry["task_id"]: split for split in ("train", "validation", "test")
               for entry in _manifest.get(split, [])}


@contextmanager
def _managed_worker(command: list[str]):
    worker = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, bufsize=1)
    try:
        yield worker
    except BaseException:
        worker.kill()
        worker.wait()
        raise
    finally:
        if worker.stdin and not worker.stdin.closed:
            worker.stdin.close()
        if worker.poll() is None:
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


def _browser_worker() -> None:
    import gymnasium as gym
    import browsergym.miniwob  # registers IDs
    from browsergym.core.action.highlevel import HighLevelActionSet
    from browsergym.utils.obs import flatten_axtree_to_str
    from PIL import Image

    actions = HighLevelActionSet(subsets=["bid"], strict=True, multiaction=False)
    for line in sys.stdin:
        req = json.loads(line)
        env = gym.make(req["task"], action_mapping=actions.to_python_code)
        try:
            obs, _ = env.reset(seed=int(req["seed"]))
            screenshots = 0
            steps = 0
            terminal = False
            reward = 0.0
            tree = flatten_axtree_to_str(obs["axtree_object"])
            print(json.dumps({"type": "observation", "goal": obs["goal"],
                              "tree": tree, "url": obs.get("url", ""),
                              "step": steps, "terminal": terminal}), flush=True)
            while True:
                cmd = json.loads(sys.stdin.readline())
                if cmd["kind"] == "screenshot":
                    if screenshots >= 4:
                        print(json.dumps({"type": "screenshot", "error": "limit"}), flush=True)
                        print(json.dumps({"type": "observation", "goal": obs["goal"],
                                          "tree": tree, "url": obs.get("url", ""),
                                          "step": steps, "terminal": terminal}), flush=True)
                        continue
                    buf = io.BytesIO()
                    Image.fromarray(obs["screenshot"]).save(buf, format="PNG")
                    screenshots += 1
                    print(json.dumps({"type": "screenshot", "png":
                                      base64.b64encode(buf.getvalue()).decode(),
                                      "width": int(obs["screenshot"].shape[1]),
                                      "height": int(obs["screenshot"].shape[0])}), flush=True)
                    print(json.dumps({"type": "observation", "goal": obs["goal"],
                                      "tree": tree, "url": obs.get("url", ""),
                                      "step": steps, "terminal": terminal}), flush=True)
                    continue
                if cmd["kind"] == "stop":
                    print(json.dumps({"type": "result", "reward": reward,
                                      "terminated": False, "truncated": True,
                                      "terminal_reason": "policy_timeout", "steps": steps,
                                      "screenshots_requested": screenshots}),
                          flush=True)
                    break
                action = cmd["action"]
                if action == "done()":
                    # BrowserGym task completion is reward/termination driven; done is not
                    # a native action and therefore is reported as an agent stop.
                    print(json.dumps({"type": "result", "reward": reward,
                                      "terminated": bool(terminal), "truncated": not terminal,
                                      "terminal_reason": "agent_done",
                                      "steps": steps, "screenshots_requested": screenshots}),
                          flush=True)
                    break
                if parse_reply(action, tree) != action:
                    print(json.dumps({"type": "action_error", "error": "unsafe_or_invalid"}),
                          flush=True)
                    print(json.dumps({"type": "observation", "goal": obs["goal"],
                                      "tree": tree, "url": obs.get("url", ""),
                                      "step": steps, "terminal": terminal}), flush=True)
                    continue
                obs, reward, terminated, truncated, _ = env.step(action)
                steps += 1
                terminal = bool(terminated or truncated)
                if terminal:
                    print(json.dumps({"type": "result", "reward": float(reward),
                                      "terminated": bool(terminated),
                                      "truncated": bool(truncated), "steps": steps,
                                      "screenshots_requested": screenshots}), flush=True)
                    break
                tree = flatten_axtree_to_str(obs["axtree_object"])
                print(json.dumps({"type": "observation", "goal": obs["goal"],
                                  "tree": tree, "url": obs.get("url", ""),
                                  "step": steps, "terminal": terminal}), flush=True)
        except Exception as e:
            print(json.dumps({"type": "result", "error": f"{type(e).__name__}: {e}"}),
                  flush=True)
        finally:
            env.close()


def _run(checkpoint: str, output: str, group_size: int, seeds: list[int], max_steps: int,
         max_new_tokens: int, tasks: list[str]) -> None:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True
    ).to("mps").eval()
    stop_ids = sorted({processor.tokenizer.convert_tokens_to_ids(t) for t in CHAT_STOP_TOKENS})

    def generate(messages: list[dict]) -> tuple[str, int]:
        batch = processor.apply_chat_template(messages, tokenize=True, return_dict=True,
                                              return_tensors="pt", add_generation_prompt=True,
                                              enable_thinking=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**batch, do_sample=True, temperature=0.8, top_p=0.95,
                                 max_new_tokens=max_new_tokens, eos_token_id=stop_ids)
        text = processor.decode(out[0, batch.input_ids.shape[1]:], skip_special_tokens=True)
        return text.strip(), int(out.shape[1] - batch.input_ids.shape[1])

    command = ["docker", "run", "--rm", "-i", "--network", "none", "-v",
               f"{Path(__file__).resolve()}:/screen.py:ro", "-v",
               f"{Path(__file__).resolve().parents[2] / 'src' / 'tiny_eyes'}:/tiny_eyes-src/tiny_eyes:ro",
               "-e", "PYTHONPATH=/tiny_eyes-src", "tiny-eyes-env", "python",
               "/screen.py", "--browser-worker"]
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with _managed_worker(command) as worker, out_path.open("w") as records:
        for task in tasks:
            for seed in seeds:
                for group_idx in range(group_size):
                    sample_seed = seed * 100000 + group_idx * 997
                    episode = {"task": task, "seed": seed, "group_index": group_idx,
                               "split": TASK_SPLITS.get(task, "unassigned"),
                               "prompt_version": PROMPT_VERSION, "sample_seed": sample_seed,
                               "temperature": 0.8, "top_p": 0.95,
                               "actions": [],
                               "screenshots": [], "start_time": time.time()}
                    worker.stdin.write(json.dumps({"task": task, "seed": seed}) + "\n")
                    worker.stdin.flush()
                    obs = json.loads(worker.stdout.readline())
                    if obs.get("type") != "observation":
                        episode["result"] = obs
                        records.write(json.dumps(episode, ensure_ascii=False) + "\n")
                        records.flush()
                        print(json.dumps({"task": task, "seed": seed, "group": group_idx,
                                          "result": obs}), flush=True)
                        continue
                    history: list[dict] = []
                    last_error = None
                    for _ in range(max_steps):
                        user = user_message(obs["goal"], obs["tree"], obs.get("url", ""), last_error)
                        content = [{"type": "text", "text": user}]
                        messages = [{"role": "system", "content": SYSTEM},
                                    *history, {"role": "user", "content": content}]
                        action_seed = sample_seed + len(episode["actions"])
                        torch.manual_seed(action_seed)
                        if hasattr(torch.backends, "mps"):
                            torch.mps.manual_seed(action_seed)
                        reply, ntokens = generate(messages)
                        action = parse_reply(reply, obs["tree"])
                        if action is None:
                            action = reply.strip()
                        item = {"reply": reply, "action": action, "generated_tokens": ntokens}
                        parsed_action = parse_reply(reply, obs["tree"])
                        if parsed_action == "get_screenshot()":
                            item["kind"] = "screenshot_request"
                            episode["actions"].append(item)
                            worker.stdin.write(json.dumps({"kind": "screenshot"}) + "\n")
                            worker.stdin.flush()
                            screenshot = json.loads(worker.stdout.readline())
                            raw = None
                            if "png" in screenshot:
                                raw = base64.b64decode(screenshot.pop("png"))
                                screenshot_image = Image.open(io.BytesIO(raw)).convert("RGB")
                                screenshot["sha256"] = hashlib.sha256(raw).hexdigest()
                                screenshot.update(width=screenshot["width"], height=screenshot["height"])
                                episode["screenshots"].append({**screenshot, "bytes": len(raw)})
                            history.extend([{"role": "user", "content": user},
                                            {"role": "assistant", "content": action}])
                            obs = json.loads(worker.stdout.readline())
                            if raw is not None:
                                history.append({"role": "tool", "content": [
                                    {"type": "text", "text": "Requested screenshot."},
                                    {"type": "image", "image": screenshot_image}]})
                            else:
                                history.append({"role": "tool", "content": screenshot.get("error", "screenshot unavailable")})
                            history.append({"role": "user", "content":
                                            f"Current accessibility tree:\n{obs.get('tree','')}"})
                            continue
                        if parsed_action == "done()":
                            item["kind"] = "done"
                            episode["actions"].append(item)
                            worker.stdin.write(json.dumps({"kind":"action", "action":action})+"\n")
                            worker.stdin.flush()
                            episode["result"] = json.loads(worker.stdout.readline())
                            break
                        if parsed_action is not None:
                            item["kind"] = "native_bid"
                        else:
                            item["kind"] = "invalid"
                        episode["actions"].append(item)
                        worker.stdin.write(json.dumps({"kind":"action", "action":action})+"\n")
                        worker.stdin.flush()
                        response = json.loads(worker.stdout.readline())
                        if response["type"] == "result":
                            episode["result"] = response
                            break
                        if response["type"] == "action_error":
                            history.extend([{"role": "user", "content": user},
                                            {"role": "assistant", "content": reply},
                                            {"role": "tool", "content": "Rejected invalid/stale BID action."}])
                            last_error = response["error"]
                            obs = json.loads(worker.stdout.readline())
                        else:
                            history.extend([{"role": "user", "content": user},
                                            {"role": "assistant", "content": reply},
                                            {"role": "tool", "content": "Action executed."}])
                            last_error = None
                            obs = response
                    else:
                        worker.stdin.write(json.dumps({"kind":"stop"})+"\n")
                        worker.stdin.flush()
                        episode["result"] = json.loads(worker.stdout.readline())
                    episode["duration_s"] = round(time.time() - episode.pop("start_time"), 3)
                    records.write(json.dumps(episode, ensure_ascii=False) + "\n")
                    records.flush()
                    print(json.dumps({"task":task, "split":episode["split"], "seed":seed,
                                      "group":group_idx, "result":episode.get("result"),
                                      "duration_s":episode["duration_s"]}), flush=True)
        worker.stdin.close()
        return_code = worker.wait()
        if return_code != 0:
            raise RuntimeError("BrowserGym worker failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--output", default="results/v2/miniwob_screen.jsonl")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--tasks", nargs="+", default=[
        "browsergym/miniwob.click-button", "browsergym/miniwob.enter-text",
        "browsergym/miniwob.login-user", "browsergym/miniwob.form-sequence",
        "browsergym/miniwob.click-dialog",
    ])
    parser.add_argument("--browser-worker", action="store_true")
    args = parser.parse_args()
    if args.browser_worker:
        _browser_worker()
    elif not args.checkpoint:
        parser.error("checkpoint path required")
    else:
        if any(TASK_SPLITS.get(t) == "test" for t in args.tasks):
            parser.error("test-split tasks are reserved and cannot be screened")
        if not _manifest:
            parser.error(f"manifest not found, refusing to screen without split guard: {MANIFEST}")
        _run(args.checkpoint, args.output, args.group_size, args.seeds,
             args.max_steps, args.max_new_tokens, args.tasks)


if __name__ == "__main__":
    main()
