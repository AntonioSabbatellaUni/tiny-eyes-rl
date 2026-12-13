"""Stochastic BrowserGym MiniWoB screen with screenshots (SPEC_V2 §4.3).

Run with the local HF checkpoint and the existing tiny-eyes-env Docker image.
The browser worker serializes observations and actions; screenshot pixels leave the worker only
for a screenshot request: the automatic one at the start of each episode (policy
initial+on_demand, the default, owner decision 24/11 evening) or the model's get_screenshot().
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import concurrent.futures
import json
import threading
import os
import random
import re
import subprocess
import sys
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
_repo = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else None
sys.path.insert(0, "/tiny_eyes-src" if Path("/tiny_eyes-src").exists()
                else str(_repo / "src") if _repo else "")
from tiny_eyes.train.v2_env import EnvInfraError, RemoteEnv, _TransportError
from tiny_eyes.v2_demo.generate import split_thinking
from tiny_eyes.v2_model_client import ModelServerError
from tiny_eyes.v2_obs import _BID_IN_TEXT, HISTORY_DEFAULT, cap_history, compress_browsergym_obs, som_png
from tiny_eyes.v2_policy import (BID_ERROR, CHAT_STOP_TOKENS, PROMPT_VERSION, TOOLS_MODE,
                                 parse_observation_call, parse_reply, recovery_hint, select_action, tree_bids,
                                 tool_reject_reason, user_message)
from tiny_eyes.v2_prompt_variants import system_prompt, tool_contract

# Split membership comes from the manifest so every reserved test family is refused,
# not just the ones listed in a local dict.
MANIFEST = _repo / "manifests" / "v2_miniwob_tasks.json" if _repo else None
_manifest = json.loads(MANIFEST.read_text()) if MANIFEST and MANIFEST.exists() else {}
TASK_SPLITS = {entry["task_id"]: split for split in ("train", "validation", "test")
               for entry in _manifest.get(split, [])}


EVAL_PROTOCOL = "v2-2026-12-11"  # worker protocol/metadata changed: never pool with earlier rows
INFRA_WAIT_S = float(os.environ.get("TINY_EYES_EVAL_INFRA_WAIT_S", "90"))  # per outage: covers a ~60 s tunnel drop
MAX_ATTEMPTS = 20  # hard cap per episode (each outage gets INFRA_WAIT_S, so bound the number of outages)


def _user_content(user: str, image=None) -> list[dict]:
    """Image first, then text, for the first message of an initial+on_demand episode."""
    if image is None:
        return [{"type": "text", "text": user}]
    return [{"type": "image", "image": image}, {"type": "text", "text": user}]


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


class _RemoteWorker:
    """Same JSON-lines surface as the local Docker worker, served by the env pool (`--env-url`).

    `_run` writes the same requests and reads the same messages in both modes; only the
    transport differs. Each episode is one lease (tiny_eyes.train.v2_env.RemoteEnv). The
    worker-side checks the local worker does (screenshot limit, BID validity) run here too, so
    the policy sees identical message types.
    """

    def __init__(self, url: str, token: str | None):
        self.url, self.token = url, token
        self.env: RemoteEnv | None = None
        self.screenshots = 0
        self.shot = None  # (w, h) of the screenshot of the current page: click_xy bounds
        self.pending: deque[str] = deque()
        self.stdin = self
        self.stdout = self
        self.closed = False
        self.transport_failed = False

    # file-like surface used by _run
    def write(self, text: str) -> int:
        for line in text.splitlines():
            if line.strip():
                for msg in self._dispatch(json.loads(line)):
                    self.pending.append(json.dumps(msg))
        return len(text)

    def flush(self) -> None:
        return None

    def readline(self) -> str:
        if not self.pending:
            raise EOFError("remote env pool returned no message")
        return self.pending.popleft() + "\n"

    def close(self) -> None:
        self._end_episode()
        self.closed = True

    def wait(self) -> int:
        return 0

    def poll(self) -> int:
        return 0

    def kill(self) -> None:
        self.close()

    def _end_episode(self) -> None:
        if self.env is not None:
            env, self.env = self.env, None
            asyncio.run(env.close())

    def _observation(self) -> dict:
        obs = self.env.obs
        return {"type": "observation", "goal": obs.get("goal", ""), "tree": obs.get("axtree", ""),
                "url": obs.get("url", ""), "step": self.env.steps, "terminal": False}

    def _dispatch(self, req: dict) -> list[dict]:
        try:
            if "task" in req:
                self._end_episode()
                self.screenshots = 0
                self.shot = None
                self.transport_failed = False
                self.tool_context = []
                self.env = RemoteEnv(self.url, token=self.token)
                asyncio.run(self.env.open())
                msgs = asyncio.run(self.env.reset(req["task"], int(req["seed"])))
            elif self.env is None:
                msgs = [{"type": "result", "error": "no episode in progress"}]
            elif req.get("kind") == "screenshot":
                self.tool_context.clear()
                if self.screenshots >= 4:
                    msgs = [{"type": "screenshot", "error": "limit"}, self._observation()]
                else:
                    self.screenshots += 1
                    msgs = asyncio.run(self.env.request({"kind": "screenshot"}))
                    self.shot = (msgs[0]["width"], msgs[0]["height"]) if "png" in msgs[0] else self.shot
            elif req.get("kind") == "action" and req["action"] != "done()" and \
                    parse_observation_call(req["action"]) is None and \
                    parse_reply(req["action"], "\n".join([self.env.obs.get("axtree", ""), *self.tool_context]), self.shot) != req["action"]:
                msgs = [{"type": "action_error", "error": "unsafe_or_invalid"}, self._observation()]
            else:
                msgs = asyncio.run(self.env.request(req))
                if msgs[-1].get("type") == "tool_result":
                    self.tool_context.append(msgs[-1]["text"])
                else:
                    self.tool_context.clear()
                    self.shot = None
        except Exception as e:  # noqa: BLE001 - an infra failure ends the episode, as locally
            self.transport_failed = isinstance(e, (_TransportError, EnvInfraError))
            msgs = [{"type": "result", "error": f"{type(e).__name__}: {e}"}]
        if any(m.get("type") == "result" for m in msgs):
            self._end_episode()
        return msgs


@contextmanager
def _remote_worker(url: str, token: str | None):
    worker = _RemoteWorker(url, token)
    try:
        yield worker
    finally:
        worker.close()


def _shown(obs: dict):
    """The tree the policy sees (token budget, tiny_eyes.v2_obs) and the index its tools read."""
    out = compress_browsergym_obs(obs)
    return out.text, out.index


def _browser_worker() -> None:
    import gymnasium as gym
    from browsergym.core.action.highlevel import HighLevelActionSet

    from tiny_eyes.v2_env_server import set_click_scale

    actions = HighLevelActionSet(subsets=["bid", "coord"], strict=True, multiaction=False)
    for line in sys.stdin:
        req = json.loads(line)
        env = gym.make(req["task"], action_mapping=actions.to_python_code)
        try:
            obs, _ = env.reset(seed=int(req["seed"]))
            screenshots = 0
            shot = None  # (w, h) of the screenshot of the current page: click_xy bounds
            steps = 0
            terminal = False
            reward = 0.0
            tree, index = _shown(obs)
            tool_context: list[str] = []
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
                    png = som_png(obs["screenshot"], env.unwrapped.page,
                                  obs.get("extra_element_properties"),
                                  frozenset(_BID_IN_TEXT.findall(tree)))
                    screenshots += 1
                    shot = (int(obs["screenshot"].shape[1]), int(obs["screenshot"].shape[0]))
                    set_click_scale(env.unwrapped.page, shot[0])
                    print(json.dumps({"type": "screenshot", "png": base64.b64encode(png).decode(),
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
                call = parse_observation_call(action)
                if call is not None:  # read_element / find_text: no page change, no step
                    if parse_reply(action, "\n".join([tree, *tool_context])) != action:
                        print(json.dumps({"type": "action_error", "error": "unsafe_or_invalid"}),
                              flush=True)
                        continue
                    text = index.run_tool(call)
                    tool_context.append(text)
                    print(json.dumps({"type": "tool_result", "tool": call["tool"], "text": text}),
                          flush=True)
                    continue
                if parse_reply(action, "\n".join([tree, *tool_context]), shot) != action:
                    print(json.dumps({"type": "action_error", "error": "unsafe_or_invalid"}),
                          flush=True)
                    print(json.dumps({"type": "observation", "goal": obs["goal"],
                                      "tree": tree, "url": obs.get("url", ""),
                                      "step": steps, "terminal": terminal}), flush=True)
                    continue
                obs, reward, terminated, truncated, _ = env.step(action)
                shot = None
                steps += 1
                terminal = bool(terminated or truncated)
                if obs.get("last_action_error"):  # as the remote pool: action_error, then observation/result
                    print(json.dumps({"type": "action_error", "error": "unsafe_or_invalid"}), flush=True)
                if terminal:
                    print(json.dumps({"type": "result", "reward": float(reward),
                                      "terminated": bool(terminated),
                                      "truncated": bool(truncated), "steps": steps,
                                      "screenshots_requested": screenshots}), flush=True)
                    break
                tree, index = _shown(obs)
                tool_context = []
                print(json.dumps({"type": "observation", "goal": obs["goal"],
                                  "tree": tree, "url": obs.get("url", ""),
                                  "step": steps, "terminal": terminal}), flush=True)
        except Exception as e:
            print(json.dumps({"type": "result", "error": f"{type(e).__name__}: {e}"}),
                  flush=True)
        finally:
            env.close()


def _docker_command() -> list[str]:
    """The local Docker browser worker; the action format and history reach it as in process mode."""
    return ["docker", "run", "--rm", "-i", "--network", "none", "-v",
            f"{Path(__file__).resolve()}:/screen.py:ro", "-v",
            f"{Path(__file__).resolve().parents[2] / 'src' / 'tiny_eyes'}:/tiny_eyes-src/tiny_eyes:ro",
            "-e", "PYTHONPATH=/tiny_eyes-src",
            "-e", f"TINY_EYES_ACTION_FORMAT={os.environ.get('TINY_EYES_ACTION_FORMAT', 'text')}",
            "-e", f"TINY_EYES_V2_OBS_HISTORY={os.environ.get('TINY_EYES_V2_OBS_HISTORY', HISTORY_DEFAULT)}",
            "tiny-eyes-env", "python", "/screen.py", "--browser-worker"]


def _http_generator(base_url: str, model_name: str | None, max_new_tokens: int,
                    temperature: float = 0.8, enable_thinking: bool = False, tools=None):
    """Sampler against the shared M5 model server (scripts/v2/model_server_up.sh), no torch here.

    Thin wrapper over tiny_eyes.v2_model_client: the same decode settings and the action seed
    sent as `seed`, roles and images passed through as the local path passes them. Returns
    (generate, served_model_id).
    """
    from tiny_eyes.v2_model_client import ModelClient, api_key_from_env

    client = ModelClient(base_url, model=model_name, api_key=api_key_from_env())
    client.tools = tools

    def generate(messages: list[dict], seed: int | None = None) -> tuple[str, int, int, bool]:
        choice = client.chat(messages, max_tokens=max_new_tokens, temperature=temperature, top_p=0.95,
                             seed=seed, enable_thinking=enable_thinking).choices[0]
        return (choice.text.strip(), choice.generated_tokens, choice.thinking_tokens,
                choice.forced_close)

    return generate, client.served_model()


def _w(records, lock, text):
    with lock:
        records.write(text)
        records.flush()


def _run(checkpoint: str | None, output: str, group_size: int, seeds: list[int], max_steps: int,
         max_new_tokens: int, tasks: list[str], env_url: str | None = None,
         screenshot_policy: str = "initial+on_demand", model_url: str | None = None,
         model_name: str | None = None, worker_mode: str = "docker",
         temperature: float = 0.8, concurrency: int = 1,
         enable_thinking: bool = False, stale_probe: bool = False, focus_probe: bool = False) -> None:
    from PIL import Image

    # tools mode: the training contract; text mode: the frozen eval prompt, no tools
    system, tools = (tool_contract("miniwob", screenshot_policy) if TOOLS_MODE
                     else (system_prompt(screenshot_policy), None))
    if model_url:  # the shared model server: no torch on this host
        torch = None
        generate, served_model = _http_generator(model_url, model_name, max_new_tokens, temperature,
                                                 enable_thinking, tools)
        generator_name = "model_server"
    else:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            checkpoint, dtype=torch.bfloat16, local_files_only=True
        ).to("mps").eval()
        stop_ids = sorted({processor.tokenizer.convert_tokens_to_ids(t) for t in CHAT_STOP_TOKENS})

        def generate(messages: list[dict], seed: int | None = None) -> tuple[str, int, int, bool]:
            batch = processor.apply_chat_template(messages, tokenize=True, return_dict=True,
                                                  return_tensors="pt", add_generation_prompt=True,
                                                  enable_thinking=enable_thinking,
                                                  tools=tools).to(model.device)
            with torch.inference_mode():
                sampling = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature else dict(do_sample=False)
                out = model.generate(**batch, **sampling,
                                     max_new_tokens=max_new_tokens, eos_token_id=stop_ids)
            text = processor.decode(out[0, batch.input_ids.shape[1]:],
                                    skip_special_tokens=not enable_thinking)
            generated_tokens = int(out.shape[1] - batch.input_ids.shape[1])
            if enable_thinking:
                thought = text.split("</think>", 1)[0].replace("<think>", "")
                thought_tokens = len(processor.tokenizer(
                    thought, add_special_tokens=False).input_ids)
                return text.strip(), generated_tokens, thought_tokens, "</think>" not in text
            return text.strip(), generated_tokens, 0, False

        served_model, generator_name = None, "local_hf"

    if worker_mode == "process":  # inside a tey-* container: the env stack is here, docker is not
        command = [sys.executable, str(Path(__file__).resolve()), "--browser-worker"]
    else:
        command = _docker_command()
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    transport_name = "remote" if env_url else "local"
    if env_url:
        worker_ctx = _remote_worker(env_url, os.environ.get("TINY_EYES_V2_ENV_TOKEN") or None)
    else:
        worker_ctx = _managed_worker(command)
    def run_one(worker, task, seed, group_idx):
        sample_seed = seed * 100000 + group_idx * 997
        episode = {"task": task, "seed": seed, "group_index": group_idx,
                   "split": TASK_SPLITS.get(task, "unassigned"),
                   "transport": transport_name,
                   "prompt_version": PROMPT_VERSION, "eval_protocol": EVAL_PROTOCOL, "sample_seed": sample_seed,
                   "temperature": temperature, "top_p": 0.95,
                   "generator": generator_name, "served_model": served_model,
                   "enable_thinking": enable_thinking, "max_new_tokens": max_new_tokens,
                   "max_decisions": max_steps, "history": os.getenv("TINY_EYES_V2_OBS_HISTORY", HISTORY_DEFAULT),
                   "actions": [], "thinking_token_counts": [],
                   "forced_close_decisions": 0,
                   "screenshots": [], "start_time": time.time()}
        worker.stdin.write(json.dumps({"task": task, "seed": seed}) + "\n")
        worker.stdin.flush()
        obs = json.loads(worker.stdout.readline())
        if obs.get("type") != "observation":
            episode["result"] = obs
            episode.pop("start_time")
            print(json.dumps({"task": task, "seed": seed, "group": group_idx,
                              "result": obs}), flush=True)
            return episode
        episode["screenshot_policy"] = screenshot_policy
        pending_image = None  # the automatic screenshot, if the policy takes one
        png_b64: dict[int, str] = {}  # id(image the model got) -> its PNG, for the SFT transcript
        seen = None  # (w, h) of the screenshot the model saw of the current page: click_xy bounds
        if screenshot_policy == "initial+on_demand":
            worker.stdin.write(json.dumps({"kind": "screenshot"}) + "\n")
            worker.stdin.flush()
            shot = json.loads(worker.stdout.readline())
            if shot.get("type") != "result":
                obs = json.loads(worker.stdout.readline())
            if "png" not in shot:
                episode["result"] = {"type": "result", "error":
                                     f"initial screenshot unavailable: {shot.get('error')}"}
                episode.pop("start_time")
                return episode
            raw = base64.b64decode(shot["png"])
            pending_image = Image.open(io.BytesIO(raw)).convert("RGB")
            png_b64[id(pending_image)] = shot.pop("png")
            shot["sha256"] = hashlib.sha256(raw).hexdigest()
            episode["screenshots"].append({**shot, "bytes": len(raw), "initial": True})
            seen = (shot["width"], shot["height"])
        history: list[dict] = []
        last_error = None
        tool_context: list[str] = []  # read_element/find_text output since the observation
        feedback = None  # tools mode: the last action's result, sent with the next observation
        injected = 2 if focus_probe else int(stale_probe)
        if injected:
            episode["fault"] = "repeat-focus" if focus_probe else "stale-click"
        if focus_probe:
            field = re.search(r"(?m)^\s*\[(\d+)\] textbox\b", obs["tree"])
            if not field:
                worker.stdin.write(json.dumps({"kind": "stop"}) + "\n")
                worker.stdin.flush()
                worker.stdout.readline()
                episode["result"] = {"type": "result", "error": "Focus probe requires a textbox"}
                episode.pop("start_time")
                return episode
            target = field[1]
        for turn in range(max_steps + injected):  # equal model-decision budgets
            user = user_message(obs["goal"], obs["tree"], obs.get("url", ""), last_error)
            if tool_context and not TOOLS_MODE:  # tools mode: results are in their own tool turns
                user += "Observation tool results:\n" + "\n".join(tool_context) + "\n"
            content = _user_content(user, pending_image)
            pending_image = None
            if TOOLS_MODE:  # as training: one user turn, then one tool turn per action
                if not history:
                    history.append({"role": "user", "content": content})
                elif feedback is not None:
                    history.append({"role": "tool", "content": f"{feedback}\n\n{user}"
                                    if isinstance(feedback, str)
                                    else [*feedback, {"type": "text", "text": user}]})
                feedback = None
            messages = [{"role": "system", "content": system},
                        *cap_history(history, os.environ.get(
                            "TINY_EYES_V2_OBS_HISTORY", HISTORY_DEFAULT)),
                        *([] if TOOLS_MODE else [{"role": "user", "content": content}])]
            action_seed = sample_seed + max(0, turn - injected)
            if torch is not None:
                torch.manual_seed(action_seed)
                if hasattr(torch.backends, "mps"):
                    torch.mps.manual_seed(action_seed)
            try:
                if turn < injected:
                    if stale_probe:
                        target = str(1000 + seed % 9000)
                        while target in tree_bids(obs["tree"]):
                            target = str(int(target) + 1)
                    reply = ("<think>\n</think>\n\n<tool_call>\n<function=click>\n"
                             f"<parameter=bid>\n{target}\n</parameter>\n</function>\n</tool_call>")
                    ntokens, thought_tokens, forced_close = 0, 0, False
                else:
                    reply, ntokens, thought_tokens, forced_close = generate(messages, action_seed)
            except ModelServerError as exc:  # only vLLM's context-length 400 ends the episode; the rest raise
                if not exc.context_overflow:
                    raise
                worker.stdin.write(json.dumps({"kind": "stop"}) + "\n")
                worker.stdin.flush()
                json.loads(worker.stdout.readline())
                episode["result"] = {"type": "result", "reward": 0.0, "terminated": False,
                                     "truncated": True, "context_overflow": True}
                break
            if TOOLS_MODE:  # full transcript for scripts/v2/build_sft_data.py (images as base64 PNG)
                episode["messages"] = [*({**m, "content": [{"type": "image", "png_b64": png_b64[id(p["image"])]}
                                                           if p.get("type") == "image" else p
                                                           for p in m["content"]]}
                                         if isinstance(m["content"], list) else m for m in messages),
                                       {"role": "assistant", "content": reply}]
                episode["tools"] = tools
            thinking, action_reply = split_thinking(reply, enable_thinking)
            parsed_action, dropped = select_action(
                action_reply, "\n".join([obs["tree"], *tool_context]), seen)
            action = parsed_action if parsed_action is not None else action_reply.strip()
            item = {"reply": reply, "thinking": thinking, "action": action,
                    "generated_tokens": ntokens,
                    "thinking_tokens": thought_tokens, "forced_close": forced_close,
                    "dropped": dropped}
            if turn < injected:
                if stale_probe and parsed_action is not None:
                    raise RuntimeError("Fault injection produced a valid target")
                if focus_probe and parsed_action != f"click('{target}')":
                    raise RuntimeError("Invalid focus target")
                item["injected"] = True
            episode["thinking_token_counts"].append(thought_tokens)
            episode["forced_close_decisions"] += int(forced_close)
            if parsed_action == "get_screenshot()":
                item["kind"] = "screenshot_request"
                episode["actions"].append(item)
                worker.stdin.write(json.dumps({"kind": "screenshot"}) + "\n")
                worker.stdin.flush()
                screenshot = json.loads(worker.stdout.readline())
                if screenshot.get("type") == "result":
                    episode["result"] = screenshot
                    break
                raw = None
                if "png" in screenshot:
                    raw = base64.b64decode(screenshot["png"])
                    screenshot_image = Image.open(io.BytesIO(raw)).convert("RGB")
                    png_b64[id(screenshot_image)] = screenshot.pop("png")
                    screenshot["sha256"] = hashlib.sha256(raw).hexdigest()
                    screenshot.update(width=screenshot["width"], height=screenshot["height"])
                    episode["screenshots"].append({**screenshot, "bytes": len(raw)})
                    seen = (screenshot["width"], screenshot["height"])
                obs = json.loads(worker.stdout.readline())
                tool_context = []
                item["rejected"] = raw is None
                last_error = None if raw is not None else str(screenshot.get("error", "screenshot unavailable"))
                if TOOLS_MODE:  # keep the raw <tool_call>; the image comes with the next observation
                    history.append({"role": "assistant", "content": reply})
                    feedback = ([{"type": "text", "text": "Requested screenshot."},
                                 {"type": "image", "image": screenshot_image}] if raw is not None
                                else str(screenshot.get("error", "screenshot unavailable")))
                    continue
                history.extend([{"role": "user", "content": content},
                                {"role": "assistant", "content": action}])
                if raw is not None:
                    history.append({"role": "tool", "content": [
                        {"type": "text", "text": "Requested screenshot."},
                        {"type": "image", "image": screenshot_image}]})
                else:
                    history.append({"role": "tool", "content": screenshot.get("error", "screenshot unavailable")})
                history.append({"role": "user", "content":
                                f"Current accessibility tree:\n{obs.get('tree','')}"})
                continue
            if parsed_action is not None and parse_observation_call(parsed_action):
                item["kind"] = "observation_tool"
                episode["actions"].append(item)
                worker.stdin.write(json.dumps({"kind": "action", "action": parsed_action})
                                   + "\n")
                worker.stdin.flush()
                tool_result = json.loads(worker.stdout.readline())
                if tool_result.get("type") == "result":
                    episode["result"] = tool_result
                    break
                tool_context.append(str(tool_result.get("text", tool_result.get("error", ""))))
                if TOOLS_MODE:  # as training: the reply, then the result alone (no new observation)
                    history.extend([{"role": "assistant", "content": reply},
                                    {"role": "tool", "content": tool_context[-1]}])
                continue
            if parsed_action == "done()":
                item["kind"] = "done"
                episode["actions"].append(item)
                worker.stdin.write(json.dumps({"kind":"action", "action":action})+"\n")
                worker.stdin.flush()
                episode["result"] = json.loads(worker.stdout.readline())
                break
            item["kind"] = ("invalid" if parsed_action is None else
                            "click_xy" if parsed_action.startswith("mouse_click") else "native_bid")
            seen = None if parsed_action is not None else seen
            episode["actions"].append(item)
            if parsed_action is None:  # never send an unvalidated reply: same feedback as the worker's
                response = {"type": "action_error", "error": "unsafe_or_invalid"}
            else:
                worker.stdin.write(json.dumps({"kind":"action", "action":action})+"\n")
                worker.stdin.flush()
                response = json.loads(worker.stdout.readline())
            if focus_probe and turn == 1 and response["type"] == "observation":
                item["unchanged"] = (obs["tree"] == response["tree"]
                                     and obs.get("url") == response.get("url"))
            if response["type"] == "result":
                episode["result"] = response
                break
            if TOOLS_MODE:
                history.append({"role": "assistant", "content": reply})
                feedback = BID_ERROR if response["type"] == "action_error" else "Action executed."
            if response["type"] == "action_error":
                item["rejected"] = True  # the parser or the env refused it (stale/invalid BID)
                if not TOOLS_MODE:
                    history.extend([{"role": "user", "content": content},
                                    {"role": "assistant", "content": reply},
                                    {"role": "tool", "content": BID_ERROR}])
                last_error = response["error"]
                if parsed_action is not None:
                    obs = json.loads(worker.stdout.readline())
                    if obs.get("type") == "result":  # rejected last step may also exhaust the budget
                        episode["result"] = obs
                        break
                    tool_context = []  # as training: cleared whenever the env answers
                elif TOOLS_MODE:  # as training: the reason, and the tool results stay
                    last_error = tool_reject_reason(action_reply, "\n".join([obs["tree"], *tool_context]), seen)
                    if stale_probe:
                        last_error = recovery_hint(action_reply, obs["tree"], None, last_error)
                else:
                    tool_context = []
            else:
                if not TOOLS_MODE:
                    history.extend([{"role": "user", "content": content},
                                    {"role": "assistant", "content": reply},
                                    {"role": "tool", "content": "Action executed."}])
                last_error = None
                obs = response
                tool_context = []
        else:
            worker.stdin.write(json.dumps({"kind":"stop"})+"\n")
            worker.stdin.flush()
            episode["result"] = json.loads(worker.stdout.readline())
        episode["duration_s"] = round(time.time() - episode.pop("start_time"), 3)
        print(json.dumps({"task":task, "split":episode["split"], "seed":seed,
                          "group":group_idx, "result":episode.get("result"),
                          "duration_s":episode["duration_s"]}), flush=True)
        return episode
    jobs = [(t, s, g) for t in tasks for s in seeds for g in range(group_size)]
    lock = threading.Lock()
    consecutive_errors = 0
    abort = threading.Event()

    def run_jobs(worker, chunk, out):
        nonlocal consecutive_errors
        for job in chunk:
            if abort.is_set():
                return
            # infra failure (tunnel/lease): restart the episode from scratch (new lease, same task+seed)
            # with backoff until INFRA_WAIT_S has passed, then record it as an infra error (not a failure)
            first_fail, delay = None, 2.0
            for attempt in range(MAX_ATTEMPTS):
                episode = run_one(worker, *job)
                if not (env_url and worker.transport_failed):
                    break
                now = time.monotonic()
                if "screenshot_policy" in episode:  # got past reset: budget per outage, not per episode
                    first_fail = None
                first_fail = first_fail or now
                left = INFRA_WAIT_S - (now - first_fail)
                if left <= 0 or attempt == MAX_ATTEMPTS - 1:
                    episode["infra_error"] = True
                    break
                time.sleep(min(delay * random.uniform(0.75, 1.25), left))
                delay = min(delay * 2, 30.0)
            _w(out, lock, json.dumps(episode, ensure_ascii=False) + "\n")
            if env_url:
                with lock:
                    if worker.transport_failed:
                        consecutive_errors += 1
                        if consecutive_errors >= 8:
                            abort.set()
                    else:
                        consecutive_errors = 0

    with out_path.open("w") as out:
        if env_url and concurrency > 1:
            # One remote lease per thread; the model server batches concurrent requests.
            def worker_thread(chunk):
                with _remote_worker(env_url, os.environ.get("TINY_EYES_V2_ENV_TOKEN") or None) as w:
                    run_jobs(w, chunk, out)

            chunks = [jobs[i::concurrency] for i in range(concurrency)]
            with concurrent.futures.ThreadPoolExecutor(concurrency) as ex:
                list(ex.map(worker_thread, filter(None, chunks)))
        else:
            with worker_ctx as worker:
                run_jobs(worker, jobs, out)
                worker.stdin.close()
                if worker.wait() != 0:
                    raise RuntimeError("BrowserGym worker failed")
    if abort.is_set():
        raise SystemExit("MiniWoB stopped after 8 consecutive env-pool transport errors")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--output", default="results/v2/miniwob_screen.jsonl")
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument("--focus-probe", action="store_true", help="Click the same training textbox twice")
    probes.add_argument("--stale-probe", action="store_true",
                        help="Insert a masked stale click before the first decision (tools screen only)")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--thinking", choices=["true", "false"],
                        default=os.environ.get("PILOT_ENABLE_THINKING", "false").lower(),
                        help="whether to enable Qwen thinking (default: PILOT_ENABLE_THINKING)")
    parser.add_argument("--tasks", nargs="+", default=[
        "browsergym/miniwob.click-button", "browsergym/miniwob.enter-text",
        "browsergym/miniwob.login-user", "browsergym/miniwob.form-sequence",
        "browsergym/miniwob.click-dialog",
    ])
    parser.add_argument("--env-url", default=None,
                        help="remote env pool (e.g. http://127.0.0.1:19201 = the 2019 Mac via "
                             "scripts/v2/tunnel_mac2019.sh). Token from TINY_EYES_V2_ENV_TOKEN. "
                             "Default: local Docker worker per episode.")
    parser.add_argument("--screenshot-policy", default="initial+on_demand",
                        choices=["initial+on_demand", "on_demand"],
                        help="initial+on_demand (default): one screenshot with the first "
                             "observation of each episode, then get_screenshot() on demand.")
    parser.add_argument("--model-url", default=None,
                        help="OpenAI-compatible chat endpoint for the policy (e.g. "
                             "http://127.0.0.1:8100/v1). Replaces the local checkpoint: no torch needed.")
    parser.add_argument("--model-name", default=None,
                        help="served model id for --model-url (default: the server's only model)")
    parser.add_argument("--worker", choices=["docker", "process"], default="docker",
                        help="docker (default): one tiny-eyes-env container per episode batch. "
                             "process: run the browser in this interpreter (inside a tey-* "
                             "container on the 2019 Mac, which has the env stack and no docker).")
    parser.add_argument("--browser-worker", action="store_true")
    parser.add_argument("--purpose", choices=["screen", "eval"], default="screen",
                        help="screen (default): training candidates, test split refused. eval: frozen "
                             "evaluation, test split only.")
    parser.add_argument("--concurrency", type=int, default=int(
        os.environ.get("TINY_EYES_V2_ENV_SLOTS", "1")),
                        help="parallel episodes (remote env pool only); one lease each")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="sampling temperature for --model-url (eval uses 0: greedy)")
    args = parser.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = int(os.environ.get(
            "PILOT_MAX_NEW_TOKENS", "512" if args.thinking == "true" else "128"))
    args.enable_thinking = args.thinking == "true"
    if args.browser_worker:
        _browser_worker()
    elif not args.checkpoint and not args.model_url:
        parser.error("checkpoint path or --model-url required")
    else:
        if (args.stale_probe or args.focus_probe) and (
                args.purpose != "screen" or not TOOLS_MODE or args.thinking != "true"
                or os.getenv("TINY_EYES_V2_OBS_HISTORY") != "full"):
            parser.error("Fault injection requires a tools screen with thinking and full history")
        if args.purpose == "screen" and any(TASK_SPLITS.get(t) == "test" for t in args.tasks):
            parser.error("test-split tasks are reserved and cannot be screened (use --purpose eval)")
        if args.purpose == "eval" and any(TASK_SPLITS.get(t) != "test" for t in args.tasks):
            parser.error("--purpose eval runs the MiniWoB test split only (manifests/v2_miniwob_tasks.json)")
        if args.purpose == "eval":
            os.environ["TINY_EYES_V2_EVAL_ONLY"] = "1"
        if not _manifest:
            parser.error(f"manifest not found, refusing to screen without split guard: {MANIFEST}")
        _run(args.checkpoint, args.output, args.group_size, args.seeds,
             args.max_steps, args.max_new_tokens, args.tasks, env_url=args.env_url,
             model_url=args.model_url, model_name=args.model_name,
             screenshot_policy=args.screenshot_policy, worker_mode=args.worker,
             temperature=args.temperature, concurrency=args.concurrency,
             enable_thinking=args.enable_thinking, stale_probe=args.stale_probe, focus_probe=args.focus_probe)


if __name__ == "__main__":
    main()
