"""LLM policy baseline: tasks x seeds, full episodes, standard run format.

usage: llm_eval.py SEEDS BUDGET [--train-prompts] [task ...]
Default uses the HELD-OUT prompt variant (evaluation).
"""
import json
import os
import sys
import time
from pathlib import Path

from tiny_eyes.env import TinyEyesEnv
from tiny_eyes.policy import LLMPolicy
from tiny_eyes.prompt import chat_prompt, sample_variant

args = [a for a in sys.argv[1:] if not a.startswith("--")]
SEEDS, BUDGET = range(int(args[0])), int(args[1])
TASKS = args[2:] or ["miniwob.click-button", "miniwob.click-link", "miniwob.enter-text"]
EVAL = "--train-prompts" not in sys.argv
MAX_STEPS = 8
URL = os.environ.get("LLM_URL", "http://host.docker.internal:1234/v1")
MODEL = os.environ.get("LLM_MODEL", "qwen3.5-0.8b")


def main():
    name = f"{time.strftime('%Y-%m-%d_%H%M')}_{MODEL}_think{BUDGET}"
    run = Path("runs") / name
    (run / "screens").mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({
        "policy": MODEL, "backend_url": URL, "thinking_budget": BUDGET, "budget_mode": "forced",
        "tasks": TASKS, "seeds": list(SEEDS), "max_steps": MAX_STEPS, "eval_prompt": EVAL,
        "scale": 3}, indent=2))
    policy = LLMPolicy(URL, MODEL, BUDGET)
    traj, metrics = (run / "trajectories.jsonl").open("w"), {}
    for task in TASKS:
        env = TinyEyesEnv(task, max_steps=MAX_STEPS)
        agg = {"success": 0, "steps": 0, "invalid": 0, "no_action": 0, "zoom": 0, "decisions": 0,
               "natural": 0, "think_tokens": 0, "llm_s": 0.0, "mirage_s": 0.0}
        for seed in SEEDS:
            variant, fmt = sample_variant(seed, EVAL)
            obs, history, steps, reward = env.reset(seed), [], [], 0.0
            for i in range(MAX_STEPS):
                d = policy.act(chat_prompt(obs.goal, obs.text, history, variant, fmt, seed))
                agg["decisions"] += 1
                agg["natural"] += d.natural_finish
                agg["think_tokens"] += d.think_tokens
                agg["llm_s"] += d.seconds
                agg["mirage_s"] += obs.mirage_s
                if d.action is None:
                    agg["no_action"] += 1
                    history.append(f"(unparsable reply: {d.raw[:40]!r})")
                    steps.append({"i": i, "obs": obs.text, "thinking": d.thinking, "raw": d.raw,
                                  "action": None, "think_tokens": d.think_tokens,
                                  "natural_finish": d.natural_finish})
                    continue
                r = env.step(d.action)
                agg["zoom"] += d.action.startswith("zoom(")
                agg["invalid"] += bool(r.error)
                history.append(d.action + (f"  -> error: {r.error}" if r.error else ""))
                steps.append({"i": i, "obs": obs.text, "thinking": d.thinking, "raw": d.raw,
                              "action": d.action, "error": r.error, "reward": r.reward,
                              "think_tokens": d.think_tokens, "natural_finish": d.natural_finish,
                              "llm_s": round(d.seconds, 2), "mirage_s": round(obs.mirage_s, 2)})
                reward, obs = max(reward, r.reward), r.obs
                if r.done:
                    break
            ok = reward > 0
            agg["success"] += ok
            agg["steps"] += len(steps)
            traj.write(json.dumps({"task": task, "seed": seed, "prompt_variant": [variant, fmt],
                                   "goal": obs.goal, "reward": reward, "steps": steps}) + "\n")
            traj.flush()
            if not ok:
                obs.screenshot.save(run / "screens" / f"{task}_{seed}.webp", quality=50)
            print(f"  {task} seed={seed} reward={reward} steps={len(steps)} "
                  f"actions={[s['action'] for s in steps]}", flush=True)
        n, dn = len(SEEDS), max(agg["decisions"], 1)
        metrics[task] = {
            "success": agg["success"] / n, "mean_steps": agg["steps"] / n,
            "invalid_action_rate": agg["invalid"] / dn, "no_action_rate": agg["no_action"] / dn,
            "zoom_rate": agg["zoom"] / dn, "natural_finish_rate": agg["natural"] / dn,
            "think_tokens_mean": agg["think_tokens"] / dn, "llm_s_per_step": agg["llm_s"] / dn,
            "mirage_s_per_step": agg["mirage_s"] / dn}
        print(task, json.dumps({k: round(v, 3) for k, v in metrics[task].items()}), flush=True)
        env.close()
    traj.close()
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"-> {run}")


if __name__ == "__main__":
    main()
