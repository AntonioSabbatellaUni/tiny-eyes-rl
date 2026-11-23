"""LLM policy baseline: tasks x seeds, full episodes, standard run format.

usage: llm_eval.py SEEDS BUDGET [--train-prompts] [--samples=K] [--old-ids] [task ...]
--samples=K runs K attempts per seed (pass@k: does at least one succeed?).
--old-ids reproduces the pre-2026-11-23 bug: later actions of one reply resolve their ids on
the obs re-perceived after the earlier ones (default: on the obs the model saw).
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
SAMPLES = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--samples=")), 1)
OLD_IDS = "--old-ids" in sys.argv
MAX_STEPS = 8
URL = os.environ.get("LLM_URL", "http://host.docker.internal:1234/v1")
MODEL = os.environ.get("LLM_MODEL", "qwen3.5-0.8b")


def main():
    name = f"{time.strftime('%Y-%m-%d_%H%M')}_{MODEL.replace('/', '_')}_think{BUDGET}"
    run = Path("runs") / name
    (run / "screens").mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({
        "policy": MODEL, "backend_url": URL, "thinking_budget": BUDGET, "budget_mode": "forced",
        "tasks": TASKS, "seeds": list(SEEDS), "max_steps": MAX_STEPS, "eval_prompt": EVAL,
        "scale": 3, "samples_per_seed": SAMPLES, "old_ids": OLD_IDS}, indent=2))
    policy = LLMPolicy(URL, MODEL, BUDGET)
    traj, metrics = (run / "trajectories.jsonl").open("w"), {}
    for task in TASKS:
        env = TinyEyesEnv(task, max_steps=MAX_STEPS)
        agg = {"success": 0, "steps": 0, "invalid": 0, "no_action": 0, "zoom": 0, "decisions": 0,
               "natural": 0, "think_tokens": 0, "llm_s": 0.0, "mirage_s": 0.0, "multi": 0}
        solved_seeds = set()
        for seed, k in ((s, k) for s in SEEDS for k in range(SAMPLES)):
            variant, fmt = sample_variant(seed, EVAL)
            obs, history, steps, reward = env.reset(seed), [], [], 0.0
            for i in range(MAX_STEPS):
                d = policy.act(chat_prompt(obs.goal, obs.text, history, variant, fmt, seed))
                agg["decisions"] += 1
                agg["natural"] += d.natural_finish
                agg["think_tokens"] += d.think_tokens
                agg["llm_s"] += d.seconds
                agg["mirage_s"] += obs.mirage_s
                if not d.actions:
                    agg["no_action"] += 1
                    history.append(f"(unparsable reply: {d.raw[:40]!r})")
                    steps.append({"i": i, "obs": obs.text, "thinking": d.thinking, "raw": d.raw,
                                  "actions": [], "think_tokens": d.think_tokens,
                                  "natural_finish": d.natural_finish})
                    continue
                agg["multi"] += len(d.actions) > 1
                done, results, seen = False, [], obs.text
                for j, a in enumerate(d.actions):  # ids resolve on the obs the model saw
                    r = env.step(a, same_reply=j > 0 and not OLD_IDS)
                    agg["zoom"] += a.startswith("zoom(")
                    agg["invalid"] += bool(r.error)
                    history.append(a + (f"  -> error: {r.error}" if r.error else ""))
                    results.append({"action": a, "error": r.error, "reward": r.reward})
                    reward, obs, done = max(reward, r.reward), r.obs, r.done
                    if r.error or done:
                        break
                steps.append({"i": i, "obs": seen, "obs_after": obs.text, "thinking": d.thinking,
                              "raw": d.raw, "actions": results, "think_tokens": d.think_tokens,
                              "natural_finish": d.natural_finish, "llm_s": round(d.seconds, 2)})
                if done:
                    break
            ok = reward > 0
            agg["success"] += ok
            if ok:
                solved_seeds.add(seed)
            agg["steps"] += len(steps)
            traj.write(json.dumps({"task": task, "seed": seed, "sample": k, "prompt_variant": [variant, fmt],
                                   "goal": obs.goal, "reward": reward, "steps": steps}) + "\n")
            traj.flush()
            if not ok:
                obs.screenshot.save(run / "screens" / f"{task}_{seed}_{k}.webp", quality=50)
            print(f"  {task} seed={seed} k={k} reward={reward} steps={len(steps)} "
                  f"actions={[[a['action'] for a in s['actions']] for s in steps]}", flush=True)
        n, dn = len(SEEDS) * SAMPLES, max(agg["decisions"], 1)
        metrics[task] = {
            "success": agg["success"] / n, f"pass@{SAMPLES}": len(solved_seeds) / len(SEEDS), "mean_steps": agg["steps"] / n,
            "invalid_action_rate": agg["invalid"] / dn, "no_action_rate": agg["no_action"] / dn,
            "zoom_rate": agg["zoom"] / dn, "multi_action_rate": agg["multi"] / dn, "natural_finish_rate": agg["natural"] / dn,
            "think_tokens_mean": agg["think_tokens"] / dn, "llm_s_per_step": agg["llm_s"] / dn,
            "mirage_s_per_step": agg["mirage_s"] / dn}
        print(task, json.dumps({k: round(v, 3) for k, v in metrics[task].items()}), flush=True)
        env.close()
    traj.close()
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"-> {run}")


if __name__ == "__main__":
    main()
