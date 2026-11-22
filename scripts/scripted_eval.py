"""Scripted (no LLM) baseline over a few MiniWoB tasks x seeds.

Checks the full loop and gives an upper bound on what Mirage's perception allows for
these simple tasks. Writes runs/<date>_scripted/ in the standard run format.
"""
import json
import re
import sys
import time
from pathlib import Path

from tiny_eyes.env import Obs, TinyEyesEnv

ZOOM = "--zoom" in sys.argv  # if the target is missing, zoom on the task area and re-plan
argv = [a for a in sys.argv[1:] if not a.startswith("--")]
SEEDS = range(int(argv[0]) if argv else 10)
TASKS = argv[1:] or ["miniwob.click-button", "miniwob.click-link", "miniwob.enter-text"]


def quoted(goal: str) -> str:
    m = re.findall(r'"([^"]+)"', goal)
    return m[0] if m else ""


def find_text(obs: Obs, target: str, exact: bool):
    t = target.lower()
    for e in obs.elements:
        if e.label and (e.label.lower() == t if exact else t in e.label.lower()):
            return e
    return None


def plan(task: str, obs: Obs) -> list[str]:
    """Return the full action list, or [] when perception misses the target."""
    target = quoted(obs.goal)
    if task.endswith("click-button"):
        e = find_text(obs, target, exact=True)
        return [f"click({e.id})"] if e else []
    if task.endswith("click-link"):
        e = find_text(obs, target, exact=False)
        return [f"click_text({e.id}, {json.dumps(target)})"] if e else []
    if task.endswith("enter-text"):
        sub = find_text(obs, "submit", exact=True)
        if not sub:
            return []
        # Mirage often labels the Submit button itself "text box": take the input-like
        # element that does not overlap Submit and sits closest above it.
        cands = [e for e in obs.elements
                 if any(k in e.kind for k in ("box", "field", "rectangle")) and "black" not in e.kind
                 and abs(e.y - sub.y) > 10 and e.y < sub.y and e.y > 60]
        box = max(cands, key=lambda e: e.y, default=None)
        return [f"fill({box.id}, {json.dumps(target)})", f"click({sub.id})"] if box else []
    raise ValueError(task)


def main():
    run = Path("runs") / f"{time.strftime('%Y-%m-%d')}_scripted{'_zoom' if ZOOM else ''}"
    (run / "screens").mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(
        {"policy": "scripted", "zoom_fallback": ZOOM, "tasks": TASKS, "seeds": list(SEEDS), "scale": 3}, indent=2))
    traj = (run / "trajectories.jsonl").open("w")
    metrics = {}
    for task in TASKS:
        env = TinyEyesEnv(task)
        wins, miss, lat = 0, 0, []
        for seed in SEEDS:
            obs = env.reset(seed)
            lat.append(obs.mirage_s)
            actions, reward, steps = plan(task, obs), 0.0, []
            if not actions and ZOOM:  # MiniWoB task area is ~160x210 at the top-left
                r = env.step("zoom(80, 130, 200)")
                steps.append({"i": -1, "action": "zoom(80, 130, 200)", "reward": 0.0, "error": r.error})
                obs = r.obs
                actions = plan(task, obs)
            if not actions:
                miss += 1
            for i, a in enumerate(actions):
                r = env.step(a)
                lat.append(r.obs.mirage_s)
                reward = max(reward, r.reward)
                steps.append({"i": i, "action": a, "reward": r.reward, "error": r.error})
                if r.done:
                    break
            ok = reward > 0
            wins += ok
            traj.write(json.dumps({"task": task, "seed": seed, "goal": obs.goal, "obs": obs.text,
                                   "steps": steps, "reward": reward, "perception_miss": not actions}) + "\n")
            if not ok or seed == 0:  # sample: failures + one success per task
                obs.screenshot.save(run / "screens" / f"{task}_{seed}.webp", quality=50)
        n = len(SEEDS)
        metrics[task] = {"success": wins / n, "perception_miss": miss / n,
                         "mirage_s_mean": round(sum(lat) / len(lat), 3)}
        print(f"{task:24s} success {wins}/{n}  perception-miss {miss}/{n}  mirage {metrics[task]['mirage_s_mean']}s")
        env.close()
    traj.close()
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"-> {run}")


if __name__ == "__main__":
    main()
