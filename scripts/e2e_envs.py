"""End-to-end check of the env service exactly as the trainer uses it: lease a slot from the
pool, reset/step over HTTP, release. Runs N episodes concurrently with a text-only scripted
policy (parses the rendered observation) and reports success, errors and throughput.

    python scripts/e2e_envs.py [episodes_per_task] [concurrency] [samples]

samples > 1 repeats each (task, seed) like GRPO's n rollouts per prompt.
"""
import asyncio
import json
import os
import re
import sys
import time
import urllib.request

from tiny_eyes.train.episode import HttpEnv

POOL = os.environ.get("TINY_EYES_POOL", "http://127.0.0.1:8900")
TASKS = ["miniwob.click-button", "miniwob.click-link", "miniwob.enter-text"]
_EL = re.compile(r'^\[(\d+)\] (?:"(.*)"|<(.*)>) \((.*)\) @ \((\d+), (\d+)\)$')


def pool(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(POOL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=700) as r:
        return json.load(r)


def plan(task, goal, obs):
    els = [m.groups() for line in obs.splitlines() if (m := _EL.match(line))]
    raw = (re.findall(r'"([^"]+)"', goal) or [""])[0]
    target = raw.lower()  # for matching; actions keep the original case
    texts = [(int(i), (t or "").lower(), kind, int(y)) for i, t, _, kind, _, y in els]
    if task.endswith("click-button"):
        return [f"click({i})" for i, t, _, _ in texts if t == target][:1]
    if task.endswith("click-link"):
        return [f"click_text({i}, {json.dumps(raw)})" for i, t, _, _ in texts if target in t][:1]
    sub = next(((i, y) for i, t, _, y in texts if t == "submit"), None)
    if not sub:
        return []
    boxes = [(y, i) for i, t, kind, y in texts
             if any(k in kind for k in ("box", "field", "rectangle")) and "black" not in kind
             and abs(y - sub[1]) > 10 and 60 < y < sub[1]]
    return [f"fill({max(boxes)[1]}, {json.dumps(raw)})", f"click({sub[0]})"] if boxes else []


async def episode(task, seed, stats):
    url = (await asyncio.to_thread(pool, "/lease"))["url"]
    try:
        env, t0 = HttpEnv(url), time.perf_counter()
        r = await env.reset(task, seed)
        reward, steps = 0.0, 1
        for a in plan(task, r["goal"], r["obs"]):
            s = await env.step(a)
            steps += 1
            reward = max(reward, s["reward"])
            if s.get("error", "") and str(s["error"]).startswith("env failure"):
                stats["env_errors"] += 1
            if s["done"]:
                break
        stats["rows"].append((task, reward, steps, time.perf_counter() - t0))
    finally:
        await asyncio.to_thread(pool, "/release", {"url": url})


async def main(n, conc, samples):
    stats = {"rows": [], "env_errors": 0}
    sem = asyncio.Semaphore(conc)

    async def guarded(task, seed):
        async with sem:
            await episode(task, seed, stats)
    t0 = time.perf_counter()
    await asyncio.gather(*(guarded(t, s) for t in TASKS for s in range(n) for _ in range(samples)))
    dt = time.perf_counter() - t0
    rows = stats["rows"]
    for task in TASKS:
        rs = [r for r in rows if r[0] == task]
        print(f"{task:24s} success {sum(r[1] for r in rs):.0f}/{len(rs)}  "
              f"ep latency {sum(r[3] for r in rs) / len(rs):.2f}s")
    obs = sum(r[2] for r in rows)
    print(f"{len(rows)} episodes, concurrency {conc}: {dt:.1f}s -> {len(rows)/dt:.2f} ep/s, "
          f"{obs/dt:.2f} obs/s, env errors {stats['env_errors']}")


if __name__ == "__main__":
    a = sys.argv[1:]
    asyncio.run(main(int(a[0]) if a else 10, int(a[1]) if len(a) > 1 else 8,
                     int(a[2]) if len(a) > 2 else 1))
