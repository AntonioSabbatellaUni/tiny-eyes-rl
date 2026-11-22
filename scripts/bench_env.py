"""Per-stage timing of the env (v1 = BrowserGym wrapper). Run inside the env container.

    python scripts/bench_env.py v1 [episodes]          per-stage timings, BrowserGym env
    python scripts/bench_env.py v2 [episodes]          per-stage timings, fastenv (1 slot)
    python scripts/bench_env.py validate [seeds]       v1 vs v2: same goals + same scripted rewards
    python scripts/bench_env.py throughput [episodes] [K...]   scripted episodes/s with K slots
"""
import asyncio
import os
import json
import sys
import time

from PIL import Image

TASKS = ["miniwob.click-button", "miniwob.click-link", "miniwob.enter-text"]


def t(f, *a):
    s = time.perf_counter()
    r = f(*a)
    return r, time.perf_counter() - s


def bench_v1(n):
    from tiny_eyes.env import TinyEyesEnv
    rows = []
    for task in TASKS:
        env, t_init = t(TinyEyesEnv, task)
        rows.append({"task": task, "stage": "init (browser+mirage load)", "s": t_init})
        for seed in range(n):
            obs, t_reset = t(env.reset, seed)
            rows.append({"task": task, "stage": "reset total", "s": t_reset})
            rows.append({"task": task, "stage": "  mirage", "s": obs.mirage_s})
            shot = obs.screenshot
            _, t_up = t(lambda: shot.resize((shot.width * 3, shot.height * 3), Image.LANCZOS))
            rows.append({"task": task, "stage": "  upscale lanczos", "s": t_up})
            _, t_bil = t(lambda: shot.resize((shot.width * 3, shot.height * 3), Image.BILINEAR))
            rows.append({"task": task, "stage": "  upscale bilinear", "s": t_bil})
            e = obs.elements[0]
            r, t_step = t(env.step, f"click_xy({e.x}, {e.y})")
            rows.append({"task": task, "stage": "step total", "s": t_step})
            rows.append({"task": task, "stage": "  mirage", "s": r.obs.mirage_s})
        _, t_close = t(env.close)
        rows.append({"task": task, "stage": "close", "s": t_close})
    return rows


def bench_v2(n):
    from tiny_eyes.fastenv import Browser

    async def go():
        rows = []
        b, t0 = None, time.perf_counter()
        b = await Browser().start()
        rows.append({"stage": "init (browser+mirage load)", "s": time.perf_counter() - t0})
        t0 = time.perf_counter()
        slot = await b.slot()
        rows.append({"stage": "new slot (context+page)", "s": time.perf_counter() - t0})
        for task in TASKS:  # same slot across tasks: task switch = page.goto
            for seed in range(n):
                t0 = time.perf_counter()
                obs = await slot.reset(task, seed)
                rows.append({"stage": "reset total", "s": time.perf_counter() - t0})
                rows.append({"stage": "  mirage", "s": obs.mirage_s})
                t0 = time.perf_counter()
                await slot._shot()
                rows.append({"stage": "  screenshot (hi-res png)", "s": time.perf_counter() - t0})
                e = obs.elements[0]
                t0 = time.perf_counter()
                r = await slot.step(f"click_xy({e.x}, {e.y})")
                rows.append({"stage": "step total", "s": time.perf_counter() - t0})
                rows.append({"stage": "  mirage", "s": r.obs.mirage_s})
        await b.close()
        return rows
    return asyncio.run(go())


def _scripted():
    sys.path.insert(0, os.path.dirname(__file__))
    sys.argv = sys.argv[:1]
    from scripted_eval import plan
    return plan


def validate(n):
    """Same seed -> same goal in both envs; scripted policy gets the same reward."""
    from tiny_eyes.env import TinyEyesEnv
    from tiny_eyes.fastenv import Browser
    plan = _scripted()

    v1 = {}
    for task in TASKS:
        env = TinyEyesEnv(task)
        for seed in range(n):
            obs, reward = env.reset(seed), 0.0
            for a in plan(task, obs):
                r = env.step(a)
                reward = max(reward, r.reward)
                if r.done:
                    break
            v1[task, seed] = (obs.goal, reward)
        env.close()

    async def go():
        b = await Browser().start()
        slot, out = await b.slot(), {}
        for task in TASKS:
            for seed in range(n):
                obs, reward = await slot.reset(task, seed), 0.0
                for a in plan(task, obs):
                    r = await slot.step(a)
                    reward = max(reward, r.reward)
                    if r.done:
                        break
                out[task, seed] = (obs.goal, reward)
        await b.close()
        return out
    import concurrent.futures  # BrowserGym's sync Playwright owns this thread's event loop
    v2 = concurrent.futures.ThreadPoolExecutor(1).submit(asyncio.run, go()).result()
    same_goal = sum(v1[k][0] == v2[k][0] for k in v1)
    for task in TASKS:
        r1 = sum(v1[task, s][1] for s in range(n))
        r2 = sum(v2[task, s][1] for s in range(n))
        print(f"{task:24s} scripted success v1 {r1:.0f}/{n}  v2 {r2:.0f}/{n}")
    print(f"same goal for same seed: {same_goal}/{len(v1)}")
    for k in v1:
        if v1[k] != v2[k]:
            print("  diff", k, v1[k], v2[k])


def throughput(n, ks):
    """n scripted episodes per task, spread over K slots in one browser + one Mirage."""
    from tiny_eyes.fastenv import Browser
    plan = _scripted()

    async def episode(slot, task, seed):
        obs, reward = await slot.reset(task, seed), 0.0
        steps = 1
        for a in plan(task, obs):
            r = await slot.step(a)
            steps += 1
            reward = max(reward, r.reward)
            if r.done:
                break
        return reward, steps

    async def go(k):
        b = await Browser().start()
        slots = [await b.slot() for _ in range(k)]
        jobs = asyncio.Queue()
        for task in TASKS:
            for seed in range(n):
                jobs.put_nowait((task, seed))
        res = []

        async def worker(slot):
            while not jobs.empty():
                res.append(await episode(slot, *jobs.get_nowait()))
        t0 = time.perf_counter()
        await asyncio.gather(*(worker(s) for s in slots))
        dt = time.perf_counter() - t0
        await b.close()
        obs_n = sum(s for _, s in res)
        print(f"K={k:2d}  {len(res)} episodes in {dt:6.1f}s  -> {len(res)/dt:5.2f} ep/s, "
              f"{obs_n/dt:5.2f} obs/s, success {sum(r for r, _ in res):.0f}/{len(res)}")
    for k in ks:
        asyncio.run(go(k))


if __name__ == "__main__":
    which, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
    if which == "validate":
        sys.exit(validate(n))
    if which == "throughput":
        sys.exit(throughput(n, [int(k) for k in sys.argv[3:]] or [1, 2, 4]))
    rows = {"v1": bench_v1, "v2": bench_v2}[which](n)
    agg = {}
    for r in rows:
        agg.setdefault(r["stage"], []).append(r["s"])
    print(f"{'stage':32} {'n':>3} {'mean s':>8} {'max s':>8}")
    for k, v in agg.items():
        print(f"{k:32} {len(v):3d} {sum(v)/len(v):8.3f} {max(v):8.3f}")
    print(json.dumps({k: round(sum(v) / len(v), 3) for k, v in agg.items()}))
