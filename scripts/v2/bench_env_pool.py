"""Client + load generator for the v2 env pool (src/tiny_eyes/v2_env_server.py).

Load mode: N client threads, each one lease at a time: acquire -> reset (MiniWoB task, seed)
-> up to --steps random BID clicks (text only; one screenshot per episode on every 10th
episode) -> release. Every request is logged to JSONL with its wall time, status and error class.

Isolation mode: K leases, same task and seed, reset concurrently; every observation must be
identical. Then, for several rounds, one lease solves the task (or misclicks) and every other
lease must keep the same observation and reward 0.

    python scripts/v2/bench_env_pool.py --url http://127.0.0.1:19101 --contexts 8 \
        --duration 120 --warmup 20 --out results/v2/env_pool_bench/raw/n8_r1.jsonl
    python scripts/v2/bench_env_pool.py --url http://127.0.0.1:19101 --mode isolation --contexts 8

The token is read from TINY_EYES_POOL_TOKEN (never printed). Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import random
import re
import statistics
import threading
import time
import uuid
from urllib.parse import urlsplit

TASKS = ["miniwob.click-button", "miniwob.click-link", "miniwob.enter-text",
         "miniwob.click-checkboxes", "miniwob.choose-list"]


WEBSHOP_TRAIN: list[int] = []   # --webshop-frac > 0: mix WebShop train goals (task ids from the manifest)
WEBSHOP_FRAC = 0.0


class Client:
    """One keep-alive HTTP connection; not shared between threads."""

    def __init__(self, url: str, token: str | None, timeout: float = 90.0):
        parts = urlsplit(url)
        self.host, self.port = parts.hostname, parts.port
        self.token, self.timeout = token, timeout
        self.conn: http.client.HTTPConnection | None = None

    def call(self, method: str, path: str, body: dict | None = None):
        """Returns (status, parsed-json-or-bytes, elapsed_ms). Reconnects once on a dropped socket."""
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = json.dumps(body or {}).encode()
        for attempt in (0, 1):
            if self.conn is None:
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            t0 = time.perf_counter()
            try:
                self.conn.request(method, path, body=data, headers=headers)
                resp = self.conn.getresponse()
                raw = resp.read()
                ms = (time.perf_counter() - t0) * 1000
                ctype = resp.getheader("Content-Type") or ""
                payload = json.loads(raw) if ctype.startswith("application/json") else raw
                return resp.status, payload, ms
            except (http.client.HTTPException, ConnectionError, OSError):
                self.conn.close()
                self.conn = None
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")


def err_class(payload) -> str | None:
    if isinstance(payload, dict) and "error" in payload:
        return payload["error"].get("class", "unknown")
    return None


class Log:
    def __init__(self, path: str | None):
        self.rows: list[dict] = []
        self.lock = threading.Lock()
        self.path = path
        self.t0 = time.perf_counter()

    def add(self, **row):
        row["t"] = round(time.perf_counter() - self.t0, 3)
        with self.lock:
            self.rows.append(row)


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = min(len(values) - 1, max(0, round(q / 100 * (len(values) - 1))))
    return round(values[k], 1)


def load_mode(args, token) -> dict:
    log = Log(args.out)
    stop_at = time.perf_counter() + args.warmup + args.duration
    rng_master = random.Random(args.seed)

    def worker(tid: int):
        cli = Client(args.url, token)
        rng = random.Random(rng_master.random() + tid)
        episode = 0
        while time.perf_counter() < stop_at:
            episode += 1
            status, body, ms = cli.call("POST", "/leases", {
                "rollout_id": f"bench-{tid}-{episode}", "request_id": uuid.uuid4().hex[:32]})
            log.add(thread=tid, op="acquire", ms=ms, status=status, cls=err_class(body))
            if status != 200:
                time.sleep(0.05)  # pool_exhausted: back off, the request is still counted
                continue
            lease = body["lease_id"]
            task = (f"webshop/goal{rng.choice(WEBSHOP_TRAIN)}" if WEBSHOP_TRAIN and rng.random() < WEBSHOP_FRAC
                    else TASKS[rng.randrange(len(TASKS))])
            seed = rng.randrange(10**6)
            status, body, ms = cli.call("POST", f"/leases/{lease}/reset", {
                "request_id": uuid.uuid4().hex, "task_id": task, "seed": seed})
            log.add(thread=tid, op="reset", ms=ms, status=status, cls=err_class(body), task=task)
            if status != 200:
                cli.call("POST", f"/leases/{lease}/release", {})
                continue
            obs, version = body["obs"], body["obs_version"]
            for step in range(args.steps):
                if not obs["bids"]:
                    break
                bid = obs["bids"][rng.randrange(len(obs["bids"]))]
                status, body, ms = cli.call("POST", f"/leases/{lease}/step", {
                    "request_id": uuid.uuid4().hex, "obs_version": version,
                    "action": f'click("{bid}")'})
                cls = err_class(body) if status != 200 else (
                    body["error"]["class"] if body.get("error") else None)
                log.add(thread=tid, op="step", ms=ms, status=status, cls=cls, task=task,
                        reward=body.get("reward") if status == 200 else None)
                if status != 200:
                    break  # infra or stale: end this episode, release below
                obs, version = body["obs"], body["obs_version"]
                if body["terminated"] or body["truncated"]:
                    break
                if episode % 10 == 0 and step == 1:  # on-demand screenshot, sampled
                    status, png, ms = cli.call("POST", f"/leases/{lease}/screenshot", {
                        "request_id": uuid.uuid4().hex, "obs_version": version})
                    log.add(thread=tid, op="screenshot", ms=ms, status=status,
                            cls=err_class(png), bytes=len(png) if isinstance(png, bytes) else 0)
            status, body, ms = cli.call("POST", f"/leases/{lease}/release", {})
            log.add(thread=tid, op="release", ms=ms, status=status, cls=err_class(body))

    threads = [threading.Thread(target=worker, args=(i,), daemon=True)
               for i in range(args.contexts)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            for row in log.rows:
                f.write(json.dumps(row) + "\n")
    return summarize(log.rows, args)


def summarize(rows: list[dict], args) -> dict:
    measured = [r for r in rows if r["t"] >= args.warmup]
    span = max(args.duration, 1e-9)
    out = {"contexts": args.contexts, "duration_s": args.duration, "warmup_s": args.warmup,
           "steps_per_s": None, "episodes": None, "ops": {}, "error_classes": {}}
    for op in ("acquire", "reset", "step", "screenshot", "release"):
        ms = [r["ms"] for r in measured if r["op"] == op and r["status"] == 200]
        n_all = [r for r in measured if r["op"] == op]
        out["ops"][op] = {"n": len(n_all), "ok": len(ms), "p50_ms": pct(ms, 50),
                          "p95_ms": pct(ms, 95), "p99_ms": pct(ms, 99),
                          "mean_ms": round(statistics.fmean(ms), 1) if ms else None}
    for r in measured:
        if r.get("cls"):
            key = f"{r['op']}:{r['cls']}"
            out["error_classes"][key] = out["error_classes"].get(key, 0) + 1
    steps = [r for r in measured if r["op"] == "step"]
    resets = [r for r in measured if r["op"] == "reset" and r["status"] == 200]
    out["steps_per_s"] = round(len(steps) / span, 2)
    out["resets_per_s"] = round(len(resets) / span, 2)
    out["episodes"] = len(resets)
    infra = sum(1 for r in measured if r.get("cls") == "infra_error")
    total_calls = len(measured)
    out["infra_error_rate"] = round(infra / max(total_calls, 1), 5)
    out["action_error_rate"] = round(
        sum(1 for r in steps if r.get("cls") == "action_error") / max(len(steps), 1), 4)
    out["pool_exhausted"] = sum(1 for r in measured if r.get("cls") == "pool_exhausted")
    out["stale_observation"] = sum(1 for r in measured if r.get("cls") == "stale_observation")
    out["calls"] = total_calls
    out["mean_reward_per_step"] = round(
        statistics.fmean([r["reward"] for r in steps if r.get("reward") is not None]), 4) \
        if any(r.get("reward") is not None for r in steps) else None
    return out


def _obs_hash(obs: dict) -> str:
    return hashlib.sha256(json.dumps([obs["goal"], obs["axtree"], obs["bids"]]).encode()).hexdigest()[:16]


def _target_bid(obs: dict) -> str | None:
    m = re.search(r"[\"']([^\"']+)[\"']", obs["goal"])
    if not m:
        return None
    for line in obs["axtree"].splitlines():
        if f"'{m.group(1)}'" in line and "button" in line:
            found = re.findall(r"^\s*\[([^\]\s]+)\]", line)
            if found:
                return found[0]
    return None


def isolation_mode(args, token) -> dict:
    """K leases on the same seed: identical obs; one solver per round must not leak."""
    cli = Client(args.url, token)
    leases = []
    for i in range(args.contexts):
        status, body, _ = cli.call("POST", "/leases", {"rollout_id": f"iso-{i}"})
        assert status == 200, body
        leases.append(body["lease_id"])
    task, seed = "miniwob.click-button", args.seed
    results = {"contexts": args.contexts, "rounds": [], "same_seed_identical": None,
               "cross_context_leaks": 0, "checks": 0}
    lock = threading.Lock()

    def reset_all():
        obs = [None] * len(leases)
        version = [None] * len(leases)

        def one(i):
            c = Client(args.url, token)
            status, body, _ = c.call("POST", f"/leases/{leases[i]}/reset", {
                "request_id": uuid.uuid4().hex, "task_id": task, "seed": seed})
            assert status == 200, body
            with lock:
                obs[i], version[i] = body["obs"], body["obs_version"]

        ths = [threading.Thread(target=one, args=(i,)) for i in range(len(leases))]
        [t.start() for t in ths]
        [t.join() for t in ths]
        return obs, version

    obs, version = reset_all()
    hashes = {_obs_hash(o) for o in obs}
    results["same_seed_identical"] = len(hashes) == 1
    results["initial_hash"] = _obs_hash(obs[0])
    for rnd in range(args.rounds):
        obs, version = reset_all()
        base = {i: _obs_hash(obs[i]) for i in range(len(leases))}
        solver = rnd % len(leases)
        target = _target_bid(obs[solver])
        misclick = rnd % 2 == 1  # alternate success and failure
        # a live, non-target BID: a real click in the browser that must not score
        other = next((b for b in obs[solver]["bids"] if b != target), None)
        bid = target if (target and not misclick) else other
        if bid is None:
            raise SystemExit("no live BID to click in the isolation task")
        status, body, _ = cli.call("POST", f"/leases/{leases[solver]}/step", {
            "request_id": uuid.uuid4().hex, "obs_version": version[solver],
            "action": f'click("{bid}")'})
        solver_reward = body.get("reward") if status == 200 else None
        solver_error = (body.get("error") or {}).get("class")  # None: a clean browser action
        leaks = 0
        for i in range(len(leases)):
            if i == solver:
                continue
            status, fresh, _ = cli.call("POST", f"/leases/{leases[i]}/observe",
                                        {"request_id": uuid.uuid4().hex})
            results["checks"] += 1
            if status != 200 or _obs_hash(fresh["obs"]) != base[i]:
                leaks += 1
            st2, step_body, _ = cli.call("POST", f"/leases/{leases[i]}/step", {
                "request_id": uuid.uuid4().hex, "obs_version": version[i], "action": "noop()"})
            if st2 == 200 and step_body.get("reward", 0.0) != 0.0:
                leaks += 1  # reward without a click in this context
        results["cross_context_leaks"] += leaks
        results["rounds"].append({"round": rnd, "solver": solver, "solver_action": "target"
                                  if not misclick and target else "misclick",
                                  "solver_reward": solver_reward, "solver_error": solver_error,
                                  "leaks": leaks})
    for lease in leases:
        cli.call("POST", f"/leases/{lease}/release", {})
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--mode", choices=["load", "isolation"], default="load")
    ap.add_argument("--contexts", type=int, required=True, help="concurrent client threads/leases")
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--warmup", type=float, default=20.0)
    ap.add_argument("--steps", type=int, default=8, help="max actions per episode")
    ap.add_argument("--rounds", type=int, default=6, help="isolation rounds")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=None, help="raw JSONL (load mode)")
    ap.add_argument("--webshop-frac", type=float, default=0.0, help="share of episodes on WebShop train goals")
    ap.add_argument("--webshop-ids", default="8,31,54,63,75,163,185,237", help="WebShop train goal ids")
    a = ap.parse_args(argv)
    global WEBSHOP_FRAC, WEBSHOP_TRAIN
    WEBSHOP_FRAC = a.webshop_frac
    WEBSHOP_TRAIN = [int(x) for x in a.webshop_ids.split(",") if x] if a.webshop_frac > 0 else []
    token = os.environ.get("TINY_EYES_POOL_TOKEN") or None
    if a.mode == "load":
        summary = load_mode(a, token)
        if a.out:
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    else:
        summary = isolation_mode(a, token)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
