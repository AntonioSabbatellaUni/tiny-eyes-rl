"""play.py RUN PARALLEL TRIES [--exam] [task ids...]: plays tasks, scores them, writes /shared/RUN.results.jsonl.
Split train only, unless --exam or --dev. For training the episode is closed one model call after the task is solved (solved_at is saved: that call shows the finished screen);
--dev and --exam runs are never helped. Every try has its own id; a run name can not be used twice. reward null = infrastructure problem, not a failure."""

import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, "/shared")
from tasks import T, PORT, check

split = "exam" if "--exam" in sys.argv else "dev" if "--dev" in sys.argv else "train"
args = [a for a in sys.argv[1:] if a not in ("--exam", "--dev")]
run, par, tries, ids = args[0], int(args[1]), int(args[2]), args[3:]
todo = [k for k in T if k["split"] == split and (not ids or k["id"] in ids)]
if ids and len(todo) != len(set(ids)):
    raise SystemExit("some ids are unknown or belong to the other split")
out = open(f"/shared/{run}.results.jsonl", "x")
q = queue.Queue()
lock = threading.Lock()
stop = threading.Event()
[q.put((k, n)) for n in range(1, tries + 1) for k in todo]


def calls_of(ep):
    try:
        return [json.loads(line) for line in open(f"/shared/calls/{ep}.jsonl")]
    except (OSError, ValueError):
        return []


def watch(k, ep, d, proc):
    """Look at the saved state every second; when the task is solved, wait for one more call that saw it, then stop the client."""
    before = solved = None
    while proc.poll() is None:
        time.sleep(1)
        try:
            pid = int(open(d + "client.pid").read())
            before = before or json.load(open(d + "before.json"))["current_state"]
            port, sid = open(d + "session").read().split()
            now = json.load(
                urllib.request.urlopen(f"http://localhost:{port}/go?sid={sid}", timeout=5)
            )["current_state"]
            reward = check(k, before, now)[0]
        except Exception:  # not started yet, or a half-saved state: look again
            continue
        if reward != 1:
            solved = None
            continue
        solved = solved or time.time()
        if any(c["t"] > solved + 1 for c in calls_of(ep)):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
            return solved
    return solved


def work(w):
    while not stop.is_set():
        try:
            k, n = q.get_nowait()
        except queue.Empty:
            return
        ep = f"{run}-{k['id']}-t{n}"
        d = f"/shared/out/{ep}/"
        proc = subprocess.Popen(
            [
                "/shared/episode.sh",
                ep,
                "-",
                str(PORT[k["app"]]),
                k["path"],
                str(8765 + w),
                k["goal"],
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        solved = watch(k, ep, d, proc) if split == "train" else None
        code = proc.wait()
        end = {}
        try:
            end = json.load(open(d + "end.json"))
            r, why = check(
                k, *(json.load(open(d + x))["current_state"] for x in ("before.json", "after.json"))
            )
        except Exception as e:
            r, why = None, f"{type(e).__name__}: {e} (script exit {code})"
        calls = calls_of(ep)
        log = open(d + "client.log").read() if os.path.exists(d + "client.log") else ""
        if not calls:
            r, why = None, "no model call"
        elif "Model call failed" in log and all(
            c["status"] == 200 and c["finish"] and not c["error"] for c in calls
        ):
            why = "the model gave no command: " + why  # it thought until the limit: its own failure
        elif "Task exceeded its time limit" in log or "Model call failed" in log:
            r, why = None, "model or time problem: " + why
        if any(c["status"] == 402 for c in calls) or "budget" in " ".join(
            str(c["error"]) for c in calls
        ):
            stop.set()
        with lock:
            out.write(
                json.dumps(
                    dict(
                        episode=ep,
                        id=k["id"],
                        split=k["split"],
                        reward=r,
                        why=why,
                        solved_at=solved,
                        done=calls[-1]["text"].strip().split("\n")[-1].startswith("done")
                        if calls
                        else False,
                        calls=len(calls),
                        errors=sum(bool(c["error"]) for c in calls),
                        cost=round(sum(c["cost"] for c in calls), 6),
                        **end,
                    )
                )
                + "\n"
            )
            out.flush()


ts = [threading.Thread(target=work, args=(w,)) for w in range(par)]
[t.start() for t in ts]
[t.join() for t in ts]
