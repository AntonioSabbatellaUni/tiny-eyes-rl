"""How often does the policy close </think> on its own within a budget?

For each real MiniWoB observation, let the model think up to MAX tokens and record where it
emits </think>. The natural-finish rate for any budget B is P(length <= B).
"""
import json
import os
import sys
import time
import urllib.request

from tiny_eyes.prompt import chat_prompt

URL = os.environ.get("LLM_URL", "http://host.docker.internal:1234/v1") + "/completions"
MODEL = os.environ.get("LLM_MODEL", "qwen3.5-0.8b")
MAX = 1024
SAMPLES = int(sys.argv[2]) if len(sys.argv) > 2 else 2


def think_tokens(prompt: str) -> tuple[int, bool]:
    body = {"model": MODEL, "prompt": prompt, "max_tokens": MAX, "stop": ["</think>"],
            "temperature": 0.6, "top_p": 0.95, "top_k": 20}  # Qwen thinking-mode defaults
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    n = r["usage"]["completion_tokens"]
    finished = r["choices"][0].get("finish_reason") == "stop" and n < MAX
    return n, finished


rows = [json.loads(line) for line in open(sys.argv[1])]
lengths, t0 = [], time.time()
for row in rows:
    for _ in range(SAMPLES):
        n, finished = think_tokens(chat_prompt(row["goal"], row["obs"], []))
        lengths.append(n if finished else None)  # None = never closed within MAX
print(f"{len(lengths)} samples in {time.time() - t0:.0f}s")
closed = sorted(n for n in lengths if n is not None)
if closed:
    print(f"closed on its own within {MAX}: {len(closed)}/{len(lengths)}  "
          f"median length {closed[len(closed) // 2]} tokens")
for b in (64, 128, 256, 512, 1024):
    k = sum(1 for n in lengths if n is not None and n <= b)
    print(f"budget {b:5d}: natural finish {k:3d}/{len(lengths)} = {100 * k / len(lengths):5.1f}%")
