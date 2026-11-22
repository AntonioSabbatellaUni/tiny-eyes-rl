"""One short real call to the policy endpoint before any run.

Checks budget forcing: think up to N tokens, force-close </think>, then get the action.
"""
import json
import os
import time
import urllib.request

URL = os.environ.get("LLM_URL", "http://host.docker.internal:1234/v1") + "/completions"
MODEL = os.environ.get("LLM_MODEL", "qwen3.5-0.8b")
USER = ('Goal: Click on the "no" button.\nElements:\n[1] "submit" (text) @ (46, 173)\n'
        '[2] "no" (text) @ (26, 111)\nReply with exactly one action like click(ID).')
PROMPT = f"<|im_start|>user\n{USER}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def complete(prompt, max_tokens, stop):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.6,
            "top_p": 0.95, "stop": stop}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=120))
    return r["choices"][0]["text"], r["usage"]["completion_tokens"]


for budget in (0, 128, 256):
    t = time.time()
    think, n = complete(PROMPT, budget, ["</think>"]) if budget else ("", 0)
    answer, m = complete(PROMPT + think + "\n</think>\n\n", 32, ["<|im_end|>", "\n"])
    print(f"budget={budget:3d} think_tokens={n:3d} answer_tokens={m:2d} {time.time() - t:.1f}s "
          f"-> {answer.strip()!r}")
