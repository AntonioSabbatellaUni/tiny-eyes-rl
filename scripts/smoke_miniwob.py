"""One MiniWoB episode end to end with a scripted policy, no LLM.

screenshot -> (upscale) -> Mirage -> find goal text -> mouse_click(x, y) -> reward
"""
import os
import re
import sys
import time

import browsergym.miniwob  # noqa: F401  (registers the tasks)
import cactus
import gymnasium as gym
from browsergym.core.action.highlevel import HighLevelActionSet
from PIL import Image

from tiny_eyes.observation import elements, render

TASK = sys.argv[1] if len(sys.argv) > 1 else "miniwob.click-button"
SCALE = 3  # MiniWoB pages are tiny; Mirage reads an upscaled copy

actions = HighLevelActionSet(subsets=["coord"], strict=False, multiaction=False)
env = gym.make(f"browsergym/{TASK}", action_mapping=actions.to_python_code)
cactus.set_threads(int(os.environ.get("MIRAGE_THREADS", "0")))
mirage = cactus.Mirage()

obs, _ = env.reset(seed=0)
goal = obs["goal"]
shot = Image.fromarray(obs["screenshot"])
w, h = shot.size
big = shot.resize((w * SCALE, h * SCALE), Image.LANCZOS)

t = time.time()
raw = mirage.describe(big)
dt = time.time() - t
els = elements(raw, w, h)  # pixel centres in ORIGINAL page coordinates

print(f"task={TASK} goal={goal!r} screenshot={w}x{h} mirage={dt:.2f}s")
print(render(els))

target = (re.findall(r'"([^"]+)"', goal) or [goal])[0].lower()
hit = next((e for e in els if e.label and target in e.label.lower()), None)
if hit is None:
    print(f"PERCEPTION MISS: {target!r} not in Mirage output")
    sys.exit(1)

action = f"mouse_click({hit.x}, {hit.y})"
_, reward, done, trunc, info = env.step(action)
print(f"action={action} reward={reward} done={done}")
big.save("runs/smoke_last.webp", quality=50)
env.close()
