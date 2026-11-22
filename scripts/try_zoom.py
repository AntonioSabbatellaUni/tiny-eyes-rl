"""Check whether zoom() recovers targets Mirage missed at full view."""
import re
import sys

from tiny_eyes.env import TinyEyesEnv

task, seed = sys.argv[1], int(sys.argv[2])
env = TinyEyesEnv(task)
obs = env.reset(seed)
target = re.findall(r'"([^"]+)"', obs.goal)[0].lower()
print("goal:", obs.goal)
print("full view finds target:", any(target in e.label.lower() for e in obs.elements))
for x, y, pct in [(80, 130, 200), (80, 130, 300)]:  # MiniWoB task area is ~160x210 at top-left
    r = env.step(f"zoom({x}, {y}, {pct})")
    hit = [e for e in r.obs.elements if target in e.label.lower() or "box" in e.kind or "rectangle" in e.kind]
    print(f"zoom({x},{y},{pct}) {r.obs.mirage_s:.2f}s ->", [(e.id, e.label or e.kind, e.x, e.y) for e in hit][:6])
env.close()
