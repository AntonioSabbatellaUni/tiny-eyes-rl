"""Divergence guard: read veRL step lines on stdin, print STOP when the last 2 steps look collapsed.

  grep -a -oE 'step:[0-9]+ .*' train_<run>.log | python3 scripts/v2/train_guard.py
Thresholds: PILOT_GUARD_MIN_ENTROPY (actor/entropy) and PILOT_GUARD_MAX_GRAD (actor/grad_norm).
"""
import math
import os
import re
import sys

# pilot_status.py's parse, plus nan/inf (a non-finite grad_norm must not look healthy)
STEP_KV = re.compile(r"([\w/@.\-]+):(?:np\.float64\()?(-?(?:[0-9.eE+-]+|nan|inf))", re.IGNORECASE)
ACTOR = ("actor/entropy", "actor/grad_norm")


def parse_steps(text):
    steps = []
    for line in text.splitlines():
        kv = dict(STEP_KV.findall(line))
        if "step" in kv and any(k in kv for k in ACTOR):  # val-only lines carry no actor metrics
            steps.append({k: float(v) for k, v in kv.items()})
    return steps


def diverged(steps, min_entropy=0.6, max_grad=10.0, consecutive=2):
    last = steps[-consecutive:]
    return len(last) == consecutive and all(
        not math.isfinite(e) or e < min_entropy or not math.isfinite(g) or g > max_grad
        for s in last for e, g in [(s.get("actor/entropy", min_entropy), s.get("actor/grad_norm", 0.0))])


if __name__ == "__main__":
    steps = parse_steps(sys.stdin.read())
    if diverged(steps, float(os.environ.get("PILOT_GUARD_MIN_ENTROPY", 0.6)),
                float(os.environ.get("PILOT_GUARD_MAX_GRAD", 10))):
        s = steps[-1]
        print(f"STOP step {int(s['step'])}: entropy {s.get('actor/entropy')} grad_norm {s.get('actor/grad_norm')}")
