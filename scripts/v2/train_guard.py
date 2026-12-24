"""Training guard: read the train log on stdin, print STOP when the last 2 steps look collapsed or browsers keep failing.

  grep -a -oE 'step:[0-9]+ .*|env infra failure, restarting' train_<run>.log | python3 scripts/v2/train_guard.py
Thresholds: PILOT_GUARD_ENTROPY_RATIO (actor/entropy, as a share of the first step), PILOT_GUARD_MAX_GRAD
(actor/grad_norm) and PILOT_GUARD_MAX_INFRA (episode restarts after a browser failure, within one step).
"""
import math
import os
import re
import sys

# pilot_status.py's parse, plus nan/inf (a non-finite grad_norm must not look healthy)
STEP_KV = re.compile(r"([\w/@.\-]+):(?:np\.float64\()?(-?(?:[0-9.eE+-]+|nan|inf))", re.IGNORECASE)
ACTOR = ("actor/entropy", "actor/grad_norm")
INFRA = "env infra failure, restarting"  # logged by v2_agent_loop.py


def parse_steps(text):
    steps = []
    for line in text.splitlines():
        kv = dict(STEP_KV.findall(line))
        if "step" in kv and any(k in kv for k in ACTOR):  # val-only lines carry no actor metrics
            steps.append({k: float(v) for k, v in kv.items()})
    return steps


def infra_failures(text):
    """The most episode restarts seen within one training step (the unfinished step counts too)."""
    worst = count = 0
    for line in text.splitlines():
        if INFRA in line:
            count += 1
            worst = max(worst, count)
        elif "step:" in line:  # also the validation-only line before training
            count = 0
    return worst


def diverged(steps, entropy_ratio=0.5, max_grad=10.0, consecutive=2):
    min_entropy = entropy_ratio * steps[0].get("actor/entropy", 0.0) if steps else 0.0
    last = steps[-consecutive:]
    return len(last) == consecutive and all(
        not math.isfinite(e) or e < min_entropy or not math.isfinite(g) or g > max_grad
        for s in last for e, g in [(s.get("actor/entropy", min_entropy), s.get("actor/grad_norm", 0.0))])


if __name__ == "__main__":
    log = sys.stdin.read()
    steps, failures = parse_steps(log), infra_failures(log)
    if failures >= int(os.environ.get("PILOT_GUARD_MAX_INFRA", 7)):
        print(f"STOP: {failures} episode restarts after browser failures within one step")
    elif diverged(steps, float(os.environ.get("PILOT_GUARD_ENTROPY_RATIO", 0.5)),
                  float(os.environ.get("PILOT_GUARD_MAX_GRAD", 10))):
        s = steps[-1]
        print(f"STOP step {int(s['step'])}: entropy {s.get('actor/entropy')} grad_norm {s.get('actor/grad_norm')}")
