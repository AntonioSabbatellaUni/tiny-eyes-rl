"""Paired comparison of two paired_eval.py outputs: exact McNemar per task and overall.

  python scripts/mcnemar.py runs/eval/step0.jsonl runs/eval/step20.jsonl
"""
import json
import sys
from math import comb


def load(p):
    return {(r["task"], r["seed"]): r["success"] for r in map(json.loads, open(p))
            if r.get("success") is not None}


def exact_p(b, c):  # two-sided exact binomial test on discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


A, B = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(A.keys() & B.keys())
print(f"{len(keys)} paired episodes  A={sys.argv[1]}  B={sys.argv[2]}")
print(f"{'task':28} {'n':>4} {'A ok':>5} {'B ok':>5} {'B-only':>7} {'A-only':>7} {'p':>8}")
for task in sorted({k[0] for k in keys}) + ["ALL"]:
    ks = [k for k in keys if task in ("ALL", k[0])]
    a, b = sum(A[k] for k in ks), sum(B[k] for k in ks)
    gain = sum(B[k] and not A[k] for k in ks)
    loss = sum(A[k] and not B[k] for k in ks)
    print(f"{task:28} {len(ks):4} {a:5} {b:5} {gain:7} {loss:7} {exact_p(gain, loss):8.4f}")
