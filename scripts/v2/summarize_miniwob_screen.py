"""Summarize a miniwob_screen JSONL into per-family, per-seed pass rates and failure modes."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path


def classify(ep: dict) -> str:
    res = ep.get("result") or {}
    if res.get("error"):
        return "env_error"
    acts = ep.get("actions", [])
    invalid = sum(1 for a in acts if a.get("kind") == "invalid")
    if acts and invalid * 2 >= len(acts):
        return "invalid_replies"
    if res.get("terminal_reason") == "policy_timeout":
        return "timeout_no_success"
    if res.get("terminal_reason") == "agent_done":
        return "gave_up_done"
    return "ended_zero_reward"


def main(path: str) -> None:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for ep in rows:
        groups[(ep["task"], ep["seed"])].append(ep)
    fams: dict[str, dict] = {}
    for (task, seed), eps in groups.items():
        fam = task.split("miniwob.")[1]
        f = fams.setdefault(fam, {"split": eps[0]["split"], "seeds": {}, "decisions": [],
                                  "tokens": [], "fail": collections.Counter()})
        wins = sum(1 for e in eps if (e.get("result") or {}).get("reward", 0) > 0)
        f["seeds"][seed] = (wins, len(eps))
        for e in eps:
            f["decisions"].append(len(e.get("actions", [])))
            f["tokens"].append(sum(a.get("generated_tokens", 0) for a in e.get("actions", [])))
            if (e.get("result") or {}).get("reward", 0) <= 0:
                f["fail"][classify(e)] += 1
    print("| family | split | seed 42 | seed 43 | mixed? | avg decisions | avg gen tokens | typical failure |")
    print("|---|---|---|---|---|---|---|---|")
    for fam, f in sorted(fams.items()):
        s = f["seeds"]
        mixed = any(0 < w < n for w, n in s.values())
        def cell(sd, s=s):
            return f"{s[sd][0]}/{s[sd][1]}" if sd in s else "-"
        dec = sum(f["decisions"]) / max(1, len(f["decisions"]))
        tok = sum(f["tokens"]) / max(1, len(f["tokens"]))
        fail = ", ".join(f"{k} ({v})" for k, v in f["fail"].most_common(2)) or "none"
        print(f"| {fam} | {f['split']} | {cell(42)} | {cell(43)} | {'yes' if mixed else 'no'} | "
              f"{dec:.1f} | {tok:.0f} | {fail} |")


if __name__ == "__main__":
    main(sys.argv[1])
