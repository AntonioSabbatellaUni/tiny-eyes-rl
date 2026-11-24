"""Aggregate scripts/v2/bench_env_pool_mac.sh output into markdown tables.

    python scripts/v2/summarize_env_pool_bench.py results/v2/env_pool_bench
"""
from __future__ import annotations

import glob
import json
import os
import re
import statistics
import sys


def _mem_gib(text: str) -> float | None:
    m = re.match(r"\s*([\d.]+)\s*([KMG]i?B)", text)
    if not m:
        return None
    scale = {"KiB": 1 / 1024 / 1024, "MiB": 1 / 1024, "GiB": 1.0, "KB": 1 / 1024 / 1024,
             "MB": 1 / 1024, "GB": 1.0}
    return float(m.group(1)) * scale.get(m.group(2), 1.0)


def stats_peaks(path: str, name: str) -> dict:
    cpu_max, mem_max, load_max = 0.0, 0.0, 0.0
    if not os.path.exists(path):
        return {}
    for line in open(path, errors="replace"):
        if line.startswith(name + " "):
            m = re.search(r"cpu=([\d.]+)%", line)
            if m:
                cpu_max = max(cpu_max, float(m.group(1)))
            mem = re.search(r"mem=(.*)", line)
            if mem:
                val = _mem_gib(mem.group(1))
                if val is not None:
                    mem_max = max(mem_max, val)
        m = re.search(r"load averages?: ([\d.]+)", line)
        if m:
            load_max = max(load_max, float(m.group(1)))
    return {"cpu_max_pct": cpu_max, "mem_max_gib": round(mem_max, 2), "load1_max": load_max}


def med(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 1) if values else None


def main(root: str):
    rows = []
    for n in sorted({int(re.search(r"n(\d+)_r", p).group(1))
                     for p in glob.glob(os.path.join(root, "summary", "n*_r*.json"))}):
        runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, "summary", f"n{n}_r*.json")))]
        iso_path = os.path.join(root, "isolation", f"n{n}.json")
        iso = json.load(open(iso_path)) if os.path.exists(iso_path) else {}
        peaks = stats_peaks(os.path.join(root, "stats", f"n{n}.log"), f"tey-pool-{n}")
        ops = lambda op, k: med([r["ops"][op][k] for r in runs])  # noqa: E731
        rows.append({
            "N": n, "workers": 2, "per_worker": n // 2, "reps": len(runs),
            "episodes": med([r["episodes"] for r in runs]),
            "steps_s": med([r["steps_per_s"] for r in runs]),
            "resets_s": med([r["resets_per_s"] for r in runs]),
            "reset_p50": ops("reset", "p50_ms"), "reset_p95": ops("reset", "p95_ms"),
            "step_p50": ops("step", "p50_ms"), "step_p95": ops("step", "p95_ms"),
            "step_p99": ops("step", "p99_ms"),
            "shot_p50": ops("screenshot", "p50_ms"),
            "infra": sum(r["infra_error_rate"] for r in runs) / len(runs),
            "action_err": med([r["action_error_rate"] for r in runs]),
            "pool_exh": sum(r["pool_exhausted"] for r in runs),
            "iso_identical": iso.get("same_seed_identical"),
            "iso_leaks": iso.get("cross_context_leaks"),
            "iso_checks": iso.get("checks"),
            **peaks,
        })
    head = ("| N (contexts) | layout | reps | episodes/run | steps/s | resets/s | reset p50 / p95 ms "
            "| step p50 / p95 / p99 ms | infra err | action err | pool_exhausted "
            "| container CPU max % | container RAM max GiB | host load1 max |")
    print(head)
    print("|" + "---|" * 14)
    for r in rows:
        print(f"| {r['N']} | 2 x {r['per_worker']} | {r['reps']} | {r['episodes']} | {r['steps_s']} "
              f"| {r['resets_s']} | {r['reset_p50']} / {r['reset_p95']} "
              f"| {r['step_p50']} / {r['step_p95']} / {r['step_p99']} | {r['infra']:.4f} "
              f"| {r['action_err']} | {r['pool_exh']} | {r.get('cpu_max_pct')} "
              f"| {r.get('mem_max_gib')} | {r.get('load1_max')} |")
    print()
    print("| N | isolation: same seed identical | cross-context leaks | checks | screenshot p50 ms |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['N']} | {r['iso_identical']} | {r['iso_leaks']} | {r['iso_checks']} "
              f"| {r['shot_p50']} |")
    print()
    print("Per run (step p50 / p95, steps/s, infra rate, action error rate):")
    for n in [r["N"] for r in rows]:
        for p in sorted(glob.glob(os.path.join(root, "summary", f"n{n}_r*.json"))):
            s = json.load(open(p))
            print(f"- N={n} {os.path.basename(p)}: step {s['ops']['step']['p50_ms']} / "
                  f"{s['ops']['step']['p95_ms']} ms, {s['steps_per_s']} steps/s, "
                  f"infra {s['infra_error_rate']}, action_err {s['action_error_rate']}, "
                  f"errors {s['error_classes']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/v2/env_pool_bench")
