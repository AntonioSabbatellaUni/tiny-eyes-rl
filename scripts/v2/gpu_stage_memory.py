"""Mark stage boundaries and record peak GPU memory from the 5-second nvidia-smi CSV."""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

LOG = Path(os.environ.get("LOGS", "/workspace/logs"))
CSV = LOG / "gpu_util.csv"
STAGES = LOG / "gpu_stages"


def main(action: str, name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise SystemExit("stage name must be alphanumeric, dash, underscore, or dot")
    STAGES.mkdir(parents=True, exist_ok=True)
    marker = STAGES / f"{name}.offset"
    if action == "begin":
        lines = sum(1 for _ in CSV.open()) if CSV.exists() else 0
        marker.write_text(f"{lines}\n")
        return
    if action != "end" or not marker.exists():
        raise SystemExit("usage: gpu_stage_memory.py begin|end NAME (begin marker missing)")
    start = int(marker.read_text().strip())
    rows = list(csv.reader(CSV.open()))[start:] if CSV.exists() else []
    samples = []
    for row in rows:
        if len(row) < 6:
            continue
        try:
            samples.append({"timestamp": row[0].strip(), "gpu_util_pct": int(row[1].strip().rstrip("%")),
                            "memory_used_mib": int(row[3].strip().split()[0]),
                            "memory_total_mib": int(row[4].strip().split()[0])})
        except (ValueError, IndexError):
            continue
    out = {"stage": name, "gpu_samples": len(samples),
           "peak_memory_used_mib": max((r["memory_used_mib"] for r in samples), default=None),
           "peak_gpu_util_pct": max((r["gpu_util_pct"] for r in samples), default=None),
           "samples": samples}
    (STAGES / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
    marker.unlink()
    print(json.dumps({k: v for k, v in out.items() if k != "samples"}))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: gpu_stage_memory.py begin|end NAME")
    main(sys.argv[1], sys.argv[2])
