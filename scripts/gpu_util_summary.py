"""Summarize an nvidia-smi CSV log (timestamp, util %, mem util %, mem MiB, power W).

  python scripts/gpu_util_summary.py /workspace/logs/gpu_pilot1.csv [--from HH:MM] [--to HH:MM]
"""
import sys

args = sys.argv[1:]
lo = args[args.index("--from") + 1] if "--from" in args else "00:00"
hi = args[args.index("--to") + 1] if "--to" in args else "99:99"
rows = []
for line in open(args[0]):
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 5 or not parts[1].isdigit():
        continue
    hm = parts[0].split()[1][:5]
    if lo <= hm <= hi:
        rows.append((int(parts[1]), float(parts[3]), float(parts[4])))
if not rows:
    sys.exit("no samples")
u = sorted(r[0] for r in rows)
n = len(u)
print(f"{n} samples (~{n * 2 / 60:.0f} min)")
print(f"GPU util: mean {sum(u) / n:.0f}%  median {u[n // 2]}%  "
      f">=90%: {sum(x >= 90 for x in u) / n:.0%}  <10% (idle): {sum(x < 10 for x in u) / n:.0%}")
print(f"memory: mean {sum(r[1] for r in rows) / n / 1024:.1f} GiB  max {max(r[1] for r in rows) / 1024:.1f} GiB")
print(f"power: mean {sum(r[2] for r in rows) / n:.0f} W  max {max(r[2] for r in rows):.0f} W")
