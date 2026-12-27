"""Read-only vast.ai offer search and pilot budget model. Rents nothing, changes nothing.

    python3 scripts/v2/vast_offers.py [--top 5] [--out runs/vast_offers_<utc>.json]

Filters (SPEC_V2 §9 and the owner's shortlist): verified, rentable, not rented, one full GPU
(gpu_frac == 1) with >= 44 GB, reliability2 > 0.98, >= 60 GB host RAM, >= 16 effective CPU cores,
>= 100 GB disk. The API key is read into a 0600 curl header file that is removed afterwards and
is never printed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

API = "https://console.vast.ai/api/v0/bundles/"
KEY_FILE = Path.home() / ".config/vastai/vast_api_key"
GPUS = ("CMP 170HX", "RTX 4090", "RTX A6000", "RTX 6000Ada", "A40", "L40S")
MIN_RELIABILITY = 0.98
MIN_RAM_GB = 60          # 64 GB hosts list ~63; r16 (64 episodes at once) peaked at 50 GB
MIN_GPU_RAM_GB = 44      # the r16 test update peaked at 42 GB (the run at 39); drops the 24 GB RTX 4090 and the 40 GB CMP 170HX
MIN_CORES = 16
MIN_DISK_GB = 100

# Pilot time model (hours). Estimates, not measurements; see docs/V2_PILOT_RUNBOOK.md §5.
SETUP_H = 0.75           # box setup once (pip/veRL/Playwright) + model download
EVAL_H = 0.3             # three greedy validations (step 0, 10, 20)
EXPORT_H = 0.2           # final merge + reload check
TAIL_GB = 12.5           # what is still copying after the last update: native ckpt + HF export
PER_UPDATE_MIN = {"low": 3.0, "base": 4.0, "high": 6.0}


def build_query(gpu: str) -> dict:
    return {
        "verified": {"eq": True}, "rentable": {"eq": True}, "rented": {"eq": False},
        "external": {"eq": False}, "num_gpus": {"eq": 1}, "gpu_frac": {"eq": 1.0},
        "gpu_name": {"eq": gpu}, "gpu_ram": {"gte": MIN_GPU_RAM_GB * 1024}, "reliability2": {"gte": MIN_RELIABILITY},
        "cpu_ram": {"gte": MIN_RAM_GB * 1024}, "cpu_cores_effective": {"gte": MIN_CORES},
        "disk_space": {"gte": MIN_DISK_GB}, "type": "on-demand",
        "order": [["dph_total", "asc"]], "limit": 200,
    }


def fetch(query: dict) -> list[dict]:
    """POST the bundle search with curl; the key goes through a 0600 header file, not argv."""
    if not KEY_FILE.exists():
        raise SystemExit(f"missing {KEY_FILE}")
    fd, header = tempfile.mkstemp()
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write(f'header = "Authorization: Bearer {KEY_FILE.read_text().strip()}"\n')
            handle.write('header = "Content-Type: application/json"\n')
        body = json.dumps(query)
        out = subprocess.run(["curl", "-s", "-m", "60", "-K", header, "-X", "POST", "--data", body,
                              API], capture_output=True, text=True, check=True).stdout
    finally:
        Path(header).unlink(missing_ok=True)
    return json.loads(out).get("offers", [])


def select(offers: list[dict]) -> list[dict]:
    """Keep offers that satisfy the shortlist filters, cheapest first. Pure, unit-tested."""
    keep = []
    for o in offers:
        if o.get("gpu_frac", 0) != 1 or o.get("num_gpus") != 1:
            continue
        if not o.get("rentable") or o.get("rented") or o.get("verification", "verified") != "verified":
            continue
        if o.get("reliability2", 0) <= MIN_RELIABILITY:
            continue
        if o.get("cpu_ram", 0) < MIN_RAM_GB * 1024 or o.get("cpu_cores_effective", 0) < MIN_CORES:
            continue
        if o.get("disk_space", 0) < MIN_DISK_GB or o.get("gpu_ram", 0) < MIN_GPU_RAM_GB * 1024:
            continue
        keep.append(o)
    return sorted(keep, key=lambda o: o["dph_total"])


def pilot_hours(per_update_min: float, tail_gb: float = TAIL_GB, inet_up_mbps: float = 400.0,
                updates: int = 20) -> float:
    """Wall-clock hours for one pilot. Pull time is the post-training tail at the offer's upload speed."""
    tail_h = tail_gb * 8 * 1000 / max(inet_up_mbps, 1.0) / 3600
    return SETUP_H + updates * per_update_min / 60 + EVAL_H + EXPORT_H + tail_h


def summarize(offer: dict) -> dict:
    up = float(offer.get("inet_up") or 0)
    row = {
        "offer_id": offer["id"], "gpu": offer["gpu_name"], "gpu_ram_gb": round(offer["gpu_ram"] / 1024, 1),
        "usd_per_h": round(offer["dph_total"], 3), "reliability": round(offer["reliability2"], 4),
        "cpu_cores_eff": offer["cpu_cores_effective"], "ram_gb": round(offer["cpu_ram"] / 1024, 1),
        "usd_per_gb_down": offer.get("inet_down_cost"), "usd_per_gb_up": offer.get("inet_up_cost"),
        "disk_gb": round(offer["disk_space"], 0), "inet_down_mbps": round(offer.get("inet_down") or 0, 1),
        "inet_up_mbps": round(up, 1), "driver": offer.get("driver_version"),
        "cuda_max": offer.get("cuda_max_good"), "geo": offer.get("geolocation"),
    }
    for label, per_update in PER_UPDATE_MIN.items():
        hours = pilot_hours(per_update, inet_up_mbps=up or 1.0)
        row[f"hours_{label}"] = round(hours, 2)
        row[f"usd_{label}"] = round(hours * offer["dph_total"], 2)
    return row


def gb_price(row: dict) -> str:
    """Download/upload price per GB; a missing price must not look free. The $ estimates leave bandwidth out."""
    return "/".join("?" if row[k] is None else f"{row[k]:.3f}" for k in ("usd_per_gb_down", "usd_per_gb_up"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%MZ")
    repo = Path(__file__).resolve().parents[2]
    out = Path(args.out) if args.out else repo / "runs" / f"vast_offers_{stamp}.json"

    raw: list[dict] = []
    per_gpu = {}
    for gpu in GPUS:
        offers = fetch(build_query(gpu))
        per_gpu[gpu] = len(offers)
        raw.extend(offers)
    chosen = select(raw)
    rows = [summarize(o) for o in chosen]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"queried_utc": stamp, "filters": {
        "reliability2": f">{MIN_RELIABILITY}", "ram_gb_min": MIN_RAM_GB, "cores_eff_min": MIN_CORES,
        "gpu_ram_gb_min": MIN_GPU_RAM_GB,
        "disk_gb_min": MIN_DISK_GB, "gpu_frac": 1, "gpus": list(GPUS)}, "returned_per_gpu": per_gpu,
        "selected": len(rows), "rows": rows}, indent=1))

    print(f"queried {stamp}: returned per GPU {per_gpu}; {len(rows)} pass the filters")
    header = ("offer    gpu          $/h    $/GB down/up  rel    cores  ramGB  diskGB  up_Mbps  h(base)  $(base)  "
              "$(low)  $(high)  geo")
    print(header)  # $ columns: GPU time only, bandwidth is extra
    for r in rows[: args.top]:
        print(f"{r['offer_id']:<9}{r['gpu']:<13}{r['usd_per_h']:<7}{gb_price(r):<14}{r['reliability']:<7}"
              f"{r['cpu_cores_eff']:<7}{r['ram_gb']:<7}{r['disk_gb']:<8}{r['inet_up_mbps']:<9}"
              f"{r['hours_base']:<9}{r['usd_base']:<9}{r['usd_low']:<8}{r['usd_high']:<9}{r['geo']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
