"""Log env-pool concurrency and latency every 5 s (CSV), next to the GPU util log.

    TINY_EYES_POOL_TOKEN=... python3 scripts/v2/pool_metrics_log.py --url http://127.0.0.1:19201 \
        --out runs/<run>/pool_metrics.csv

Columns: unix time, leases, free slots, in-flight calls, in-flight peak, then for step/reset:
calls per s, p50 ms, p95 ms, errors (all over the server's last 60 s). Stdlib only.
"""
import argparse
import json
import os
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:19201")
ap.add_argument("--out", required=True)
ap.add_argument("--every", type=float, default=5.0)
a = ap.parse_args()
headers = {"Authorization": f"Bearer {os.environ.get('TINY_EYES_POOL_TOKEN') or os.environ.get('TINY_EYES_V2_ENV_TOKEN', '')}"}
OPS = ("step", "reset")
new = not os.path.exists(a.out)
with open(a.out, "a", buffering=1) as f:
    if new:
        f.write("t,leases,free,inflight,inflight_peak," +
                ",".join(f"{o}_{k}" for o in OPS for k in ("per_s", "p50_ms", "p95_ms", "errors")) + "\n")
    while True:
        try:
            req = urllib.request.Request(a.url + "/metrics", headers=headers)
            m = json.load(urllib.request.urlopen(req, timeout=4))
            w = m.get("window_60s", {})
            vals = [m["leases"], m["free"], m.get("inflight", ""), m.get("inflight_peak", "")]
            for o in OPS:
                vals += [w.get(o, {}).get(k, "") for k in ("per_s", "p50_ms", "p95_ms", "errors")]
            f.write(f"{time.time():.0f}," + ",".join(str(v) for v in vals) + "\n")
        except Exception as e:  # noqa: BLE001  keep logging through pool restarts
            f.write(f"{time.time():.0f},ERR {type(e).__name__}\n")
        time.sleep(a.every)
