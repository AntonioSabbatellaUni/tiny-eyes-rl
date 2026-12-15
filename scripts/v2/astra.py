"""Reproducible Astra panels against already-running services. Prints commands unless --execute."""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from urllib.parse import urlsplit

from suite_args import run as suite

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("use-autocomplete", "click-menu", "copy-paste", "multi-layouts",
            "stock-market", "login-user-popup")
PANELS = ("live", "probe", "clean", "collect", "focus", "repeat-dev", "shop-dev", "shop-replay", "frozen", "screen")


def commands(panel, run, out, model, pool, shop, workers, start):
    common = ["--model-url", model, "--thinking", "true", "--max-new-tokens", "512"]
    if panel == "live":
        for seed in range(3):
            yield ["daytoday_bench", *common, "--run-name", f"{run}-{seed}", "--model-name", run,
                   "--seed", str(seed), "--out-dir", str(out), "--split", "dev",
                   "--only", "d04,d08,d10,d13,d16,d17", "--max-decisions", "15"]
        return

    common += ["--concurrency", str(workers)]
    if panel not in {"shop-dev", "shop-replay"}:
        tasks = ["browsergym/miniwob." + family for family in FAMILIES]
        if not set(tasks) <= set(suite(["miniwob-screen"]).split(",")):
            raise ValueError("review training families against current manifest")
        seeds, n = range(start, start + 8), 4
        if panel in {"clean", "probe"}:
            tasks = ["browsergym/miniwob.click-dialog", "browsergym/miniwob.click-button-sequence"]
            seeds, n = range(100000, 100006), 3
        elif panel == "focus":
            tasks = [t for t in tasks if t.rsplit(".", 1)[-1] not in {"click-menu", "stock-market"}]
            seeds = range(7200, 7208)
        elif panel == "repeat-dev":  # fresh seeds on train families, diagnostic only
            tasks = ["browsergym/miniwob.enter-text", "browsergym/miniwob.login-user"]
            seeds, n = range(100100, 100106), 3
        elif panel == "frozen":
            tasks = suite(["miniwob-test"]).split(",")
            seeds, n = range(200000, 200010), 1
        elif panel == "screen":
            seeds, n = [42, 43], 8
        yield ["miniwob_screen", *common, "--env-url", pool, "--tasks", *tasks,
               "--seeds", *map(str, seeds), "--group-size", str(n), "--max-steps", "12",
               "--temperature", "0" if n == 1 else "0.8", "--screenshot-policy", "initial+on_demand",
               "--purpose", "eval" if panel == "frozen" else "screen",
               *(["--stale-probe"] if panel in {"probe", "collect"} else []),
               *(["--focus-probe"] if panel in {"focus", "repeat-dev"} else []),
               "--output", str(out / "miniwob.jsonl")]
    if panel in {"shop-dev", "shop-replay", "frozen", "screen"}:
        split = {"shop-dev": "validation", "frozen": "generalization_test"}.get(panel, "train")
        indices = {"shop-dev": suite(["webshop-validation", "30"]),
                   "shop-replay": suite(["webshop-train", "52"]),
                   "screen": suite(["webshop-train", "24"])}.get(panel)
        yield ["webshop_rollouts", *common, "--base", shop, "--split", split,
               *(["--indices", indices] if indices else []),
               "--max-decisions", "15", "--samples", {"screen": "8", "shop-replay": "4"}.get(panel, "1"),
               "--temperature", "0.8" if split == "train" else "0", "--out", str(out / "webshop.jsonl")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", choices=PANELS)
    ap.add_argument("run")
    ap.add_argument("--model-url", default="http://127.0.0.1:18010/v1")
    ap.add_argument("--pool", default="http://127.0.0.1:19201")
    ap.add_argument("--shop", default="http://127.0.0.1:3301")
    ap.add_argument("--start", type=int, help="fresh block of 8 train seeds for collect")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--harness", choices=["legacy", "recovery", "history", "progress", "resample"], default="legacy")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run) or args.workers < 1:
        ap.error("use a simple run name and positive worker count")
    if args.start is not None and (args.panel != "collect" or not 0 <= args.start <= 99992):
        ap.error("--start needs collect and eight seeds below 100000")
    if args.harness != "legacy" and args.panel != "live":
        ap.error("the recovery, history and progress switches are demo-only")
    for url in (args.model_url, args.pool, args.shop):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None or parts.query or parts.fragment:
            ap.error("use service URLs without credentials, queries or fragments")
    out = ROOT / "runs" / "astra" / args.run / args.panel
    settings = dict(TINY_EYES_ACTION_FORMAT="tools", TINY_EYES_V2_OBS_HISTORY="full",
                    TINY_EYES_RELIABILITY=args.harness)
    if args.execute:
        out.mkdir(parents=True, exist_ok=False)
    for script, *options in commands(args.panel, args.run, out, args.model_url, args.pool, args.shop, args.workers,
                                     7100 if args.start is None else args.start):
        cmd = [sys.executable, f"scripts/v2/{script}.py", *options]
        if args.execute:
            subprocess.run(cmd, cwd=ROOT, env={**os.environ, **settings}, check=True)
        else:
            print(shlex.join(["env", *(f"{k}={v}" for k, v in settings.items()), *cmd]))
