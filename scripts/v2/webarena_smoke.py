"""WebArena-Verified smoke test: scripted browser agent on shopping_admin (retrieve tasks).

For each task it drives the Magento admin with Playwright, reads the answer from the
page, writes an agent_response.json in the layout eval-tasks expects, and records a HAR
(network.har) which the evaluator also requires. Two modes:
  correct : the value read from the UI
  wrong   : the same value +1 (negative control, should score 0)

Usage (tunnel to the 2019 Mac must be up on localhost:7780):
  python3 scripts/v2/webarena_smoke.py --mode correct --out runs/v2-wa/out
  python3 scripts/v2/webarena_smoke.py --mode wrong   --out runs/v2-wa/out
Then evaluate with the native evaluator:
  runs/v2-wa/venv/bin/webarena-verified eval-tasks --task-ids 11,77 --output-dir runs/v2-wa/out/correct
"""
import argparse, json, re, time
from pathlib import Path
from playwright.sync_api import sync_playwright

import os
# Env overrides let the same driver run on the 2019 Mac (container: WA_BASE=http://host.internal:7780,
# WA_CHROME= empty = Playwright's bundled Chromium). Defaults are the M5 smoke setup.
BASE = os.environ.get("WA_BASE", "http://localhost:7780")
SHELL = os.environ.get("WA_CHROME", "/Users/antoniosb/Library/Caches/ms-playwright/chromium_headless_shell-1217/chrome-headless-shell-mac-arm64/chrome-headless-shell") or None
ADMIN_USER, ADMIN_PASS = "admin", "admin1234"
REVIEWS = BASE + "/admin/review/product/index/"


def login(pg):
    pg.goto(BASE + "/admin", wait_until="domcontentloaded", timeout=60000)
    if pg.locator("#username").count():
        pg.fill("#username", ADMIN_USER)
        pg.fill("#login", ADMIN_PASS)
        pg.click("input[type=submit], button[type=submit], .action-login")
        pg.wait_for_load_state("domcontentloaded")


def grid_count(pg):
    """Read 'N records found' from the Magento review grid."""
    pg.wait_for_selector("#reviewGrid-total-count", timeout=60000)
    txt = pg.locator("#reviewGrid-total-count").inner_text().strip()
    return int(re.sub(r"[^0-9]", "", txt))


def task_11(pg):
    """'Get the total number of reviews ... mention term "disappointed"'"""
    pg.goto(REVIEWS, wait_until="domcontentloaded", timeout=60000)
    pg.fill("#reviewGrid_filter_detail", "disappointed")
    pg.press("#reviewGrid_filter_detail", "Enter")
    pg.wait_for_load_state("domcontentloaded")
    time.sleep(0.5)
    return grid_count(pg)


def task_77(pg):
    """'Get the total number of Pending reviews amongst all the reviews'"""
    pg.goto(REVIEWS, wait_until="domcontentloaded", timeout=60000)
    pg.select_option("#reviewGrid_filter_status", label="Pending")
    pg.press("#reviewGrid_filter_status", "Enter")
    pg.wait_for_load_state("domcontentloaded")
    time.sleep(0.5)
    return grid_count(pg)


TASKS = {11: task_11, 77: task_77}


def ax_tokens(pg):
    """Approximate AXTree size of a page: aria snapshot text, chars/4 as tokens."""
    snap = pg.locator("body").aria_snapshot()
    return len(snap), len(snap) // 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["correct", "wrong"], required=True)
    ap.add_argument("--out", default="runs/v2-wa/out")
    ap.add_argument("--tasks", default="11,77")
    ap.add_argument("--results", default="", help="optional JSON file to write timings/AX sizes")
    args = ap.parse_args()
    out_root = Path(args.out) / args.mode
    report = {"mode": args.mode, "tasks": {}}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=SHELL)
        for tid in [int(x) for x in args.tasks.split(",")]:
            tdir = out_root / str(tid)
            tdir.mkdir(parents=True, exist_ok=True)
            ctx = browser.new_context(record_har_path=str(tdir / "network.har"), record_har_content="omit")
            pg = ctx.new_page()
            t0 = time.time()
            login(pg)
            t_login = time.time() - t0
            # AXTree size of the start page (after login: the admin dashboard)
            ax_chars, ax_tok = ax_tokens(pg)
            t1 = time.time()
            value = TASKS[tid](pg)
            t_task = time.time() - t1
            answer = value if args.mode == "correct" else value + 1
            resp = {"task_type": "RETRIEVE", "status": "SUCCESS", "retrieved_data": [answer], "error_details": None}
            (tdir / "agent_response.json").write_text(json.dumps(resp))
            ctx.close()  # flushes the HAR
            report["tasks"][tid] = {"ui_value": value, "answer": answer, "login_s": round(t_login, 2),
                                    "task_s": round(t_task, 2), "total_s": round(time.time() - t0, 2),
                                    "ax_chars": ax_chars, "ax_tokens_est": ax_tok}
            print(f"task {tid}: ui={value} answer={answer} login={t_login:.1f}s task={t_task:.1f}s ax_tok~{ax_tok}", flush=True)
        browser.close()
    if args.results:
        Path(args.results).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
