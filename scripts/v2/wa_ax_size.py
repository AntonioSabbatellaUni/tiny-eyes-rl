"""Measure approximate AXTree size (tokens ~ chars/4) of shopping_admin pages."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from playwright.sync_api import sync_playwright
from webarena_smoke import BASE, SHELL, login  # reuse helpers

PAGES = {
    "start_root_(pre_login)": BASE + "/",
    "admin_login": BASE + "/admin",
    "dashboard_(post_login)": None,
    "reviews_grid": BASE + "/admin/review/product/index/",
}
out = {}
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, executable_path=SHELL)
    ctx = b.new_context()
    pg = ctx.new_page()
    for name, url in PAGES.items():
        if name == "dashboard_(post_login)":
            login(pg)
        else:
            pg.goto(url, wait_until="domcontentloaded", timeout=60000)
        pg.wait_for_load_state("load")
        snap = pg.locator("body").aria_snapshot()
        out[name] = {"url": pg.url, "chars": len(snap), "tokens_est": len(snap) // 4, "lines": snap.count("\n")}
        print(name, out[name], flush=True)
    b.close()
Path("results/v2/webarena_ax_size.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
