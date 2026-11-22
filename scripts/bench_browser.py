"""Browser-only timings (no Mirage): page load + seeded reset, hi-res screenshot, click.

    python scripts/bench_browser.py [n]
"""
import asyncio
import sys
import time

from tiny_eyes import fastenv
from tiny_eyes.fastenv import Browser


async def main(n):
    b = Browser()
    from playwright.async_api import async_playwright
    b._pw = await async_playwright().start()
    b._browser = await b._pw.chromium.launch(headless=True, args=fastenv.CHROME_ARGS)
    s = await b.slot()
    t = {"goto+seed": [], "screenshot": [], "click+settle": []}
    for i in range(n):
        t0 = time.perf_counter()
        await s.page.goto(b.base_url + "click-button.html")
        await s.page.evaluate(fastenv._HIDE_DISPLAY)
        await s.page.evaluate(fastenv._START.format(seed=fastenv.task_seed(i)))
        await s.page.wait_for_function("() => WOB_TASK_READY")
        t["goto+seed"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        await s._shot()
        t["screenshot"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        await s.page.mouse.click(80, 100)
        await asyncio.sleep(b.settle_ms / 1000)
        t["click+settle"].append(time.perf_counter() - t0)
    for k, v in t.items():
        print(f"{k:14s} {sum(v) / len(v) * 1000:7.0f} ms")
    await b._browser.close()
    await b._pw.stop()

asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 10))
