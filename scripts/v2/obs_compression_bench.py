"""Benchmark the v2 observation compressor (tiny_eyes.v2_obs) on real pages.

Run inside the env image, on the 2019 Mac (browsers belong there, in a tey-* container):

  docker run --rm --name tey-obs-bench -v ~/tey-obs-bench:/w -w /w tiny-eyes-env \
    sh -c 'pip install -q tokenizers; PYTHONPATH=src python scripts/v2/obs_compression_bench.py \
           --webshop http://<ip>:3000 --admin http://<ip>:80 --out results/v2/obs_compression.json'

Per page: the standard BrowserGym text (flatten_axtree_to_str) and the compressed text, token
counts with the model tokenizer, compression latency (median of 3 runs after a warm-up), the share
of BIDs and of interactive BIDs kept, and a retrievability check of the omitted content through the
two observation tools:
  * interactive elements dropped from the view: find_text(<its name>) lists its BID (first 20 sampled);
  * text dropped from the view: find_text(<its first 3 words>) lists the BID that owns it;
  * truncated text: read_element(<marker BID>) returns the whole text, in chunks.

One browser at a time. Page content is read through tiny_eyes.v2_env_server.observe_page, the same
function the env pool uses, so the measured view is the one the policy gets.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from tiny_eyes.v2_obs import (TEXT_TRUNCATE_ROLES as TRUNCATE_ROLES, TRUNCATE_OVER_WORDS,
                              ObsIndex, compress_observation, default_budget, default_counter)

ROOT = Path(__file__).resolve().parents[2]
LIVE_PAGES = [
    ("live", "en.wikipedia.org Alan_Turing", "https://en.wikipedia.org/wiki/Alan_Turing"),
    ("live", "en.wikipedia.org Main_Page", "https://en.wikipedia.org/wiki/Main_Page"),
    ("live", "github.com python/cpython", "https://github.com/python/cpython"),
    ("live", "docs.python.org functions", "https://docs.python.org/3/library/functions.html"),
]
MINIWOB_TASKS = [  # one per family: 5 families from manifests/v2_miniwob_tasks.json
    "browsergym/miniwob.click-button", "browsergym/miniwob.enter-text",
    "browsergym/miniwob.form-sequence", "browsergym/miniwob.click-dialog",
    "browsergym/miniwob.click-tab",
]
ADMIN_USER, ADMIN_PASS = "admin", "admin1234"
WORDS = 3


def _timed(fn, repeat=3):
    times = []
    result = None
    for _ in range(repeat):
        began = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - began) * 1000)
    return result, statistics.median(times)


def read_all(index: ObsIndex, bid: str, max_chunks: int = 60) -> str:
    """The whole text of one node, read as a policy would: read_element in 500-character chunks."""
    chunks, offset = [], 0
    while len(chunks) < max_chunks:
        part = index.read_element(bid, offset, 500)
        trailer = part.rsplit("\n", 1)[-1]
        chunks.append(part.split("\n", 1)[0].split(": ", 1)[-1])
        if "end of element text" in trailer:
            break
        match = re.search(r"next: read_element\('[^']+', (\d+), ", trailer)
        if not match:
            break
        offset = int(match.group(1))
    return "".join(chunks) if len(chunks) < max_chunks else ""  # a node this long is not read in full


def verify_retrievable(out, index: ObsIndex, shown: str) -> dict:
    """Omitted content must be reachable through find_text / read_element."""
    res = {"interactive_sampled": 0, "interactive_found": 0, "interactive_found_uncapped": 0,
           "text_sampled": 0, "text_found": 0, "long_sampled": 0, "long_found": 0}
    omitted_inter = sorted(b for b in out.interactive_bids if b not in out.kept_bids)
    step = max(1, len(omitted_inter) // 20)
    for bid in omitted_inter[::step][:20]:
        line = index.by_bid.get(bid)
        name = " ".join((line.name or "").split())[:60] if line else ""
        res["interactive_sampled"] += 1
        if not name:  # no label to search for: reachable if read_element returns its text
            if not index.read_element(bid).startswith("error"):
                res["interactive_found"] += 1
            continue
        if f"[{bid}] " in index.find_text(name):
            res["interactive_found"] += 1
        if f"[{bid}] " in index.find_text(name, limit=10**6):  # past find_text's 10-hit limit?
            res["interactive_found_uncapped"] += 1
    omitted_text = [line for line in index.lines
                    if line.role == "StaticText" and line.has_name
                    and len(line.name.split()) >= WORDS and line.name.strip() not in shown]
    step = max(1, len(omitted_text) // 20) if omitted_text else 1
    for line in omitted_text[::step][:20]:
        query = " ".join(line.name.split()[:WORDS])
        owner = index._nearest_bid(line.idx)
        res["text_sampled"] += 1
        hits = index.find_text(query)
        if (owner is not None and f"[{owner}] " in hits) or (owner is None and "(no BID)" in hits):
            res["text_found"] += 1
    # every long text node in the full tree (stage 1 may have cut it, whether or not it is shown):
    # its nearest-BID node must read back to contain the whole text
    longs = [line for line in index.lines if line.has_name and line.role in TRUNCATE_ROLES
             and len(line.name.split()) > TRUNCATE_OVER_WORDS]
    step = max(1, len(longs) // 10) if longs else 1
    for line in longs[::step][:10]:
        ref = index._nearest_bid(line.idx)
        res["long_sampled"] += 1
        if ref is not None and " ".join(line.name.split()) in " ".join(read_all(index, ref).split()):
            res["long_found"] += 1
    return res


def row(suite: str, name: str, url: str, standard: str, props, focused, counter, budget,
        observe_ms: float | None) -> dict:
    counter_fn = counter.count
    out, compress_ms = _timed(lambda: compress_observation(
        standard, props, focused, budget=budget, count_tokens=counter_fn,
        counter_label=counter.label))
    kept_all, kept_inter = out.retention()
    shown = out.text
    checks = verify_retrievable(out, out.index, shown)
    return {
        "suite": suite, "name": name, "url": url,
        "original_tokens": out.original_tokens, "compressed_tokens": out.tokens,
        "budget": budget, "over_budget": out.over_budget, "stages": list(out.stages),
        "omitted_nodes": out.omitted, "words_omitted": out.words_omitted,
        "deduped": out.deduped, "bids_total": len(out.all_bids),
        "bids_kept_pct": round(100 * kept_all, 1),
        "interactive_total": len(out.interactive_bids),
        "interactive_kept_pct": round(100 * kept_inter, 1),
        "compress_ms": round(compress_ms, 1),
        "observe_ms": None if observe_ms is None else round(observe_ms, 1),
        "retrieval": checks, "token_counter": counter.label,
    }


def browser_rows(entries, counter, budget, rows, log):
    from playwright.sync_api import sync_playwright

    from tiny_eyes.v2_env_server import observe_page

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            for suite, name, url, prepare in entries:
                page = browser.new_page(viewport={"width": 1280, "height": 720})
                try:
                    if prepare:
                        prepare(page)
                    else:
                        page.goto(url, wait_until="load", timeout=180000)
                    began = time.perf_counter()
                    obs = observe_page(page, goal=name)
                    observe_ms = (time.perf_counter() - began) * 1000
                    real_url = page.url
                    r = row(suite, name, real_url, obs["axtree"], obs["props"], obs["focused_bid"],
                            counter, budget, observe_ms)
                    rows.append(r)
                    log(f"{suite:9s} {name}: {r['original_tokens']} -> {r['compressed_tokens']} tok, "
                        f"interactive kept {r['interactive_kept_pct']}% of {r['interactive_total']}, "
                        f"retrieval {r['retrieval']}")
                except Exception as exc:  # noqa: BLE001 - one page failing must not hide the rest
                    rows.append({"suite": suite, "name": name, "url": url,
                                 "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                    log(f"{suite:9s} {name}: FAILED {type(exc).__name__}: {str(exc)[:200]}")
                finally:
                    page.close()
        finally:
            browser.close()


def webshop_prepare(base: str):
    def prepare(page):
        page.goto(f"{base}/fixed_obs_bench_0", wait_until="load", timeout=180000)
        body = urllib.parse.urlencode({"search_query": "shoes"}).encode()
        req = urllib.request.Request(f"{base}/fixed_obs_bench_0", data=body)
        with urllib.request.urlopen(req, timeout=180) as resp:
            results = resp.read().decode("utf-8", "replace")
        page.set_content(results, wait_until="load")
    return prepare


def admin_prepare(base: str, dashboard: bool):
    def prepare(page):
        page.goto(f"{base}/admin", wait_until="domcontentloaded", timeout=180000)
        if dashboard:
            if page.locator("#username").count():
                page.fill("#username", ADMIN_USER)
                page.fill("#login", ADMIN_PASS)
                page.click("input[type=submit], button[type=submit], .action-login")
                page.wait_for_load_state("domcontentloaded")
            page.goto(f"{base}/admin/review/product/index/", wait_until="domcontentloaded",
                      timeout=180000)
            page.wait_for_load_state("load")
    return prepare


def miniwob_rows(counter, budget, rows, log):
    import gymnasium as gym
    import browsergym.miniwob  # noqa: F401 - registers the task IDs
    from browsergym.utils.obs import flatten_axtree_to_str

    for task in MINIWOB_TASKS:
        env = gym.make(task)
        try:
            obs, _ = env.reset(seed=42)
            standard = flatten_axtree_to_str(obs["axtree_object"])
            r = row("miniwob", task.split(".", 1)[1], task, standard,
                    obs.get("extra_element_properties"), obs.get("focused_element_bid"),
                    counter, budget, None)
            rows.append(r)
            log(f"miniwob   {task}: {r['original_tokens']} -> {r['compressed_tokens']} tok, "
                f"interactive kept {r['interactive_kept_pct']}% of {r['interactive_total']}")
        finally:
            env.close()


def markdown(rows: list[dict], budget: int, counter_label: str) -> str:
    head = ["suite", "page", "orig tok", "compressed tok", "stages", "interactive kept",
            "all BIDs kept", "compress ms", "retrieval: interactive / omitted text / long text"]
    lines = [f"Budget {budget} tokens; counter: {counter_label}.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['suite']} | {r['name']} | error: {r['error']} |" + " |" * (len(head) - 3))
            continue
        ret = r["retrieval"]
        lines.append(
            f"| {r['suite']} | {r['name']} | {r['original_tokens']} | {r['compressed_tokens']}"
            f"{' (over)' if r['over_budget'] else ''} | {','.join(r['stages']) or '-'} | "
            f"{r['interactive_kept_pct']}% of {r['interactive_total']} | {r['bids_kept_pct']}% of "
            f"{r['bids_total']} | {r['compress_ms']} | "
            f"{ret['interactive_found']}/{ret['interactive_sampled']} / "
            f"{ret['text_found']}/{ret['text_sampled']} / {ret['long_found']}/{ret['long_sampled']} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--suites", default="miniwob,webshop,admin,live")
    ap.add_argument("--webshop", default="http://192.168.215.5:3000")
    ap.add_argument("--admin", default="http://192.168.215.3:80")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results/v2/obs_compression.json"))
    ap.add_argument("--md", default=None, help="also write the summary table here")
    ap.add_argument("--render", nargs="+", default=None,
                    help="only merge these result JSON files (e.g. one run per netns) into --out/--md")
    a = ap.parse_args(argv)
    if a.render:
        rows = [r for path in a.render for r in json.loads(Path(path).read_text())["rows"]]
        budget = json.loads(Path(a.render[0]).read_text())["budget"]
        label = json.loads(Path(a.render[0]).read_text())["token_counter"]
        Path(a.out).write_text(json.dumps({"budget": budget, "token_counter": label, "rows": rows},
                                          indent=1, ensure_ascii=False))
        table = markdown(rows, budget, label)
        if a.md:
            Path(a.md).write_text(table)
        print(table)
        return 0
    suites = set(a.suites.split(","))
    budget = a.budget if a.budget is not None else default_budget()
    counter = default_counter()
    # warm-up: the tokenizer and the compressor's imports load once, outside the timings
    compress_observation("RootWebArea\n\t[1] button 'x'", None, None, budget=budget,
                         count_tokens=counter.count, counter_label=counter.label)

    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    rows: list[dict] = []
    log(f"budget {budget} tokens, counter {counter.label}")
    if "miniwob" in suites:
        miniwob_rows(counter, budget, rows, log)
    browser_entries = []
    if "webshop" in suites:
        browser_entries.append(("webshop", "WebShop Small search results", a.webshop,
                                webshop_prepare(a.webshop)))
    if "admin" in suites:
        browser_entries.append(("admin", "shopping_admin login", a.admin, admin_prepare(a.admin, False)))
        browser_entries.append(("admin", "shopping_admin reviews grid", a.admin,
                                admin_prepare(a.admin, True)))
    if "live" in suites:
        browser_entries += [(suite, name, url, None) for suite, name, url in LIVE_PAGES]
    if browser_entries:  # own thread: BrowserGym leaves an asyncio loop in the caller's thread
        import threading

        failure: list[BaseException] = []

        def run():
            try:
                browser_rows(browser_entries, counter, budget, rows, log)
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                failure.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        worker.join()
        if failure:
            raise failure[0]

    out = {"budget": budget, "token_counter": counter.label, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    table = markdown(rows, budget, counter.label)
    if a.md:
        Path(a.md).write_text(table)
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
