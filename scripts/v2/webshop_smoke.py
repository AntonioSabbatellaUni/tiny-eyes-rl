#!/usr/bin/env python3
"""WebShop Small smoke test against the containerised WebShop server.

Drives the Flask server over HTTP (stdlib only, nothing to install on the host):
  reset(index)  GET /fixed_<tag>_<index>   -> goal = goals[index] (server-side, deterministic)
  search        POST /<session> search_query=...
  click result  GET item page
  choose option GET the radio's data-url
  buy           POST the "Buy Now" form action -> /done/... -> native reward in the page

Policies (scripted, no model):
  good: search with instruction words, open the top-3 results, keep the one whose
        title best overlaps the instruction, choose one option per group whose
        value overlaps the instruction (else first), click Buy Now.
  bad:  search with the same words, open the first result, click Buy Now at once.

Also checks determinism: the same index reset under a second session tag must give the same
instruction text (no unit-test framework needed).

Usage:  python3 scripts/v2/webshop_smoke.py --base http://127.0.0.1:3300 --indices 0,1,2,3,4
"""
import argparse
import datetime
import html
import json
import re
import statistics
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STOP = set(
    "a an the and or of to for with in on at by from is are be that this it its as "
    "i need want me my under over than less more lower higher price dollars dollar "
    "buy looking find get item items product some any which who also please can "
    "should would like under".split()
)


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9][a-z0-9\.\-']*", text.lower()) if t not in STOP]


def content_tokens(text):
    # drop bare numbers / prices so "100.00" does not drive the search
    return [t for t in tokens(text) if not re.fullmatch(r"[\d\.]+", t)]


class _Visible(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def visible_text(page):
    """Text observation: visible strings joined with [SEP] (same convention as the WebShop text env)."""
    p = _Visible()
    p.feed(page)
    return " [SEP] ".join(p.parts)


def http(method, url, data=None, timeout=120):
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, method=method)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        page = r.read().decode("utf-8", "replace")
        final = r.geturl()
    return page, final, time.perf_counter() - t0


def instruction_of(page):
    m = re.search(r'id="instruction-text".*?<h4>.*?<br>\s*(.*?)</h4>', page, re.S)
    return html.unescape(re.sub(r"\s+", " ", m.group(1))).strip() if m else None


def product_links(page):
    return [html.unescape(h) for h in re.findall(r'class="product-link" href="([^"]+)"', page)]


def product_title(page):
    m = re.search(r"<h2>(.*?)</h2>", page, re.S)
    return html.unescape(m.group(1)).strip() if m else ""


def radio_groups(page):
    groups = {}
    for m in re.finditer(r"<input type=\"radio\"([^>]*)>", page):
        attrs = {k: html.unescape(v) for k, v in re.findall(r'([\w-]+)="([^"]*)"', m.group(1))}
        groups.setdefault(attrs.get("name", ""), []).append((attrs.get("value", ""), attrs.get("data-url", "")))
    return groups


def buy_url(page):
    m = re.search(r'<form method="post" action="([^"]+)">\s*<button type="submit" class="btn btn-lg purchase">', page)
    return html.unescape(m.group(1)) if m else None


def reward_of(page):
    m = re.search(r'id="reward">.*?<pre>\s*([-0-9.eE]+)\s*</pre>', page, re.S)
    return float(m.group(1)) if m else None


class Episode:
    def __init__(self, base, sid):
        self.base, self.sid, self.steps, self.page = base, sid, [], None

    def _record(self, name, page, final, dt):
        self.page = page
        self.steps.append({"action": name, "seconds": round(dt, 4), "obs_chars": len(page), "url": final})

    def reset(self, index):
        page, final, dt = http("GET", f"{self.base}/{self.sid}")
        self._record("reset", page, final, dt)
        return dt

    def search(self, query):
        page, final, dt = http("POST", f"{self.base}/{self.sid}", {"search_query": query})
        self._record("search", page, final, dt)
        return page

    def open_url(self, name, url):
        page, final, dt = http("GET", urllib.parse.urljoin(self.base + "/", url))
        self._record(name, page, final, dt)
        return page

    def buy(self, page):
        url = buy_url(page)
        out, final, dt = http("POST", urllib.parse.urljoin(self.base + "/", url))
        self._record("buy", out, final, dt)
        return out


def run_good(ep, instr, results_page):
    kws = content_tokens(instr)
    cands = product_links(results_page)[:3]
    best = None
    for href in cands:
        page = ep.open_url("click_result", href)
        overlap = sum(t in set(tokens(product_title(page))) for t in set(kws))
        score = overlap / max(1, len(set(kws)))
        if best is None or score > best[0]:
            best = (score, page, product_title(page))
    page = best[1]
    chosen_title = best[2]
    # choose options: per group, the value with the largest token overlap with the instruction
    instr_set = set(tokens(instr))
    for name, opts in radio_groups(page).items():
        scored = [(len(set(tokens(v)) & instr_set), i) for i, (v, _) in enumerate(opts)]
        scored.sort(key=lambda s: (-s[0], s[1]))
        value, url = opts[scored[0][1]]
        if url:
            page = ep.open_url("choose_option", url)
    out = ep.buy(page)
    return out, chosen_title


def run_bad(ep, results_page):
    href = product_links(results_page)[0]
    page = ep.open_url("click_result", href)
    title = product_title(page)
    out = ep.buy(page)
    return out, title


def bought_asin_options(steps):
    done = [s for s in steps if s["action"] == "buy"]
    if not done:
        return None, None
    m = re.search(r"/done/[^/]+/([^/]+)/(.*)$", done[-1]["url"])
    return (m.group(1), urllib.parse.unquote(m.group(2))) if m else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:3300")
    ap.add_argument("--indices", default="0,1,2,3,4")
    ap.add_argument("--out", default=str(REPO / "results/v2/webshop_smoke.jsonl"))
    args = ap.parse_args()
    indices = [int(x) for x in args.indices.split(",")]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # warm-up: the server builds the product table and Lucene searcher on the first request
    t0 = time.perf_counter()
    http("GET", f"{args.base}/fixed_warmup_0")
    server_init_s = time.perf_counter() - t0
    print(f"server init (first request, lazy load): {server_init_s:.2f}s")

    rows, resets, all_steps = [], [], []
    for idx in indices:
        instr_by_tag = {}
        per_policy = {}
        for policy, tag in (("good", "good"), ("bad", "bad"), ("repro", "repro")):
            ep = Episode(args.base, f"fixed_{tag}_{idx}")
            reset_s = ep.reset(idx)
            resets.append(reset_s)
            instr_by_tag[tag] = instruction_of(ep.page)
            if policy == "repro":
                continue
            search_query = " ".join(content_tokens(instr_by_tag[tag]))
            results = ep.search(search_query)
            if not product_links(results):
                raise SystemExit(f"index {idx}: no search results for query {search_query!r}")
            if policy == "good":
                final_page, title = run_good(ep, instr_by_tag[tag], results)
            else:
                final_page, title = run_bad(ep, results)
            reward = reward_of(final_page)
            asin, opts = bought_asin_options(ep.steps)
            per_policy[policy] = dict(ep=ep, reward=reward, title=title, asin=asin, options=opts,
                                      final_page=final_page)
        instruction = instr_by_tag["good"]
        repro_ok = instr_by_tag["good"] == instr_by_tag["repro"] == instr_by_tag["bad"]
        for policy in ("good", "bad"):
            pp = per_policy[policy]
            steps = pp["ep"].steps
            all_steps.extend(steps)
            rec = dict(
                index=idx,
                policy=policy,
                instruction=instruction,
                search_query=" ".join(content_tokens(instruction)),
                bought_title=pp["title"],
                bought_asin=pp["asin"],
                bought_options=pp["options"],
                reward=pp["reward"],
                reward_in_unit_interval=(pp["reward"] is not None and 0.0 <= pp["reward"] <= 1.0),
                n_actions=len(steps),
                steps=steps,
                reward_text_excerpt=visible_text(pp["final_page"])[:300],
                instruction_repro_ok=repro_ok,
                timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
            )
            rows.append(rec)
            print(f"[{idx}] {policy:4s} reward={pp['reward']} asin={pp['asin']} steps={len(steps)} "
                  f"title={pp['title'][:60]!r}")
        print(f"[{idx}] instruction: {instruction}")
        print(f"[{idx}] repro (same index, new session) identical: {repro_ok}")

    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    good = {r["index"]: r["reward"] for r in rows if r["policy"] == "good"}
    bad = {r["index"]: r["reward"] for r in rows if r["policy"] == "bad"}
    print("\nSUMMARY")
    print(f"server init: {server_init_s:.2f}s")
    print(f"reset: mean {statistics.mean(resets):.4f}s over {len(resets)} resets")
    secs = [s["seconds"] for s in all_steps if s["action"] != "reset"]
    print(f"step: mean {statistics.mean(secs):.4f}s over {len(secs)} actions (median {statistics.median(secs):.4f}s)")
    for a in sorted({s["action"] for s in all_steps}):
        xs = [s["seconds"] for s in all_steps if s["action"] == a]
        print(f"  {a:14s} n={len(xs):3d} mean={statistics.mean(xs):.4f}s")
    print(f"good rewards: {good}")
    print(f"bad  rewards: {bad}")
    print(f"good > bad on {sum(good[i] > bad[i] for i in indices)}/{len(indices)} indices; "
          f"all rewards in [0,1]: {all(0 <= v <= 1 for v in list(good.values()) + list(bad.values()) if v is not None)}")
    print(f"determinism (same index => same instruction): "
          f"{all(r['instruction_repro_ok'] for r in rows)}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
