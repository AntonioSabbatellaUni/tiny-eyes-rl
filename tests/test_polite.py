import pytest

from tiny_eyes.polite import Polite

ROBOTS = "User-agent: *\nDisallow: /private\nCrawl-delay: 8\n"
AI = "User-agent: GPTBot\nUser-agent: ClaudeBot\nDisallow: /\n\nUser-agent: *\nAllow: /\n"


def make(robots):
    t, fetched, slept = [100.0], [], []
    def sleep(s):
        slept.append(s)
        t[0] += s
    p = Polite(fetch=lambda h: fetched.append(h) or robots.get(h, ""), clock=lambda: t[0], sleep=sleep)
    return p, t, fetched, slept


def test_disallow_crawl_delay_and_robots_once():
    p, t, fetched, slept = make({"a.org": ROBOTS})
    p.wait("https://a.org/x")
    with pytest.raises(PermissionError):
        p.wait("https://a.org/private/y")
    p.wait("https://a.org/z")
    assert slept == [8.0] and fetched == ["a.org"]


def test_min_interval_ai_block_and_localhost():
    p, t, fetched, slept = make({"ai.org": AI})
    p.wait("https://b.org/")
    t[0] += 2
    p.wait("https://b.org/")
    assert slept == [3.0]
    with pytest.raises(PermissionError):
        p.wait("https://ai.org/")
    p.wait("http://127.0.0.1:8000/x")
    p.wait("http://localhost/x")
    assert fetched == ["b.org", "ai.org"]


def test_ip_hosts_are_exempt_like_localhost():
    from tiny_eyes.polite import Polite
    calls = []
    p = Polite(fetch=lambda h: calls.append(h) or "User-agent: *\nDisallow: /", clock=lambda: 0.0, sleep=lambda s: None)
    p.wait("http://100.82.143.17:7780/admin")
    p.wait("http://192.168.1.5/x")
    assert calls == []


def test_two_hosts_do_not_serialize():
    p, t, fetched, slept = make({})
    p.wait("https://a.org/")
    p.wait("https://b.org/")  # other host: no wait
    p.wait("https://a.org/")
    assert slept == [5.0]
    p.wait("https://c.local/"), p.wait("http://envbox/"), p.wait("https://x.tail1.ts.net/")
    assert fetched == ["a.org", "b.org"]


def test_robots_fetch_errors(monkeypatch):
    import urllib.error

    from tiny_eyes import polite

    def fake(code):
        def urlopen(req, timeout):
            if code is None:
                raise TimeoutError
            raise urllib.error.HTTPError(req.full_url, code, "x", {}, None)
        return urlopen
    for code, deny in [(404, False), (410, False), (401, True), (403, True), (503, True), (None, True)]:
        monkeypatch.setattr(polite.urllib.request, "urlopen", fake(code))
        assert (polite._fetch_robots("a.org") == polite.DENY_ALL) is deny, code
    monkeypatch.setattr(polite.urllib.request, "urlopen", fake(429))
    assert polite._fetch_robots("a.org") == polite.SLOW_DOWN


def test_ai_bot_disallow_star():
    p, *_ = make({"s.org": "User-agent: anthropic-ai\nDisallow: /*\n"})
    with pytest.raises(PermissionError):
        p.wait("https://s.org/", check_only=True)


def test_preflight_records_robots_block(tmp_path, monkeypatch):
    import importlib.util
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("daytoday_bench", root / "scripts/v2/daytoday_bench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    class Refused:
        def __init__(self, *a, **k):
            raise PermissionError("robots: a.org disallows AI bots")
    monkeypatch.setitem(sys.modules, "tiny_eyes.v2_demo.browser", SimpleNamespace(BrowserSession=Refused))
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    (tmp_path / "o").mkdir()
    monkeypatch.setattr(bench, "tasks_for", lambda m, s: [{"id": "t1", "start_url": "https://a.org/"}])
    bench.preflight_sites({}, SimpleNamespace(split="all", out_dir="o"), None)
    (row,) = [json.loads(x) for x in (tmp_path / "o" / f"{bench.DATE}_daytoday_site_preflight.jsonl").read_text().splitlines()]
    assert row["blocked"] is True and row["error"].startswith("robots:")


def test_wildcard_disallow_for_star_group():
    p, *_ = make({"w.org": "User-agent: *\nDisallow: /*.pdf$\nDisallow: /a/*/b\n", "all.org": "User-agent: *\nDisallow: /*\n"})
    p.wait("https://w.org/docs/page")
    for url in ("https://w.org/x/file.pdf", "https://w.org/a/q/b", "https://all.org/"):
        with pytest.raises(PermissionError):
            p.wait(url)
