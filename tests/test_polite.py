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
