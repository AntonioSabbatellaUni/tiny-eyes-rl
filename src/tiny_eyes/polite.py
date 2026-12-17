"""Polite live fetching: robots.txt once per host, AI-bot opt-outs honoured, >= 5 s between hits."""
from __future__ import annotations

import ipaddress
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Callable
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
AI_BOTS = ("gptbot", "claudebot", "anthropic-ai")
MIN_INTERVAL = 5.0
DENY_ALL = "User-agent: *\nDisallow: /"
SLOW_DOWN = "User-agent: *\nCrawl-delay: 30"  # 429 on robots.txt: rate limit, not a ban
LOCAL = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def _fetch_robots(host: str) -> str:
    req = urllib.request.Request(f"https://{host}/robots.txt", headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.read(500_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:  # other 4xx (404, 410, ...) = no robots.txt = allow
        if e.code == 429:
            return SLOW_DOWN
        return DENY_ALL if e.code in (401, 403) or e.code >= 500 else ""
    except Exception:  # timeout, TLS, DNS: fail closed
        return DENY_ALL


def blocks_ai_bots(robots: str) -> bool:
    """True if a group naming GPTBot/ClaudeBot/anthropic-ai has `Disallow: /` (or `/*`)."""
    agents, in_rules = set(), False
    for raw in robots.splitlines():
        key, _, val = raw.split("#")[0].partition(":")
        key, val = key.strip().lower(), val.strip()
        if key == "user-agent":
            if in_rules:
                agents, in_rules = set(), False
            agents.add(val.lower())
        elif key in ("disallow", "allow", "crawl-delay"):
            in_rules = True
            if key == "disallow" and val in ("/", "/*") and agents & set(AI_BOTS):
                return True
    return False


def _exempt(host: str) -> bool:
    """Self-hosted envs: localhost, IPs (LAN/Tailscale), bare hostnames, *.local, *.ts.net."""
    if not host or host in LOCAL or "." not in host or host.endswith((".local", ".ts.net")):
        return True
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _wildcard_disallowed(robots: str, path: str) -> bool:
    """`*`/`$` Disallow rules in the `User-agent: *` group (urllib.robotparser ignores wildcards).
    Conservative: a matching wildcard Disallow refuses even if an Allow would win."""
    agents, in_rules, hit = set(), False, False
    for raw in robots.splitlines():
        key, _, val = raw.split("#")[0].partition(":")
        key, val = key.strip().lower(), val.strip()
        if key == "user-agent":
            if in_rules:
                agents, in_rules = set(), False
            agents.add(val.lower())
        elif key in ("disallow", "allow", "crawl-delay"):
            in_rules = True
            if key == "disallow" and "*" in agents and ("*" in val or val.endswith("$")):
                rx = re.escape(val).replace(r"\*", ".*")
                rx = rx[:-2] + "$" if rx.endswith(r"\$") else rx
                hit = hit or re.match(rx, path) is not None
    return hit


class Polite:
    def __init__(self, fetch: Callable[[str], str] = _fetch_robots,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.fetch, self.clock, self.sleep = fetch, clock, sleep
        self.hosts: dict[str, tuple[RobotFileParser, bool, float, str]] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.next: dict[str, float] = {}
        self.lock = threading.Lock()  # guards self.locks only; robots fetch and sleep happen per host

    def _rules(self, host: str) -> tuple[RobotFileParser, bool, float, str]:
        if host not in self.hosts:  # caller holds the host lock
            text = self.fetch(host)
            rp = RobotFileParser()
            rp.parse(text.splitlines())
            self.hosts[host] = (rp, blocks_ai_bots(text), max(float(rp.crawl_delay("*") or 0), MIN_INTERVAL), text)
        return self.hosts[host]

    def wait(self, url: str, *, check_only: bool = False) -> None:
        """Raise PermissionError if robots.txt forbids `url`; otherwise sleep until the host's slot
        (one load per max(Crawl-delay, 5 s)). check_only: robots rule only, no slot, no sleep."""
        host = (urlsplit(url).hostname or "").lower()
        if _exempt(host):
            return
        with self.lock:
            host_lock = self.locks.setdefault(host, threading.Lock())
        with host_lock:
            rp, ai_blocked, interval, text = self._rules(host)
            if ai_blocked:
                raise PermissionError(f"robots: {host} disallows AI bots")
            parts = urlsplit(url)
            path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
            if not rp.can_fetch("*", url) or _wildcard_disallowed(text, path):
                raise PermissionError(f"robots: {url} disallowed")
            if check_only:
                return
            now = self.clock()
            slot = max(now, self.next.get(host, now))
            self.next[host] = slot + interval
        if slot > now:
            self.sleep(slot - now)


POLITE = Polite()
