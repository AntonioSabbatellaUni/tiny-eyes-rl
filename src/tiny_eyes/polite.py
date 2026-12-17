"""Polite live fetching: robots.txt once per host, AI-bot opt-outs honoured, >= 5 s between hits."""
from __future__ import annotations

import ipaddress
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
LOCAL = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def _fetch_robots(host: str) -> str:
    req = urllib.request.Request(f"https://{host}/robots.txt", headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.read(500_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:  # 401/403 = the site refuses bots (stdlib RobotFileParser rule)
        return "User-agent: *\nDisallow: /" if e.code in (401, 403) else ""
    except Exception:  # no robots.txt (TLS, timeout): everything allowed
        return ""


def blocks_ai_bots(robots: str) -> bool:
    """True if a group naming GPTBot/ClaudeBot/anthropic-ai has `Disallow: /`."""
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
            if key == "disallow" and val == "/" and agents & set(AI_BOTS):
                return True
    return False


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


class Polite:
    def __init__(self, fetch: Callable[[str], str] = _fetch_robots,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.fetch, self.clock, self.sleep = fetch, clock, sleep
        self.hosts: dict[str, tuple[RobotFileParser, bool, float]] = {}
        self.last: dict[str, float] = {}
        self.lock = threading.Lock()

    def wait(self, url: str) -> None:
        """Raise PermissionError if robots.txt forbids `url`; otherwise sleep until the host's interval passed."""
        host = (urlsplit(url).hostname or "").lower()
        if not host or host in LOCAL or _is_ip(host):  # self-hosted envs (localhost, LAN/Tailscale IPs)
            return
        with self.lock:
            if host not in self.hosts:
                text = self.fetch(host)
                rp = RobotFileParser()
                rp.parse(text.splitlines())
                self.hosts[host] = (rp, blocks_ai_bots(text), max(float(rp.crawl_delay("*") or 0), MIN_INTERVAL))
            rp, ai_blocked, interval = self.hosts[host]
            if ai_blocked:
                raise PermissionError(f"{host}: robots.txt disallows AI bots")
            if not rp.can_fetch("*", url):
                raise PermissionError(f"{url}: disallowed by robots.txt")
            delay = self.last.get(host, -1e18) + interval - self.clock()
            if delay > 0:
                self.sleep(delay)
            self.last[host] = self.clock()


POLITE = Polite()
