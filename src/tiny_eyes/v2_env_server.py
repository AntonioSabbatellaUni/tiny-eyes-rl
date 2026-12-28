"""v2 environment pool: MiniWoB and text-only WebShop episodes on persistent workers.

Each worker is one owner thread running sync Playwright and one Chromium; its K slots are
isolated browser contexts. Episodes use BrowserGym's own task classes (seeded setup, native
validate/reward), BrowserGym's BID action mapping and executor, and BrowserGym's AXTree
extraction. Nothing here is a copy of BrowserGym logic.

    POST /leases                          {"rollout_id", "request_id"?}   -> {"lease_id", "ttl_s"}
    POST /leases/<id>/reset               {"request_id", "task_id", "seed"} -> {"obs", "obs_version"}
    POST /leases/<id>/observe             {"request_id"}                  -> {"obs", "obs_version"} (read-only)
    POST /leases/<id>/step                {"request_id", "obs_version", "action"}
                                          -> {"obs", "obs_version", "reward", "terminated", "truncated", "error"}
    POST /leases/<id>/screenshot          {"request_id", "obs_version"}   -> image/png (header X-Obs-Version)
    POST /leases/<id>/release             {}                              -> {"released": true}
    GET  /health, GET /metrics

obs (to the client) = {"goal", "url", "axtree", "bids", "focused_bid", "title", "compression"}:
"axtree" is the standard BrowserGym tree compressed to the token budget (tiny_eyes.v2_obs); "bids"
are the BIDs shown in it. Text only: pixels leave the server only through /screenshot.

Observation-only tools (read_element(bid[, offset, limit]), find_text(query)) are sent as the
"action" of a step. They change no page and no obs_version, and they are not counted as steps;
the answer comes back as "tool_result" text, and the full (uncompressed) text stays server-side.

Error classes:
    action_error       step 200, reward 0, error set: invalid/stale BID or the browser action failed.
                       This is the policy's fault and is part of the episode.
    infra_error        503 (step/reset/observe): the browser or worker failed. No reward is given;
                       the lease is marked broken and must be released.
    stale_observation  409: obs_version does not match the lease's current observation.
    episode_over       409: step after terminated/truncated.
    not_reset          409: step/observe before reset.
    lease_not_found    404 (also after TTL expiry). pool_exhausted 503. bad_request 400.

Idempotency: every mutating call takes a request_id. A repeated request_id on a lease replays the
first outcome, errors included, without touching the browser; an uncertain outcome is never
re-executed blindly.

    python -m tiny_eyes.v2_env_server --port 9000 --workers 2 --contexts-per-worker 4

Binding a non-loopback host requires TINY_EYES_POOL_TOKEN (Authorization: Bearer ...).
"""
from __future__ import annotations

import argparse
import collections
import ast
import hmac
import io
import json
import os
import queue
import re
import signal
import threading
import time
import uuid
import urllib.parse
import urllib.request
from collections import Counter, OrderedDict, deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tiny_eyes.v2_obs import compress_observation, som_png
from tiny_eyes.v2_policy import parse_observation_call, xy_error

VIEWPORT = {"width": 332, "height": 214}  # BrowserGym MiniWoB viewport (CSS px)
CHROME_ARGS = ["--disable-background-timer-throttling", "--disable-renderer-backgrounding",
               "--disable-backgrounding-occluded-windows",
               "--disable-features=OverlayScrollbars,ExtendedOverlayScrollbars",
               "--disable-dev-shm-usage"]
CALL_TIMEOUT_S = 60.0
MAX_BODY = 64 * 1024
MAX_ACTION_CHARS = 300
MAX_RESPONSES = 512
BID_ACTIONS = frozenset({"click", "dblclick", "hover", "fill", "clear", "focus", "press",
                         "select_option", "check", "uncheck"})
NON_BID_ACTIONS = frozenset({"noop"})
# Playwright/Chromium messages that mean the browser or page is gone (infrastructure), not that
# the policy's action failed (a click timeout is a wasted step, as in BrowserGym).
INFRA_MARKERS = ("has been closed", "Target closed", "Connection closed", "crashed",
                 "Browser closed", "Execution context was destroyed", "detached",
                 "Browser has been")
_LEASE_PATH = re.compile(r"^/leases/([0-9a-f]{32})/(reset|observe|step|screenshot|release)$")
_BID_LINE = re.compile(r"^\s*\[([^\]\s]+)\]", re.M)


class PoolError(Exception):
    def __init__(self, status: int, cls: str, message: str, **extra):
        super().__init__(message)
        self.status, self.cls, self.extra = status, cls, extra


class ActionRejected(Exception):
    """The action never reached the browser: not a single BID-subset call on a live BID."""


class SlotLost(RuntimeError):
    """The slot's context is gone (browser restarted or slot released underneath a lease)."""


def is_infra_text(text: str) -> bool:
    return any(marker in text for marker in INFRA_MARKERS)


def check_action(action, live_bids: frozenset, shot: tuple[int, int] | None = None) -> str:
    """Accept only `name(literal, ...)` from the BID subset whose BIDs are live in the current obs.

    Pure string/AST check: nothing is evaluated, so a policy cannot reach page JS, Python or
    a BID the last observation did not show.
    """
    if not isinstance(action, str) or not action.strip() or len(action) > MAX_ACTION_CHARS:
        raise ActionRejected("action must be one non-empty string of at most 300 characters")
    try:
        node = ast.parse(action.strip(), mode="eval").body
    except SyntaxError:
        raise ActionRejected("expected exactly one call, e.g. click(\"12\")") from None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.keywords:
        raise ActionRejected("expected one positional call, e.g. click(\"12\")")
    name = node.func.id
    args = []
    for arg in node.args:
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, (str, int, float)):
            raise ActionRejected("arguments must be plain literals")
        args.append(arg.value)
    if name in NON_BID_ACTIONS:
        return action.strip()
    if name == "mouse_click":  # click_xy: see v2_policy.xy_error; validate the parsed ints, run a canonical call
        if len(args) != 2 or not all(type(a) is int for a in args):
            raise ActionRejected("click_xy needs two integers")
        canonical = f"mouse_click({args[0]}, {args[1]})"
        error = xy_error(canonical, shot)
        if error:
            raise ActionRejected(error)
        return canonical
    if name not in BID_ACTIONS:
        raise ActionRejected(f"action {name!r} is not available in this environment")
    if not args or str(args[0]) not in live_bids:
        raise ActionRejected("unknown or stale BID; use a BID from the latest observation")
    return action.strip()


def set_click_scale(page, image_width: int) -> None:
    """click_xy coordinates are screenshot pixels: BrowserGym's map_coordinates divides by this."""
    page._bgym_scale_factor = image_width / page.evaluate("window.innerWidth")


def bids_of(axtree_text: str) -> list[str]:
    return _BID_LINE.findall(axtree_text)


def _to_code(action: str) -> str:
    from browsergym.core.action.highlevel import HighLevelActionSet

    global _ACTION_SET
    if _ACTION_SET is None:
        _ACTION_SET = HighLevelActionSet(subsets=["bid", "coord"], strict=False, multiaction=False)
    try:
        return _ACTION_SET.to_python_code(action)
    except Exception as e:
        raise ActionRejected(f"BrowserGym rejected the action: {e}") from None


_ACTION_SET = None


def _ignore(*_args, **_kwargs):
    return None


def observe_page(page, goal: str) -> dict:
    """BrowserGym's observation extraction (the calls made by BrowserGym's BrowserEnv._get_obs)."""
    from browsergym.core.observation import (MarkingError, _post_extract, _pre_extract,
                                             extract_dom_extra_properties, extract_dom_snapshot,
                                             extract_focused_element_bid, extract_merged_axtree)
    from playwright.sync_api import Error as PlaywrightError

    from tiny_eyes.v2_obs import flatten_tree

    try:
        for attempt in reversed(range(3)):
            try:
                _pre_extract(page, tags_to_mark="standard_html", lenient=(attempt == 0))
                snapshot = extract_dom_snapshot(page)
                props = extract_dom_extra_properties(snapshot, scale_factor=1.0)
                axtree = extract_merged_axtree(page)
                focused = extract_focused_element_bid(page)
                break
            except (PlaywrightError, MarkingError):
                if attempt == 0:
                    raise
                _post_extract(page)
                time.sleep(0.5)
    finally:
        _post_extract(page)
    tree = flatten_tree(axtree, props)
    return {"goal": goal, "url": page.url, "axtree": tree, "bids": bids_of(tree),
            "focused_bid": str(focused) if focused else None, "props": props,
            "title": page.title()}


class BrowserWorker:
    """One owner thread: one sync-Playwright Chromium, K slots (isolated contexts).

    Every browser call runs on this thread (Playwright sync objects are not thread-safe).
    Callers use `call(fn, *args)`, which blocks the calling request thread, not the browser.
    """

    def __init__(self, index: int, slots: int, tasks: dict):
        self.index, self.n, self.tasks = index, slots, tasks
        self._jobs: queue.Queue = queue.Queue()
        self._started: Future = Future()
        self._thread = threading.Thread(target=self._loop, name=f"pool-browser-{index}",
                                        daemon=True)
        self._pw = self._browser = None
        self._slots: list = [None] * slots

    def start(self) -> "BrowserWorker":
        self._thread.start()
        self._started.result(timeout=180)
        return self

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def call(self, fn, *args):
        fut: Future = Future()
        self._jobs.put((fn, args, fut))
        return fut.result(timeout=CALL_TIMEOUT_S)

    def close(self):
        self._jobs.put((None, (), None))
        self._thread.join(timeout=30)

    # --- owner thread -------------------------------------------------------------------
    def _loop(self):
        try:
            from browsergym.core.constants import BROWSERGYM_ID_ATTRIBUTE
            from playwright.sync_api import sync_playwright

            self._pw = sync_playwright().start()
            # BrowserGym's BID actions locate elements with get_by_test_id(); it must match the
            # attribute that observation marks (BrowserGym's env.py does exactly this).
            self._pw.selectors.set_test_id_attribute(BROWSERGYM_ID_ATTRIBUTE)
            self._ensure_browser()
        except BaseException as e:  # noqa: BLE001 - report startup failure to start()
            self._started.set_exception(e)
            return
        self._started.set_result(True)
        while True:
            fn, args, fut = self._jobs.get()
            if fn is None:
                break
            try:
                self._ensure_browser()
                fut.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001 - delivered to the caller
                fut.set_exception(e)
        self._shutdown()

    def _ensure_browser(self):
        if self._browser is not None and self._browser.is_connected():
            return
        self._slots = [None] * self.n  # contexts died with the browser
        self._browser = self._pw.chromium.launch(headless=True, args=CHROME_ARGS,
                                                 ignore_default_args=["--hide-scrollbars"])

    def _shutdown(self):
        for k in range(self.n):
            self._close_slot(k)
        try:
            if self._browser is not None:
                self._browser.close()
            if self._pw is not None:
                self._pw.stop()
        except Exception:  # noqa: BLE001 - best effort, we only close what we opened
            pass

    def _slot(self, k: int):
        s = self._slots[k]
        if s is None:
            raise SlotLost(f"slot {k} has no live context")
        return s

    def _close_slot(self, k: int):
        s, self._slots[k] = self._slots[k], None
        if s is not None:
            try:
                s["ctx"].close()
            except Exception:  # noqa: BLE001 - already gone with the browser
                pass

    def reset_slot(self, k: int, task_id: str, seed: int) -> dict:
        self._close_slot(k)  # fresh context per episode: no cookies, storage or page state carry over
        if task_id.startswith("webshop/"):
            return self.reset_webshop_slot(k, int(task_id.split("/", 1)[1]), seed)
        ctx = self._browser.new_context(viewport=VIEWPORT, device_scale_factor=1)
        ctx.set_default_timeout(5000)
        page = ctx.new_page()
        self._slots[k] = {"ctx": ctx, "page": page, "task": None, "goal": ""}
        task = self.tasks[task_id](seed=seed)
        goal, _info = task.setup(page=page)
        self._slots[k].update(task=task, goal=goal)
        return observe_page(page, goal)

    def _webshop_obs(self, slot: dict) -> dict:
        from tiny_eyes.v2_rollouts import render_webshop

        tree, elements = render_webshop(slot["page"], slot["url"])
        policy_url = slot["url"].replace(slot["sid"], "fixed_session")
        return {"goal": slot["goal"], "url": policy_url, "axtree": tree,
                "bids": list(elements), "title": "WebShop"}

    def _webshop_http(self, method: str, url: str, data: dict | None = None):
        from tiny_eyes.v2_rollouts import open_retry

        # Comma-separated replicas: each worker sticks to one (WebShop keeps sessions in-process,
        # and one Flask process is GIL-bound to ~1 core).
        urls = [u.strip().rstrip("/") for u in
                os.environ.get("TINY_EYES_V2_WEBSHOP_URL", "http://127.0.0.1:3301").split(",") if u.strip()]
        base = urls[self.index % len(urls)]
        target = urllib.parse.urljoin(base + "/", url)
        if urllib.parse.urlsplit(target).netloc != urllib.parse.urlsplit(base).netloc:
            raise ValueError("WebShop response pointed outside the configured server")
        body = urllib.parse.urlencode(data).encode() if data is not None else None
        request = urllib.request.Request(target, data=body, method=method)
        with open_retry(request, 60) as response:
            return response.read().decode("utf-8", "replace"), response.geturl()

    def reset_webshop_slot(self, k: int, index: int, seed: int) -> dict:
        from tiny_eyes.v2_rollouts import webshop_instruction

        # GRPO samples share the goal and seed, but WebShop stores state per session ID.
        sid = f"fixed_{uuid.uuid4().hex}_{index}"
        page, url = self._webshop_http("GET", f"/{sid}")
        instruction = webshop_instruction(page)
        if not instruction:
            raise ValueError("WebShop reset returned no instruction")
        goal = f"Buy one product that matches this instruction: {instruction}"
        self._slots[k] = {"kind": "webshop", "index": index, "goal": goal,
                          "sid": sid, "page": page, "url": url}
        return self._webshop_obs(self._slots[k])

    def act_webshop_slot(self, k: int, action: str) -> str | None:
        from tiny_eyes.v2_rollouts import render_webshop, webshop_request

        slot = self._slot(k)
        if slot.get("kind") != "webshop":
            raise ValueError("lease is not a WebShop episode")
        _tree, elements = render_webshop(slot["page"], slot["url"])
        req = webshop_request(action, elements)
        if req is None:
            return "WebShop does not support this action on the selected BID"
        if req.get("noop"):
            return None
        data = {"search_query": req["search"]} if req.get("search") else None
        target = req["target"] or slot["url"]
        slot["page"], slot["url"] = self._webshop_http(req["method"], target, data)
        return None

    def validate_webshop_slot(self, k: int) -> tuple[float, bool]:
        from tiny_eyes.v2_rollouts import webshop_reward

        reward = webshop_reward(self._slot(k)["page"])
        return (float(reward), True) if reward is not None else (0.0, False)

    def observe_slot(self, k: int) -> dict:
        s = self._slot(k)
        if s.get("kind") == "webshop":
            return self._webshop_obs(s)
        return observe_page(s["page"], s["goal"])

    def act_slot(self, k: int, code: str):
        """Run BrowserGym's generated code. Returns an error string for a failed action, None if ok."""
        from browsergym.core.action.base import execute_python_code

        s = self._slot(k)
        if s.get("kind") == "webshop":
            raise ValueError("WebShop actions must use its BID adapter")
        try:
            execute_python_code(code, s["page"], send_message_to_user=_ignore,
                                report_infeasible_instructions=_ignore)
            return None
        except Exception as e:  # noqa: BLE001
            if is_infra_text(str(e)):
                raise
            return f"{type(e).__name__}: {e}"

    def validate_slot(self, k: int) -> tuple[float, bool]:
        s = self._slot(k)
        if s.get("kind") == "webshop":
            return self.validate_webshop_slot(k)
        reward, done, _msg, _info = s["task"].validate(s["page"], [])
        return float(reward), bool(done)

    def screenshot_slot(self, k: int, props: dict | None = None, shown=frozenset()) -> bytes:
        """PNG of the page with set-of-marks; pixels and mark geometry are read in this one call."""
        s = self._slot(k)
        if s.get("kind") == "webshop":
            raise ValueError("WebShop does not provide screenshots")
        png = s["page"].screenshot(type="png")
        set_click_scale(s["page"], int.from_bytes(png[16:20], "big"))  # PNG IHDR width
        if os.environ.get("TINY_EYES_V2_SCREENSHOT_SOM", "1") == "0":
            return png
        from PIL import Image

        return som_png(Image.open(io.BytesIO(png)), s["page"], props, shown)

    def release_slot(self, k: int):
        self._close_slot(k)


@dataclass
class Lease:
    lease_id: str
    worker: BrowserWorker
    slot: int
    rollout_id: str
    expires_at: float
    lock: threading.Lock = field(default_factory=threading.Lock)
    responses: OrderedDict = field(default_factory=OrderedDict)
    task_id: str | None = None
    seed: int | None = None
    obs: dict | None = None
    obs_version: int = 0
    bids: frozenset = frozenset()
    shot: tuple = (-1, None)  # (obs_version, (w, h)) of the last screenshot: click_xy bounds
    index: object = None  # ObsIndex of the current observation: full texts for the tools
    shown: frozenset = frozenset()  # BIDs in the tree the client saw (set-of-marks filter)
    steps: int = 0
    over: bool = False
    broken: bool = False
    released: bool = False


def _json_out(status: int, body: dict, headers: dict | None = None):
    return status, "application/json", json.dumps(body).encode(), headers or {}


def _err(status: int, cls: str, message: str, **extra):
    return _json_out(status, {"error": {"class": cls, "message": message, **extra}})


class Pool:
    """Leases: a lease owns one (worker, slot) until release or TTL expiry."""

    def __init__(self, workers, *, tasks: dict, ttl_s: float = 300.0, max_steps: int = 20,
                 settle_s: float = 0.5, clock=time.monotonic):
        self.workers, self.tasks = list(workers), tasks
        self.ttl_s, self.max_steps, self.settle_s, self.clock = ttl_s, max_steps, settle_s, clock
        self._free = deque((w, k) for w in self.workers for k in range(w.n))
        self._leases: dict[str, Lease] = {}
        self._acquired: OrderedDict = OrderedDict()  # request_id -> lease_id (acquire replay)
        self._lock = threading.Lock()
        self.counts: Counter = Counter()
        self._started = time.monotonic()
        self._inflight = self._inflight_peak = 0
        self._lat = collections.deque(maxlen=20000)
        self._closing = threading.Event()
        self._reaper = threading.Thread(target=self._reap_loop, name="pool-reaper", daemon=True)
        self._reaper.start()

    # --- counters ----------------------------------------------------------------------
    def _count(self, name: str, n: int = 1):
        with self._lock:
            self.counts[name] += n

    # --- leases ------------------------------------------------------------------------
    def acquire(self, rollout_id: str, request_id: str | None = None) -> Lease:
        with self._lock:
            if request_id and request_id in self._acquired:
                lease = self._leases.get(self._acquired[request_id])
                if lease is not None:
                    lease.expires_at = self.clock() + self.ttl_s
                    return lease
            while self._free:
                worker, k = self._free.popleft()
                if not worker.alive:
                    continue  # a dead browser's slots are never handed out again
                lease = Lease(uuid.uuid4().hex, worker, k, rollout_id,
                              self.clock() + self.ttl_s)
                self._leases[lease.lease_id] = lease
                if request_id:
                    self._acquired[request_id] = lease.lease_id
                    while len(self._acquired) > MAX_RESPONSES:
                        self._acquired.popitem(last=False)
                self.counts["leases_acquired"] += 1
                return lease
        self._count("pool_exhausted")
        raise PoolError(503, "pool_exhausted", "no free browser slot; retry later")

    def get(self, lease_id: str) -> Lease:
        with self._lock:
            lease = self._leases.get(lease_id)
            expired = lease is not None and self.clock() > lease.expires_at
        if lease is None:
            raise PoolError(404, "lease_not_found", "unknown or released lease")
        if expired:
            self.release(lease)
            raise PoolError(404, "lease_not_found", "lease expired (TTL); acquire again")
        lease.expires_at = self.clock() + self.ttl_s
        return lease

    def release(self, lease: Lease):
        with self._lock:
            if lease.released:
                return
            lease.released = True
            self._leases.pop(lease.lease_id, None)
        with lease.lock:  # wait for an in-flight call on this lease, then tear its slot down
            if lease.worker.alive:  # a dead browser thread has nothing left to tear down
                try:
                    lease.worker.call(lease.worker.release_slot, lease.slot)
                except Exception:  # noqa: BLE001 - the slot is recreated on the next reset anyway
                    self._count("release_error")
        with self._lock:
            if lease.worker.alive:
                self._free.append((lease.worker, lease.slot))
        self._count("leases_released")

    def reap(self):
        now = self.clock()
        with self._lock:
            expired = [lease for lease in self._leases.values() if now > lease.expires_at]
        for lease in expired:
            self.release(lease)
            self._count("leases_expired")

    def _reap_loop(self):
        while not self._closing.wait(2.0):
            try:
                self.reap()
            except Exception:  # noqa: BLE001 - the reaper must never die
                pass

    def close(self):
        self._closing.set()
        with self._lock:
            leases = list(self._leases.values())
        for lease in leases:
            self.release(lease)
        for worker in self.workers:
            worker.close()

    # --- request handling ------------------------------------------------------------
    def health(self) -> dict:
        with self._lock:
            return {"ok": True, "workers": sum(w.alive for w in self.workers),
                    "slots": sum(w.n for w in self.workers), "free": len(self._free),
                    "leases": len(self._leases), "max_steps": self.max_steps,
                    "settle_ms": round(self.settle_s * 1000), "ttl_s": self.ttl_s,
                    "uptime_s": round(time.monotonic() - self._started, 1)}

    def metrics(self) -> dict:
        health = self.health()
        now = time.monotonic()
        with self._lock:
            recent = [r for r in self._lat if now - r[0] <= 60.0]
            ops = {}
            for op in sorted({r[1] for r in recent}):
                ms = sorted(r[2] for r in recent if r[1] == op)
                ops[op] = {"n": len(ms), "per_s": round(len(ms) / 60.0, 2),
                           "p50_ms": round(ms[len(ms) // 2], 1),
                           "p95_ms": round(ms[min(len(ms) - 1, int(len(ms) * 0.95))], 1),
                           "errors": sum(1 for r in recent if r[1] == op and r[3] >= 500)}
            return {**health, "counts": dict(self.counts), "inflight": self._inflight,
                    "inflight_peak": self._inflight_peak, "window_60s": ops}

    def dispatch(self, method: str, path: str, req: dict):
        """Timed wrapper: in-flight calls and per-op latency for the last 60 s go to /metrics."""
        if method == "GET":
            return self._dispatch(method, path, req)
        m = _LEASE_PATH.match(path)
        op = m.group(2) if m else ("acquire" if path == "/leases" else "other")
        t0 = time.monotonic()
        with self._lock:
            self._inflight += 1
            self._inflight_peak = max(self._inflight_peak, self._inflight)
        status = 500
        try:
            out = self._dispatch(method, path, req)
            status = out[0]
            return out
        except PoolError as e:
            status = e.status
            raise
        finally:
            with self._lock:
                self._inflight -= 1
                self._lat.append((time.monotonic(), op, (time.monotonic() - t0) * 1000, status))

    def _dispatch(self, method: str, path: str, req: dict):
        if method == "GET" and path == "/health":
            return _json_out(200, self.health())
        if method == "GET" and path == "/metrics":
            return _json_out(200, self.metrics())
        if method != "POST":
            raise PoolError(404, "not_found", "unknown path")
        if path == "/leases":
            rid = req.get("request_id")
            rollout = str(req.get("rollout_id", ""))[:128]
            lease = self.acquire(rollout, rid if isinstance(rid, str) else None)
            return _json_out(200, {"lease_id": lease.lease_id, "ttl_s": self.ttl_s})
        m = _LEASE_PATH.match(path)
        if not m:
            raise PoolError(404, "not_found", "unknown path")
        lease_id, op = m.group(1), m.group(2)
        lease = self.get(lease_id)
        if op == "release":
            self.release(lease)
            return _json_out(200, {"released": True})
        handler = {"reset": self._op_reset, "observe": self._op_observe,
                   "step": self._op_step, "screenshot": self._op_screenshot}[op]
        return self._run_once(lease, req.get("request_id"), lambda: handler(lease, req))

    def _run_once(self, lease: Lease, request_id, fn):
        """Serialize calls on a lease; a repeated request_id replays the first outcome."""
        if not isinstance(request_id, str) or not 8 <= len(request_id) <= 64:
            raise PoolError(400, "bad_request", "request_id must be a string of 8-64 characters")
        with lease.lock:
            if request_id in lease.responses:
                self._count("replayed")
                return lease.responses[request_id]
            try:
                out = fn()
            except PoolError as e:
                out = _err(e.status, e.cls, str(e), **e.extra)
            except Exception as e:  # noqa: BLE001 - a bug must not reach the browser again
                lease.broken = True
                self._count("internal_error")
                out = _err(500, "internal_error", f"{type(e).__name__}: {e}", lease_broken=True)
            lease.responses[request_id] = out
            while len(lease.responses) > MAX_RESPONSES:
                lease.responses.popitem(last=False)
            return out

    def _infra(self, lease: Lease, exc: BaseException):
        lease.broken = True
        self._count("infra_error")
        return _err(503, "infra_error", f"{type(exc).__name__}: {exc}", lease_broken=True,
                    reward_withheld=True)

    def _live(self, lease: Lease, obs_version, need_episode: bool = True):
        if lease.broken:
            raise PoolError(503, "infra_error", "lease is broken; release it and lease again",
                            lease_broken=True)
        if lease.obs is None:
            raise PoolError(409, "not_reset", "call reset first")
        if obs_version != lease.obs_version:
            raise PoolError(409, "stale_observation",
                            f"obs_version {obs_version} != current {lease.obs_version}",
                            current_obs_version=lease.obs_version)
        if need_episode and lease.over:
            raise PoolError(409, "episode_over", "episode ended; reset to start another")

    def _public(self, lease: Lease, obs: dict) -> dict:
        """The client's view: the standard tree compressed to the budget; the index stays here."""
        out = compress_observation(obs["axtree"], obs.get("props"), obs.get("focused_bid"))
        lease.index, lease.shown = out.index, out.kept_bids
        public = {k: v for k, v in obs.items() if k not in ("props", "axtree", "bids")}
        public["axtree"] = out.text
        public["bids"] = sorted(out.kept_bids)
        public["compression"] = {"tokens": out.tokens, "original_tokens": out.original_tokens,
                                 "budget": out.budget, "stages": list(out.stages),
                                 "omitted": out.omitted, "over_budget": out.over_budget,
                                 "token_counter": out.token_counter}
        return public

    def _op_reset(self, lease: Lease, req: dict):
        raw = str(req.get("task_id", ""))
        task_id = raw.removeprefix("browsergym/")
        split = str(req.get("split", "train"))
        if task_id.startswith("webshop/"):
            allowed_splits = {"train", "validation"}
            if os.environ.get("TINY_EYES_V2_EVAL_ONLY") == "1":
                allowed_splits.add("test")
            if split not in allowed_splits:
                raise PoolError(403, "reserved_task", f"WebShop {split} split is eval-only")
            try:
                index = int(task_id.split("/", 1)[1].removeprefix("goal"))
                with open(os.path.join(os.path.dirname(__file__), "../../manifests/v2_webshop_tasks.json")) as f:
                    manifest = json.load(f)
                split_ids = {int(e["task_id"]) for e in manifest[split]}
            except (ValueError, KeyError, OSError, TypeError):
                raise PoolError(400, "bad_request", "invalid WebShop goal") from None
            if index not in split_ids:
                raise PoolError(403, "reserved_task", f"WebShop goal is not in its {split} split")
            task_id = f"webshop/{index}"
        elif task_id not in self.tasks:
            raise PoolError(400, "bad_request", f"unknown task {raw!r}")
        try:
            seed = int(req["seed"])
        except (KeyError, TypeError, ValueError):
            raise PoolError(400, "bad_request", "seed must be an integer") from None
        if lease.broken:
            raise PoolError(503, "infra_error", "lease is broken; release it and lease again",
                            lease_broken=True)
        try:
            obs = lease.worker.call(lease.worker.reset_slot, lease.slot, task_id, seed)
        except Exception as e:  # noqa: BLE001
            return self._infra(lease, e)
        lease.task_id, lease.seed, lease.steps, lease.over = task_id, seed, 0, False
        lease.obs, lease.obs_version = obs, lease.obs_version + 1
        lease.bids = frozenset(obs["bids"])
        self._count("resets")
        return _json_out(200, {"obs": self._public(lease, obs), "obs_version": lease.obs_version})

    def _op_observe(self, lease: Lease, req: dict):
        obs_version = req.get("obs_version", lease.obs_version)
        self._live(lease, obs_version, need_episode=False)
        try:
            obs = lease.worker.call(lease.worker.observe_slot, lease.slot)
        except Exception as e:  # noqa: BLE001
            return self._infra(lease, e)
        return _json_out(200, {"obs": self._public(lease, obs), "obs_version": lease.obs_version})

    def _op_step(self, lease: Lease, req: dict):
        try:
            obs_version = int(req.get("obs_version"))
        except (TypeError, ValueError):
            raise PoolError(400, "bad_request", "obs_version must be an integer") from None
        self._live(lease, obs_version)
        call = parse_observation_call(req["action"]) if isinstance(req.get("action"), str) else None
        if call is not None:  # not a step: no page change, no step budget used
            return self._observation_tool(lease, call)
        self._count("steps")
        lease.steps += 1
        budget_out = lease.steps >= self.max_steps
        action = req.get("action")
        try:
            shot = lease.shot[1] if lease.shot[0] == lease.obs_version else None
            safe = check_action(action, lease.bids, shot)
            webshop = bool(lease.task_id and lease.task_id.startswith("webshop/"))
            if webshop and safe.startswith("mouse_click"):
                raise ActionRejected("click_xy is not available in WebShop (text only)")
            code = safe if webshop else _to_code(safe)
        except ActionRejected as e:
            # Never reached the browser: obs and obs_version stay as they were, reward is 0.
            self._count("action_error")
            lease.over = lease.over or budget_out
            return self._step_out(lease, lease.obs, 0.0, False, budget_out,
                                  {"class": "action_error", "message": str(e)})
        try:
            failure = lease.worker.call(lease.worker.act_webshop_slot if lease.task_id and
                                        lease.task_id.startswith("webshop/") else lease.worker.act_slot,
                                        lease.slot, code)
        except Exception as e:  # noqa: BLE001
            return self._infra(lease, e)
        error = None
        if failure:
            self._count("action_error")
            error = {"class": "action_error", "message": failure}
        time.sleep(self.settle_s)  # BrowserGym's pre_observation_delay, off the browser thread
        try:
            reward, done = lease.worker.call(lease.worker.validate_slot, lease.slot)
            obs = lease.worker.call(lease.worker.observe_slot, lease.slot)
        except Exception as e:  # noqa: BLE001
            return self._infra(lease, e)
        lease.obs_version += 1
        lease.obs, lease.bids = obs, frozenset(obs["bids"])
        terminated = done
        truncated = budget_out and not terminated
        lease.over = lease.over or terminated or truncated
        return self._step_out(lease, obs, reward, terminated, truncated, error)

    def _observation_tool(self, lease: Lease, call: dict):
        """read_element / find_text on the current observation: no page change, no step counted."""
        if lease.index is None:
            raise PoolError(409, "not_reset", "call reset first")
        text = lease.index.run_tool(call)
        return _json_out(200, {"obs_version": lease.obs_version, "reward": 0.0,
                               "terminated": False, "truncated": False, "error": None,
                               "tool": call["tool"], "tool_result": text})

    def _step_out(self, lease, obs, reward, terminated, truncated, error):
        return _json_out(200, {"obs": self._public(lease, obs), "obs_version": lease.obs_version,
                               "reward": float(reward), "terminated": bool(terminated),
                               "truncated": bool(truncated), "error": error})

    def _op_screenshot(self, lease: Lease, req: dict):
        obs_version = req.get("obs_version")
        self._live(lease, obs_version, need_episode=False)
        try:
            png = lease.worker.call(lease.worker.screenshot_slot, lease.slot,
                                    (lease.obs or {}).get("props"), lease.shown)
        except Exception as e:  # noqa: BLE001
            return self._infra(lease, e)
        self._count("screenshots")
        lease.shot = (lease.obs_version, (int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")))
        return 200, "image/png", png, {"X-Obs-Version": str(lease.obs_version)}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "tiny-eyes-pool/1"

    def log_message(self, *_args):  # counts are in /metrics; keep stderr quiet
        return

    def _authorized(self) -> bool:
        token = self.server.token
        if not token:
            return True
        return hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}")

    def _send(self, out):
        status, ctype, body, headers = out
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _handle(self, method: str):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            self.close_connection = True
            return self._send(_err(413, "bad_request", "body too large"))
        raw = self.rfile.read(length) if length else b""
        if not self._authorized():
            return self._send(_err(401, "unauthorized", "missing or wrong bearer token"))
        try:
            req = json.loads(raw) if raw else {}
            if not isinstance(req, dict):
                raise ValueError("body must be a JSON object")
        except ValueError as e:
            return self._send(_err(400, "bad_request", f"invalid JSON: {e}"))
        try:
            out = self.server.pool.dispatch(method, self.path.split("?")[0], req)
        except PoolError as e:
            out = _err(e.status, e.cls, str(e), **e.extra)
        except Exception as e:  # noqa: BLE001
            out = _err(500, "internal_error", f"{type(e).__name__}: {e}")
        self._send(out)

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")


def task_registry() -> dict:
    from browsergym.miniwob import ALL_MINIWOB_TASKS

    return {cls.get_task_id(): cls for cls in ALL_MINIWOB_TASKS}


def serve(host: str, port: int, pool: Pool, token: str | None) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), _Handler)
    httpd.pool, httpd.token = pool, token
    return httpd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--workers", type=int, default=2, help="Chromium processes")
    ap.add_argument("--contexts-per-worker", type=int, default=4, help="isolated contexts each")
    ap.add_argument("--ttl-s", type=float, default=300.0, help="idle lease expiry")
    ap.add_argument("--max-steps", type=int, default=20, help="episode budget per lease")
    ap.add_argument("--settle-ms", type=int, default=500,
                    help="wait after an action before observing (BrowserGym: 500)")
    a = ap.parse_args(argv)
    token = os.environ.get("TINY_EYES_POOL_TOKEN") or None
    if a.host not in ("127.0.0.1", "localhost", "::1") and not token:
        ap.error("binding a non-loopback host requires TINY_EYES_POOL_TOKEN")
    tasks = task_registry()
    workers = [BrowserWorker(i, a.contexts_per_worker, tasks).start() for i in range(a.workers)]
    pool = Pool(workers, tasks=tasks, ttl_s=a.ttl_s, max_steps=a.max_steps,
                settle_s=a.settle_ms / 1000)
    httpd = serve(a.host, a.port, pool, token)
    httpd.daemon_threads = True
    print(f"tiny-eyes env pool on {a.host}:{a.port}: {a.workers} browsers x "
          f"{a.contexts_per_worker} contexts, {len(tasks)} MiniWoB tasks", flush=True)

    def _stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    try:
        httpd.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        httpd.server_close()
        pool.close()


if __name__ == "__main__":
    main()
