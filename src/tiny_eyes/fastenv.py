"""Env v2: one persistent Chromium per process, K isolated contexts ("slots"), no BrowserGym.

Same task semantics as BrowserGym MiniWoB (same seed -> same episode, same reward rule), minus
what we never use: per-reset browser launch, slow_mo, the 0.5 s post-action sleep, DOM/AXTree
extraction. Pages render natively at `dsf` device pixels per CSS pixel, so Mirage gets a sharp
high-res screenshot instead of an upscaled one.

Coordinate space for the policy is BrowserGym's (CSS px x 1.5 = 498x321 screenshot), so prompts,
baselines and episodes stay comparable. Needs the env container.
"""
import asyncio
import hashlib
import io
import json
import os
import time

import numpy as np
from PIL import Image

from tiny_eyes.actions import ActionError, parse, to_browsergym, zoom_args
from tiny_eyes.env import Obs, StepResult
from tiny_eyes.observation import elements, zoom_box

VIEWPORT = {"width": 332, "height": 214}  # MiniWoB/BrowserGym viewport (CSS px)
OBS_SCALE = 1.5  # policy pixels per CSS px (BrowserGym's _bgym_scale_factor)
CHROME_ARGS = ["--disable-background-timer-throttling", "--disable-renderer-backgrounding",
               "--disable-backgrounding-occluded-windows",
               "--disable-features=OverlayScrollbars,ExtendedOverlayScrollbars"]

# BrowserGym's MiniWoB setup: hide the human display, then start a seeded episode.
_HIDE_DISPLAY = r"""
let __display_ids = ['reward-display', 'click-canvas', 'sync-task-cover'];
let __display_divs = {};
let __query_div_hidden_copy = null;
removeDisplay = function() {
  core.clearTimer();
  document.body.removeEventListener('click', core.canvasDrawClick);
  __query_div_hidden_copy = document.getElementById('query').cloneNode(true);
  document.getElementById('query').innerHTML = '';
  for (i in __display_ids) {
    elem = document.getElementById(__display_ids[i]); elem.remove(); __display_divs[__display_ids[i]] = elem;
  }
};
bringBackDisplay = function() {
  document.getElementById('query').innerHTML = __query_div_hidden_copy.innerHTML;
  for (var elem_id in __display_divs) document.body.appendChild(__display_divs[elem_id]);
  core.createDisplay();
};
core.endEpisode_legacy = core.endEpisode;
core.startEpisodeReal_legacy = core.startEpisodeReal;
core.getUtterance_legacy = core.getUtterance;
core.getUtterance = function () { bringBackDisplay(); u = core.getUtterance_legacy(); removeDisplay(); return u; };
core.endEpisode = function(r, t, reason) { bringBackDisplay(); core.endEpisode_legacy(r, t, reason); removeDisplay(); };
core.startEpisodeReal = function() { bringBackDisplay(); core.startEpisodeReal_legacy(); removeDisplay(); };
removeDisplay();
"""
_START = "Math.seedrandom({seed}); core.EPISODE_MAX_TIME = 1000000; core.startEpisodeReal();"
_GOAL = "() => { const u = core.getUtterance(); return typeof u === 'object' ? u.utterance : u; }"
_STATUS = "() => [WOB_RAW_REWARD_GLOBAL, WOB_DONE_GLOBAL]"


def task_seed(seed: int) -> int:
    """BrowserGym derives the JS seed from the episode seed like this (same episodes as v1)."""
    return int(np.random.RandomState(seed).randint(0, 1000000))


class Perception:
    """One Mirage per process, shared by all slots; calls are serialized (lock + one thread).

    Results are cached by pixel hash: Mirage is deterministic, and GRPO's n samples of one
    prompt start from the same page and often reach the same next pages.
    """

    def __init__(self, cache_size: int = 4096):
        import cactus

        cactus.set_threads(int(os.environ.get("MIRAGE_THREADS", "0")))
        self.mirage = cactus.Mirage()
        self.lock = asyncio.Lock()
        self.cache: dict[str, dict] = {}
        self.cache_size, self.hits, self.calls = cache_size, 0, 0
        # shared by all worker processes on the machine: GRPO samples of one prompt land on
        # different workers. Set MIRAGE_CACHE_DIR="" to disable.
        self.dir = os.environ.get("MIRAGE_CACHE_DIR", "/dev/shm/tiny_eyes_mirage")
        if self.dir:
            os.makedirs(self.dir, exist_ok=True)

    def _disk_get(self, key: str):
        if self.dir:
            try:
                with open(os.path.join(self.dir, key + ".json")) as f:
                    return json.load(f)
            except (OSError, ValueError):
                return None

    def _disk_put(self, key: str, out: dict):
        if self.dir:
            tmp = os.path.join(self.dir, f".{key}.{os.getpid()}")
            with open(tmp, "w") as f:
                json.dump(out, f)
            os.replace(tmp, os.path.join(self.dir, key + ".json"))  # atomic

    async def describe(self, img: Image.Image) -> tuple[dict, float]:
        key = hashlib.blake2b(img.tobytes() + str(img.size).encode(), digest_size=16).hexdigest()
        self.calls += 1
        out = self.cache.get(key) or self._disk_get(key)
        if out is not None:
            self.hits += 1
            self.cache[key] = out
            return out, 0.0
        if self.dir and not self._claim(key):  # another worker is computing these pixels
            out = await self._wait_for(key)
            if out is not None:
                self.hits += 1
                self.cache[key] = out
                return out, 0.0
        async with self.lock:
            t = time.perf_counter()
            out = await asyncio.to_thread(self.mirage.describe, img)
            if len(self.cache) >= self.cache_size:
                self.cache.pop(next(iter(self.cache)))  # FIFO is enough here
            self.cache[key] = out
            self._disk_put(key, out)
            return out, time.perf_counter() - t

    def _claim(self, key: str) -> bool:
        """First worker to see these pixels computes them; True if that is us."""
        try:
            os.close(os.open(os.path.join(self.dir, key + ".lock"), os.O_CREAT | os.O_EXCL))
            return True
        except FileExistsError:
            return False

    async def _wait_for(self, key: str, timeout: float = 60.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            out = self._disk_get(key)
            if out is not None:
                return out
            await asyncio.sleep(0.05)
        return None  # owner died or is very slow: compute it ourselves


class Browser:
    """One Chromium process; `slot()` gives an isolated context (own cookies/storage/page)."""

    def __init__(self, dsf: float = 4.5, settle_ms: int = 100):
        self.dsf, self.settle_ms = dsf, settle_ms  # 4.5 = 1.5 x 3, same pixels Mirage saw in v1
        self.base_url = os.environ["MINIWOB_URL"]

    async def start(self):
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=True, args=CHROME_ARGS,
                                                       ignore_default_args=["--hide-scrollbars"])
        self.perception = Perception()
        return self

    async def slot(self, max_steps: int = 10_000, viewport: dict | None = None,
                   dsf: float | None = None) -> "Slot":
        ctx = await self._browser.new_context(viewport=viewport or VIEWPORT,
                                               device_scale_factor=self.dsf if dsf is None else dsf)
        ctx.set_default_timeout(5000)
        return Slot(self, ctx, await ctx.new_page(), max_steps)

    async def close(self):
        await self._browser.close()
        await self._pw.stop()


class Slot:
    """Gym-style episode API on one browser context (async twin of TinyEyesEnv)."""

    def __init__(self, browser: Browser, ctx, page, max_steps: int):
        self.b, self.ctx, self.page, self.max_steps = browser, ctx, page, max_steps
        self.task: str | None = None
        self._obs: Obs | None = None
        self._hires: Image.Image | None = None
        self._ref = None  # elements the policy decided on (see step)
        self._steps = 0
        self.on_screenshot = None  # optional demo telemetry; training/eval leave this unset

    async def _shot(self) -> Image.Image:
        return Image.open(io.BytesIO(await self.page.screenshot(type="png"))).convert("RGB")

    async def _analyse(self, goal: str, box=None) -> Obs:
        """Mirage on the native hi-res render (or a crop of it, upscaled back to full size)."""
        hi = self._hires
        viewport = self.page.viewport_size
        w, h = round(viewport["width"] * OBS_SCALE), round(viewport["height"] * OBS_SCALE)
        k = hi.width / w  # hi-res pixels per policy pixel
        img = hi
        if box is not None:
            img = hi.crop(tuple(round(v * k) for v in box)).resize(hi.size, Image.BILINEAR)
        out, dt = await self.b.perception.describe(img)
        x1, y1, x2, y2 = box or (0, 0, w, h)
        shot = hi.resize((w, h), Image.BILINEAR)  # what we store: policy resolution
        return Obs(goal, elements(out, x2 - x1, y2 - y1, offset=(x1, y1)), shot, dt, box)

    async def _perceive(self) -> Obs:
        self._hires = await self._shot()
        if self.on_screenshot is not None:
            self.on_screenshot(self._hires)
        return await self._analyse(self._goal)

    async def reset(self, task: str, seed: int) -> Obs:
        self.task = task
        await self.page.goto(self.b.base_url + task.removeprefix("miniwob.") + ".html")
        await self.page.evaluate(_HIDE_DISPLAY)
        await self.page.evaluate(_START.format(seed=task_seed(seed)))
        await self.page.wait_for_function("() => WOB_TASK_READY")
        self._goal = await self.page.evaluate(_GOAL)
        self._steps = 0
        self._obs = await self._perceive()
        return self._obs

    async def open(self, url: str, goal: str) -> Obs:
        """Experimental unscored episode on an arbitrary HTTP(S) page."""
        from urllib.parse import urlsplit

        if urlsplit(url).scheme not in ("http", "https"):
            raise ValueError("URL must use http or https")
        self.task, self._goal, self._steps, self._ref = None, goal, 0, None
        await self.page.goto(url, wait_until="load", timeout=30000)
        self._obs = await self._perceive()
        return self._obs

    async def _run(self, bg_action: str):
        """Execute BrowserGym-style coordinate calls directly on the page."""
        m, kb = self.page.mouse, self.page.keyboard
        for line in bg_action.splitlines():
            name, a = parse(line)
            if name == "mouse_click":
                await m.click(a[0] / OBS_SCALE, a[1] / OBS_SCALE)
            elif name == "keyboard_type":
                await kb.type(a[0])
            elif name == "keyboard_press":
                await kb.press(a[0])
            elif name == "scroll":
                await m.wheel(a[0], a[1])
            else:
                raise ActionError(f"unsupported browser call {line!r}")

    async def step(self, action: str, same_reply: bool = False) -> StepResult:
        """same_reply=True: a later action of the same reply, e.g. click(2) in
        `fill(4, "x"); click(2)`. Its ids refer to the obs the model saw, not to the one
        re-perceived after the earlier actions (ids are re-sorted by score on every obs)."""
        self._steps += 1
        out_of_steps = self._steps >= self.max_steps
        if not (same_reply and self._ref is not None):
            self._ref = self._obs.elements
        try:
            z = zoom_args(action)
            if z is not None:  # perception-only
                x, y, pct = z
                w, h = self._obs.screenshot.size
                self._obs = await self._analyse(self._goal, zoom_box(x, y, pct, w, h))
                return StepResult(self._obs, 0.0, out_of_steps)
            bg_action = to_browsergym(action, self._ref)
        except ActionError as e:
            return StepResult(self._obs, 0.0, out_of_steps, error=str(e))
        if bg_action is None:
            return StepResult(self._obs, 0.0, True)
        error = None
        try:
            await self._run(bg_action)
        except Exception as e:  # e.g. timeout: like BrowserGym, a wasted step, not a crash
            error = f"{type(e).__name__}: {e}"
        await asyncio.sleep(self.b.settle_ms / 1000)  # let task JS react (BrowserGym: 500 ms)
        raw, done = await self.page.evaluate(_STATUS) if self.task else (0, False)
        self._obs = await self._perceive()
        return StepResult(self._obs, float(raw > 0), bool(done or out_of_steps), error=error)

    async def close(self):
        await self.ctx.close()
