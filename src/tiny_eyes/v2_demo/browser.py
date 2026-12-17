"""BrowserGym free-URL session: native OpenEndedTask + BrowserEnv with bid-based actions.

The observation is BrowserGym's own flattened AXTree; actions go through the native
HighLevelActionSet restricted to the ``bid`` subset, exactly as in the v2 training screen.
Screenshots are only read when the caller asks (``screenshot_png``).
"""
from __future__ import annotations

import glob
import io
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Observation:
    url: str
    title: str
    tree: str
    error: str
    index: Any = field(default=None, compare=False, repr=False)  # ObsIndex for read_element/find_text

    focused: str | None = None

    @property
    def ax_lines(self) -> int:
        return self.tree.count("\n") + 1 if self.tree else 0


def find_chromium() -> str | None:
    """Explicit Chromium for Playwright (e.g. the cached build on the M5), else None.

    Playwright 1.44 pins chromium-1117, which is not installed here; an existing newer
    build works with it when passed explicitly. ``V2_CHROMIUM_PATH`` overrides the search.
    """
    if os.environ.get("V2_CHROMIUM_PATH"):
        return os.environ["V2_CHROMIUM_PATH"]
    cache = Path.home() / "Library" / "Caches" / "ms-playwright"
    if not cache.exists():
        return None
    candidates = sorted(glob.glob(str(cache / "chromium-*" / "chrome-mac*" /
                                      "Google Chrome for Testing.app" / "Contents" / "MacOS" /
                                      "Google Chrome for Testing")),
                        key=lambda p: int(p.split("chromium-")[1].split(os.sep)[0]))
    return candidates[-1] if candidates else None


def _polite_route(route) -> None:
    """Refuse robots-disallowed main-frame navigations (check only: the interval is taken in
    step(), outside Playwright's event loop, so a 5-30 s wait never times out an action)."""
    from tiny_eyes.polite import POLITE

    req = route.request
    if req.is_navigation_request() and req.frame.parent_frame is None and req.url.startswith("http"):
        try:
            POLITE.wait(req.url, check_only=True)
        except PermissionError:
            return route.abort("blockedbyclient")
    route.continue_()


class BrowserSession:
    """Owns one Playwright browser through BrowserGym. Use from a single thread."""

    def __init__(self, start_url: str, goal: str, *, chromium_path: str | None = None,
                 headless: bool = True, viewport: dict | None = None):
        from browsergym.core.action.highlevel import HighLevelActionSet
        from browsergym.core.env import BrowserEnv
        from browsergym.core.task import OpenEndedTask

        self.actions = HighLevelActionSet(subsets=["bid", "coord"], strict=True, multiaction=False)
        if chromium_path:
            ensure_playwright_alias(chromium_path)
        pw_kwargs = {"executable_path": chromium_path} if chromium_path else {}
        from tiny_eyes.polite import POLITE

        POLITE.wait(start_url)  # before any browser exists: robots.txt + per-host interval
        # BrowserGym's CDP screenshot drops Playwright's viewport emulation on newer Chromium
        # (159 here): the page fell back to the 756x469 headless window, so e.g. Wikipedia hid its
        # search box and every fill/click on it timed out. A real window of the right size avoids
        # it; 807 = 720 visible + the headless window's 87 px of browser UI (1280x720 page, as in
        # training).
        self.env = BrowserEnv(task_entrypoint=OpenEndedTask,
                              task_kwargs={"start_url": start_url, "goal": goal},
                              headless=headless, resizeable_window=True,
                              viewport=viewport or {"width": 1280, "height": 807},
                              pw_chromium_kwargs=pw_kwargs,
                              action_mapping=self.actions.to_python_code)
        self._obs, _ = self.env.reset(seed=0)
        self.env.context.route("**/*", _polite_route)
        final = self._obs["url"]
        if final != start_url:  # reset redirects (same or other host) bypass the route
            try:
                POLITE.wait(final, check_only=True)
            except PermissionError:
                self.env.close()
                raise

    def observe(self) -> Observation:
        from tiny_eyes.v2_obs import compress_observation, flatten_tree

        # Same 3000-token compression as the training env pool (a full Wikipedia tree is ~100k chars).
        out = compress_observation(flatten_tree(self._obs["axtree_object"],
                                                 self._obs.get("extra_element_properties")),
                                    self._obs.get("extra_element_properties"),
                                    self._obs.get("focused_element_bid"))
        self._shown = out.kept_bids
        return Observation(url=self._obs["url"], title=self._title(), tree=out.text,
                           error=self._obs["last_action_error"], index=out.index,
                           focused=self._obs.get("focused_element_bid"))

    def step(self, action: str) -> Observation:
        from tiny_eyes.polite import POLITE

        POLITE.wait(self._obs["url"], check_only=False)  # live hosts: one action per interval
        self._obs, _reward, _terminated, _truncated, _info = self.env.step(action)
        return self.observe()

    def refresh(self) -> Observation:
        """One read-only snapshot after a timeout. observe() alone reads cached state."""
        from playwright.sync_api import TimeoutError as NavigationTimeout

        page = self.env.page
        try:
            page.wait_for_url(lambda url: url != self._obs["url"], wait_until="commit", timeout=750)
        except NavigationTimeout:
            pass
        self._obs = self.env._get_obs()  # BrowserGym 0.14.3, without dispatching another action
        return self.observe()

    def screenshot_png(self) -> bytes:
        from tiny_eyes.v2_obs import som_png

        from tiny_eyes.v2_env_server import set_click_scale

        set_click_scale(self.env.page, self._obs["screenshot"].shape[1])  # click_xy: image px -> CSS px
        return som_png(self._obs["screenshot"], self.env.page,
                       self._obs.get("extra_element_properties"), getattr(self, "_shown", frozenset()))

    def view_jpeg(self, width: int = 480) -> bytes:
        """Small JPEG of the current page for the viewer only (never sent to the model)."""
        from PIL import Image

        image = Image.fromarray(self._obs["screenshot"]).convert("RGB")
        image.thumbnail((width, width * 4))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=70)
        return buf.getvalue()

    def probe(self) -> dict:
        """Post-hoc facts for the record. MiniWoB pages expose WOB_REWARD_GLOBAL when scored."""
        try:
            reward = self.env.page.evaluate(
                "typeof WOB_REWARD_GLOBAL !== 'undefined' ? WOB_REWARD_GLOBAL : null")
        except Exception:
            reward = None
        return {"url": self._obs["url"], "title": self._title(), "wob_reward": reward}

    def _title(self) -> str:
        try:
            return self.env.page.title()
        except Exception:
            return ""

    def close(self) -> None:
        self.env.close()


def ensure_playwright_alias(chromium_path: str, root: str | Path = "runs/v2-demo/pw-browsers") -> str:
    """Make BrowserGym's internal Chat browser launchable from a newer cached Chromium.

    BrowserEnv opens a second browser (the chat window) with Playwright's pinned revision and
    does not forward pw_chromium_kwargs. This creates the expected chromium-<rev>/chrome-mac/
    Chromium.app layout as symlinks to the given build and points PLAYWRIGHT_BROWSERS_PATH at it.
    """
    import json

    import playwright

    app = Path(chromium_path).resolve().parents[2]  # .../Google Chrome for Testing.app
    browsers = json.loads((Path(playwright.__file__).parent / "driver" / "package" /
                           "browsers.json").read_text())
    revision = next(b["revision"] for b in browsers["browsers"] if b["name"] == "chromium")
    base = Path(root).resolve() / f"chromium-{revision}"
    bundle = base / "chrome-mac" / "Chromium.app"
    (bundle / "Contents" / "MacOS").mkdir(parents=True, exist_ok=True)
    for link, target in [(bundle / "Contents" / "Frameworks", app / "Contents" / "Frameworks"),
                         (bundle / "Contents" / "MacOS" / "Chromium",
                          app / "Contents" / "MacOS" / app.stem)]:
        try:  # episodes for several models start at once and race to create the same links
            link.symlink_to(target)
        except FileExistsError:
            pass
    plist = bundle / "Contents" / "Info.plist"
    if not plist.exists():  # temp + rename: a concurrent caller never sees a half-written plist
        tmp = plist.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes((app / "Contents" / "Info.plist").read_bytes())
        os.replace(tmp, plist)
    for marker in ("INSTALLATION_COMPLETE", "DEPENDENCIES_VALIDATED"):
        (base / marker).touch()
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(root).resolve())
    return str(Path(root).resolve())
