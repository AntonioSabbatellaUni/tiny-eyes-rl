"""BrowserGym free-URL session: native OpenEndedTask + BrowserEnv with bid-based actions.

The observation is BrowserGym's own flattened AXTree; actions go through the native
HighLevelActionSet restricted to the ``bid`` subset, exactly as in the v2 training screen.
Display thumbnails use the current page pixels separately from model screenshots.
"""
from __future__ import annotations

import glob
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Observation:
    url: str
    title: str
    tree: str  # the token-budgeted tree the model sees (tiny_eyes.v2_obs)
    error: str
    index: Any = None  # ObsIndex: full texts for read_element / find_text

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


def _display_jpeg(image) -> bytes:
    image.thumbnail((640, 640))
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=70)
    return buf.getvalue()


class _BrowserGymScreenshots:
    def display_screenshot(self) -> bytes:
        from PIL import Image

        return _display_jpeg(Image.fromarray(self._obs["screenshot"]))

    def screenshot_png(self) -> bytes:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(self._obs["screenshot"]).save(buf, format="PNG")
        return buf.getvalue()


class BrowserSession(_BrowserGymScreenshots):
    """Owns one Playwright browser through BrowserGym. Use from a single thread."""

    def __init__(self, start_url: str, goal: str, *, seed: int = 0, chromium_path: str | None = None,
                 headless: bool = True, viewport: dict | None = None):
        from browsergym.core.action.highlevel import HighLevelActionSet
        from browsergym.core.env import BrowserEnv
        from browsergym.core.task import OpenEndedTask

        self.actions = HighLevelActionSet(subsets=["bid"], strict=True, multiaction=False)
        if chromium_path:
            ensure_playwright_alias(chromium_path)
        pw_kwargs = {"executable_path": chromium_path} if chromium_path else {}
        self.env = BrowserEnv(task_entrypoint=OpenEndedTask,
                              task_kwargs={"start_url": start_url, "goal": goal},
                              headless=headless, viewport=viewport,
                              pw_chromium_kwargs=pw_kwargs,
                              action_mapping=self.actions.to_python_code)
        self._obs, _ = self.env.reset(seed=seed)

    def observe(self) -> Observation:
        from tiny_eyes.v2_obs import compress_browsergym_obs

        out = compress_browsergym_obs(self._obs)
        return Observation(url=self._obs["url"], title=self._title(), tree=out.text,
                           error=self._obs["last_action_error"], index=out.index)

    def step(self, action: str) -> Observation:
        self._obs, _reward, _terminated, _truncated, _info = self.env.step(action)
        return self.observe()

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


class MiniWoBSession(_BrowserGymScreenshots):
    """Seeded local MiniWoB task with the same observation/action surface."""

    def __init__(self, task: str, seed: int, *, chromium_path: str | None = None):
        import browsergym.miniwob  # noqa: F401 -- registers task IDs
        import gymnasium as gym
        from browsergym.core.action.highlevel import HighLevelActionSet

        if chromium_path:
            ensure_playwright_alias(chromium_path)
        actions = HighLevelActionSet(subsets=["bid"], strict=True, multiaction=False)
        self.env = gym.make(task, action_mapping=actions.to_python_code)
        self._obs, _ = self.env.reset(seed=seed)
        self.goal = self._obs["goal"]
        self.reward = 0.0
        self.done = False
        self.terminal_outcome = "task complete"

    def observe(self) -> Observation:
        from tiny_eyes.v2_obs import compress_browsergym_obs

        out = compress_browsergym_obs(self._obs)
        return Observation(url=self._obs.get("url", ""), title=self._obs.get("title", ""),
                           tree=out.text, error=self._obs.get("last_action_error", ""),
                           index=out.index)

    def step(self, action: str) -> Observation:
        self._obs, reward, terminated, truncated, _ = self.env.step(action)
        self.reward = float(reward)
        self.done = bool(terminated or truncated)
        self.terminal_outcome = "task complete" if terminated else "step limit"
        return self.observe()

    def probe(self) -> dict:
        obs = self.observe()
        return {"url": obs.url, "title": obs.title, "wob_reward": self.reward}

    def close(self) -> None:
        self.env.close()


class RemoteWebShopSession:
    """Text-only WebShop task through the configured v2 environment pool."""

    def __init__(self, task: str, seed: int):
        import asyncio
        import os
        from tiny_eyes.train.v2_env import RemoteEnv
        from tiny_eyes.v2_obs import ObsIndex, parse_lines

        self._asyncio, self._ObsIndex, self._parse_lines = asyncio, ObsIndex, parse_lines
        self.env = RemoteEnv(os.environ.get("TINY_EYES_V2_ENV_URL", ""),
                             token=os.environ.get("TINY_EYES_V2_ENV_TOKEN") or None)
        if not self.env.base:
            raise ValueError("WebShop comparison requires TINY_EYES_V2_ENV_URL")
        old = os.environ.get("TINY_EYES_V2_EVAL_ONLY")
        os.environ["TINY_EYES_V2_EVAL_ONLY"] = "1"
        try:
            messages = asyncio.run(self.env.reset(task, seed, split="test"))
        finally:
            if old is None: os.environ.pop("TINY_EYES_V2_EVAL_ONLY", None)
            else: os.environ["TINY_EYES_V2_EVAL_ONLY"] = old
        self._message = next(m for m in messages if m["type"] == "observation")
        self.goal = self._message.get("goal", "")

    def observe(self) -> Observation:
        tree = self._message.get("tree", "")
        return Observation(url=self._message.get("url", ""), title="WebShop",
                           tree=tree, error="",
                           index=self._ObsIndex(self._parse_lines(tree)))

    def step(self, action: str) -> Observation:
        messages = self._asyncio.run(self.env.request({"kind": "action", "action": action}))
        self._message = next((m for m in messages if m["type"] == "observation"), self._message)
        error = next((m.get("error") for m in messages if m["type"] == "action_error"), None)
        obs = self.observe()
        return Observation(obs.url, obs.title, obs.tree, error or "", obs.index)

    def screenshot_png(self) -> bytes:
        raise ValueError("WebShop tasks do not provide screenshots")

    def probe(self) -> dict:
        obs = self.observe()
        return {"url": obs.url, "title": obs.title, "wob_reward": self.env.reward}

    def close(self) -> None:
        self._asyncio.run(self.env.close())


class RemoteMiniWoBSession(RemoteWebShopSession):
    """Seeded MiniWoB task through the v2 env pool, including real screenshots."""

    def observe(self) -> Observation:
        obs = super().observe()
        return Observation(obs.url, "MiniWoB", obs.tree, obs.error, obs.index)

    def _read_screenshot(self):
        import base64

        messages = self._asyncio.run(self.env.request({"kind": "screenshot"}))
        shot = next(m for m in messages if m["type"] == "screenshot")
        return base64.b64decode(shot["png"]), messages

    def screenshot_png(self) -> bytes:
        png, messages = self._read_screenshot()
        self._message = next((m for m in messages if m["type"] == "observation"), self._message)
        return png

    def display_screenshot(self) -> bytes:
        from PIL import Image

        png, _ = self._read_screenshot()
        with Image.open(io.BytesIO(png)) as image:
            return _display_jpeg(image)

    def step(self, action: str) -> Observation:
        obs = super().step(action)
        self.done = self.env.over
        self.terminal_outcome = "task complete" if self.env.terminated else "step limit"
        return obs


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
        if not link.exists() and not link.is_symlink():
            link.symlink_to(target)
    if not (bundle / "Contents" / "Info.plist").exists():
        (bundle / "Contents" / "Info.plist").write_bytes((app / "Contents" / "Info.plist").read_bytes())
    for marker in ("INSTALLATION_COMPLETE", "DEPENDENCIES_VALIDATED"):
        (base / marker).touch()
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(root).resolve())
    return str(Path(root).resolve())
