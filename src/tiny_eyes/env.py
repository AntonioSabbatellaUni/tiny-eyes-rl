"""Gym-style env: BrowserGym task + Mirage perception + coordinate-only actions.

Needs the `env` container (Chromium, BrowserGym, Mirage); unit tests don't import this.
"""
import os
import time
from dataclasses import dataclass, field

from PIL import Image

from tiny_eyes.actions import ActionError, to_browsergym, zoom_args
from tiny_eyes.observation import Element, elements, render, zoom_box


@dataclass
class Obs:
    goal: str
    elements: list[Element]
    screenshot: Image.Image  # lossless, original page resolution
    mirage_s: float = 0.0
    zoom: tuple[int, int, int, int] | None = None  # crop box when this obs is a zoomed view

    @property
    def text(self) -> str:
        head = f"(zoomed view of page region {self.zoom})\n" if self.zoom else ""
        return head + render(self.elements)


@dataclass
class StepResult:
    obs: Obs
    reward: float
    done: bool
    error: str | None = None
    info: dict = field(default_factory=dict)


class TinyEyesEnv:
    def __init__(self, task: str, scale: int = 3, max_steps: int = 10):
        import browsergym.miniwob  # noqa: F401  (registers tasks)
        import cactus
        import gymnasium as gym
        from browsergym.core.action.highlevel import HighLevelActionSet

        cactus.set_threads(int(os.environ.get("MIRAGE_THREADS", "0")))
        self._mirage = cactus.Mirage()
        actions = HighLevelActionSet(subsets=["coord"], strict=False, multiaction=True)  # fill() = click + clear + type
        self._env = gym.make(f"browsergym/{task}", action_mapping=actions.to_python_code)
        self.task, self.scale, self.max_steps = task, scale, max_steps
        self._obs: Obs | None = None
        self._steps = 0

    def _perceive(self, raw: dict) -> Obs:
        shot = Image.fromarray(raw["screenshot"])
        return self._analyse(raw["goal"], shot, (0, 0, *shot.size))

    def _analyse(self, goal: str, shot: Image.Image, box: tuple[int, int, int, int]) -> Obs:
        """Run Mirage on `box` of the page (upscaled to scale x page size)."""
        x1, y1, x2, y2 = box
        w, h = shot.size
        crop = shot.crop(box).resize((w * self.scale, h * self.scale), Image.LANCZOS)
        t = time.time()
        out = self._mirage.describe(crop)
        zoomed = box != (0, 0, w, h)
        return Obs(goal, elements(out, x2 - x1, y2 - y1, offset=(x1, y1)), shot,
                   time.time() - t, box if zoomed else None)

    def reset(self, seed: int) -> Obs:
        raw, _ = self._env.reset(seed=seed)
        self._steps = 0
        self._obs = self._perceive(raw)
        return self._obs

    def step(self, action: str, same_reply: bool = False) -> StepResult:
        """same_reply=True: ids refer to the obs the model saw before this reply's earlier
        actions (see fastenv.Slot.step)."""
        self._steps += 1
        out_of_steps = self._steps >= self.max_steps
        if not (same_reply and getattr(self, "_ref", None) is not None):
            self._ref = self._obs.elements
        try:
            z = zoom_args(action)
            if z is not None:  # perception-only: page untouched, costs a step
                x, y, pct = z
                shot = self._obs.screenshot
                self._obs = self._analyse(self._obs.goal, shot, zoom_box(x, y, pct, *shot.size))
                return StepResult(self._obs, 0.0, out_of_steps)
            bg_action = to_browsergym(action, self._ref)
        except ActionError as e:  # invalid action: wasted step, same observation
            return StepResult(self._obs, 0.0, out_of_steps, error=str(e))
        if bg_action is None:  # done()
            return StepResult(self._obs, 0.0, True)
        raw, reward, term, trunc, info = self._env.step(bg_action)
        self._obs = self._perceive(raw)
        return StepResult(self._obs, float(reward), bool(term or trunc or out_of_steps),
                          error=raw.get("last_action_error") or None)

    def close(self):
        self._env.close()
