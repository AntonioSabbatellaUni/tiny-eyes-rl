"""Later actions of one reply resolve ids on the obs the model saw (2026-11-23 bug)."""
from PIL import Image

from tiny_eyes.env import Obs, TinyEyesEnv
from tiny_eyes.observation import Element


POS = {"Name": (50, 40), "Submit": (90, 150), "Anna": (60, 40)}


def _els(*names):
    return [Element(i, "text", n, *POS[n], (0, 0, 1, 1)) for i, n in enumerate(names, 1)]


class FakeGym:
    def __init__(self):
        self.calls = []

    def step(self, bg):
        self.calls.append(bg)
        return {}, 0.0, False, False, {}


def _env():
    env = object.__new__(TinyEyesEnv)
    env.max_steps, env._steps, env._env = 10, 0, FakeGym()
    shot = Image.new("RGB", (10, 10))
    env._obs = Obs("g", _els("Name", "Submit"), shot)
    # after typing, Mirage re-ranks: the typed text takes id 1, Submit moves to id 3
    env._perceive = lambda raw: Obs("g", _els("Anna", "Name", "Submit"), shot)
    return env


def test_same_reply_uses_ids_the_model_saw():
    env = _env()
    env.step('fill(1, "Anna")')
    env.step("click(2)", same_reply=True)
    assert env._env.calls[-1] == "mouse_click(90, 150)"  # Submit, as the model saw it


def test_new_reply_uses_current_obs():
    env = _env()
    env.step('fill(1, "Anna")')
    env.step("click(2)")  # old behaviour / new turn: id 2 is now "Name" (the bug, if same reply)
    assert env._env.calls[-1] == "mouse_click(50, 40)"
    env.step("click(3)")
    assert env._env.calls[-1] == "mouse_click(90, 150)"
