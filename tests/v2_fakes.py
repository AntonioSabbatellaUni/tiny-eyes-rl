"""Shared fakes for the v2 loop/env tests: a fake browser behind the real env pool server."""
from __future__ import annotations

import contextlib
import io
import threading

from PIL import Image

from tiny_eyes import v2_env_server as S

TASK = "miniwob.click-button"
BIDS = ("12", "13")


def png_bytes(size=(8, 8)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


def obs(task: str, seed: int) -> dict:
    tree = "RootWebArea\n" + "\n".join(f"\t[{b}] button 'B{b}'" for b in BIDS)
    return {"goal": f"Click Submit ({task} {seed})", "url": "http://t.test", "axtree": tree,
            "bids": list(BIDS), "focused_bid": None}


class FakeBrowser:
    """Same method names as the pool's BrowserWorker. Any valid action solves the task (reward 1)."""

    def __init__(self, n_slots: int = 2):
        self.index, self.n, self.alive = 0, n_slots, True
        self.slots: dict = {}
        self.fail: set[str] = set()

    def call(self, fn, *args):
        return fn(*args)

    def _check(self, op: str) -> None:
        if op in self.fail:
            raise RuntimeError(f"browser {op} crashed: Target closed")

    def reset_slot(self, k, task_id, seed):
        self._check("reset")
        if task_id.startswith("webshop/"):
            return self.reset_webshop_slot(k, int(task_id.split("/", 1)[1]), seed)
        self.slots[k] = {"task": task_id, "seed": seed, "clicks": 0}
        return obs(task_id, seed)

    def reset_webshop_slot(self, k, index, seed):
        self.slots[k] = {"task": f"webshop/{index}", "seed": seed, "clicks": 0, "reward": 0.0}
        return {"goal": "Buy one product that matches this instruction: test goal", "url": "http://w.test",
                "axtree": "RootWebArea\n\t[12] button 'Buy Now'", "bids": ["12"]}

    def observe_slot(self, k):
        self._check("observe")
        s = self.slots[k]
        if s["task"].startswith("webshop/"):
            return {"goal": "Buy one product that matches this instruction: test goal", "url": "http://w.test",
                    "axtree": "RootWebArea\n\t[12] button 'Buy Now'", "bids": ["12"]}
        return obs(s["task"], s["seed"])

    def act_slot(self, k, code):
        self._check("act")
        self.slots[k]["clicks"] += 1
        return None

    def act_webshop_slot(self, k, action):
        self._check("act")
        self.slots[k]["clicks"] += 1
        self.slots[k]["reward"] = 0.375
        return None

    def validate_slot(self, k):
        if self.slots[k]["task"].startswith("webshop/"):
            return self.slots[k]["reward"], self.slots[k]["clicks"] > 0
        solved = self.slots[k]["clicks"] >= 1
        return (1.0 if solved else 0.0), solved

    def screenshot_slot(self, k, props=None, shown=frozenset()):
        self._check("screenshot")
        return png_bytes()

    def release_slot(self, k):
        self.slots.pop(k, None)


@contextlib.contextmanager
def pool_server(token: str = "s3cret", max_steps: int = 20, browser: FakeBrowser | None = None):
    """Run the real env pool HTTP server (tiny_eyes.v2_env_server) on 127.0.0.1."""
    browser = browser or FakeBrowser()
    pool = S.Pool([browser], tasks={TASK: object}, ttl_s=300.0, max_steps=max_steps, settle_s=0.0)
    httpd = S.serve("127.0.0.1", 0, pool, token=token)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", browser, pool
    finally:
        httpd.shutdown()
        httpd.server_close()
