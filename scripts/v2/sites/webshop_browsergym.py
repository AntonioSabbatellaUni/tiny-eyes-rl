"""BrowserGym/Playwright task adapter for an official WebShop Small web server."""
from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path

import gymnasium as gym
from browsergym.core.registration import register_task
from browsergym.core.task import AbstractBrowserTask
from browsergym.core.action.highlevel import HighLevelActionSet


class WebShopSmallTask(AbstractBrowserTask):
    def __init__(self, seed: int, base_url: str, native_index: int,
                 expected_goal: str, session_id: str):
        super().__init__(seed)
        self.base_url = base_url.rstrip("/")
        self.native_index = int(native_index)
        self.expected_goal = expected_goal
        self.session_id = session_id
        self.viewport = {"width": 1280, "height": 720}
        self.slow_mo = 0
        self.timeout = 15000
        self._finished = False

    def setup(self, page):
        url = f"{self.base_url}/fixed_tey_{self.session_id}_{self.native_index}"
        page.goto(url, wait_until="domcontentloaded")
        observed_goal = page.locator("#instruction-text h4").inner_text().strip()
        if observed_goal != self.expected_goal:
            raise RuntimeError(
                "Native WebShop task index mismatch: the live server selected a different goal. "
                "Rebuild splits.json from this server's pinned data/runtime."
            )
        return observed_goal, {
            "benchmark": "webshop-small",
            "native_index": self.native_index,
            "session_id": self.session_id,
        }

    def validate(self, page, chat_messages):
        reward_node = page.locator("#reward pre")
        if reward_node.count() == 0:
            return 0.0, False, "", {}
        reward = float(reward_node.inner_text().strip())
        self._finished = True
        return reward, True, "", {
            "native_verifier": "WebShop get_reward, rendered by official done route",
            "session_id": self.session_id,
            "native_index": self.native_index,
        }

    def teardown(self):
        # WebShop user sessions are isolated by generated session_id. Never reset a shared site.
        pass


def run_group8(manifest_path: Path, base_url: str) -> dict:
    data = json.loads(manifest_path.read_text())
    task = next(row for row in data["tasks"] if row["split"] == "train")
    register_task(
        "webshop.small.fixed",
        WebShopSmallTask,
        default_task_kwargs={
            "base_url": base_url,
            "native_index": task["native_index"],
            "expected_goal": task["goal"],
        },
        nondeterministic=True,
    )
    action_mapping = HighLevelActionSet(subsets=["bid", "keyboard"], strict=True,
                                        multiaction=False).to_python_code
    envs = []
    workers = []
    run_id = uuid.uuid4().hex[:12]
    try:
        for worker in range(8):
            session_id = f"{run_id}-worker-{worker}"
            env = gym.make(
                "browsergym/webshop.small.fixed",
                task_kwargs={"session_id": session_id},
                action_mapping=action_mapping,
                headless=True,
                pre_observation_delay=0.0,
            )
            obs, info = env.reset(seed=233 + worker)
            envs.append(env)
            workers.append({
                "worker": worker,
                "session_id": session_id,
                "goal": obs["goal"],
                "url": obs["url"],
                "native_index": task["native_index"],
                "context_id": id(env.unwrapped.context),
                "task_info": info.get("task_info", {}),
            })
        assert all(row["goal"] == task["goal"] for row in workers)
        assert len({row["session_id"] for row in workers}) == 8
        assert len({row["context_id"] for row in workers}) == 8

        # Exercise the actual site from separate BrowserGym pages. BrowserGym uses a fresh
        # BrowserContext for each env; each search must remain in its own session URL.
        for worker, env in enumerate(envs):
            page = env.unwrapped.page
            search = page.locator("#search_input")
            search.fill(f"isolated worker {worker}")
            search.press("Enter")
            page.wait_for_load_state("domcontentloaded")
            if f"{run_id}-worker-{worker}" not in page.url:
                raise AssertionError(f"worker {worker} navigated into another session")
        return {
            "requested_workers": 8,
            "completed_workers": len(workers),
            "same_goal_key": task["task_key"],
            "same_native_goal_index": task["native_index"],
            "distinct_browser_contexts": len({row["context_id"] for row in workers}),
            "distinct_session_ids": len({row["session_id"] for row in workers}),
            "isolation": "PASS: eight live BrowserGym contexts navigated the same native task independently",
            "workers": workers,
        }
    finally:
        for env in envs:
            env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-url", default=os.environ.get("WEBSHOP_URL", "http://webshop-small:3000"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_group8(args.manifest, args.base_url)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
