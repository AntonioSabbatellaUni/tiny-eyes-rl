"""Environment transports for the v2 loop: local worker protocol, remote lease client, split guard.

The remote tests run the real env pool server (tiny_eyes.v2_env_server) with a fake browser.
"""
from __future__ import annotations

import asyncio
import base64
import sys

import pytest

from tiny_eyes.train import v2_env
from tiny_eyes.train.episode import EnvError
from v2_fakes import FakeBrowser, pool_server

# A stand-in worker speaking the same JSON-lines contract as miniwob_screen.py --browser-worker.
FAKE_WORKER = r'''
import json, sys
OBS = {"type": "observation", "goal": "g", "tree": "[12] button 'Submit'", "url": "u", "step": 0, "terminal": False}
for line in sys.stdin:
    cmd = json.loads(line)
    if "task" in cmd:
        print(json.dumps(OBS), flush=True)
    elif cmd["kind"] == "screenshot":
        print(json.dumps({"type": "screenshot", "png": "AAAA", "width": 1, "height": 1}), flush=True)
        print(json.dumps(OBS), flush=True)
    elif cmd["kind"] == "action":
        print(json.dumps({"type": "result", "reward": 1.0, "terminated": True}), flush=True)
    elif cmd["kind"] == "stop":
        print(json.dumps({"type": "result", "reward": 0.0, "truncated": True}), flush=True)
'''
TASK = "browsergym/miniwob.click-button"


def _run(coro):
    return asyncio.run(coro)


def test_guard_refuses_reserved_test_tasks():
    with pytest.raises(EnvError, match="reserved test-split"):
        v2_env.guard_task("browsergym/miniwob.click-tab")
    v2_env.guard_task(TASK)  # train split passes
    v2_env.guard_task("browsergym/miniwob.click-tab", "validation", v2_env.DEV_SEED0)  # dev panel
    for split, seed in (("train", v2_env.DEV_SEED0), ("validation", 200_000), ("validation", None)):
        with pytest.raises(EnvError, match="reserved test-split"):
            v2_env.guard_task("browsergym/miniwob.click-tab", split, seed)


def test_webshop_guard_refuses_generalization_and_test_splits():
    import json
    from pathlib import Path

    manifest = json.loads((Path(__file__).resolve().parents[1] / "manifests/v2_webshop_tasks.json").read_text())
    train = f"webshop/goal{manifest['train'][0]['task_id']}"
    validation = f"webshop/goal{manifest['validation'][0]['task_id']}"
    generalization = manifest["generalization_test"][0]["task_id"]
    v2_env.guard_task(train)
    v2_env.guard_task(validation, "validation")
    with pytest.raises(EnvError, match="generalization_test"):
        v2_env.guard_task(f"webshop/goal{generalization}", "generalization_test")
    with pytest.raises(EnvError, match="test-split"):
        v2_env.guard_task(train, "test")


def test_local_worker_reads_multi_line_responses(tmp_path, monkeypatch):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    monkeypatch.setenv("TINY_EYES_V2_WORKER_CMD", f"{sys.executable} {script}")
    monkeypatch.setattr(v2_env, "_local_sem", None)

    async def go():
        env = await v2_env.open_env()
        first = await env.reset(TASK, 42)
        shot = await env.request({"kind": "screenshot"})
        act = await env.request({"kind": "action", "action": "click('12')"})
        await env.close()
        await env.close()  # idempotent
        return first, shot, act, env.transport

    first, shot, act, transport = _run(go())
    assert [m["type"] for m in first] == ["observation"]
    assert [m["type"] for m in shot] == ["screenshot", "observation"]
    assert [m["type"] for m in act] == ["result"] and act[0]["reward"] == 1.0
    assert transport == "local"


def test_local_slots_are_bounded(tmp_path, monkeypatch):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    monkeypatch.setenv("TINY_EYES_V2_WORKER_CMD", f"{sys.executable} {script}")
    monkeypatch.setenv("TINY_EYES_V2_MAX_LOCAL_ENVS", "1")
    monkeypatch.setattr(v2_env, "_local_sem", None)

    async def go():
        first = await v2_env.open_env()
        waiter = asyncio.create_task(v2_env.open_env())
        await asyncio.sleep(0.2)
        blocked = not waiter.done()
        await first.close()  # frees the slot
        second = await asyncio.wait_for(waiter, timeout=20)
        await second.close()
        return blocked

    assert _run(go()) is True


def test_remote_episode_matches_the_loop_contract(monkeypatch):
    with pool_server(token="s3cret") as (url, browser, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            first = await env.reset(TASK, 7)
            act = await env.request({"kind": "action", "action": "click('12')"})
            await env.close()
            await env.close()  # idempotent
            return first, act, env.transport

        first, act, transport = _run(go())
    assert first[0]["type"] == "observation" and "[12] button" in first[0]["tree"]
    assert first[0]["goal"].startswith("Click Submit")
    assert [m["type"] for m in act] == ["result"] and act[0]["reward"] == 1.0
    assert act[0]["terminated"] is True
    assert transport == "remote"
    assert browser.slots == {}                 # released: the slot is back in the pool


def test_remote_waits_when_the_only_slot_is_busy():
    with pool_server(browser=FakeBrowser(n_slots=1)) as (url, _browser, pool):
        async def go():
            first = v2_env.RemoteEnv(url, token="s3cret")
            second = v2_env.RemoteEnv(url, token="s3cret")
            await first.open()
            waiter = asyncio.create_task(second.open())
            try:
                async with asyncio.timeout(3):
                    while not pool.counts["pool_exhausted"]:
                        await asyncio.sleep(0.01)
                assert not waiter.done()
                await first.close()
                await asyncio.wait_for(waiter, timeout=3)
                assert second.lease_id
            finally:
                await first.close()
                await second.close()

        _run(go())


def test_remote_webshop_episode_preserves_fractional_native_reward():
    import json
    from pathlib import Path

    index = json.loads((Path(__file__).resolve().parents[1] / "manifests/v2_webshop_tasks.json").read_text())["train"][0]["task_id"]
    task = f"webshop/goal{index}"
    with pool_server(token="s3cret") as (url, _, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            first = await env.reset(task, 7, "train")
            result = await env.request({"kind": "action", "action": "click('12')"})
            await env.close()
            return first, result

        first, result = _run(go())
    assert first[0]["goal"].startswith("Buy one product")
    assert result == [{"type": "result", "reward": 0.375, "terminated": True, "truncated": False}]


def test_remote_webshop_server_serves_validation_split_for_evaluation():
    import json
    from pathlib import Path

    index = json.loads((Path(__file__).resolve().parents[1] / "manifests/v2_webshop_tasks.json").read_text())["validation"][0]["task_id"]
    with pool_server(token="s3cret") as (url, _, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            first = await env.reset(f"webshop/goal{index}", 7, "validation")
            stopped = await env.request({"kind": "stop"})
            await env.close()
            return first, stopped

        first, stopped = _run(go())
    assert first[0]["goal"].startswith("Buy one product")
    assert stopped[0]["truncated"] is True


def test_remote_webshop_server_refuses_human_test_split_even_if_client_is_bypassed():
    with pool_server(token="s3cret") as (url, _, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            with pytest.raises(EnvError, match="HTTP 403"):
                await env._acall("POST", env._lease_path("reset"),
                                 {"request_id": "server-refusal-001", "task_id": "webshop/goal0",
                                  "seed": 7, "split": "test"})
            await env.close()

        _run(go())


def test_remote_action_error_keeps_the_episode_going():
    with pool_server(token="s3cret") as (url, _, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            await env.reset(TASK, 1)
            bad = await env.request({"kind": "action", "action": "click('99')"})
            good = await env.request({"kind": "action", "action": "click('12')"})
            await env.close()
            return bad, good

        bad, good = _run(go())
    assert [m["type"] for m in bad] == ["action_error", "observation"]
    assert good[-1]["type"] == "result" and good[-1]["reward"] == 1.0


def test_remote_screenshot_returns_png_and_the_current_observation():
    with pool_server(token="s3cret") as (url, _, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            await env.reset(TASK, 1)
            shot = await env.request({"kind": "screenshot"})
            await env.close()
            return shot

        shot = _run(go())
    assert [m["type"] for m in shot] == ["screenshot", "observation"]
    raw = base64.b64decode(shot[0]["png"], validate=True)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and (shot[0]["width"], shot[0]["height"]) == (8, 8)


def test_remote_step_budget_ends_with_one_terminal_result():
    with pool_server(token="s3cret", max_steps=1) as (url, _, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            await env.reset(TASK, 1)
            out = await env.request({"kind": "action", "action": "click('99')"})
            await env.close()
            return out

        out = _run(go())
    assert out[-1]["type"] == "result" and out[-1]["truncated"] is True


def test_remote_infra_error_is_never_a_zero_reward():
    browser = FakeBrowser()
    browser.fail.add("act")
    with pool_server(token="s3cret", browser=browser) as (url, _, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            await env.reset(TASK, 1)
            with pytest.raises(EnvError, match="HTTP 503"):
                await env.request({"kind": "action", "action": "click('12')"})
            await env.close()

        _run(go())


def test_remote_wrong_token_is_refused():
    with pool_server(token="s3cret") as (url, _, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="wrong")
            with pytest.raises(EnvError, match="HTTP 401"):
                await env.open()

        _run(go())


def test_remote_stop_and_done_release_the_lease_with_native_reward():
    with pool_server(token="s3cret") as (url, browser, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            await env.reset(TASK, 1)
            stopped = await env.request({"kind": "stop"})
            await env.close()
            return stopped

        stopped = _run(go())
    assert stopped == [{"type": "result", "reward": 0.0, "terminated": False, "truncated": True}]
    assert browser.slots == {}


def test_open_env_selects_remote_from_the_flag(monkeypatch):
    with pool_server(token="s3cret") as (url, _, _):
        monkeypatch.setenv("TINY_EYES_V2_ENV_URL", url)
        monkeypatch.setenv("TINY_EYES_V2_ENV_TOKEN", "s3cret")

        async def go():
            env = await v2_env.open_env()
            await env.reset(TASK, 3)
            await env.close()
            return env

        env = _run(go())
    assert isinstance(env, v2_env.RemoteEnv) and env.transport == "remote"


def test_remote_refuses_reserved_test_task_before_any_request():
    with pool_server(token="s3cret") as (url, browser, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            with pytest.raises(EnvError, match="reserved test-split"):
                await env.reset("browsergym/miniwob.click-tab", 1)
            await env.close()

        _run(go())
    assert browser.slots == {}


def test_remote_infra_error_is_typed_for_episode_restart():
    browser = FakeBrowser()
    browser.fail.add("act")
    with pool_server(token="s3cret", browser=browser) as (url, _, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            await env.reset(TASK, 1)
            with pytest.raises(v2_env.EnvInfraError):
                await env.request({"kind": "action", "action": "click('12')"})
            await env.close()

        _run(go())


def test_remote_release_is_idempotent_after_a_lost_reply():
    with pool_server(token="s3cret") as (url, browser, _):
        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            await env.reset(TASK, 1)
            path = env._lease_path("release")
            await env._acall("POST", path, {})                  # the pool released the slot...
            out, _ = await env._acall("POST", path, {})         # ...the reply was lost, the client resends
            return out

        out = _run(go())
    assert out["released"] is True and browser.slots == {}


def test_remote_transport_failure_resends_the_same_request(monkeypatch):
    with pool_server(token="s3cret") as (url, _, pool):
        sent = []
        real_call = v2_env.RemoteEnv._call

        def flaky(self, method, path, body=None, raw=False):
            sent.append(dict(body or {}))
            if len(sent) == 1:
                raise v2_env._TransportError("timeout")
            return real_call(self, method, path, body, raw)

        monkeypatch.setattr(v2_env.RemoteEnv, "_call", flaky)
        monkeypatch.setattr(v2_env, "TRANSPORT_RETRIES", 1)

        async def go():
            env = v2_env.RemoteEnv(url, token="s3cret")
            await env.open()
            await env.close()

        _run(go())
    assert len(sent) >= 2 and sent[0]["request_id"] == sent[1]["request_id"]
