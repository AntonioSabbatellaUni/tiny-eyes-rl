"""miniwob_screen.py --env-url: the remote shim speaks the local worker's JSON-lines contract.

The shim runs against the real env pool server (tiny_eyes.v2_env_server) with a fake browser,
so the screen loop sees the same message types it sees from the local Docker worker.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from v2_fakes import pool_server

TASK = "browsergym/miniwob.click-button"
SCREEN = Path(__file__).resolve().parents[1] / "scripts" / "v2" / "miniwob_screen.py"


@pytest.fixture(scope="module")
def screen():
    spec = importlib.util.spec_from_file_location("miniwob_screen_under_test", SCREEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _send(worker, payload):
    worker.stdin.write(json.dumps(payload) + "\n")
    worker.stdin.flush()


def _read(worker):
    return json.loads(worker.stdout.readline())


def test_remote_worker_episode_matches_the_local_protocol(screen):
    with pool_server(token="s3cret") as (url, browser, _):
        worker = screen._RemoteWorker(url, token="s3cret")
        _send(worker, {"task": TASK, "seed": 7})
        first = _read(worker)
        _send(worker, {"kind": "action", "action": "click('12')"})
        result = _read(worker)
        worker.close()
        worker.close()  # idempotent
    assert first["type"] == "observation" and "[12] button" in first["tree"]
    assert first["goal"].startswith("Click Submit")
    assert result["type"] == "result" and result["reward"] == 1.0 and result["terminated"] is True
    assert browser.slots == {}  # the lease was released: the slot is back in the pool


def test_remote_worker_invalid_bid_is_an_action_error_and_the_episode_continues(screen):
    with pool_server(token="s3cret") as (url, _browser, _):
        worker = screen._RemoteWorker(url, token="s3cret")
        _send(worker, {"task": TASK, "seed": 7})
        _read(worker)
        _send(worker, {"kind": "action", "action": "click('99')"})  # not in the tree
        err = _read(worker)
        obs = _read(worker)
        _send(worker, {"kind": "action", "action": "click('12')"})
        result = _read(worker)
        worker.close()
    assert err == {"type": "action_error", "error": "unsafe_or_invalid"}
    assert obs["type"] == "observation" and "[12] button" in obs["tree"]
    assert result["type"] == "result" and result["reward"] == 1.0


def test_remote_worker_caps_screenshots_at_four_per_episode(screen):
    with pool_server(token="s3cret") as (url, _browser, _):
        worker = screen._RemoteWorker(url, token="s3cret")
        _send(worker, {"task": TASK, "seed": 7})
        _read(worker)
        shots = []
        for _ in range(5):  # each request answers with [screenshot-or-error, observation]
            _send(worker, {"kind": "screenshot"})
            shots.append(_read(worker))
            assert _read(worker)["type"] == "observation"
        worker.close()
    assert [("png" in s) for s in shots] == [True, True, True, True, False]
    assert shots[-1]["error"] == "limit"


def test_remote_worker_refuses_reserved_test_task_without_a_lease(screen):
    with pool_server(token="s3cret") as (url, browser, _):
        worker = screen._RemoteWorker(url, token="s3cret")
        _send(worker, {"task": "browsergym/miniwob.click-tab", "seed": 1})
        out = _read(worker)
        worker.close()
    assert out["type"] == "result" and "reserved test-split" in out["error"]
    assert browser.slots == {}


def test_remote_worker_wrong_token_ends_the_episode_with_an_error(screen):
    with pool_server(token="s3cret") as (url, _browser, _):
        worker = screen._RemoteWorker(url, token="wrong")
        _send(worker, {"task": TASK, "seed": 7})
        out = _read(worker)
        worker.close()
    assert out["type"] == "result" and "error" in out


def test_screen_aborts_after_eight_transport_errors(screen, monkeypatch, tmp_path):
    async def fail_to_open(self):
        raise screen._TransportError("connection refused")

    def unexpected_generation(*args, **kwargs):
        pytest.fail("an unreachable env must never reach generation")

    monkeypatch.setattr(screen.RemoteEnv, "open", fail_to_open)
    monkeypatch.setattr(screen, "INFRA_WAIT_S", 0)  # no episode restarts: the abort counter alone
    monkeypatch.setattr(screen, "_http_generator", lambda *args: (unexpected_generation, "stub"))
    output = tmp_path / "screen.jsonl"
    with pytest.raises(SystemExit, match="8 consecutive env-pool transport errors"):
        screen._run(None, str(output), 20, [7], 1, 1, [TASK], env_url="http://localhost",
                    model_url="http://localhost")
    assert len(output.read_text().splitlines()) == 8


def test_context_overflow_ends_only_that_episode(screen, monkeypatch, tmp_path):
    from tiny_eyes.v2_model_client import ModelServerError

    calls = []

    def generate(messages, seed=None):
        calls.append(seed)
        if len(calls) == 1:  # the first episode's prompt is too long for the server
            raise ModelServerError(400, "Input length (9000) exceeds model's maximum context length (8192)")
        return "done()", 3, 0, False

    monkeypatch.setattr(screen, "_http_generator", lambda *args: (generate, "stub"))
    output = tmp_path / "screen.jsonl"
    with pool_server() as (url, _browser, _pool):
        monkeypatch.setenv("TINY_EYES_V2_ENV_TOKEN", "s3cret")
        screen._run(None, str(output), 2, [7], 3, 8, [TASK], env_url=url, model_url="http://localhost")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["result"] == {"type": "result", "reward": 0.0, "terminated": False,
                                 "truncated": True, "context_overflow": True}
    assert not rows[1]["result"].get("context_overflow")


def test_other_model_server_errors_still_raise(screen, monkeypatch, tmp_path):
    from tiny_eyes.v2_model_client import ModelServerError

    def generate(messages, seed=None):
        raise ModelServerError(400, "bad request")

    monkeypatch.setattr(screen, "_http_generator", lambda *args: (generate, "stub"))
    with pool_server() as (url, _browser, _pool):
        monkeypatch.setenv("TINY_EYES_V2_ENV_TOKEN", "s3cret")
        with pytest.raises(ModelServerError):
            screen._run(None, str(tmp_path / "s.jsonl"), 1, [7], 3, 8, [TASK], env_url=url,
                        model_url="http://localhost")
