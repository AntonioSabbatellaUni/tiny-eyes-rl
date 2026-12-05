"""Eval clients restart an episode lost to an env/tunnel outage (fresh lease/session, same task+seed)
for up to TINY_EYES_EVAL_INFRA_WAIT_S; a longer outage is recorded as an infra error, never as an agent
failure, and the summary is then incomplete. Time is faked: sleep advances a clock, no real waiting."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tiny_eyes.v2_mini_eval import summarize

ROOT = Path(__file__).resolve().parents[1]

_CLOCK = """
import time
_off = [0.0]; _real = time.monotonic
time.monotonic = lambda: _real() + _off[0]
time.sleep = lambda s: _off.__setitem__(0, _off[0] + s)
T0 = time.monotonic()
down = lambda: time.monotonic() - T0 < {outage}
"""

_MINIWOB = _CLOCK + """
import importlib.util, sys
sys.path.insert(0, {tests!r})
from v2_fakes import pool_server
from tiny_eyes.train.v2_env import _TransportError
spec = importlib.util.spec_from_file_location("screen", {script!r})
screen = importlib.util.module_from_spec(spec); spec.loader.exec_module(screen)
screen._http_generator = lambda *a, **k: ((lambda messages, seed=None: ("click('12')", 1, 0, False)), "stub")
state = {{"until": None}}  # second=True: up after the first outage, then drop mid-episode for 70 s
class FlakyEnv(screen.RemoteEnv):
    async def open(self):
        if down() or (state["until"] and time.monotonic() < state["until"]):
            raise _TransportError("tunnel down")
        return await super().open()
    async def request(self, req):
        if {second} and state["until"] is None:
            state["until"] = time.monotonic() + 70
            raise _TransportError("tunnel down again")
        return await super().request(req)
screen.RemoteEnv = FlakyEnv
with pool_server(token="t") as (url, _b, _p):
    import os; os.environ["TINY_EYES_V2_ENV_TOKEN"] = "t"
    screen._run(None, {out!r}, 1, [7], 4, 8, ["browsergym/miniwob.click-button"], env_url=url,
                screenshot_policy="on_demand", model_url="http://model")
"""

_WEBSHOP = _CLOCK + """
import sys
sys.argv = ["ws", "--model-url", "http://model", "--base", "http://ws", "--split", "test", "--indices", "3",
            "--samples", "1", "--out", {out!r}]
import importlib.util
spec = importlib.util.spec_from_file_location("ws", {script!r})
ws = importlib.util.module_from_spec(spec); spec.loader.exec_module(ws)
import tiny_eyes.v2_model_client as mc
mc.api_key_from_env = lambda: None
mc.ModelClient = lambda *a, **k: type("C", (), {{}})()
mc.RemoteSampler = lambda *a, **k: (lambda messages, seed: ("click('5')", 1, 1))
clicked, state = [], {{"until": None}}
def http(method, url, data=None):
    if down() or (state["until"] and time.monotonic() < state["until"]):
        raise OSError("tunnel down")
    if {second} and state["until"] is None and method == "GET" and url != "http://ws/x":
        if "got" in state:  # second call: the episode is past its start
            state["until"] = time.monotonic() + 70
            raise OSError("tunnel down again")
        state["got"] = 1
    return ("bought" if clicked else "page", url, None)
ws.http = http
ws.instruction_of = lambda page: "a red shirt"
ws.render_webshop = lambda page, url: ("[5] button 'Buy Now'", {{"5": None}})
ws.webshop_request = lambda action, elements: clicked.append(action) or {{"method": "GET", "target": "/x", "search": None}}
ws.reward_of = lambda page: 1.0 if page == "bought" else None
{extra}
ws.main()
"""


def _run(tmp_path, template, script, outage, extra="", second=False):
    out = tmp_path / "out.jsonl"
    code = template.format(tests=str(ROOT / "tests"), script=str(ROOT / script), out=str(out), outage=outage,
                           extra=extra, second=second)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "TINY_EYES_ACTION_FORMAT": "text",
           "TINY_EYES_EVAL_INFRA_WAIT_S": "90"}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_miniwob_short_outage_is_retried_and_scored(tmp_path):
    (row,) = _run(tmp_path, _MINIWOB, "scripts/v2/miniwob_screen.py", outage=40)
    assert not row.get("infra_error") and row["result"]["reward"] == 1.0
    s = summarize([row], [], expected=(1, 0))
    assert s["miniwob_successes"] == 1 and s["complete"] is True


def test_miniwob_long_outage_is_an_infra_error_not_a_failure(tmp_path):
    (row,) = _run(tmp_path, _MINIWOB, "scripts/v2/miniwob_screen.py", outage=1000)
    assert row["infra_error"] is True
    s = summarize([row], [], expected=(1, 0))
    assert s["miniwob"] == {"expected": 1, "scored": 0, "infra_errors": 1, "missing": 0, "duplicates": 0}
    assert s["miniwob_episodes"] == 0 and s["complete"] is False


def test_webshop_short_outage_is_retried_and_scored(tmp_path):
    (row,) = _run(tmp_path, _WEBSHOP, "scripts/v2/webshop_rollouts.py", outage=40)
    assert row["reward"] == 1.0 and "infra_error" not in row


def test_webshop_exception_is_recorded_as_infra_error_not_dropped(tmp_path):
    (row,) = _run(tmp_path, _WEBSHOP, "scripts/v2/webshop_rollouts.py", outage=1000)
    assert row["task_id"] == 3 and "tunnel down" in row["infra_error"]
    s = summarize([], [row], expected=(0, 1))
    assert s["webshop"] == {"expected": 1, "scored": 0, "infra_errors": 1, "missing": 0, "duplicates": 0}
    assert s["webshop_mean_reward"] is None and s["complete"] is False


def test_missing_episodes_make_the_summary_incomplete():
    s = summarize([{"result": {"reward": 1}}], [], expected=(13, 13))
    assert s["miniwob"]["missing"] == 12 and s["webshop"]["missing"] == 13 and s["complete"] is False


def test_launcher_does_not_mark_an_incomplete_eval_done(tmp_path):
    pilot = (ROOT / "scripts/v2/vast_pilot.sh").read_text()
    gate = "grep -qs '\"complete\": true' \"$d/summary.json\" && continue"
    assert gate in pilot and '[ -f "$d/summary.json" ] && continue' not in pilot
    wrapper = (ROOT / "scripts/v2/ckpt_mini_eval.sh").read_text()
    assert "grep -q '\"complete\": true' \"$OUT/summary.json\" || { [ $rc -ne 0 ] || rc=3;" in wrapper

    def done(summary):
        (tmp_path / "summary.json").write_text(json.dumps(summary) + "\n") if summary else None
        cmd = f'd={tmp_path}; for _ in 1; do {gate}; exit 1; done; exit 0'
        return subprocess.run(["bash", "-c", cmd]).returncode == 0

    assert not done(None)
    assert not done(summarize([], [], expected=(13, 13)))
    assert done(summarize([{"result": {"reward": 1}}], [{"reward": 1.0}], expected=(1, 1)))


def test_webshop_agent_exception_is_a_scored_failure_not_retried(tmp_path):
    extra = ("calls = []\n"
             "def bad(page):\n    calls.append(1)\n    raise ValueError('parser bug')\n"
             "ws.instruction_of = bad\n"
             "import atexit; atexit.register(lambda: open({out!r} + '.calls', 'w').write(str(len(calls))))")
    (row,) = _run(tmp_path, _WEBSHOP, "scripts/v2/webshop_rollouts.py", outage=0,
                  extra=extra.replace("{out!r}", repr(str(tmp_path / "out.jsonl"))))
    assert (tmp_path / "out.jsonl.calls").read_text() == "1"  # not retried
    assert row["error"] == "ValueError: parser bug" and row["reward"] == 0.0 and "infra_error" not in row
    s = summarize([], [row], expected=(0, 1))
    assert s["webshop_episodes"] == 1 and s["webshop_mean_reward"] == 0.0 and s["complete"] is True


def test_webshop_model_5xx_is_retried_4xx_is_not(tmp_path):
    for status, infra in ((502, True), (400, False)):
        extra = ("from tiny_eyes.v2_model_client import ModelServerError\n"
                 f"def sampler(messages, seed):\n    raise ModelServerError({status}, 'x')\n"
                 "mc.RemoteSampler = lambda *a, **k: sampler")
        (row,) = _run(tmp_path, _WEBSHOP, "scripts/v2/webshop_rollouts.py", outage=0, extra=extra)
        assert ("infra_error" in row) is infra and ("error" in row) is (not infra)


def test_duplicate_row_cannot_hide_a_missing_episode():
    a = {"task": "t", "seed": 1, "group_index": 0, "result": {"reward": 1}}
    s = summarize([a, dict(a)], [], expected=(2, 0))
    assert s["miniwob"] == {"expected": 2, "scored": 1, "infra_errors": 0, "missing": 1, "duplicates": 1}
    assert s["complete"] is False


def test_retry_budget_is_per_outage_not_per_episode(tmp_path):
    # 40 s outage, then the episode starts and drops again for 70 s: 110 s in total but each outage < 90 s
    (row,) = _run(tmp_path, _MINIWOB, "scripts/v2/miniwob_screen.py", outage=40, second=True)
    assert not row.get("infra_error") and row["result"]["reward"] == 1.0
    (row,) = _run(tmp_path, _WEBSHOP, "scripts/v2/webshop_rollouts.py", outage=40, second=True)
    assert row["reward"] == 1.0 and "infra_error" not in row


def test_tunnel_down_skip_does_not_burn_a_launcher_try(tmp_path):
    import shutil
    (tmp_path / "scripts/v2").mkdir(parents=True)
    (tmp_path / "configs/v2").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/v2/ckpt_mini_eval.sh", tmp_path / "scripts/v2/")
    shutil.copy(ROOT / "configs/v2/pilot.env", tmp_path / "configs/v2/")
    fake = tmp_path / "scripts/v2/tunnel_mac2019.sh"
    fake.write_text('#!/bin/sh\necho \'env-server {"ok": false}\'\n')
    fake.chmod(0o755)
    d = tmp_path / "step10"
    d.mkdir()
    for i in range(12):  # the launcher's step: .tries += 1, then run the wrapper
        (d / ".tries").write_text(str(int((d / ".tries").read_text() if (d / ".tries").exists() else 0) + 1))
        rc = subprocess.run(["bash", str(tmp_path / "scripts/v2/ckpt_mini_eval.sh"), "r@step10", str(d)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,  # the deadline sleeper keeps pipes open
                            env={**os.environ, "MINI_EVAL_DEADLINE_S": "1"}).returncode
        assert rc == 2
        assert (d / ".tries").read_text().strip() == ("0" if i < 10 else str(i - 9))  # refund, at most 10x
