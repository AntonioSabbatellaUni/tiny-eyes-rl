"""v2 env pool: protocol, leases and action gate (fake browser) + real Chromium integration.

The fake-browser tests run anywhere. The integration tests need BrowserGym and MINIWOB_URL
(the env image provides both) and skip otherwise.
"""

import http.client
import json
import os
import threading
from collections import Counter

import pytest

from tiny_eyes import v2_env_server as S
from tiny_eyes.v2_policy import XY_SHOT_FIRST

TASK = "miniwob.click-button"
PNG = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + (332).to_bytes(4, "big") + (214).to_bytes(4, "big")  # header only


def test_webshop_rollouts_share_goal_but_not_session(monkeypatch):
    worker = object.__new__(S.BrowserWorker)
    worker._slots = {}

    def respond(method, target, data=None):
        page = '<div id="instruction-text"><h4>Instruction: <br>buy a toothbrush</h4></div>'
        return page, "http://example.test" + target

    monkeypatch.setattr(worker, "_webshop_http", respond)
    first = worker.reset_webshop_slot(0, index=12, seed=42)
    second = worker.reset_webshop_slot(1, index=12, seed=42)
    assert first["goal"] == second["goal"]
    assert first["url"] == second["url"] == "http://example.test/fixed_session"
    first_sid, second_sid = (worker._slots[i]["sid"] for i in (0, 1))
    assert first_sid != second_sid
    assert first_sid.endswith("_12") and second_sid.endswith("_12")


def _obs(task, seed, bids=("1", "2", "3")):
    lines = [f'[{b}] button "B{b}"' for b in bids]
    return {"goal": f"goal {task} {seed}", "url": "file:///x", "axtree": "\n".join(lines),
            "bids": list(bids), "focused_bid": None}


class FakeWorker:
    """Same method names as BrowserWorker; `call` runs inline on the test thread."""

    def __init__(self, index, n):
        self.index, self.n, self.alive = index, n, True
        self.calls = Counter()
        self.slots = {}
        self.fail = {}  # op name -> exception raised by that op
        self.solve = {}  # slot -> clicks needed for reward 1 (default: never)

    def call(self, fn, *args):
        return fn(*args)

    def _maybe_fail(self, op):
        if op in self.fail:
            raise self.fail[op]

    def reset_slot(self, k, task_id, seed):
        self.calls["reset"] += 1
        self._maybe_fail("reset")
        self.slots[k] = {"task": task_id, "seed": seed, "clicks": 0}
        return _obs(task_id, seed)

    def observe_slot(self, k):
        self.calls["observe"] += 1
        self._maybe_fail("observe")
        s = self.slots[k]
        return _obs(s["task"], s["seed"])

    def act_slot(self, k, code):
        self.calls["act"] += 1
        self._maybe_fail("act")
        self.slots[k]["clicks"] += 1
        return None

    def validate_slot(self, k):
        self.calls["validate"] += 1
        self._maybe_fail("validate")
        s = self.slots[k]
        solved = s["clicks"] >= self.solve.get(k, 10**9)
        return (1.0 if solved else 0.0), solved

    def screenshot_slot(self, k, props=None, shown=frozenset()):
        self.calls["screenshot"] += 1
        return PNG

    def release_slot(self, k):
        self.calls["release"] += 1
        self.slots.pop(k, None)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _pool(n_slots=2, *, max_steps=20, ttl=300.0, clock=None):
    worker = FakeWorker(0, n_slots)
    pool = S.Pool([worker], tasks={TASK: object}, ttl_s=ttl, max_steps=max_steps, settle_s=0.0,
                  clock=clock or S.time.monotonic)
    return pool, worker


def _call(pool, method, path, body=None):
    """Same status mapping as the HTTP handler (PoolError -> status + error body)."""
    try:
        status, ctype, out, headers = pool.dispatch(method, path, body or {})
    except S.PoolError as e:
        return e.status, {"error": {"class": e.cls, "message": str(e), **e.extra}}, {}
    return status, (json.loads(out) if ctype == "application/json" else out), headers


def _open(pool, rollout="r"):
    _, body, _ = _call(pool, "POST", "/leases", {"rollout_id": rollout})
    return body["lease_id"]


def _rid(i):
    return f"req-{i:08d}"


def _reset(pool, lease, i=1, seed=7):
    return _call(pool, "POST", f"/leases/{lease}/reset",
                 {"request_id": _rid(i), "task_id": TASK, "seed": seed})


def _step(pool, lease, version, action, i):
    return _call(pool, "POST", f"/leases/{lease}/step",
                 {"request_id": _rid(i), "obs_version": version, "action": action})


# --- action gate (pure) -----------------------------------------------------------------

@pytest.mark.parametrize("action", ['click("3")', "click(3)", 'fill("2", "hi")', "noop()"])
def test_gate_accepts_live_bid_actions(action):
    assert S.check_action(action, frozenset({"2", "3"})) == action


@pytest.mark.parametrize("action", [
    'click("9")',  # stale / unknown BID
    "click(x)",  # non-literal argument
    "__import__('os').system('id')",  # not a Name call
    'click("3"); click("3")',  # two statements
    'click(bid="3")',  # keyword argument
    'eval("1")',  # not in the BID subset
    "",
    "click(" + "9" * 400 + ")",  # too long
    "not python at all (",
])
def test_gate_rejects_everything_else(action):
    with pytest.raises(S.ActionRejected):
        S.check_action(action, frozenset({"3"}))


@pytest.mark.parametrize("action", ["mouse_click( 900, 900)", "mouse_click(900,900,)", "mouse_click(900 , 900)"])
def test_gate_checks_click_xy_bounds_whatever_the_spacing(action):
    with pytest.raises(S.ActionRejected):
        S.check_action(action, frozenset(), None)  # no screenshot yet
    with pytest.raises(S.ActionRejected):
        S.check_action(action, frozenset(), (332, 214))  # outside it
    assert S.check_action("mouse_click( 30,40 ,)", frozenset(), (332, 214)) == "mouse_click(30, 40)"


def test_bids_come_from_axtree_lines_only():
    tree = '[12] button "Go"\n  [a7] textbox "x"\nText [99] not a bid at line start'
    assert S.bids_of(tree) == ["12", "a7"]


# --- lease lifecycle and protocol (fake browser) ----------------------------------------

def test_acquire_until_exhausted_then_release_frees_slot():
    pool, _ = _pool(2)
    a, b = _open(pool), _open(pool)
    status, body, _ = _call(pool, "POST", "/leases", {"rollout_id": "c"})
    assert status == 503 and body["error"]["class"] == "pool_exhausted"
    _call(pool, "POST", f"/leases/{a}/release")
    assert _open(pool) and b  # the freed slot is leased again


def test_reset_step_and_reward_path():
    pool, worker = _pool(1)
    lease = _open(pool)
    _, body, _ = _reset(pool, lease)
    assert body["obs"]["goal"] == f"goal {TASK} 7" and body["obs_version"] == 1
    worker.solve[0] = 1
    status, body, _ = _step(pool, lease, 1, 'click("2")', 2)
    assert status == 200 and body["reward"] == 1.0 and body["terminated"] is True
    assert body["error"] is None and body["obs_version"] == 2
    status, body, _ = _step(pool, lease, 2, 'click("2")', 3)  # after the episode
    assert status == 409 and body["error"]["class"] == "episode_over"


def test_invalid_action_is_a_reward_zero_action_error_and_never_reaches_browser():
    pool, worker = _pool(1)
    lease = _open(pool)
    _reset(pool, lease)
    status, body, _ = _step(pool, lease, 1, 'click("404")', 2)
    assert status == 200 and body["reward"] == 0.0
    assert body["error"]["class"] == "action_error" and body["obs_version"] == 1
    assert worker.calls["act"] == 0


def test_stale_observation_is_rejected_before_any_action():
    pool, worker = _pool(1)
    lease = _open(pool)
    _reset(pool, lease)
    status, body, _ = _step(pool, lease, 0, 'click("1")', 2)
    assert status == 409 and body["error"]["class"] == "stale_observation"
    assert worker.calls["act"] == 0


def test_step_before_reset_is_refused():
    pool, _ = _pool(1)
    lease = _open(pool)
    status, body, _ = _step(pool, lease, 0, 'click("1")', 2)
    assert status == 409 and body["error"]["class"] == "not_reset"


def test_retry_with_same_request_id_replays_without_running_again():
    pool, worker = _pool(1)
    lease = _open(pool)
    _reset(pool, lease)
    first = _step(pool, lease, 1, 'click("1")', 5)
    again = _step(pool, lease, 1, 'click("1")', 5)
    assert first[1] == again[1] and worker.calls["act"] == 1
    assert pool.counts["replayed"] == 1


def test_infra_failure_is_structured_withholds_reward_and_breaks_lease():
    pool, worker = _pool(1)
    lease = _open(pool)
    _reset(pool, lease)
    worker.fail["validate"] = RuntimeError("Target closed")
    status, body, _ = _step(pool, lease, 1, 'click("1")', 2)
    assert status == 503 and body["error"]["class"] == "infra_error"
    assert "reward" not in body and body["error"]["lease_broken"] is True
    # the outcome is cached: a retry of the same request does not act again
    again_status, again_body, _ = _step(pool, lease, 1, 'click("1")', 2)
    assert (again_status, again_body) == (status, body)
    assert worker.calls["act"] == 1
    # a broken lease refuses new work until it is released
    assert _step(pool, lease, 1, 'click("1")', 3)[1]["error"]["class"] == "infra_error"
    _call(pool, "POST", f"/leases/{lease}/release")
    assert len(pool._free) == 1


def test_reset_infra_failure_is_not_a_reward():
    pool, worker = _pool(1)
    lease = _open(pool)
    worker.fail["reset"] = TimeoutError("page.goto timed out")
    status, body, _ = _reset(pool, lease)
    assert status == 503 and body["error"]["class"] == "infra_error"


def test_click_xy_needs_a_screenshot_of_the_current_page():
    pool, worker = _pool(1)
    lease = _open(pool)
    _call(pool, "POST", f"/leases/{lease}/screenshot", {"request_id": _rid(1), "obs_version": 0})
    _reset(pool, lease, i=2)  # a screenshot before reset does not count
    status, body, _ = _step(pool, lease, 1, "mouse_click(40, 30)", 3)
    assert body["error"]["message"] == XY_SHOT_FIRST and worker.calls["act"] == 0
    _call(pool, "POST", f"/leases/{lease}/screenshot", {"request_id": _rid(4), "obs_version": 1})
    status, body, _ = _step(pool, lease, 1, "mouse_click(400, 30)", 5)
    assert "outside the screenshot" in body["error"]["message"]
    status, body, _ = _step(pool, lease, 1, "mouse_click(40, 30)", 6)
    assert status == 200 and body.get("error") is None and worker.calls["act"] == 1
    status, body, _ = _step(pool, lease, 2, "mouse_click(40, 30)", 7)  # the page may have changed
    assert body["error"]["message"] == XY_SHOT_FIRST
    pool._leases[lease].task_id = "webshop/1"
    _call(pool, "POST", f"/leases/{lease}/screenshot", {"request_id": _rid(8), "obs_version": 2})
    status, body, _ = _step(pool, lease, 2, "mouse_click(40, 30)", 9)
    assert "not available in WebShop" in body["error"]["message"] and worker.calls["act"] == 1


def test_action_timeout_is_a_wasted_step_not_infra():
    pool, worker = _pool(1)
    lease = _open(pool)
    _reset(pool, lease)
    worker.act_slot = lambda k, code: "TimeoutError: Timeout 5000ms exceeded."
    status, body, _ = _step(pool, lease, 1, 'click("1")', 2)
    assert status == 200 and body["error"]["class"] == "action_error" and body["reward"] == 0.0


def test_step_budget_truncates_then_refuses():
    pool, _ = _pool(1, max_steps=2)
    lease = _open(pool)
    _reset(pool, lease)
    _, body, _ = _step(pool, lease, 1, 'click("1")', 2)
    assert body["truncated"] is False
    _, body, _ = _step(pool, lease, 2, 'click("1")', 3)
    assert body["truncated"] is True and body["terminated"] is False
    assert _step(pool, lease, 3, 'click("1")', 4)[1]["error"]["class"] == "episode_over"


def test_ttl_expiry_releases_the_slot_and_hides_the_lease():
    clock = Clock()
    pool, worker = _pool(1, ttl=10.0, clock=clock)
    lease = _open(pool)
    _reset(pool, lease)
    clock.t = 11.0
    status, body, _ = _call(pool, "POST", f"/leases/{lease}/observe", {"request_id": _rid(9)})
    assert status == 404 and body["error"]["class"] == "lease_not_found"
    assert worker.slots == {}  # its browser context was torn down
    assert _open(pool) != lease


def test_reaper_only_touches_expired_leases():
    clock = Clock()
    pool, _ = _pool(2, ttl=10.0, clock=clock)
    _open(pool, "old")
    fresh = _open(pool, "fresh")
    clock.t = 9.0
    _call(pool, "POST", f"/leases/{fresh}/observe", {"request_id": _rid(9)})  # touch
    clock.t = 12.0
    pool.reap()
    assert pool.get(fresh) is not None
    assert pool.counts["leases_expired"] == 1


def test_release_does_not_wait_on_a_dead_browser_thread():
    pool, worker = _pool(1)
    lease = _open(pool)
    worker.alive = False  # the owner thread died: its calls would block until timeout
    status, body, _ = _call(pool, "POST", f"/leases/{lease}/release")
    assert status == 200 and body == {"released": True}
    assert worker.calls["release"] == 0  # no call into the dead thread
    assert len(pool._free) == 0  # its slot is never handed out again
    assert _call(pool, "POST", "/leases", {"rollout_id": "x"})[0] == 503


def test_release_is_final():
    pool, _ = _pool(1)
    lease = _open(pool)
    assert _call(pool, "POST", f"/leases/{lease}/release")[0] == 200
    assert _call(pool, "POST", f"/leases/{lease}/release")[0] == 404


def test_same_request_id_on_acquire_returns_the_same_lease():
    pool, _ = _pool(2)
    _, a, _ = _call(pool, "POST", "/leases", {"rollout_id": "r", "request_id": "acq-00000001"})
    _, b, _ = _call(pool, "POST", "/leases", {"rollout_id": "r", "request_id": "acq-00000001"})
    assert a["lease_id"] == b["lease_id"] and len(pool._free) == 1


def test_leases_do_not_share_state():
    pool, worker = _pool(2)
    a, b = _open(pool, "a"), _open(pool, "b")
    _reset(pool, a, 1, seed=3)
    _reset(pool, b, 1, seed=3)
    worker.solve[0] = 1  # only slot 0 (lease a) can be solved
    _step(pool, a, 1, 'click("1")', 2)
    _, body, _ = _call(pool, "POST", f"/leases/{b}/observe", {"request_id": _rid(3)})
    assert worker.slots[1]["clicks"] == 0
    assert body["obs"]["axtree"] == _obs(TASK, 3)["axtree"]


def test_screenshot_is_the_only_pixel_path_and_is_version_checked():
    pool, _ = _pool(1)
    lease = _open(pool)
    _reset(pool, lease)
    status, body, headers = _call(pool, "POST", f"/leases/{lease}/screenshot",
                                  {"request_id": _rid(2), "obs_version": 1})
    assert status == 200 and body == PNG and headers["X-Obs-Version"] == "1"
    status, body, _ = _call(pool, "POST", f"/leases/{lease}/screenshot",
                            {"request_id": _rid(3), "obs_version": 5})
    assert status == 409


def test_unknown_task_and_bad_seed_are_bad_requests():
    pool, _ = _pool(1)
    lease = _open(pool)
    status, body, _ = _call(pool, "POST", f"/leases/{lease}/reset",
                            {"request_id": _rid(1), "task_id": "miniwob.nope", "seed": 1})
    assert status == 400
    status, body, _ = _call(pool, "POST", f"/leases/{lease}/reset",
                            {"request_id": _rid(2), "task_id": TASK, "seed": "x"})
    assert status == 400


# --- HTTP layer -------------------------------------------------------------------------

@pytest.fixture
def http_server():
    pool, _ = _pool(2)
    httpd = S.serve("127.0.0.1", 0, pool, token="s3cret-token")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def _http(port, method, path, body=None, token="s3cret-token"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=data, headers={**headers, "Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, resp.getheader("Content-Type"), raw


def test_http_round_trip_and_auth(http_server):
    port = http_server
    assert _http(port, "GET", "/health", token=None)[0] == 401
    assert _http(port, "GET", "/health", token="wrong")[0] == 401
    status, _, raw = _http(port, "GET", "/health")
    assert status == 200 and json.loads(raw)["slots"] == 2
    status, _, raw = _http(port, "POST", "/leases", {"rollout_id": "http"})
    lease = json.loads(raw)["lease_id"]
    status, _, raw = _http(port, "POST", f"/leases/{lease}/observe", {"request_id": "http-00000001"})
    assert status == 409 and json.loads(raw)["error"]["class"] == "not_reset"
    status, _, raw = _http(port, "POST", "/nope", {})
    assert status == 404


def test_http_rejects_non_object_json(http_server):
    conn = http.client.HTTPConnection("127.0.0.1", http_server, timeout=5)
    conn.request("POST", "/leases", body=b"[1,2]",
                 headers={"Authorization": "Bearer s3cret-token"})
    resp = conn.getresponse()
    assert resp.status == 400
    conn.close()


def test_non_loopback_bind_requires_a_token(monkeypatch):
    monkeypatch.delenv("TINY_EYES_POOL_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        S.main(["--host", "0.0.0.0", "--port", "0"])


# --- real Chromium (env image only) -----------------------------------------------------

@pytest.fixture(scope="module")
def real_pool():
    pytest.importorskip("browsergym.miniwob")
    pytest.importorskip("playwright.sync_api")
    if not os.environ.get("MINIWOB_URL"):
        pytest.skip("MINIWOB_URL not set (needs the env image)")
    tasks = S.task_registry()
    worker = S.BrowserWorker(0, 3, tasks).start()
    pool = S.Pool([worker], tasks=tasks, ttl_s=120, max_steps=10, settle_s=0.0)
    yield pool
    pool.close()


def _target_bid(axtree, goal):
    import re

    name = re.search(r"[\"']([^\"']+)[\"']", goal)
    assert name, goal
    for line in axtree.splitlines():
        if f"'{name.group(1)}'" in line and "button" in line:
            return S.bids_of(line)[0]
    raise AssertionError(f"no button for {goal!r} in:\n{axtree}")


def test_real_reset_is_seeded_and_contexts_are_isolated(real_pool):
    pool = real_pool
    leases = [_open(pool, f"real{i}") for i in range(3)]
    obs = []
    for i, lease in enumerate(leases):
        status, body, _ = _reset(pool, lease, i=1, seed=42)
        assert status == 200, body
        obs.append(body["obs"])
    assert obs[0]["bids"] and obs[0]["axtree"]
    assert obs[0] == obs[1] == obs[2]  # same seed -> identical goal, tree and BIDs

    before = _call(pool, "POST", f"/leases/{leases[1]}/observe", {"request_id": _rid(7)})[1]
    bid = _target_bid(obs[0]["axtree"], obs[0]["goal"])
    status, body, _ = _step(pool, leases[0], 1, f'click("{bid}")', 2)
    assert status == 200 and body["reward"] == 1.0 and body["terminated"] is True
    after = _call(pool, "POST", f"/leases/{leases[1]}/observe", {"request_id": _rid(8)})[1]
    assert after["obs"] == before["obs"]  # solving A changed nothing in B
    assert _step(pool, leases[1], 1, 'noop()', 3)[1]["reward"] == 0.0

    for lease in leases:
        _call(pool, "POST", f"/leases/{lease}/release")
    assert len(pool._free) == 3
