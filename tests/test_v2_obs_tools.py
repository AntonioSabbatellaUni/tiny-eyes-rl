"""Observation tools end to end: env pool (compressed tree + read_element/find_text over HTTP-shaped
dispatch) and the training loop (tool calls are decisions, their output is context).

Reuses the fakes of test_v2_env_server.py and test_v2_loop.py (pytest puts tests/ on sys.path).
"""
import pytest
from test_v2_env_server import TASK, FakeWorker, _open, _reset, _step
from test_v2_loop import OBS, ScriptedEnv, ScriptedServer, _drive, loop_mod  # noqa: F401

from tiny_eyes import v2_env_server as S

LONG = " ".join(f"w{i}" for i in range(300))


def rich_tree() -> str:
    lines = ["RootWebArea 'page'", "\t[7] paragraph ''", f"\t\tStaticText {LONG!r}",
             "\t[9] link 'Find me'", "\t\tStaticText 'Find me'"]
    lines += [f"\t[{100 + i}] button 'Filler button number {i} with a label'" for i in range(30)]
    return "\n".join(lines)


def rich_obs() -> dict:
    tree = rich_tree()
    bids = [line.split("]")[0].split("[")[1] for line in tree.split("\n") if line.lstrip().startswith("[")]
    props = {bid: {"visibility": 1.0, "bbox": [0.0, 10.0 * i, 50.0, 10.0], "clickable": False}
             for i, bid in enumerate(bids)}
    return {"goal": "goal", "url": "http://t.test/page", "axtree": tree, "bids": bids,
            "focused_bid": None, "props": props, "title": "Page"}


class RichWorker(FakeWorker):
    def reset_slot(self, k, task_id, seed):
        self.slots[k] = {"task": task_id, "seed": seed, "clicks": 0}
        return rich_obs()

    def observe_slot(self, k):
        return rich_obs()


@pytest.fixture
def pool(monkeypatch, tmp_path):
    monkeypatch.setenv("TINY_EYES_OBS_BUDGET_TOKENS", "120")  # chars/4 in tests: forces compression
    monkeypatch.setenv("TINY_EYES_OBS_TOKENIZER", str(tmp_path / "missing-tokenizer.json"))
    worker = RichWorker(0, 2)
    return S.Pool([worker], tasks={TASK: object}, ttl_s=300.0, max_steps=20, settle_s=0.0,
                  clock=S.time.monotonic)


def test_client_sees_the_compressed_tree_and_no_internal_fields(pool):
    lease = _open(pool)
    status, body, _ = _reset(pool, lease)
    assert status == 200
    obs = body["obs"]
    assert "props" not in obs and "title" in obs
    assert len(obs["axtree"]) < len(rich_tree())
    assert obs["compression"]["omitted"] > 0  # the text under [7] went first (text before controls)
    assert obs["compression"]["omitted"] and obs["compression"]["token_counter"].startswith("chars/4")
    assert "[… " in obs["axtree"]


def test_read_element_returns_the_full_text_without_a_step_or_page_change(pool):
    lease = _open(pool)
    _, body, _ = _reset(pool, lease)
    version, steps_before = body["obs_version"], pool._leases[lease].steps
    status, out, _ = _step(pool, lease, version, "read_element('7', 0, 2000)", 2)
    assert status == 200
    assert out["tool"] == "read_element" and out["obs_version"] == version
    assert LONG in out["tool_result"]
    status, out, _ = _step(pool, lease, version, "read_element('7', 0, 40)", 3)
    assert "next: read_element('7', 40, 40)" in out["tool_result"]
    assert pool._leases[lease].steps == steps_before  # tools are not browser steps


def test_find_text_returns_snippets_with_their_bids(pool):
    lease = _open(pool)
    _, body, _ = _reset(pool, lease)
    status, out, _ = _step(pool, lease, body["obs_version"], "find_text('find me')", 2)
    assert status == 200
    assert out["tool_result"].splitlines()[0].startswith("[9] link:")


def test_omitted_text_is_found_by_find_text_with_the_bid_of_its_paragraph(pool):
    lease = _open(pool)
    _, body, _ = _reset(pool, lease)
    status, out, _ = _step(pool, lease, body["obs_version"], "find_text('w250')", 2)
    assert status == 200
    assert out["tool_result"].startswith("[7] ")  # nearest BID of the StaticText


def test_unknown_bid_in_a_tool_call_is_a_text_error_not_a_browser_action(pool):
    lease = _open(pool)
    _, body, _ = _reset(pool, lease)
    status, out, _ = _step(pool, lease, body["obs_version"], "read_element('999')", 2)
    assert status == 200 and out["tool_result"].startswith("error:")


def test_non_tool_calls_still_go_through_the_bid_gate(pool):
    lease = _open(pool)
    _, body, _ = _reset(pool, lease)
    status, out, _ = _step(pool, lease, body["obs_version"], "eval('1')", 2)
    assert status == 200 and out["error"]["class"] == "action_error"


class ToolEnv(ScriptedEnv):
    """Answers observation tools with a text result that names a new BID (77)."""

    async def request(self, payload):
        action = payload.get("action") if payload.get("kind") == "action" else None
        if isinstance(action, str) and action.startswith(("read_element(", "find_text(")):
            self.payloads.append(payload)
            return [{"type": "tool_result", "tool": action.split("(")[0],
                     "text": "[77] link 'Found by find_text'"}]
        return await super().request(payload)


def _run_with_tools(loop_mod, monkeypatch, replies, **kwargs):
    env = ToolEnv()

    async def fake_open_env(**_kwargs):
        return env

    monkeypatch.setattr(loop_mod, "open_env", fake_open_env)
    loop = loop_mod.TinyEyesV2AgentLoop(response_length=4096, max_turns=8, max_new_tokens=128,
                                        max_screenshots=4, screenshot_policy="optional",
                                        task="browsergym/miniwob.click-button", **kwargs)
    loop.server_manager = ScriptedServer(replies)
    return _drive(loop), env


def test_tool_call_is_a_decision_and_its_result_makes_a_new_bid_valid(loop_mod, monkeypatch):
    out, env = _run_with_tools(loop_mod, monkeypatch, ["find_text('Found')", "click('77')"])
    kinds = [a["kind"] for a in out.extra_fields["actions"]]
    assert kinds[0] == "observation_tool"
    assert any(p.get("action") == "find_text('Found')" for p in env.payloads)
    assert any(p.get("action") == "click('77')" for p in env.payloads)  # 77 came from the tool text


def test_unknown_bid_for_a_tool_is_rejected_before_the_env(loop_mod, monkeypatch):
    out, env = _run_with_tools(loop_mod, monkeypatch, ["read_element('500')", "done()"])
    assert not any(str(p.get("action", "")).startswith("read_element") for p in env.payloads)
    assert out.extra_fields["invalid_actions"] == 1


def test_latest_history_is_refused_by_the_training_loop_until_it_is_wired(loop_mod):
    with pytest.raises(NotImplementedError):
        loop_mod.TinyEyesV2AgentLoop(response_length=64, max_turns=2, max_new_tokens=8,
                                     max_screenshots=1, screenshot_policy="optional",
                                     task="browsergym/miniwob.click-button", obs_history="latest")
