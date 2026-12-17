"""v2 demo wiring: parser, prompt rules, screenshot-on-request, stop/stuck guards, trajectories.

Uses fakes for the model and the browser, so these run in the tiny-eyes-env image without
torch, transformers or Playwright.
"""
import base64
import io
import json
import threading
import types

import pytest

from tiny_eyes.v2_demo import generate as gen
from tiny_eyes.v2_demo.browser import Observation, find_chromium
from tiny_eyes.v2_demo.episode import (MAX_SCREENSHOTS, OMITTED_TREE, EpisodeConfig,
                                       run_episode)
from tiny_eyes.v2_demo.server import ModelRegistry, episode_config, parse_model_specs
from tiny_eyes.v2_demo.trajectory import TrajectoryWriter
from tiny_eyes.v2_policy import SYSTEM

TREE = "RootWebArea 'Example'\n\t[12] link 'More information'\n\t[13] button 'Search'"
PNG = b"\x89PNG\r\n\x1a\nfake-png-bytes"


class FakeGenerator:
    temperature = 0.0

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls, self.temps = [], []

    def generate(self, messages, *, max_new_tokens, seed):
        self.temps.append(self.temperature)
        self.calls.append([dict(m, content=list(m["content"]) if isinstance(m["content"], list)
                                else m["content"]) for m in messages])
        return self.replies.pop(0)


class FakeBrowser:
    def __init__(self, tree=TREE, errors=()):
        self.tree, self.errors = tree, list(errors)
        self.actions, self.screenshots = [], 0
        self.url = "https://example.com/"

    def _obs(self, error=""):
        return Observation(url=self.url, title="Example", tree=self.tree, error=error)

    def observe(self):
        return self._obs()

    def step(self, action):
        self.actions.append(action)
        return self._obs(self.errors.pop(0) if self.errors else "")

    def screenshot_png(self):
        self.screenshots += 1
        return PNG

    def view_jpeg(self):
        return b"jpeg"

    def probe(self):
        return {"url": self.url, "title": "Example", "wob_reward": None}


def _config(**overrides):
    base = dict(url="https://example.com", goal="open the More information link",
                run_id="t1", max_steps=12, max_new_tokens=64, seed=3)
    base.update(overrides)
    return EpisodeConfig(**base)


def _run(tmp_path, replies, browser=None, stop=None, **overrides):
    events = []
    generator = FakeGenerator(replies)
    browser = browser or FakeBrowser()
    trajectory = TrajectoryWriter(tmp_path, "t1")
    summary = run_episode(_config(**overrides), generator, browser,
                          emit=lambda kind, **d: events.append((kind, d)),
                          stop=stop or threading.Event(), trajectory=trajectory)
    return summary, generator, browser, trajectory, events


def _images(messages):
    return [part for m in messages if isinstance(m["content"], list)
            for part in m["content"] if part["type"] == "image"]


def _records(trajectory):
    return [json.loads(line) for line in trajectory.path.read_text().splitlines()]


def test_split_thinking_strips_think_block_and_stop_tokens():
    assert gen.split_thinking("<think>\nlook\n</think>\nclick('12')<|im_end|>junk") == (
        "look", "click('12')")
    assert gen.split_thinking("click('12')<|endoftext|>") == ("", "click('12')")
    assert gen.split_thinking("click('99')", enabled=True) == ("click('99')", "")


def test_config_rejects_bad_url_goal_and_limits():
    for bad in [dict(url="file:///etc/passwd"), dict(url="https://"), dict(goal="  "),
                dict(max_steps=0), dict(max_new_tokens=5000)]:
        with pytest.raises(ValueError):
            _config(**bad)


def test_valid_bid_action_is_executed_and_system_prompt_is_frozen(tmp_path):
    summary, generator, browser, _, events = _run(tmp_path, ["click('12')", "done()"], screenshot_policy="on_demand")
    assert browser.actions == ["click('12')"]
    assert summary["outcome"] == "agent finished" and summary["actions"] == 1
    assert generator.calls[0][0] == {"role": "system", "content": SYSTEM}
    assert any(kind == "decision" and d["valid"] for kind, d in events)


def test_unknown_bid_or_prose_is_rejected_without_touching_the_browser(tmp_path):
    summary, generator, browser, _, _ = _run(
        tmp_path, ["click('999')", "I think you should click the link", "done()"])
    assert browser.actions == []
    assert summary["invalid"] == 2 and summary["outcome"] == "agent finished"
    second_prompt = generator.calls[1][-1]["content"][0]["text"]
    assert "is not one permitted call with a BID" in second_prompt


def test_screenshot_is_taken_and_attached_only_to_the_turn_after_the_request(tmp_path):
    summary, generator, browser, trajectory, _ = _run(
        tmp_path, ["click('12')", "get_screenshot()", "click('13')", "done()"],
        screenshot_policy="on_demand")
    assert browser.screenshots == 1 and summary["screenshots"] == 1
    attached = [len(_images(messages)) for messages in generator.calls]
    assert attached == [0, 0, 1, 0]
    shot = [r for r in _records(trajectory) if r.get("screenshot")]
    assert shot and (trajectory.dir / shot[0]["screenshot"]).read_bytes() == PNG
    assert _images(generator.calls[2])[0]["png"] == PNG


def test_no_screenshot_without_request_across_a_full_episode(tmp_path):
    _, _, browser, _, _ = _run(tmp_path, ["click('12')", "click('13')", "done()"],
                               browser=FakeBrowser(errors=["", ""]), screenshot_policy="on_demand")
    assert browser.screenshots == 0


def test_screenshot_requests_are_capped(tmp_path):
    replies = ["get_screenshot()"] * (MAX_SCREENSHOTS + 2) + ["done()"]
    summary, generator, browser, _, _ = _run(tmp_path, replies, max_steps=len(replies))
    assert browser.screenshots == MAX_SCREENSHOTS
    assert summary["screenshots"] == MAX_SCREENSHOTS
    assert "screenshot limit" in generator.calls[-1][-1]["content"][0]["text"]


def test_past_turns_keep_text_but_not_the_tree(tmp_path):
    _, generator, _, _, _ = _run(tmp_path, ["click('12')", "done()"])
    second = generator.calls[1]
    history_user = [m for m in second if m["role"] == "user"][0]["content"]
    assert OMITTED_TREE in history_user
    assert "[12] link" not in history_user
    assert "[12] link" in second[-1]["content"][0]["text"]


def test_same_action_three_times_is_stuck_not_executed(tmp_path):
    summary, _, browser, _, _ = _run(tmp_path, ["click('12')"] * 5, max_steps=5)
    assert browser.actions == ["click('12')", "click('12')"]
    assert summary["outcome"].startswith("stuck:")


def test_demo_stops_on_identical_click_that_changed_nothing(tmp_path):
    summary, _, browser, _, events = _run(tmp_path, ["click('12')"] * 5, max_steps=5,
                                          stop_on_noop_repeat=True)
    assert browser.actions == ["click('12')"]  # the 2nd identical click is not executed
    assert summary["outcome"] == "stuck: click('12') changed nothing; your turn"
    assert events[-1] == ("outcome", summary)
    assert EpisodeConfig(url="https://e.com", goal="g", run_id="r").stop_on_noop_repeat is False


def test_demo_keeps_repeating_a_click_that_changes_the_page(tmp_path):
    class Paginator(FakeBrowser):  # "Next" redraws the list; URL and title stay the same
        def step(self, action):
            self.tree += "\n\tStaticText 'more'"
            return super().step(action)

    summary, _, browser, _, _ = _run(tmp_path, ["click('12')"] * 2 + ["done()"], browser=Paginator(),
                                     stop_on_noop_repeat=True)
    assert browser.actions == ["click('12')", "click('12')"]
    assert summary["outcome"] == "agent finished"


def test_stop_before_first_call_makes_no_model_or_browser_calls(tmp_path):
    stop = threading.Event()
    stop.set()
    summary, generator, browser, _, _ = _run(tmp_path, [], stop=stop)
    assert summary["outcome"] == "stopped"
    assert generator.calls == [] and browser.actions == []


def test_step_limit_when_model_never_finishes(tmp_path):
    summary, _, _, _, _ = _run(tmp_path, ["click('13')"] * 2, max_steps=2)
    assert summary["outcome"] == "step limit"


def test_trajectory_jsonl_records_tree_thinking_action_and_outcome(tmp_path):
    replies = ["<think>find the link</think>click('12')", "done()"]
    _, _, _, trajectory, _ = _run(tmp_path, replies)
    records = _records(trajectory)
    steps = [r for r in records if r["type"] == "step"]
    assert steps[0]["thinking"] == "find the link" and steps[0]["action"] == "click('12')"
    assert steps[0]["tree"] == TREE and steps[0]["ax_lines"] == 3
    assert records[-1]["type"] == "outcome" and records[-1]["outcome"] == "agent finished"


def test_openai_generator_sends_image_only_when_given_and_returns_content(monkeypatch):
    sent = {}

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout):
        sent["url"] = request.full_url
        sent["body"] = json.loads(request.data)
        body = {"choices": [{"message": {"content": "click('12')"}}]}
        return Response(json.dumps(body).encode())

    monkeypatch.setattr(gen.urllib.request, "urlopen", fake_urlopen)
    generator = gen.OpenAIGenerator("http://127.0.0.1:8091/v1/", "qwen")
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "text", "text": "tree"},
                                             {"type": "image", "png": PNG}]}]
    assert generator.generate(messages, max_new_tokens=32, seed=1) == "click('12')"
    assert sent["url"] == "http://127.0.0.1:8091/v1/chat/completions"
    body = sent["body"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0] == {"role": "system", "content": SYSTEM}
    image_url = body["messages"][1]["content"][1]["image_url"]["url"]
    assert base64.b64decode(image_url.split(",", 1)[1]) == PNG
    generator.generate(messages[:1], max_new_tokens=32, seed=1)
    assert sent["body"]["messages"] == [{"role": "system", "content": SYSTEM}]


def test_model_specs_and_registry_kinds():
    specs = parse_model_specs(["base=runs/v2-smoke/hf", "vllm=http://h:8000/v1"])
    assert specs == {"base": "runs/v2-smoke/hf", "vllm": "http://h:8000/v1"}
    kinds = {m["name"]: m["kind"] for m in ModelRegistry(specs).kinds()}
    assert kinds == {"base": "local", "vllm": "endpoint"}
    assert not ModelRegistry(specs).uses_modal()
    modal = ModelRegistry({"m": "https://a--b-models.modal.run/m/v1"})
    assert modal.uses_modal() and modal.all_endpoints()
    assert not ModelRegistry(specs).all_endpoints()  # a local checkpoint keeps runs one at a time
    with pytest.raises(ValueError):
        parse_model_specs(["no-equals-sign"])


def test_episode_config_from_query_uses_first_model_by_default():
    registry = ModelRegistry({"base": "runs/v2-smoke/hf"})
    cfg = episode_config({"url": "https://example.com", "goal": " find it ", "id": "r-1"},
                         registry)
    assert cfg.model == "base" and cfg.goal == "find it" and cfg.max_steps == 12
    thinking_cfg = episode_config({"url": "https://example.com", "goal": "find it", "id": "r-2",
                                   "enable_thinking": "true"}, registry)
    assert thinking_cfg.enable_thinking and thinking_cfg.max_new_tokens == 512
    with pytest.raises(ValueError):
        episode_config({"url": "https://example.com", "goal": "x", "id": "r", "model": "nope"},
                       registry)


def test_find_chromium_respects_override(monkeypatch):
    monkeypatch.setenv("V2_CHROMIUM_PATH", "/opt/chromium/bin/chrome")
    assert find_chromium() == "/opt/chromium/bin/chrome"


def _tools_mode(monkeypatch):
    from tiny_eyes import v2_model_client, v2_prompt_variants
    from tiny_eyes.v2_demo import episode
    for module in (episode, gen, v2_model_client, v2_prompt_variants):
        monkeypatch.setattr(module, "TOOLS_MODE", True)


def test_tools_mode_converts_tool_calls_and_uses_one_tool_turn_per_action(tmp_path, monkeypatch):
    from tiny_eyes.v2_policy import BID_ERROR
    from tiny_eyes.v2_prompt_variants import tool_contract
    _tools_mode(monkeypatch)
    click = "<tool_call>\n<function=click>\n<parameter=bid>\n12\n</parameter>\n</function>\n</tool_call>"
    bad = click.replace("12", "99")
    done = "<tool_call>\n<function=done>\n</function>\n</tool_call>"
    summary, generator, browser, _, events = _run(tmp_path, [click, bad, done],
                                                  screenshot_policy="on_demand")
    assert browser.actions == ["click('12')"] and summary["outcome"] == "agent finished"
    assert generator.tools == tool_contract("miniwob", "on_demand")[1]
    third = generator.calls[2]
    assert [m["role"] for m in third] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert third[2]["content"] == click and third[4]["content"] == bad  # raw replies stay
    assert third[3]["content"].startswith("Action executed.\n\nGoal:")
    assert third[5]["content"].startswith(BID_ERROR + "\n\nGoal:")
    assert "BID '99' is not in the current tree" in third[5]["content"]
    assert [d["reply"] for k, d in events if k == "decision"] == [click, bad, done]


def test_tools_mode_multi_turn_thought_find_text_rejection_and_denied_screenshot(
        tmp_path, monkeypatch):
    from tiny_eyes.v2_demo import episode
    from tiny_eyes.v2_policy import BID_ERROR, SCREENSHOT_BUDGET_ERROR
    _tools_mode(monkeypatch)
    monkeypatch.setattr(episode, "MAX_SCREENSHOTS", 1)  # the initial screenshot uses it up

    class Index:
        def run_tool(self, call):
            assert call == {"tool": "find_text", "query": "Login"}
            return "[42] button 'Login'"

    class Browser(FakeBrowser):
        def _obs(self, error=""):
            return Observation(url=self.url, title="Example", tree=self.tree, error=error,
                               index=Index())

    def call(name, **params):
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
        return (f"<think>\nthought {name}\n</think>\n\n<tool_call>\n<function={name}>\n{body}"
                "</function>\n</tool_call><|im_end|>")

    replies = [call("find_text", query="Login"), call("click", bid="42"),
               call("get_screenshot"), call("done")]
    browser = Browser(errors=["TimeoutError: element 42 not visible"])
    summary, generator, _, trajectory, events = _run(
        tmp_path, replies, browser=browser, screenshot_policy="initial+on_demand",
        enable_thinking=True)
    full = [r.removesuffix("<|im_end|>") for r in replies]
    assert browser.actions == ["click('42')"]  # the BID came from find_text
    assert summary["outcome"] == "agent finished" and summary["invalid"] == 1
    calls = generator.calls
    assert [m["role"] for m in calls[0]] == ["system", "user"]
    assert calls[1][2:] == [{"role": "assistant", "content": full[0]},
                            {"role": "tool", "content": "[42] button 'Login'"}]
    assert calls[2][:4] == calls[1] and calls[2][4] == {"role": "assistant", "content": full[1]}
    env_error = calls[2][5]["content"]
    assert env_error.startswith(BID_ERROR + "\n\nGoal:")
    assert "Previous action error: unsafe_or_invalid." in env_error
    assert calls[3][:6] == calls[2] and calls[3][6] == {"role": "assistant", "content": full[2]}
    denied = calls[3][7]["content"]
    assert denied.startswith(SCREENSHOT_BUDGET_ERROR + "\n\nGoal:")
    assert f"Previous action error: {SCREENSHOT_BUDGET_ERROR}." in denied
    assert browser.screenshots == 1
    errors = [d["error"] for k, d in events if k == "observation" and d.get("error")]
    assert errors == ["TimeoutError: element 42 not visible"]  # the step log keeps the real one


def test_openai_generator_sends_tools_in_tools_mode(monkeypatch):
    from tiny_eyes.v2_model_client import ModelClient
    _tools_mode(monkeypatch)
    bodies = []

    def fake_request(self, method, path, body=None, timeout=None):
        if method == "GET":
            return {"data": [{"id": "m", "owned_by": "vllm"}]}
        bodies.append(body)
        text = "</think>" if len(bodies) == 1 else "<tool_call>x</tool_call>"
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 1, "prompt_tokens": 1}}

    monkeypatch.setattr(ModelClient, "_request", fake_request)
    generator = gen.OpenAIGenerator("http://x/v1", "m", enable_thinking=True)
    generator.tools = [{"type": "function", "function": {"name": "click"}}]
    reply = generator.generate([{"role": "system", "content": "s"}], max_new_tokens=8, seed=1)
    assert "<tool_call>" in reply
    assert all(b["tools"] == generator.tools and b["tool_choice"] == "none" for b in bodies)


def test_cold_endpoint_shows_waiting_status_until_models_answers(tmp_path, monkeypatch):
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        if len(calls) < 3:
            raise gen.urllib.error.HTTPError(request.full_url, 503, "booting", {}, None)
        return io.BytesIO(b'{"data": []}')

    monkeypatch.setattr(gen.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(gen.time, "sleep", lambda s: None)
    generator = gen.OpenAIGenerator("http://x/v1", "qwen")
    texts = []
    generator.wait_ready(lambda e, a, err: texts.append((a, err)))
    assert calls == ["http://x/v1/models"] * 3 and texts == [(1, 503), (2, 503)]


def test_tools_mode_long_pages_keep_prompt_under_budget(tmp_path, monkeypatch):
    from tiny_eyes.v2_demo.episode import HISTORY_CHAR_BUDGET
    _tools_mode(monkeypatch)
    click = "<tool_call>\n<function=click>\n<parameter=bid>\n12\n</parameter>\n</function>\n</tool_call>"
    long_tree = TREE + "".join(f"\n\tStaticText 'paragraph {i} " + "x" * 100 + "'" for i in range(110))
    other = click.replace("12", "13")
    summary, generator, _, _, _ = _run(tmp_path, [click, other] * 6, browser=FakeBrowser(long_tree),
                                       screenshot_policy="on_demand")
    assert len(generator.calls) == 12 and len(long_tree) > 12_000
    sizes = [sum(len(str(m["content"])) for m in call) for call in generator.calls]
    assert max(sizes) < HISTORY_CHAR_BUDGET + 2 * len(long_tree)
    assert max(sizes) < 45_000  # ~13k tokens at a conservative 3.5 chars/token, under vLLM's 16384 with reply
    last = generator.calls[-1]
    assert long_tree in str(last[-1]["content"])
    assert all(long_tree not in str(m["content"]) for m in last[:-1])


def test_context_length_error_ends_episode_cleanly(tmp_path, monkeypatch):
    from tiny_eyes.v2_model_client import ModelServerError

    class Overflow(FakeGenerator):
        status = 400

        def generate(self, messages, **kw):
            raise ModelServerError(self.status, "maximum context length is 16384 tokens")
    _tools_mode(monkeypatch)
    summary = run_episode(_config(screenshot_policy="on_demand"), Overflow([]), FakeBrowser(),
                          emit=lambda *a, **k: None, stop=threading.Event(),
                          trajectory=TrajectoryWriter(tmp_path, "t1"))
    assert "context window" in summary["outcome"]
    Overflow.status = 500  # any other server error still surfaces
    with pytest.raises(ModelServerError):
        run_episode(_config(screenshot_policy="on_demand"), Overflow([]), FakeBrowser(),
                    emit=lambda *a, **k: None, stop=threading.Event(), trajectory=TrajectoryWriter(tmp_path, "t2"))


def test_recovery_hints_and_new_page_after_timeout(tmp_path, monkeypatch):
    _tools_mode(monkeypatch)
    monkeypatch.setenv("TINY_EYES_RELIABILITY", "recovery")

    class Browser(FakeBrowser):
        def refresh(self):
            self.url += "next"
            return self._obs()

    browser = Browser(TREE + "\n[1861] combobox 'Search' focused", ["TimeoutError"])
    stale = "<tool_call><function=fill><parameter=bid>115</parameter><parameter=text>x</parameter></function></tool_call>"
    click = "<tool_call><function=click><parameter=bid>12</parameter></function></tool_call>"
    done = "<tool_call><function=done></function></tool_call>"
    result, gen, *_ = _run(tmp_path, [stale, stale, click, click, done], browser=browser)
    assert "1861] combobox focused" in str(gen.calls[1][-1])
    assert "Address changed" in str(gen.calls[3][-1])
    assert result["blocked_repeats"] == 1 and result["action_errors"] == 1
    assert browser.actions == ["click('12')"] * 2  # same BID, different page


def test_uncertain_mutation_is_not_replayed(tmp_path, monkeypatch):
    _tools_mode(monkeypatch)
    monkeypatch.setenv("TINY_EYES_RELIABILITY", "recovery")
    browser = FakeBrowser(errors=["TimeoutError"])
    browser.refresh = browser.observe
    click = "<tool_call><function=click><parameter=bid>12</parameter></function></tool_call>"
    result, gen, *_ = _run(tmp_path, [click] * 4, browser=browser)
    assert "Outcome unknown" in str(gen.calls[1][-1])
    assert len(browser.actions) == 1 and result["outcome"].startswith("stuck")


def test_history_keeps_page_and_read_and_ends_lookup_loop(tmp_path, monkeypatch):
    from types import SimpleNamespace
    _tools_mode(monkeypatch)
    monkeypatch.setenv("TINY_EYES_RELIABILITY", "history")
    monkeypatch.setattr("tiny_eyes.v2_demo.episode.HISTORY_CHAR_BUDGET", 10)

    class Browser(FakeBrowser):
        def _obs(self, error=""):
            return Observation(self.url, "Page", self.tree, error,
                               SimpleNamespace(run_tool=lambda c: "[44] button 'Submit'"))

    read = "<tool_call><function=find_text><parameter=query>x</parameter></function></tool_call>"
    bad = "<tool_call><function=click><parameter=bid>88</parameter></function></tool_call>"
    result, gen, *_ = _run(tmp_path, [read, bad, read, bad], browser=Browser())
    assert result["lookups"] == 1 and result["outcome"].startswith("stuck")
    for request in gen.calls[1:]:
        assert TREE in str(request[1]["content"][1]["text"]) and _images(request)
        assert "Goal:" in str(request)  # budget 10: only the goal and the latest observation stay
    assert "Submit" in str(gen.calls[1])


FOCUS_CUE = "The search field is focused. If you need to enter text, use fill."
LINK_CUE = "This link points here. Check whether the goal is met. Otherwise try find_text or a different control."


@pytest.mark.parametrize("case, cue", [
    ("focused field", FOCUS_CUE), ("same-page link", LINK_CUE), ("changed content", "Action executed."),
    ("navigation", "Action executed."), ("timeout", "Outcome unknown after timeout."),
])
def test_progress_cues_only_change_success_feedback(tmp_path, monkeypatch, case, cue):
    _tools_mode(monkeypatch)
    here = "https://example.com/"
    link = "[12] link 'More information', url='{}'".format(here + "next" if case == "navigation" else here)
    field = "[20] searchbox 'Search'"
    target = "20" if case == "focused field" else "12"

    class Browser(FakeBrowser):
        focused = None

        def _obs(self, error=""):
            return Observation(self.url, "Example", self.tree, error, focused=self.focused)

        def step(self, action):
            if case == "focused field":
                self.focused = "20"
                self.tree = self.tree.replace(field, field + ", focused")
            elif case == "changed content":
                self.tree += "\n\tStaticText 'Expanded'"
            elif case == "navigation":
                self.url = here + "next"
            return super().step(action)

    click = f"<tool_call><function=click><parameter=bid>{target}</parameter></function></tool_call>"
    done = "<tool_call><function=done></function></tool_call>"
    runs = {}
    for mode in ("recovery", "progress"):
        monkeypatch.setenv("TINY_EYES_RELIABILITY", mode)
        browser = Browser(f"RootWebArea 'Example'\n\t{link}\n\t{field}",
                          ["TimeoutError"] if case == "timeout" else [])
        browser.refresh = browser.observe
        summary, gen, *_ = _run(tmp_path / mode, [click, done], browser=browser,
                                screenshot_policy="on_demand")
        runs[mode] = (summary, gen.calls[1][-1]["content"].split("\n\n")[0], browser.actions)
    (progress, message, actions), (recovery, control, control_actions) = runs["progress"], runs["recovery"]
    assert message.startswith(cue) and actions == control_actions == [f"click('{target}')"]
    assert control == (message if cue.startswith(("Action", "Outcome")) else "Action executed.")
    keys = ("outcome", "actions", "invalid", "blocked_repeats", "action_errors")
    assert [progress[k] for k in keys] == [recovery[k] for k in keys]


def test_progress_cue_ignores_focused_in_the_name():
    from types import SimpleNamespace
    from tiny_eyes.v2_demo.episode import _progress_cue
    tree = "[20] textbox 'Focused results'"
    obs = SimpleNamespace(tree=tree, url="https://a.test/", focused=None)
    assert _progress_cue("click('20')", "https://a.test/", tree, obs) is None
    obs.tree = tree + ", focused"
    assert _progress_cue("click('20')", "https://a.test/", tree, obs) == FOCUS_CUE


def _call(bid):
    return f"<tool_call><function=click><parameter=bid>{bid}</parameter></function></tool_call>"


def test_resample_replaces_repeated_action_with_sampled_one(tmp_path, monkeypatch):
    _tools_mode(monkeypatch)
    monkeypatch.setenv("TINY_EYES_RELIABILITY", "resample")
    done = "<tool_call><function=done></function></tool_call>"
    result, gen, browser, *_ = _run(tmp_path, [_call(12), _call(12), _call(12), _call(13), done])
    assert browser.actions == ["click('12')", "click('13')"]
    assert gen.temps == [0.0, 0.0, 0.8, 0.8, 0.0] and gen.temperature == 0.0
    assert result["resampled"] == result["resample_changed"] == 1
    assert "bid>13" in str(gen.calls[-1]) and str(gen.calls[-1]).count("bid>12") == 1  # no extra text


def test_resample_falls_back_when_all_samples_repeat(tmp_path, monkeypatch):
    _tools_mode(monkeypatch)
    monkeypatch.setenv("TINY_EYES_RELIABILITY", "resample")
    result, gen, browser, *_ = _run(tmp_path, [_call(12)] * 9)
    assert browser.actions == ["click('12')"] * 2 and result["outcome"].startswith("stuck")
    assert result["resampled"] == 2 and result["resample_changed"] == 0 and gen.temperature == 0.0


def test_resample_refuses_a_generator_without_temperature(tmp_path, monkeypatch):
    _tools_mode(monkeypatch)
    monkeypatch.setenv("TINY_EYES_RELIABILITY", "resample")
    generator = types.SimpleNamespace(generate=FakeGenerator([_call(12)]).generate)  # no temperature
    with pytest.raises(ValueError, match="temperature"):
        run_episode(_config(), generator, FakeBrowser(), emit=lambda *a, **k: None,
                    stop=threading.Event(), trajectory=TrajectoryWriter(tmp_path, "t1"))
