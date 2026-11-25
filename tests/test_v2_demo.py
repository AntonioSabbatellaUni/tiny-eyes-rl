"""v2 demo wiring: parser, prompt rules, screenshot-on-request, stop/stuck guards, trajectories.

Uses fakes for the model and the browser, so these run in the tiny-eyes-env image without
torch, transformers or Playwright.
"""
import base64
import io
import json
import threading

import pytest

from tiny_eyes.v2_demo import generate as gen
from tiny_eyes.v2_demo.browser import Observation, find_chromium
from tiny_eyes.v2_demo.episode import (MAX_SCREENSHOTS, EpisodeConfig,
                                       run_episode)
from tiny_eyes.v2_demo.server import (ModelRegistry, comparison_configs, episode_config,
                                      parse_model_specs)
from tiny_eyes.v2_demo.compare import export_html
from tiny_eyes.v2_demo.trajectory import TrajectoryWriter
from tiny_eyes.v2_policy import SYSTEM
from tiny_eyes.v2_prompt_variants import SYSTEM_INITIAL

TREE = "RootWebArea 'Example'\n\t[12] link 'More information'\n\t[13] button 'Search'"
PNG = b"\x89PNG\r\n\x1a\nfake-png-bytes"


class FakeGenerator:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, messages, *, max_new_tokens, seed):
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


def test_config_rejects_bad_url_goal_and_limits():
    for bad in [dict(url="file:///etc/passwd"), dict(url="https://"), dict(goal="  "),
                dict(max_steps=0), dict(max_new_tokens=5000)]:
        with pytest.raises(ValueError):
            _config(**bad)


def test_valid_bid_action_is_executed_and_system_prompt_is_frozen(tmp_path):
    summary, generator, browser, _, events = _run(tmp_path, ["click('12')", "done()"],
                                                  screenshot_policy="on_demand")
    assert browser.actions == ["click('12')"]
    assert summary["outcome"] == "agent finished" and summary["actions"] == 1
    assert generator.calls[0][0] == {"role": "system", "content": SYSTEM}
    assert any(kind == "decision" and d["valid"] for kind, d in events)


def test_default_policy_gives_one_initial_screenshot_with_the_first_prompt(tmp_path):
    summary, generator, browser, trajectory, events = _run(tmp_path, ["click('12')", "done()"])
    assert generator.calls[0][0] == {"role": "system", "content": SYSTEM_INITIAL}
    assert [len(_images(m)) for m in generator.calls] == [1, 0]
    assert _images(generator.calls[0])[0]["png"] == PNG
    assert browser.screenshots == 1 and summary["screenshots"] == 1
    assert [d["initial"] for k, d in events if k == "screenshot"] == [True]
    assert any(r.get("type") == "initial_screenshot" for r in _records(trajectory))
    assert _config().screenshot_policy == "initial+on_demand"


def test_initial_screenshot_counts_against_the_cap_and_requests_follow(tmp_path):
    summary, generator, browser, _, _ = _run(
        tmp_path, ["get_screenshot()", "get_screenshot()", "done()"], max_steps=5)
    assert [len(_images(m)) for m in generator.calls] == [1, 1, 1]  # initial, then each request
    assert browser.screenshots == 3 and summary["screenshots"] == 3
    last_text = [part for part in generator.calls[-1][-1]["content"] if part["type"] == "text"][0]
    assert "screenshot limit" not in last_text["text"]


def test_screenshot_policy_rejects_unknown_names():
    with pytest.raises(ValueError, match="screenshot_policy"):
        _config(screenshot_policy="always")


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
                               browser=FakeBrowser(errors=["", ""]),
                               screenshot_policy="on_demand")
    assert browser.screenshots == 0


def test_screenshot_requests_are_capped(tmp_path):
    replies = ["get_screenshot()"] * (MAX_SCREENSHOTS + 2) + ["done()"]  # initial one included
    summary, generator, browser, _, _ = _run(tmp_path, replies, max_steps=len(replies))
    assert browser.screenshots == MAX_SCREENSHOTS
    assert summary["screenshots"] == MAX_SCREENSHOTS
    assert "screenshot limit" in generator.calls[-1][-1]["content"][0]["text"]


def test_past_turns_keep_one_summary_line_not_the_tree(tmp_path):
    _, generator, _, _, _ = _run(tmp_path, ["click('12')", "done()"])
    second = generator.calls[1]
    history_user = [m for m in second if m["role"] == "user"][0]["content"]
    assert history_user.startswith("[earlier page omitted: https://example.com/")
    assert "action taken: click('12')]" in history_user
    assert "[12] link" not in history_user
    assert "[12] link" in second[-1]["content"][0]["text"]


def test_same_action_three_times_is_stuck_not_executed(tmp_path):
    summary, _, browser, _, _ = _run(tmp_path, ["click('12')"] * 5, max_steps=5)
    assert browser.actions == ["click('12')", "click('12')"]
    assert summary["outcome"].startswith("stuck:")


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
    with pytest.raises(ValueError):
        parse_model_specs(["no-equals-sign"])


def test_episode_config_from_query_uses_first_model_by_default():
    registry = ModelRegistry({"base": "runs/v2-smoke/hf"})
    cfg = episode_config({"url": "https://example.com", "goal": " find it ", "id": "r-1"},
                         registry)
    assert cfg.model == "base" and cfg.goal == "find it" and cfg.max_steps == 12
    with pytest.raises(ValueError):
        episode_config({"url": "https://example.com", "goal": "x", "id": "r", "model": "nope"},
                       registry)


def test_find_chromium_respects_override(monkeypatch):
    monkeypatch.setenv("V2_CHROMIUM_PATH", "/opt/chromium/bin/chrome")
    assert find_chromium() == "/opt/chromium/bin/chrome"


def test_episode_config_accepts_seeded_miniwob_and_rejects_bad_task():
    cfg = episode_config({"id": "mw-1", "task": "browsergym/miniwob.click-button",
                          "seed": "42", "max_steps": "9"},
                         ModelRegistry({"original": "local"}))
    assert cfg.task == "browsergym/miniwob.click-button"
    assert cfg.seed == 42 and cfg.max_steps == 9
    with pytest.raises(ValueError, match="MiniWoB"):
        EpisodeConfig(url="", goal="", run_id="x", task="browsergym/miniwob/../bad")


def test_comparison_configs_share_start_and_require_two_models():
    models = ModelRegistry({"original": "base", "trained": "step20"})
    cfgs = comparison_configs({"id": "pair", "task": "browsergym/miniwob.click-button",
                               "seed": "42", "max_steps": "10"}, models)
    assert [cfg.model for cfg in cfgs] == ["original", "trained"]
    assert all(cfg.task == cfgs[0].task and cfg.seed == 42 and cfg.max_steps == 10 for cfg in cfgs)
    with pytest.raises(ValueError, match="two configured models"):
        comparison_configs({"id": "pair"}, ModelRegistry({"only": "base"}))


def test_step_preview_is_post_action_and_display_only(tmp_path):
    class PreviewBrowser(FakeBrowser):
        def display_screenshot(self):
            return f"preview after {len(self.actions)}".encode()

    browser = PreviewBrowser(errors=["", "element disappeared"])
    summary, generator, _, _, events = _run(
        tmp_path, ["click('12')", "invalid", "click('13')", "done()"], browser=browser)
    steps = [data for kind, data in events if kind == "step"]
    assert [step["executed"] for step in steps] == [True, False, True, False]
    assert [step["valid"] for step in steps] == [True, False, True, True]
    assert steps[1]["reply"] == "invalid"
    assert steps[2]["action_error"] == "element disappeared"
    assert [base64.b64decode(step["image"]) for step in steps if "image" in step] == [
        b"preview after 1", b"preview after 2"]
    assert steps[0]["mime"] == "image/jpeg"
    assert [len(_images(call)) for call in generator.calls] == [1, 0, 0, 0]
    assert summary["screenshots"] == 1


def test_static_export_inlines_webp_screenshot(tmp_path):
    from PIL import Image

    png = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(png, format="PNG")
    out = tmp_path / "comparison.html"
    export_html([{"agents": [{"name": "Original", "events": [
        {"kind": "screenshot", "step": 0,
         "image": base64.b64encode(png.getvalue()).decode()},
        {"kind": "step", "step": 1, "action": "click('12')", "executed": True,
         "valid": True, "image": base64.b64encode(png.getvalue()).decode()}]}]}], out)
    text = out.read_text()
    assert text.count('"mime": "image/webp"') == 2
    assert "renderColumn(column,a.events,step,false)" in text
    assert "if(e.executed)actions.append" in text
    assert "https://" not in text


def test_episode_stops_on_browsergym_task_terminal(tmp_path):
    class TerminalBrowser(FakeBrowser):
        done = False
        terminal_outcome = "task complete"

        def step(self, action):
            self.actions.append(action)
            self.done = True
            return self._obs()

    summary, _, _, _, _ = _run(tmp_path, ["click('12')"], browser=TerminalBrowser())
    assert summary["outcome"] == "task complete"
    assert summary["actions"] == 1


def test_remote_webshop_session_uses_test_lease_and_returns_reward(monkeypatch):
    from tiny_eyes.train import v2_env
    from tiny_eyes.v2_demo.browser import RemoteWebShopSession

    class FakeRemote:
        def __init__(self, base, token=None):
            assert base == "http://env.test"
            self.base, self.reward, self.action = base, 0.0, None

        async def reset(self, task, seed, split):
            assert (task, seed, split) == ("webshop/goal0", 7, "test")
            return [{"type": "observation", "goal": "Buy a blue item", "tree": TREE,
                     "url": "http://shop.test"}]

        async def request(self, payload):
            self.action = payload["action"]
            self.reward = 1.0
            return [{"type": "observation", "goal": "Buy a blue item", "tree": TREE,
                     "url": "http://shop.test"}]

        async def close(self):
            return None

    monkeypatch.setattr(v2_env, "RemoteEnv", FakeRemote)
    monkeypatch.setenv("TINY_EYES_V2_ENV_URL", "http://env.test")
    session = RemoteWebShopSession("webshop/goal0", 7)
    assert session.observe().tree == TREE
    session.step("click('12')")
    assert session.env.action == "click('12')"
    assert session.probe()["wob_reward"] == 1.0
    session.close()


def test_remote_miniwob_session_supplies_seeded_screenshots_and_reward(monkeypatch):
    import base64
    from tiny_eyes.train import v2_env
    from tiny_eyes.v2_demo.browser import RemoteMiniWoBSession

    class FakeRemote:
        def __init__(self, base, token=None):
            self.base, self.reward, self.over, self.terminated = base, 0.0, False, False

        async def reset(self, task, seed, split):
            assert (task, seed, split) == ("browsergym/miniwob.click-button", 42, "test")
            return [{"type": "observation", "goal": "Click Submit", "tree": TREE,
                     "url": "http://mini.test"}]

        async def request(self, payload):
            if payload["kind"] == "screenshot":
                return [{"type": "screenshot", "png": base64.b64encode(PNG).decode()},
                        {"type": "observation", "goal": "Click Submit", "tree": TREE,
                         "url": "http://mini.test"}]
            self.reward, self.over, self.terminated = 1.0, True, True
            return [{"type": "result", "reward": 1.0}]

        async def close(self):
            return None

    monkeypatch.setattr(v2_env, "RemoteEnv", FakeRemote)
    monkeypatch.setenv("TINY_EYES_V2_ENV_URL", "http://env.test")
    session = RemoteMiniWoBSession("browsergym/miniwob.click-button", 42)
    assert session.screenshot_png() == PNG
    session.step("click('12')")
    assert session.done and session.probe()["wob_reward"] == 1.0
    session.close()
