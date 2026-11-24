"""Free-URL v2 guard/role behavior; the training stack is pinned byte-for-byte."""

import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from tiny_eyes.demo.scaffold import RepeatGuard, blocked_reason, mark_roles, reply_plan
from tiny_eyes.demo.server import Demo, TRAINED, config
from tiny_eyes.env import Obs
from tiny_eyes.observation import Element
from tiny_eyes.policy import Decision


def test_training_sources_unchanged_and_miniwob_flag_cannot_enable():
    expected = {
        "prompt.py": "b682efcb5f80c9eb27cfabf875d79d943e97b307038c06382bffd996cd5e130d",
        "policy.py": "1517283f76e70d335dd66227857880acc1e6eb61ae511658ff5ad2d8c1f05c9d",
        "actions.py": "080771c82c4ac81354aad4090a03916f76ed934470cd78847835d989dd51b97f",
        "fastenv.py": "49c61dfc2d9b3391d61b95c572cd14f20d4fa1f5229974e48e9f5fe54b8183a8",
        "observation.py": "bf05167147e1173c1b99c1d21861d25b6e5430a7a0869a4567e55c40f545fcee",
        "env.py": "87b8ffc1d32836779461530c4f7f52dbb3a6049cd9e6615a93077af4c07c17fc",
    }
    assert expected
    for name, digest in expected.items():
        assert hashlib.sha256((Path("src/tiny_eyes") / name).read_bytes()).hexdigest() == digest
    assert not config(dict(mode="miniwob", scaffold_v2="1", helpers="1"), TRAINED)["scaffold_v2"]
    assert not config(dict(mode="url", url="https://example.com", goal="g", helpers="0"), [])[
        "scaffold_v2"
    ]


def test_whole_reply_keeps_done_outside_browser_cap():
    browser, terminal, parsed = reply_plan(
        'fill(25,"q"); click(32); fill(25,"q"); click(32); done()'
    )
    assert len(browser) == 4 and terminal
    assert parsed == ['fill(25,"q")', "click(32)", 'fill(25,"q")', "done()"]
    assert reply_plan("done()") == ([], True, ["done()"])
    assert not reply_plan("click(ID)")[
        1
    ]  # Bad arguments become an action error, never a run crash.


def test_roles_order_cap_and_coordinates_preserved():
    es = [
        Element(i + 1, "text", f"plain{i}", 50, 100 + i, (0, 95 + i, 100, 105 + i))
        for i in range(40)
    ]
    es += [
        Element(51, "text/button", "Search", 80, 20, (60, 10, 100, 30)),
        Element(52, "text/text block", "QSearch", 30, 20, (10, 10, 50, 30)),
    ]
    obs = Obs("g", es, Image.new("RGB", (200, 200)))
    out, meta = mark_roles(
        obs,
        [
            dict(role="button", placeholder="", box=(60, 10, 100, 30)),
            dict(role="input", placeholder="Query", box=(0, 0, 55, 40)),
        ],
        1,
    )
    assert len(out.elements) == 30 and meta["text_dropped"] == 12
    assert [e.id for e in out.elements] == list(range(1, 31))
    assert [e.kind for e in out.elements[:2]] == ["text box", "button"]  # training vocabulary
    assert out.elements[0].box == (10, 10, 50, 30) and out.elements[0].label == "QSearch"
    assert obs.elements[-1].id == 52  # No mutation of original observation.
    assert meta["role_counts"] == dict(input=1, button=1, link=0)


def test_one_element_per_real_field_and_placeholder_only_when_unlabelled():
    es = [
        Element(2, "text", "Q", 12, 20, (8, 12, 16, 28)),      # its icon, higher confidence
        Element(1, "text box", "", 60, 20, (5, 5, 115, 35)),   # the field itself
        Element(3, "text", "Cerca", 60, 20, (40, 14, 80, 26)),  # its placeholder text
        Element(4, "text", "body", 60, 150, (10, 140, 110, 160)),
    ]
    obs = Obs("g", es, Image.new("RGB", (200, 200)))
    out, meta = mark_roles(obs, [dict(role="input", placeholder="Cerca", box=(5, 5, 115, 35))], 1)
    assert [(e.kind, e.label) for e in out.elements] == [("text box", "Cerca"), ("text", "body")]
    assert meta["duplicates_dropped"] == 2


def test_repeat_key_uses_pixels_point_and_text_not_local_id():
    obs = Obs("g", [], Image.new("RGB", (10, 10), "white"))
    guard = RepeatGuard()
    key = guard.key(obs, 'fill(1,"q")', [4, 5])
    guard.remember(key, obs, obs, None)
    assert guard.error(guard.key(obs, 'fill(99,"q")', [4, 5]))
    assert not guard.error(guard.key(obs, 'fill(99,"new")', [4, 5]))
    changed = Obs("g", [], Image.new("RGB", (10, 10), "black"))
    assert not guard.error(guard.key(changed, 'fill(1,"q")', [4, 5]))
    assert guard.key(obs, "zoom(1,2,150)", None) is None
    assert guard.key(obs, "click(ID)", None)  # Invalid literal handled by Slot, not the guard.


def test_block_detection_precise_signals():
    assert blocked_reason({}, 403) == "HTTP 403"
    assert blocked_reason({"url": "https://duckduckgo.com/static-pages/home-error/418.html"})
    assert blocked_reason({"text": "If this persists, please email us"})
    assert blocked_reason({"title": "CAPTCHA challenge"})
    assert not blocked_reason({"title": "Hacker News", "text": "An article about captcha research"})


def run_agent(
    monkeypatch, answers, *, navigate=False, initially_blocked=False, late_navigate=False
):
    prompts, calls, events = [], [], []
    image = Image.new("RGB", (100, 100), "white")
    obs = Obs(
        "goal",
        [
            Element(1, "input", "Search", 20, 20, (10, 10, 30, 30)),
            Element(2, "button", "Go", 50, 20, (40, 10, 60, 30)),
        ],
        image,
    )

    class Page:
        url = "https://example.com"
        main_frame = object()

        def on(self, *args):
            pass

        async def title(self):
            return "test"

        def locator(self, *args):
            return self

        async def inner_text(self, **kwargs):
            return "If this persists" if initially_blocked else "test"

        async def evaluate(self, code):
            return None

    class Slot:
        page = Page()
        _ref = []

        async def open(self, *args):
            return obs

        async def step(self, action, same_reply=False):
            calls.append(action)
            if not same_reply:
                self._ref = self._obs.elements
            if navigate and action.startswith("click("):
                self.page.url = "https://example.com/new"
            return SimpleNamespace(obs=obs, done=False, reward=0, error=None)

        async def _perceive(self):
            return obs

        async def close(self):
            calls.append("closed")

    class Browser:
        async def slot(self, **kwargs):
            return Slot()

    class Policy:
        def __init__(self, *args):
            pass

        def act(self, prompt):
            prompts.append(prompt)
            raw = answers[min(len(prompts) - 1, len(answers) - 1)]
            return Decision([], raw, "reason", 1, True, 0.01)

    class Queue:
        def put_nowait(self, row):
            events.append(row)

    async def roles(obs, page):
        if late_navigate and calls:
            page.url = "https://example.com/new"
        return obs, dict(role_counts={"input": 1})

    monkeypatch.setattr("tiny_eyes.demo.server.LLMPolicy", Policy)
    monkeypatch.setattr("tiny_eyes.demo.server.role_observation", roles)
    cfg = config(dict(mode="url", url=Page.url, goal="goal", seed="42"), [])
    asyncio.run(
        Demo(Browser(), []).agent("trained", cfg, Queue(), asyncio.Event(), max_decisions=3)
    )
    return prompts, calls, events


def test_navigation_skips_stale_batch_and_defers_done(monkeypatch):
    prompts, calls, events = run_agent(
        monkeypatch,
        ['fill(1,"q"); click(2); fill(1,"q"); click(2); done()', "done()"],
        navigate=True,
    )
    assert calls == ['fill(1,"q")', "click(2)", "closed"]
    assert events[-1]["steps"] == 2 and events[-1]["outcome"] == "agent finished (unscored)"
    assert any("2 actions skipped: page changed" in e.get("skipped_note", "") for e in events)
    assert len(prompts) == 2
    assert "you wrote done() before seeing the result" in prompts[1]
    assert "page changed to test (https://example.com/new)" in prompts[1]


def test_skip_note_and_decision_history_reach_next_prompt(monkeypatch):
    prompts, calls, events = run_agent(
        monkeypatch, ['click(2); fill(1,"q")', "done()"], navigate=True
    )
    assert "(1 actions skipped: page changed)" in prompts[1]
    assert "[decision 1] click(2)" in prompts[1]
    assert calls == ["click(2)", "closed"]


def test_repeat_guard_reports_error_without_executing(monkeypatch):
    prompts, calls, events = run_agent(monkeypatch, ["click(2)"])
    assert calls == ["click(2)", "closed"]
    assert sum(e["kind"] == "guard" for e in events) == 2
    assert "Repeat guard:" in prompts[2]
    assert events[-1]["action_count"] == 1


def test_blocked_initial_page_has_no_model_or_actions(monkeypatch):
    prompts, calls, events = run_agent(monkeypatch, ["done()"], initially_blocked=True)
    assert not prompts and calls == ["closed"]
    assert events[-1]["outcome"] == "blocked" and events[-1]["steps"] == 0


def test_navigation_during_role_await_stops_remaining_actions(monkeypatch):
    prompts, calls, events = run_agent(
        monkeypatch, ['click(2); fill(1,"q"); done()', "done()"], late_navigate=True
    )
    assert calls == ["click(2)", "closed"]
    assert events[-1]["outcome"] == "agent finished (unscored)"
    assert any("page changed" in e.get("skipped_note", "") for e in events)


def test_done_without_navigation_ends_and_ignores_later_actions(monkeypatch):
    prompts, calls, events = run_agent(monkeypatch, ["done(); click(2)"], navigate=True)
    assert calls == ["closed"] and len(prompts) == 1
    assert events[-1]["outcome"] == "agent finished (unscored)"
    assert reply_plan("done(); click(2)") == ([], True, ["done()"])


def test_button_nearest_the_field_follows_it():
    es = [
        Element(1, "text", "Set As Default", 500, 700, (450, 690, 550, 710)),
        Element(2, "text", "Search", 220, 20, (200, 10, 240, 30)),
        Element(3, "text box", "", 100, 20, (10, 10, 190, 30)),
    ]
    obs = Obs("g", es, Image.new("RGB", (800, 800)))
    out, _ = mark_roles(obs, [dict(role="button", placeholder="", box=(450, 690, 550, 710)),
                              dict(role="button", placeholder="", box=(200, 10, 240, 30)),
                              dict(role="input", placeholder="q", box=(10, 10, 190, 30))], 1)
    assert [e.label for e in out.elements] == ["q", "Search", "Set As Default"]


def test_unlabelled_kept_button_gets_duplicate_text_or_dom_name():
    es = [
        Element(1, "button", "", 100, 20, (60, 5, 140, 35)),      # button frame, no text
        Element(2, "text", "Ricerca", 100, 20, (75, 12, 125, 28)),  # its OCR text
        Element(3, "button", "", 300, 20, (260, 5, 340, 35)),
    ]
    obs = Obs("g", es, Image.new("RGB", (400, 100)))
    out, _ = mark_roles(obs, [dict(role="button", name="Go", placeholder="", box=(60, 5, 140, 35)),
                              dict(role="button", name="Vai", placeholder="", box=(260, 5, 340, 35))], 1)
    assert sorted(e.label for e in out.elements) == ["Ricerca", "Vai"]


def test_same_row_button_beats_closer_button_below():
    es = [
        Element(1, "text box", "", 580, 47, (300, 30, 860, 64)),
        Element(2, "text", "Ricerca", 1107, 48, (1070, 35, 1140, 60)),
        Element(3, "text", "Menu", 174, 221, (150, 210, 200, 232)),
    ]
    obs = Obs("g", es, Image.new("RGB", (1300, 400)))
    out, _ = mark_roles(obs, [dict(role="input", placeholder="q", box=(300, 30, 860, 64)),
                              dict(role="button", placeholder="", box=(150, 210, 200, 232)),
                              dict(role="button", placeholder="", box=(1070, 35, 1140, 60))], 1)
    assert [e.label for e in out.elements[:2]] == ["q", "Ricerca"]


def test_done_after_actions_without_navigation_is_deferred(monkeypatch):
    prompts, calls, events = run_agent(monkeypatch, ['fill(1,"q"); click(2); done()', "done()"])
    assert calls == ['fill(1,"q")', "click(2)", "closed"] and len(prompts) == 2
    assert "page is still" in prompts[1] and "call done() again" in prompts[1]
    assert events[-1]["steps"] == 2 and events[-1]["outcome"] == "agent finished (unscored)"


def test_done_in_reply_to_confirmation_ends_without_rerunning_plan(monkeypatch):
    prompts, calls, events = run_agent(
        monkeypatch, ['fill(1,"q"); click(2); done()', 'fill(1,"q"); click(2); done()'])
    assert calls == ['fill(1,"q")', "click(2)", "closed"] and len(prompts) == 2
    assert events[-1]["steps"] == 2 and events[-1]["outcome"] == "agent finished (unscored)"
