"""Pure demo boundaries and SSE formatting need neither browser nor model."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from tiny_eyes.demo.server import TRAINED, Demo, click_point, config, event, observation
from tiny_eyes.env import Obs
from tiny_eyes.observation import Element


def test_sse_is_single_frame_with_escaped_newlines():
    data = {'kind': 'decision', 'thinking': 'one\ntwo\n\ndata: fake', 'label': '→'}
    encoded = event(data)
    assert encoded.count(b'\n') == 2
    assert json.loads(encoded.decode()[6:].strip()) == data


def test_config_validates_mode_seed_task_and_free_url():
    assert config({}, TRAINED)['agent'] == 'both'
    assert config({'seed': '42'}, TRAINED)['seed'] == 42
    for bad in ({'seed': '-1'}, {'seed': 'bad'}, {'task': '../foo'}, {'agent': 'other'},
                {'mode': 'url', 'url': 'file:///etc/passwd', 'goal': 'read'},
                {'mode': 'url', 'url': 'https://example.com', 'goal': ''}):
        with pytest.raises(ValueError):
            config(bad, TRAINED)
    assert config({'mode': 'url', 'url': 'https://example.com', 'goal': 'click'}, TRAINED)


def test_click_marker_uses_action_coordinates_without_mutating_screenshot():
    el = Element(1, 'text', 'More information', 40, 20, (0, 10, 80, 30))
    assert click_point('click(1)', [el]) == [40, 20]
    assert click_point('click(999)', [el]) is None
    assert click_point('zoom(1, 2, 200)', [el]) is None
    obs = Obs('goal', [el], Image.new('RGB', (100, 50), 'white'))
    out = observation(obs, [40, 20])
    assert out['image'].startswith('iVBOR')
    assert obs.screenshot.getpixel((40, 20)) == (255, 255, 255)


def test_free_url_step_does_not_read_miniwob_state():
    from tiny_eyes.fastenv import Slot

    async def run():
        async def no_op(*args):
            pass
        async def forbidden(*args):
            raise AssertionError('MiniWoB state must not be read on free URLs')
        obs = Obs('goal', [], Image.new('RGB', (10, 10)))
        slot = Slot(SimpleNamespace(settle_ms=0), None,
                    SimpleNamespace(evaluate=forbidden), 2)
        slot._obs = obs
        slot._run = no_op
        async def perceive():
            return obs
        slot._perceive = perceive
        result = await slot.step('press("Enter")')
        assert result.reward == 0 and not result.done
        assert (await slot.step('done()')).done
    asyncio.run(run())


def test_stopped_agent_never_calls_policy(monkeypatch):
    async def run():
        obs = Obs('goal', [], Image.new('RGB', (10, 10)))
        class Slot:
            async def reset(self, *args):
                return obs
            async def close(self):
                pass
        class Browser:
            async def slot(self, **kwargs):
                return Slot()
        q, stopped = asyncio.Queue(), asyncio.Event()
        stopped.set()
        demo = Demo(Browser(), TRAINED)
        await demo.agent('original', config({'seed': '1'}, TRAINED), q, stopped)
        data = []
        while not q.empty():
            data.append(q.get_nowait())
        assert data[-1]['outcome'] == 'stopped'
        assert not any(d['kind'] == 'decision' for d in data)
    asyncio.run(run())


def test_analysis_uses_each_slots_viewport():
    from tiny_eyes.fastenv import OBS_SCALE, Slot

    async def run():
        async def describe(img):
            return {'objects': [{'name': 'button', 'bbox': [0, 0, 1000, 1000]}]}, 0.1
        browser = SimpleNamespace(perception=SimpleNamespace(describe=describe))
        for width, height in [(332, 214), (800, 500)]:
            slot = Slot(browser, None, SimpleNamespace(
                viewport_size={'width': width, 'height': height}), 8)
            slot._hires = Image.new('RGB', (round(width*4.5), round(height*4.5)))
            obs = await slot._analyse('goal')
            assert obs.screenshot.size == (round(width*OBS_SCALE), round(height*OBS_SCALE))
            assert obs.elements[0].x == round(width*OBS_SCALE/2)
            assert obs.elements[0].y == round(height*OBS_SCALE/2)
    asyncio.run(run())


def test_observation_carries_mirage_boxes():
    from PIL import Image

    from tiny_eyes.demo.server import observation
    from tiny_eyes.env import Obs
    from tiny_eyes.observation import Element

    els = [Element(1, "text/text box", "Submit", 50, 40, (30, 30, 70, 50))]
    d = observation(Obs("g", els, Image.new("RGB", (498, 321))), point=(50, 40))
    assert d["size"] == [498, 321]
    assert d["boxes"] == [{"id": 1, "kind": "text/text box", "label": "Submit", "box": [30, 30, 70, 50]}]


def test_run_log_removes_images_inherits_metadata_and_reloads(tmp_path, capsys):
    from tiny_eyes.demo.run_log import RunLog

    log = RunLog(tmp_path)
    log.append('r1', {'kind': 'start', 'agent': 'both', 'mode': 'url',
                     'url': 'https://example.com', 'goal': 'click', 'seed': 42, 'task': '',
                     'helpers': True, 'scaffold_v2': True})
    log.append('r1', {'kind': 'observation', 'agent': 'original', 'step': 0,
                     'image': 'SECRET_BASE64', 'elements': 'line\nnext',
                     'action': 'click(1)', 'error': 'bad target'})
    log.append('r1', {'kind': 'outcome', 'agent': 'original', 'steps': 1,
                     'outcome': 'stopped', 'seconds': 1.2, 'reward': None})
    log.append('r1', {'kind': 'complete'})
    rows = [json.loads(s) for s in log.path.read_text().splitlines()]
    assert len(rows) == 4 and 'SECRET_BASE64' not in log.path.read_text()
    assert rows[1]['goal'] == 'click' and rows[1]['url'] == 'https://example.com'
    assert rows[1]['helpers'] is True and rows[1]['scaffold_v2'] is True
    assert rows[1]['timestamp'] and rows[1]['step'] == 0
    assert rows[1]['actions'] == ['click(1)'] and rows[1]['errors'] == ['bad target']
    assert RunLog(tmp_path).recent()[0]['agents']['original']['outcome'] == 'stopped'
    assert 'start url' in capsys.readouterr().out


def test_run_log_retains_only_last_runs_and_marks_interrupted(tmp_path):
    from tiny_eyes.demo.run_log import RunLog

    log = RunLog(tmp_path, keep=2)
    for i in range(4):
        log.append(str(i), {'kind': 'start', 'agent': 'original', 'mode': 'miniwob',
                            'task': 'click-button', 'seed': i})
    assert [r['run_id'] for r in log.recent()] == ['3', '2']
    assert {json.loads(s)['run_id'] for s in log.path.read_text().splitlines()} == {'2', '3'}
    assert RunLog(tmp_path).recent()[0]['status'] == 'interrupted'


def test_maintenance_gate_and_recent_runs_without_browser(tmp_path):
    from tiny_eyes.demo.run_log import RunLog

    async def run():
        demo = Demo(None, TRAINED, RunLog(tmp_path))
        server = await asyncio.start_server(demo.handle, '127.0.0.1', 0)
        port = server.sockets[0].getsockname()[1]
        async def request(method, path):
            reader, writer = await asyncio.open_connection('127.0.0.1', port)
            writer.write(f'{method} {path} HTTP/1.1\r\nHost: localhost\r\n\r\n'.encode())
            await writer.drain()
            raw = await reader.read()
            writer.close()
            return raw.split(b'\r\n', 1)[0], json.loads(raw.split(b'\r\n\r\n')[1])
        async with server:
            assert (await request('GET', '/api/status'))[1]['active'] == []
            demo.active['busy'] = asyncio.Event()
            assert b'409' in (await request('POST', '/api/maintenance'))[0]
            demo.active.clear()
            assert (await request('POST', '/api/maintenance'))[1]['maintenance']
            assert b'409' in (await request('GET', '/api/run?id=test'))[0]
            assert (await request('GET', '/api/runs'))[1] == []
            assert not (await request('POST', '/api/maintenance?enabled=0'))[1]['maintenance']
    asyncio.run(run())


def test_run_log_recovers_from_partial_tail(tmp_path):
    from tiny_eyes.demo.run_log import RunLog

    (tmp_path / 'runs.jsonl').write_text('{"partial":')
    log = RunLog(tmp_path)
    log.append('new', {'kind': 'start', 'agent': 'original', 'mode': 'miniwob',
                       'task': 'click-button'})
    assert RunLog(tmp_path).recent()[0]['run_id'] == 'new'


def test_helpers_gated_to_free_url_and_explicit_off():
    assert not config({'helpers': '1'}, TRAINED)['helpers']
    params = {'mode': 'url', 'url': 'https://example.com', 'goal': 'search'}
    assert config(params, TRAINED)['helpers']
    assert not config({**params, 'helpers': '0'}, TRAINED)['helpers']


def test_helper_pixels_typing_and_focus_format():
    from tiny_eyes.demo.helpers import field_line, pixel_hash, policy_text, typed

    image = Image.new('RGB', (1920, 1200), 'white')
    assert pixel_hash(image) == pixel_hash(image.copy())
    changed = image.copy()
    changed.putpixel((1, 1), (0, 0, 0))
    assert pixel_hash(image) != pixel_hash(changed)
    assert typed(['click(1)', 'fill(2, "Gabriele")'])
    assert typed(['type("hello")'])
    assert not typed(['press("Enter")', 'invalid'])
    note = field_line({'tag': 'input', 'type': 'search', 'placeholder': 'Cerca',
                       'value': "Gabriele d'Annunzio"})
    assert note == '(focused field: <input type=search placeholder="Cerca"> contains "Gabriele d\'Annunzio")'
    assert field_line(None) == '(no text field is focused)'
    obs = Obs('goal', [], image)
    assert policy_text(obs, False, note) == obs.text
    assert '1920x1200' in policy_text(obs, True, note)
    assert policy_text(obs, True, note).endswith(note)


@pytest.mark.parametrize('enabled', [False, True])
def test_free_helpers_count_decisions_and_feed_next_prompt(monkeypatch, enabled):
    from tiny_eyes.demo.helpers import NO_CHANGE
    from tiny_eyes.policy import Decision

    prompts, options, calls = [], [], []
    obs = Obs('goal', [], Image.new('RGB', (1920, 1200), 'white'))
    class Page:
        url = 'https://example.com'
        async def evaluate(self, code):
            assert enabled and 'document.activeElement' in code
            return None
    class Slot:
        page, _ref = Page(), []
        async def open(self, *args):
            return obs
        async def step(self, action, same_reply=False):
            calls.append((action, same_reply))
            return SimpleNamespace(obs=obs, done=False, reward=0, error=None)
        async def close(self):
            pass
    class Browser:
        async def slot(self, **kwargs):
            options.append(kwargs)
            return Slot()
    class Policy:
        def __init__(self, *args):
            pass
        def act(self, prompt):
            prompts.append(prompt)
            return Decision(['fill(1, "x")', 'click(1)', 'press("Enter")'], '', '', 0, True, 0)
    monkeypatch.setattr('tiny_eyes.demo.server.LLMPolicy', Policy)
    async def run():
        q = asyncio.Queue()
        cfg = config({'mode': 'url', 'url': Page.url, 'goal': 'goal', 'seed': '42',
                      'helpers': '1' if enabled else '0', 'scaffold_v2': '0'}, TRAINED)
        await Demo(Browser(), TRAINED).agent('trained', cfg, q, asyncio.Event())
        rows = []
        while not q.empty():
            rows.append(q.get_nowait())
        assert rows[-1]['steps'] == 15 and rows[-1]['action_count'] == 45
        assert rows[-1]['outcome'] == 'step limit (unscored)'
        assert len([r for r in rows if r['kind'] == 'feedback']) == (15 if enabled else 0)
    asyncio.run(run())
    assert len(prompts) == 15 and len(calls) == 45
    assert options == ([{'max_steps': 10000, 'viewport': {'width': 1280, 'height': 800},
                         'dsf': 1.5}] if enabled else
                       [{'max_steps': 10000, 'viewport': {'width': 800, 'height': 500}}])
    assert (NO_CHANGE in prompts[1]) == enabled
    assert ('(no text field is focused)' in prompts[1]) == enabled
    assert [x[1] for x in calls[:3]] == [False, True, True]


def test_miniwob_prompt_and_action_budget_remain_training_equivalent(monkeypatch):
    from tiny_eyes.policy import Decision
    from tiny_eyes.prompt import chat_prompt, sample_variant

    prompts, options = [], []
    obs = Obs('Click button', [Element(23, 'webpage', '', 200, 150, (0, 0, 498, 321))],
              Image.new('RGB', (498, 321), 'white'))
    class Slot:
        async def reset(self, *args):
            return obs
        async def step(self, *args, **kwargs):
            return SimpleNamespace(obs=obs, done=True, reward=1, error=None)
        async def close(self):
            pass
    class Browser:
        async def slot(self, **kwargs):
            options.append(kwargs)
            return Slot()
    class Policy:
        def __init__(self, *args):
            pass
        def act(self, prompt):
            prompts.append(prompt)
            return Decision(['done()'], '', '', 0, True, 0)
    monkeypatch.setattr('tiny_eyes.demo.server.LLMPolicy', Policy)
    async def run():
        cfg = config({'seed': '42', 'helpers': '1'}, TRAINED)
        await Demo(Browser(), TRAINED).agent('original', cfg, asyncio.Queue(), asyncio.Event())
    asyncio.run(run())
    variant, fmt = sample_variant(42, True)
    assert prompts == [chat_prompt(obs.goal, obs.text, [], variant, fmt, 42)]
    assert options == [{'max_steps': 8}]
    assert '<webpage>' in prompts[0]  # the demo-only filter never alters MiniWoB


def test_giant_filter_and_semantic_action_labels_keep_ids():
    from tiny_eyes.demo.helpers import filter_observation, labelled_action, policy_text

    giant = Element(23, 'webpage', '', 500, 400, (0, 0, 1920, 1200))
    search = Element(31, 'text', 'Cerca in Wikipedia', 600, 50, (400, 30, 800, 70))
    box = Element(42, 'text box', '', 900, 50, (850, 30, 950, 70))
    obs = Obs('search', [giant, search, box], Image.new('RGB', (1920, 1200)))
    filtered = filter_observation(obs)
    assert [e.id for e in filtered.elements] == [31, 42]
    assert [e.id for e in obs.elements] == [23, 31, 42]  # no in-place/global mutation
    assert '<webpage>' not in policy_text(filtered, True)
    assert '(element ids are renumbered at every observation)' in policy_text(filtered, True)
    assert labelled_action('click(31)', filtered.elements) == 'click(31) ["Cerca in Wikipedia"]'
    assert labelled_action('fill(42, "x")', filtered.elements) == 'fill(42, "x") [<text box>]'
    assert labelled_action('click(23)', filtered.elements).endswith('[id not in this observation]')


def test_progressive_frame_precedes_mirage_and_keeps_policy_pixels():
    from tiny_eyes.demo.server import progressive_observation
    from tiny_eyes.fastenv import Slot

    async def run():
        order = []
        hi = Image.new('RGB', (3840, 2400), 'white')
        slot = Slot(None, None, None, 8)
        slot._goal = 'goal'
        async def shot():
            return hi
        async def analyse(*args):
            order.append('mirage')
            return 'done'
        slot._shot, slot._analyse = shot, analyse
        def preview(image):
            order.append('preview')
            data = progressive_observation(image, {'width': 1280, 'height': 800}, 'goal')
            assert data['size'] == [1920, 1200] and data['boxes'] == []
        slot.on_screenshot = preview
        assert await slot._perceive() == 'done'
        assert order == ['preview', 'mirage']
        assert hi.getpixel((1, 1)) == (255, 255, 255)
    asyncio.run(run())
