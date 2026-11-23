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
