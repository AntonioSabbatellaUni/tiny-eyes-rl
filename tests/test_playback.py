import json
from types import SimpleNamespace

from PIL import Image

from tiny_eyes.demo.playback import Recorder, RecordingPolicy, action_audit, boxed, in_scope, render, success
from tiny_eyes.policy import LLMPolicy


def test_recording_wraps_exact_policy_requests(tmp_path, monkeypatch):
    rec = Recorder(tmp_path, 'original', 'example', {})
    rec.current = {'requests': []}
    rec.step_dir = rec.directory
    calls = []
    def complete(self, prompt, max_tokens, stop):
        calls.append(prompt)
        return ('reason', 2, 'stop') if len(calls) == 1 else ('done()', 2, 'stop')
    monkeypatch.setattr(LLMPolicy, '_complete', complete)
    decision = RecordingPolicy('http://test/v1', 'model', 512, 0, recorder=rec).act('EXACT\n<think>')
    assert decision.actions == ['done()']
    assert calls == ['EXACT\n<think>', 'EXACT\n<think>reason\n</think>\n\n']
    for request, prompt in zip(rec.current['requests'], calls):
        assert (tmp_path/request['prompt_file']).read_text() == prompt
    assert json.loads((rec.directory/'record.json').read_text())['agent'] == 'original'


def test_overlay_is_copy_with_resolved_cross():
    image = Image.new('RGB', (100, 100), 'white')
    element = SimpleNamespace(id=27, kind='text', box=(5, 5, 80, 50))
    output = boxed(image, [element], [(40, 40)])
    assert image.getpixel((40, 40)) == (255, 255, 255)
    assert output.getpixel((40, 40)) == (255, 48, 79)
    assert output.getpixel((20, 20))[0] > 200  # Translucent, not an opaque block.


def test_success_and_containment():
    assert success('wikipedia-it', {'url':"https://it.wikipedia.org/wiki/Gabriele_D%27Annunzio"})
    assert success('duckduckgo-html', {'url':'https://html.duckduckgo.com/html/?q=tiny+eyes'})
    assert not success('duckduckgo', {'url':'https://duckduckgo.com/?q=test', 'text':'Verify you are human'})
    assert not success('duckduckgo-html', {'url':'https://html.duckduckgo.com/html/?q=test',
        'text':'Our support email address includes an anonymized error code'})
    assert not success('example', {'url':'https://example.com'})
    assert success('example', {'url':'https://www.iana.org/domains/example'})
    assert in_scope('wikipedia-it', 'https://en.wikipedia.org/wiki/Main_Page')
    assert not in_scope('wikipedia-it', 'https://donate.wikimedia.org/')


def test_demo_loop_recorder_and_decision_cap(tmp_path, monkeypatch):
    import asyncio
    from tiny_eyes.demo.server import Demo, config
    from tiny_eyes.env import Obs
    from tiny_eyes.policy import Decision

    calls = []
    obs = Obs('goal', [], Image.new('RGB', (100, 100), 'white'))
    class Page:
        url = 'https://example.com'
        async def title(self):
            return 'Example Domain'
        def locator(self, selector):
            return self
        async def inner_text(self, **kwargs):
            return 'Example Domain'
    class Slot:
        page, _ref = Page(), []
        async def open(self, *args):
            return obs
        async def step(self, action, **kwargs):
            calls.append(action)
            return SimpleNamespace(obs=obs, done=False, reward=0, error=None)
        async def close(self):
            calls.append('closed')
    class Browser:
        async def slot(self, **kwargs):
            return Slot()
    monkeypatch.setattr(RecordingPolicy, 'act', lambda self, prompt:
                        Decision(['scroll(0, 10)'], 'scroll(0, 10)', 'reason', 2, True, .01))
    cfg = config(dict(mode='url', url=Page.url, goal='goal', seed='42', scaffold_v2='0'), [])
    rec = Recorder(tmp_path, 'trained', 'example', cfg)
    asyncio.run(Demo(Browser(), []).agent('trained', cfg, asyncio.Queue(),
                asyncio.Event(), recorder=rec, max_decisions=2))
    assert calls == ['scroll(0, 10)', 'scroll(0, 10)', 'closed']
    saved = json.loads((rec.directory/'record.json').read_text())
    assert saved['outcome']['steps'] == 2
    assert len(saved['steps']) == 2
    assert saved['steps'][1]['history'][-1] == '(the page did not change after your actions)'
    assert saved['final']['title'] == 'Example Domain'
    (tmp_path/'manifest.json').write_text(json.dumps({'task': '<script>alert(1)</script>'}))
    render(tmp_path)
    document = (tmp_path/'index.html').read_text()
    assert '<script>' not in document and '&lt;script&gt;' in document
    assert 'src="data:image/png;base64,' in document
    assert 'id="trained-step-02"' in document


def test_action_audit_exposes_dropped_done_and_post_navigation():
    step = {'before': {'url': 'https://a'},
            'decision': {'raw': 'fill(25,"q"); click(32); fill(25,"q"); click(32); done()',
                         'actions': ['fill(25,"q")', 'click(32)', 'fill(25,"q")']},
            'actions': [{'action': action, 'after': {'url': url}} for action, url in
                [('fill(25,"q")','https://a'),('click(32)','https://b'),('fill(25,"q")','https://b')]]}
    action_audit(step)
    assert step['raw_action_count'] == 5 and step['executed_action_count'] == 3
    assert step['raw_has_done'] and step['cap_dropped_done']
    assert step['post_nav_action_count'] == step['post_nav_mutating_action_count'] == 1
    assert [a['post_navigation'] for a in step['actions']] == [False, False, True]
    step['decision'] = {'raw': 'fill(25,"q"); click(32); done()',
                        'actions': ['fill(25,"q")','click(32)','done()']}
    step['actions'][-1]['action'] = 'done()'
    action_audit(step)
    assert step['post_nav_action_count'] == 1 and step['post_nav_mutating_action_count'] == 0
    assert not step['cap_dropped_done'] and step['diagnostic_tags'] == []
