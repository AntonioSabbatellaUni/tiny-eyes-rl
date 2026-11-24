"""Offline playback recorder for Demo.agent. Evaluation DOM reads never enter its prompts."""
import base64
from dataclasses import asdict
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import time
from urllib.parse import parse_qs, unquote, urlsplit

from PIL import Image, ImageDraw, ImageFont

from tiny_eyes.policy import LLMPolicy, extract_actions

TASKS = [
    ('wikipedia-it', 'https://it.wikipedia.org/wiki/Pagina_principale',
     "cerca la pagina di Gabriele D'Annunzio"),
    ('wikipedia-en', 'https://en.wikipedia.org/wiki/Main_Page', 'search for Alan Turing'),
    ('duckduckgo-html', 'https://html.duckduckgo.com/html/',
     'search for tiny eyes reinforcement learning'),
    ('duckduckgo', 'https://duckduckgo.com/', 'search for tiny eyes reinforcement learning'),
    ('example', 'https://example.com', 'open the More information link'),
    ('hackernews', 'https://news.ycombinator.com', 'open the new page'),
]
TAGS = {'wrong-target', 'target-not-in-obs', 'label-ambiguous', 'stale-id',
        'premature-done', 'parse-error', 'think-cutoff', 'page-blocked', 'nav-drift', 'ok',
        'cap-dropped-done', 'post-nav-actions'}


def blocked(state):
    text = (state.get('title', '') + '\n' + state.get('text', '')).casefold()
    return any(s in text for s in ('unfortunately, bots use duckduckgo too',
        'please complete the following challenge', 'verify you are human',
        'confirm you are a human', 'access denied', 'just a moment...',
        'our support email address includes an anonymized error code'))


def success(task, state):
    """Provided URL criteria, with an explicit challenge-page veto."""
    if blocked(state):
        return False
    url = urlsplit(state.get('url', ''))
    host, path = url.hostname or '', unquote(url.path)
    if task == 'wikipedia-it':
        return host.endswith('wikipedia.org') and 'annunzio' in unquote(url.geturl()).casefold()
    if task == 'wikipedia-en':
        return host.endswith('wikipedia.org') and 'Alan_Turing' in unquote(url.geturl())
    if task.startswith('duckduckgo'):
        return host.endswith('duckduckgo.com') and bool(parse_qs(url.query).get('q', [''])[0])
    if task == 'example':
        return host == 'iana.org' or host.endswith('.iana.org')
    return host == 'news.ycombinator.com' and path.rstrip('/') == '/newest'


def in_scope(task, url):
    """Bench containment only: no unrelated forms after navigation drifts off the task sites."""
    host = urlsplit(url).hostname or ''
    if task.startswith('wikipedia'):
        return host.endswith('.wikipedia.org') or host == 'wikipedia.org'
    if task.startswith('duckduckgo'):
        return host == 'duckduckgo.com' or host.endswith('.duckduckgo.com')
    if task == 'example':
        return host in ('example.com', 'iana.org') or host.endswith('.iana.org')
    return host == 'news.ycombinator.com'


async def page_state(page, text=False):
    state = {'url': page.url, 'title': '', 'text': ''}
    try:
        state['title'] = await page.title()
        if text:
            state['text'] = (await page.locator('body').inner_text(timeout=5000))[:30000]
    except Exception as exc:
        state['read_error'] = f'{type(exc).__name__}: {exc}'
    return state


def boxed(image, elements, points=()):
    """Same text/object/merged colours, translucent boxes and ids as the viewer."""
    shot = image.copy().convert('RGBA')
    overlay = Image.new('RGBA', shot.size)
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 12)
    except OSError:
        font = ImageFont.load_default()
    for e in elements:
        color = (42, 120, 214) if e.kind == 'text' else (
            (155, 81, 224) if e.kind.startswith('text/') else (235, 104, 52))
        x1, y1, x2, y2 = e.box
        if x2 < x1 or y2 < y1:
            continue
        draw.rectangle(e.box, fill=(*color, 31), outline=(*color, 179), width=1)
        draw.text((x1+2, max(0, y1)), str(e.id), font=font, fill=(*color, 255),
                  stroke_width=2, stroke_fill=(255, 255, 255, 255))
    for point in points:
        if point is None:
            continue
        x, y = point
        draw.ellipse((x-9, y-9, x+9, y+9), outline=(255, 48, 79, 255), width=3)
        draw.line((x-14, y, x+14, y), fill=(255, 48, 79, 255), width=2)
        draw.line((x, y-14, x, y+14), fill=(255, 48, 79, 255), width=2)
    return Image.alpha_composite(shot, overlay).convert('RGB')


class RecordingPolicy(LLMPolicy):
    def __init__(self, *args, recorder, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorder = recorder

    def _complete(self, prompt, max_tokens, stop):
        """Wrap the existing transport: prompt bytes and generation logic are unchanged."""
        rec = self.recorder
        sequence = len(rec.current['requests']) + 1
        stem = rec.step_dir / f'request-{sequence:02d}'
        stem.with_suffix('.prompt.txt').write_text(prompt)
        item = {'prompt_file': str(stem.with_suffix('.prompt.txt').relative_to(rec.root)),
                'max_tokens': max_tokens, 'stop': stop, 'temperature': self.temperature,
                'model': self.model, 'endpoint': self.url}
        rec.current['requests'].append(item)
        start = time.perf_counter()
        try:
            answer, tokens, reason = super()._complete(prompt, max_tokens, stop)
            item.update(text=answer, tokens=tokens, finish_reason=reason)
            return answer, tokens, reason
        except Exception as exc:
            item['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            item['seconds'] = time.perf_counter()-start
            stem.with_suffix('.json').write_text(json.dumps(item, indent=2, ensure_ascii=False))
            rec.save()


class Recorder:
    def __init__(self, root, agent, task, cfg):
        self.root, self.agent, self.task, self.cfg = Path(root), agent, task, cfg
        self.directory = self.root / agent
        self.directory.mkdir(parents=True, exist_ok=True)
        self.steps, self.current, self.outcome, self.final = [], None, None, {}
        self.out_of_scope = False
        self.initial_state = {}
        self.before_image = self.before_elements = None

    def policy(self, *args):
        return RecordingPolicy(*args, recorder=self)

    def event(self, data):
        row = {k: v for k, v in data.items() if k != 'image'}
        row['timestamp'] = datetime.now(timezone.utc).isoformat()
        with (self.directory / 'events.jsonl').open('a') as out:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
        if self.current and data['kind'] in ('guard', 'roles', 'blocked', 'reply_result'):
            self.current.setdefault('scaffold_events', []).append(row)
        if data['kind'] == 'feedback' and self.current:
            self.current['helper_lines'] = data['helper_lines']
            self.current['no_change'] = data['no_change']
        if data['kind'] == 'outcome':
            self.outcome = data
            self.save()

    def save(self):
        for step in self.steps:
            action_audit(step)
        data = {'agent': self.agent, 'task': self.task, 'config': self.cfg,
                'steps': self.steps, 'initial': self.initial_state, 'outcome': self.outcome, 'final': self.final,
                'success': success(self.task, self.final), 'scope_stop': self.out_of_scope}
        temporary = self.directory / 'record.tmp'
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        temporary.replace(self.directory / 'record.json')

    def frame(self, stem, obs, points=()):
        raw, annotated = self.step_dir / (stem+'.raw.png'), self.step_dir / (stem+'.boxed.png')
        obs.screenshot.save(raw)
        boxed(obs.screenshot, obs.elements, points).save(annotated)
        return {'raw': str(raw.relative_to(self.root)), 'boxed': str(annotated.relative_to(self.root)),
                'element_count': len(obs.elements), 'elements': [asdict(e) for e in obs.elements],
                'observation': obs.text, 'mirage_s': obs.mirage_s}

    async def initial(self, obs, page):
        self.step_dir = self.directory / 'initial'
        self.step_dir.mkdir(exist_ok=True)
        self.initial_state = self.frame('initial', obs)
        self.initial_state.update(await page_state(page, text=True))
        self.save()

    async def begin(self, step, obs, page, prompt, field_note, history):
        self.step_dir = self.directory / f'step-{step:02d}'
        self.step_dir.mkdir(exist_ok=True)
        self.current = {'step': step, 'requests': [], 'actions': [], 'helper_lines': [],
                        'focused_field_before': field_note, 'history': list(history),
                        'failure_tag': None, 'failure_note': 'Pending human playback review'}
        self.steps.append(self.current)
        self.before_image, self.before_elements = obs.screenshot.copy(), list(obs.elements)
        (self.step_dir / 'prompt.txt').write_text(prompt)
        self.current['prompt_file'] = str((self.step_dir / 'prompt.txt').relative_to(self.root))
        self.current['before'] = self.frame('before', obs)
        self.current['before'].update(await page_state(page))
        self.save()

    def decision(self, decision):
        self.current['decision'] = asdict(decision)
        (self.step_dir / 'thinking.txt').write_text(decision.thinking)
        (self.step_dir / 'answer.txt').write_text(decision.raw)
        self.save()

    async def action(self, action, label, point, obs, page, error):
        index = len(self.current['actions'])+1
        item = {'action': action, 'labelled_action': label, 'click_point': point,
                'error': error, 'after': self.frame(f'action-{index:02d}', obs, [point])}
        item['after'].update(await page_state(page))
        self.current['actions'].append(item)
        points = [a['click_point'] for a in self.current['actions']]
        boxed(self.before_image, self.before_elements, points).save(self.step_dir / 'before.boxed.png')
        self.save()

    async def end(self, obs, page, field_note, results, wall_s, llm_s, mirage_s):
        points = [a['click_point'] for a in self.current['actions']]
        self.current['after'] = self.frame('after', obs, points)
        self.current['after'].update(await page_state(page, text=True))
        self.current.update(focused_field_after=field_note, seconds=wall_s,
                            llm_s=llm_s, mirage_s=mirage_s, results=results)
        self.out_of_scope = not in_scope(self.task, page.url)
        self.current['scope_stop'] = self.out_of_scope
        self.save()

    async def finish(self, slot):
        self.final = await page_state(slot.page, text=True)
        if not self.steps and not self.initial_state:
            self.step_dir = self.directory
            try:
                from tiny_eyes.env import Obs
                image = await slot._shot()
                from tiny_eyes.fastenv import OBS_SCALE
                vp = slot.page.viewport_size
                image = image.resize(tuple(round(vp[k]*OBS_SCALE) for k in ('width','height')))
                self.final['frame'] = self.frame('failed-open', Obs(self.cfg['goal'], [], image))
            except Exception as exc:
                self.final['screenshot_error'] = str(exc)
        self.save()


def action_audit(step):
    """Derived diagnostics only: never change the policy parser or executed actions."""
    decision = step.get('decision', {})
    raw = extract_actions(decision.get('raw', ''), max_n=100)
    parsed = decision.get('actions', [])
    step.update(raw_actions=raw, raw_action_count=len(raw), parsed_action_count=len(parsed),
                executed_action_count=len(step['actions']),
                raw_has_done=any(a.startswith('done(') for a in raw),
                cap_dropped_done=any(a.startswith('done(') for a in raw) and
                    not any(a.startswith('done(') for a in parsed) and len(raw) > len(parsed))
    previous = step['before'].get('url')
    navigated = False
    for action in step['actions']:
        after = action['after'].get('url')
        action['post_navigation'] = navigated
        action['url_changed'] = after != previous
        navigated |= action['url_changed']
        previous = after
    step['post_nav_action_count'] = sum(a['post_navigation'] for a in step['actions'])
    step['post_nav_mutating_action_count'] = sum(a['post_navigation'] and
        a['action'].split('(', 1)[0] not in ('done', 'zoom') for a in step['actions'])
    step['diagnostic_tags'] = (['cap-dropped-done'] if step['cap_dropped_done'] else []) + (
        ['post-nav-actions'] if step['post_nav_mutating_action_count'] else [])
    return step


def image_tag(root, relative, caption):
    data = base64.b64encode((root / relative).read_bytes()).decode()
    return f'<figure><figcaption>{escape(caption)}</figcaption><img loading="lazy" src="data:image/png;base64,{data}" alt="{escape(caption)}"></figure>'


def render(root):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    content = [f'<h1>{escape(manifest["task"])}</h1><pre>{escape(json.dumps(manifest,indent=2,ensure_ascii=False))}</pre>']
    for name in ('original', 'trained'):
        path = root / name / 'record.json'
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        for step in rec['steps']:
            action_audit(step)
        rec['success'] = success(rec['task'], rec['final'])
        path.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        content.append(f'<h2 id="{name}">{name} · success={rec["success"]}</h2>')
        if rec.get('initial'):
            frame = rec['initial']
            content.append('<details><summary>Initial observation (including zero-decision blocked runs)</summary><div class="images">')
            content.extend([image_tag(root, frame['raw'], 'initial raw'),image_tag(root, frame['boxed'], 'initial boxed')])
            content.append('</div><pre>'+escape(frame['observation'])+'</pre></details>')
        content.append('<details><summary>Final outcome and evaluator page text</summary><pre>'+escape(json.dumps({'outcome':rec['outcome'],'final':rec['final']},indent=2,ensure_ascii=False))+'</pre></details>')
        for step in rec['steps']:
            ident = f'{name}-step-{step["step"]:02d}'
            content.append(f'<section id="{ident}"><h3>{name} · decision {step["step"]} · {escape(step.get("failure_tag") or "unreviewed")}</h3>')
            content.append('<p>'+escape(step.get('failure_note',''))+'</p>')
            content.append('<pre>'+escape(json.dumps({k:step.get(k) for k in ('seconds','llm_s','mirage_s','helper_lines','raw_action_count',
                    'parsed_action_count','executed_action_count','raw_has_done',
                    'cap_dropped_done','post_nav_action_count','post_nav_mutating_action_count',
                    'failure_tags','diagnostic_tags')},indent=2,ensure_ascii=False))+'</pre>')
            for key in ('before','after'):
                if key not in step:
                    continue
                frame=step[key]
                content.append(f'<h4>{key} · {frame["element_count"]} elements</h4><pre>'+escape(frame.get('url','')+'\n'+frame.get('title',''))+'</pre><div class="images">')
                content.extend([image_tag(root,frame['raw'],'raw pixels'),image_tag(root,frame['boxed'],'Mirage boxes + resolved clicks')])
                content.append('</div>')
            for index, action in enumerate(step['actions'], 1):
                frame = action['after']
                content.append(f'<details><summary>After action {index}: '+escape(action['labelled_action'])+'</summary><div class="images">')
                content.extend([image_tag(root, frame['raw'], 'raw pixels'), image_tag(root, frame['boxed'], 'resolved click')])
                content.append('</div></details>')
            sections = [('EXACT policy prompt', (root/step['prompt_file']).read_text()),
                        ('Thinking / answer / actions',json.dumps(step.get('decision'),indent=2,ensure_ascii=False)),
                        ('Resolved actions and intermediate frames',json.dumps(step['actions'],indent=2,ensure_ascii=False)),
                        ('Scaffolding events / guards',json.dumps(step.get('scaffold_events',[]),indent=2,ensure_ascii=False))]
            for request in step['requests']:
                sections.append(('EXACT completion request · '+request['prompt_file'],(root/request['prompt_file']).read_text()+'\n\n'+json.dumps(request,indent=2,ensure_ascii=False)))
            for title, text in sections:
                content.append('<details><summary>'+escape(title)+'</summary><pre>'+escape(text)+'</pre></details>')
            content.append('</section>')
    document='<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Agent playback</title><style>body{font:14px system-ui;margin:24px;color:#1d2430;background:#f4f6fa}section{background:white;border:1px solid #cdd5e2;border-radius:10px;padding:16px;margin:24px 0}.images{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 monospace}summary{cursor:pointer;font-weight:600;padding:8px 0}figcaption{color:#586578;margin:6px 0}h4{margin-bottom:4px}</style></head><body>'+''.join(content)+'</body></html>'
    (root/'index.html').write_text(document)
