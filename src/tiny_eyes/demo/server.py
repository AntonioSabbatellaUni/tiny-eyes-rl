"""Small stdlib HTTP/SSE viewer using exactly the training environment and policy."""
import argparse
import asyncio
import base64
import io
import json
import os
from pathlib import Path
import random
import re
import time
from urllib.parse import parse_qs, unquote, urlsplit

from tiny_eyes.actions import ActionError, parse, to_browsergym
from tiny_eyes.demo.helpers import (NO_CHANGE, filter_observation, focused_field,
                                    labelled_action, pixel_hash, policy_text, typed)
from tiny_eyes.policy import LLMPolicy
from tiny_eyes.prompt import chat_prompt, sample_variant

TRAINED = ['click-button', 'click-link', 'enter-text']


def event(data):
    return ('data: ' + json.dumps(data, ensure_ascii=True) + '\n\n').encode()


def config(params, tasks):
    mode, agent = params.get('mode', 'miniwob'), params.get('agent', 'both')
    if mode not in ('miniwob', 'url') or agent not in ('original', 'trained', 'both'):
        raise ValueError('Invalid mode or agent')
    seed = int(params['seed']) if params.get('seed') else random.randrange(2**31)
    if not 0 <= seed < 2**32:
        raise ValueError('Seed must be between 0 and 4294967295')
    task = params.get('task', TRAINED[0])
    if mode == 'miniwob' and task not in tasks:
        raise ValueError('Unknown task')
    url, goal = params.get('url', ''), params.get('goal', '').strip()
    if mode == 'url' and (urlsplit(url).scheme not in ('http', 'https') or
                          not urlsplit(url).hostname or not goal or len(goal) > 4000):
        raise ValueError('Enter an HTTP(S) URL and a goal (up to 4000 characters)')
    helpers = mode == 'url' and params.get('helpers', '1') == '1'
    return dict(mode=mode, agent=agent, seed=seed, task=task, url=url,
                goal=goal if mode == 'url' else '', helpers=helpers)


def click_point(action, elements):
    try:
        if action.startswith('zoom('):
            return None
        translated = to_browsergym(action, elements)
        for line in (translated or '').splitlines():
            name, args = parse(line)
            if name == 'mouse_click':
                return args[:2]
    except (ActionError, TypeError, ValueError, KeyError, IndexError):
        pass
    return None


def observation(obs, point=None):
    from PIL import ImageDraw

    shot = obs.screenshot.copy()
    if point:
        x, y = point
        draw = ImageDraw.Draw(shot)
        draw.ellipse((x-9, y-9, x+9, y+9), outline='#ff304f', width=3)
        draw.line((x-14, y, x+14, y), fill='#ff304f', width=2)
        draw.line((x, y-14, x, y+14), fill='#ff304f', width=2)
    buf = io.BytesIO()
    shot.save(buf, format='PNG')
    boxes = [dict(id=e.id, kind=e.kind, label=e.label, box=list(e.box)) for e in obs.elements]
    return dict(image=base64.b64encode(buf.getvalue()).decode(), elements=obs.text,
                goal=obs.goal, mirage_s=obs.mirage_s, click=point, boxes=boxes,
                size=list(shot.size))


def progressive_observation(hires, viewport, goal, point=None):
    """UI telemetry before Mirage; the raw image passed to perception stays untouched."""
    from PIL import Image

    from tiny_eyes.env import Obs
    from tiny_eyes.fastenv import OBS_SCALE

    size = tuple(round(viewport[k]*OBS_SCALE) for k in ('width', 'height'))
    return observation(Obs(goal, [], hires.resize(size, Image.BILINEAR)), point)


class Demo:
    def __init__(self, browser, tasks, run_log=None):
        self.browser, self.tasks, self.active = browser, tasks, {}
        self.run_log, self.maintenance = run_log, False

    def emit(self, queue, run_id, data):
        if self.run_log is not None:
            try:
                self.run_log.append(run_id, data)
            except OSError as exc:
                print(f"RUN {run_id} log error: {exc}", flush=True)
        queue.put_nowait(data)

    async def agent(self, name, cfg, queue, stopped, run_id=None, *,
                    recorder=None, max_decisions=None):
        def emit(kind, **data):
            event_data = dict(agent=name, kind=kind, **data)
            if recorder is not None:
                recorder.event(event_data)
            self.emit(queue, run_id, event_data)

        slot = None
        started, steps, reward = time.perf_counter(), 0, 0
        free = cfg['mode'] == 'url'
        enabled = free and cfg['helpers']
        limit = 15 if free else 8
        if max_decisions is not None:
            limit = min(limit, max_decisions)
        action_count, point = 0, None
        try:
            options = {'max_steps': 10000 if free else limit}
            if free:
                options['viewport'] = ({'width': 1280, 'height': 800} if enabled else
                                       {'width': 800, 'height': 500})
                if enabled:
                    options['dsf'] = 1.5
            slot = await self.browser.slot(**options)
            slot.on_screenshot = lambda hi: emit('preview', step=steps,
                **progressive_observation(hi, slot.page.viewport_size, slot._goal, point))
            emit('status', text='perceiving…', step=0)
            obs = (await slot.reset('miniwob.' + cfg['task'], cfg['seed'])
                   if cfg['mode'] == 'miniwob' else await slot.open(cfg['url'], cfg['goal']))
            if enabled:
                slot._obs = obs = filter_observation(obs)
            emit('observation', step=0, **observation(obs))
            port = 8091 if name == 'original' else 8092
            policy_type = recorder.policy if recorder is not None else LLMPolicy
            policy = policy_type(os.environ.get(name.upper() + '_LLM_URL',
                f'http://host.docker.internal:{port}/v1'), 'qwen3.5-0.8b', 512, 0)
            variant, fmt = sample_variant(cfg['seed'], True)
            history, done, point, field_note = [], False, None, ''
            for step in range(1, limit + 1):
                if stopped.is_set():
                    break
                steps, begin = step, time.perf_counter()
                emit('status', text='thinking…', step=step)
                prompt = chat_prompt(obs.goal, policy_text(obs, enabled, field_note),
                                     history, variant, fmt, cfg['seed'])
                if recorder is not None:
                    await recorder.begin(step, obs, slot.page, prompt, field_note, history)
                decision = await asyncio.to_thread(policy.act, prompt)
                if recorder is not None:
                    recorder.decision(decision)
                emit('decision', step=step, thinking=decision.thinking,
                     think_tokens=decision.think_tokens, actions=decision.actions,
                     raw=decision.raw, llm_s=decision.seconds,
                     labelled_actions=[labelled_action(a, obs.elements) for a in decision.actions]
                                      if enabled else decision.actions)
                if stopped.is_set():
                    break
                before = pixel_hash(obs.screenshot) if enabled else None
                mirage_s, results = 0, []
                field_note = ''
                if not decision.actions:
                    history.append(f'(unparsable reply: {decision.raw[:40]!r})')
                for j, action in enumerate(decision.actions):
                    if stopped.is_set():
                        break
                    target_elements = slot._ref if j else obs.elements
                    labelled = labelled_action(action, target_elements) if enabled else action
                    resolved_point = click_point(action, target_elements)
                    point = resolved_point or point
                    emit('status', text='perceiving…', step=step)
                    result = await slot.step(action, same_reply=j > 0)
                    obs, done = result.obs, result.done
                    if enabled:
                        slot._obs = obs = filter_observation(obs)
                    mirage_s += obs.mirage_s
                    reward = max(reward, result.reward)
                    history.append(labelled + (f' -> error: {result.error}' if result.error else ''))
                    action_count += 1
                    results.append(dict(action=action, labelled_action=labelled, error=result.error,
                        reward=result.reward if cfg['mode'] == 'miniwob' else None, done=done))
                    if recorder is not None:
                        await recorder.action(action, labelled, resolved_point, obs, slot.page,
                                              result.error)
                    emit('observation', step=step, action=action, error=result.error,
                         **observation(obs, point))
                    if done or result.error:
                        break
                if enabled and results:
                    unchanged = before == pixel_hash(obs.screenshot)
                    if unchanged:
                        history.append(NO_CHANGE)
                    if typed([r['action'] for r in results]):
                        field_note = await focused_field(slot.page)
                    emit('feedback', step=step, no_change=unchanged, focused_field=field_note,
                         helper_lines=([NO_CHANGE] if unchanged else []) +
                                      ([field_note] if field_note else []))
                if recorder is not None:
                    await recorder.end(obs, slot.page, field_note, results,
                                       time.perf_counter()-begin, decision.seconds, mirage_s)
                    if recorder.out_of_scope:
                        stopped.set()
                emit('step', step=step, results=results, llm_s=decision.seconds,
                     mirage_s=mirage_s, seconds=time.perf_counter()-begin,
                     page_url=slot.page.url if free else None,
                     error=None if decision.actions else 'No parsable action')
                if done:
                    break
            outcome = ('stopped' if stopped.is_set() else
                       ('success' if reward > 0 else 'fail') if cfg['mode'] == 'miniwob' else
                       'agent finished (unscored)' if done else 'step limit (unscored)')
            emit('outcome', outcome=outcome, steps=steps, action_count=action_count,
                 page_url=slot.page.url if free else None,
                 reward=reward if cfg['mode'] == 'miniwob' else None,
                 seconds=time.perf_counter()-started)
        except Exception as exc:
            emit('error', error=f'{type(exc).__name__}: {exc}')
            emit('outcome', outcome='error', steps=steps, action_count=action_count,
                 page_url=slot.page.url if slot and free else None,
                 seconds=time.perf_counter()-started)
        finally:
            if slot:
                try:
                    try:
                        if recorder is not None:
                            await recorder.finish(slot)
                    finally:
                        await slot.close()
                except Exception as exc:
                    emit("error", error=f"Context cleanup: {exc}")

    async def stream(self, writer, cfg, run_id):
        queue, stopped = asyncio.Queue(), asyncio.Event()
        self.active[run_id] = stopped
        self.emit(queue, run_id, dict(kind='start', run_id=run_id, **cfg))
        names = ['original', 'trained'] if cfg['agent'] == 'both' else [cfg['agent']]
        async def run():
            try:
                await asyncio.gather(*(self.agent(n, cfg, queue, stopped, run_id) for n in names))
            finally:
                self.emit(queue, run_id, dict(kind='complete'))
        task = asyncio.create_task(run())
        try:
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n'
                         b'Cache-Control: no-cache\r\nConnection: close\r\n\r\n')
            await writer.drain()
            while True:
                try:
                    data = await asyncio.wait_for(queue.get(), 10)
                except asyncio.TimeoutError:
                    writer.write(b': heartbeat\n\n')
                    await writer.drain()
                    continue
                writer.write(event(data))
                await writer.drain()
                if data['kind'] == 'complete':
                    break
        finally:
            stopped.set()
            await task
            self.active.pop(run_id, None)

    async def handle(self, reader, writer):
        try:
            line = await asyncio.wait_for(reader.readline(), 10)
            method, target, _ = line.decode().split(' ', 2)
            while (line := await reader.readline()) not in (b'\r\n', b'\n', b''):
                pass
            path = urlsplit(target)
            params = {k: v[0] for k, v in parse_qs(path.query).items()}
            if method == 'GET' and path.path == '/api/run':
                if self.active or self.maintenance:
                    await response(writer, 409, {'error': 'A run is active or brief maintenance is in progress; retry shortly'})
                else:
                    cfg = config(params, self.tasks)
                    run_id = params.get('id', '')
                    if not re.fullmatch(r'[a-zA-Z0-9-]{1,80}', run_id):
                        raise ValueError('A run id is required')
                    if self.run_log and run_id in self.run_log.summaries:
                        raise ValueError('Run id already used; choose a new id')
                    await self.stream(writer, cfg, run_id)
            elif method == 'POST' and path.path == '/api/stop':
                stopped = self.active.get(params.get('id'))
                if stopped:
                    stopped.set()
                await response(writer, 200, {'stopping': bool(stopped)})
            elif method == 'GET' and path.path == '/api/status':
                await response(writer, 200, {'active': list(self.active),
                                             'maintenance': self.maintenance})
            elif method == 'POST' and path.path == '/api/maintenance':
                if self.active:
                    await response(writer, 409, {'error': 'A run is active'})
                else:
                    self.maintenance = params.get('enabled', '1') == '1'
                    await response(writer, 200, {'maintenance': self.maintenance})
            elif method == 'GET' and path.path == '/api/runs':
                await response(writer, 200, self.run_log.recent() if self.run_log else [])
            elif method == 'GET' and path.path == '/api/tasks':
                await response(writer, 200, self.tasks)
            elif method == 'GET' and path.path == '/':
                await response(writer, 200, Path(__file__).with_name('index.html').read_bytes(),
                               'text/html; charset=utf-8')
            else:
                await response(writer, 404, {'error': 'Not found'})
        except (ValueError, UnicodeError) as exc:
            await response(writer, 400, {'error': str(exc)})
        except (ConnectionError, asyncio.IncompleteReadError, TimeoutError):
            pass
        finally:
            writer.close()


async def response(writer, code, body, content_type='application/json'):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    reason = {200: 'OK', 400: 'Bad Request', 404: 'Not Found', 409: 'Conflict'}[code]
    writer.write((f'HTTP/1.1 {code} {reason}\r\nContent-Type: {content_type}\r\n'
                  f'Content-Length: {len(data)}\r\nConnection: close\r\n\r\n').encode() + data)
    await writer.drain()


async def main(port):
    from tiny_eyes.fastenv import Browser

    root = Path(unquote(urlsplit(os.environ['MINIWOB_URL']).path))
    tasks = TRAINED + sorted(p.stem for p in root.glob('*.html') if p.stem not in TRAINED)
    browser = await Browser().start()
    from tiny_eyes.demo.run_log import RunLog

    demo = Demo(browser, tasks, RunLog(os.environ.get("DEMO_LOG_DIR", "/logs")))
    server = await asyncio.start_server(demo.handle, '0.0.0.0', port)
    print(f'Demo listening on {port}', flush=True)
    try:
        async with server:
            await server.serve_forever()
    finally:
        await browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8090)
    asyncio.run(main(parser.parse_args().port))
