"""Record real-site episodes through the unchanged Demo.agent loop (no live restart)."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import urllib.request

from tiny_eyes.demo.playback import Recorder, TASKS, render
from tiny_eyes.demo.server import Demo, config
from tiny_eyes.fastenv import Browser


class DiscardEvents:
    def put_nowait(self, event):
        pass  # Recorder persists events; do not retain base64 previews in memory.


def idle(url):
    with urllib.request.urlopen(url + '/api/status', timeout=5) as response:
        status = json.load(response)
    return not status['active'] and not status.get('maintenance')


async def wait_idle(url):
    while not await asyncio.to_thread(idle, url):
        print('Waiting: live demo has a user run or maintenance', flush=True)
        await asyncio.sleep(10)


async def main(args):
    if args.render:
        render(args.render)
        return
    browser = await Browser().start()
    demo = Demo(browser, [])
    try:
        for number in args.task:
            task, url, goal = TASKS[number-1]
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            root = args.output / f'{stamp}_{number:02d}_{task}'
            root.mkdir(parents=True)
            cfg = config(dict(mode='url', agent='both', seed=str(args.seed),
                              url=url, goal=goal, helpers='1', scaffold_v2=str(args.scaffold_v2)), [])
            manifest = dict(task=task, number=number, config=cfg, max_decisions=6,
                            started=stamp, scaffold_v2=bool(args.scaffold_v2), sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [Path('src/tiny_eyes')/f for f in
                                ('policy.py', 'prompt.py', 'fastenv.py', 'demo/server.py',
                                 'demo/helpers.py', 'demo/playback.py', 'demo/scaffold.py')]}, protocol='Demo.agent; helpers ON; 1280x800; greedy; think512',
                            scope_guard='Stop after a decision navigates outside task sites; evaluator DOM never enters prompts')
            (root/'manifest.json').write_text(json.dumps(manifest, indent=2))
            # Sequential agents allow pausing immediately between every episode.
            for name in ('original', 'trained'):
                await wait_idle(args.live_url)
                print(f'START {task} {name} {root}', flush=True)
                recorder = Recorder(root, name, task, cfg)
                await demo.agent(name, cfg, DiscardEvents(), asyncio.Event(),
                                 recorder=recorder, max_decisions=6)
                render(root)
                print(f'END {task} {name} success={json.loads((root/name/"record.json").read_text())["success"]} {recorder.outcome}', flush=True)
            print(f'PLAYBACK {root}/index.html', flush=True)
    finally:
        await browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', nargs='+', type=int, choices=range(1,7), default=[1])
    parser.add_argument('--output', type=Path, default=Path('/playback'))
    parser.add_argument('--scaffold-v2', type=int, choices=(0,1), default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--live-url', default='http://host.docker.internal:8090')
    parser.add_argument('--render', type=Path)
    asyncio.run(main(parser.parse_args()))
