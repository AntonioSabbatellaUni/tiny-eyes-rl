"""Run an SSE episode from the M5, saving events and printing step timings."""
import argparse
import json
import os
from pathlib import Path
import time
import urllib.parse
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default=os.environ.get('TINY_EYES_DEMO_URL', 'http://127.0.0.1:8090'))
    parser.add_argument('--free-url')
    parser.add_argument('--goal', default='click the More information link')
    parser.add_argument('--agent', default='both', choices=['original', 'trained', 'both'])
    parser.add_argument('--seed', default='42')
    parser.add_argument('--helpers', choices=['0', '1'], default='1')
    parser.add_argument('--output', default='runs/demo/smoke.jsonl')
    args = parser.parse_args()
    params = {'id': f'smoke-{time.time_ns()}', 'agent': args.agent, 'seed': args.seed,
              'mode': 'url' if args.free_url else 'miniwob', 'task': 'click-button',
              'url': args.free_url or '', 'goal': args.goal, 'helpers': args.helpers}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(args.url + '/api/run?' + urllib.parse.urlencode(params),
                                timeout=600) as response, path.open('w') as out:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            data = json.loads(line[6:])
            # Screenshots are already visible in the viewer; keep the evidence log small.
            data.pop('image', None)
            out.write(json.dumps(data) + '\n')
            out.flush()
            if data['kind'] in ('start', 'status', 'feedback', 'step', 'outcome', 'error', 'complete'):
                print(json.dumps(data), flush=True)
            if data['kind'] == 'complete':
                break


if __name__ == '__main__':
    main()
