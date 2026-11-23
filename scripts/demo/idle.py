"""Run inside the app container immediately before maintenance; exit nonzero if busy."""
import argparse
import json
from pathlib import Path
import urllib.error
import urllib.request


def get(url, method='GET'):
    with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=5) as r:
        return json.load(r)


def models_idle():
    return all(not slot['is_processing'] for port in (8091, 8092)
               for slot in get(f'http://host.docker.internal:{port}/slots'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lock', action='store_true')
    args = parser.parse_args()
    if not models_idle():
        raise SystemExit('Busy: a llama-server is processing; no restart')
    url = 'http://127.0.0.1:8090'
    try:
        status = get(url + '/api/status')
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        # First migration only: old app has no status route. Every request closes except
        # an active SSE run, so any established inbound socket conservatively means busy.
        established = []
        for file in ('/proc/net/tcp', '/proc/net/tcp6'):
            for row in Path(file).read_text().splitlines()[1:]:
                parts = row.split()
                if int(parts[1].split(':')[-1], 16) == 8090 and parts[3] == '01':
                    established.append(parts[1])
        renderers = []
        for path in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                command = path.read_bytes().split(bytes([0]))
                if command and command[0].endswith(b'/chrome') and b'--type=renderer' in command:
                    renderers.append(path.parent.name)
            except FileNotFoundError:
                pass
        status = {'active': established + renderers, 'legacy_socket_check': True}
    if status['active']:
        raise SystemExit(f'Busy: app active {status}; no restart')
    if args.lock and not status.get('legacy_socket_check'):
        get(url + '/api/maintenance', 'POST')
        if not models_idle():
            get(url + '/api/maintenance?enabled=0', 'POST')
            raise SystemExit('Model became busy; maintenance released; no restart')
    print(json.dumps({'idle': True, **status}), flush=True)


if __name__ == '__main__':
    main()
