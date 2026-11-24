"""Bounded JSONL journal, written by producers so disconnects do not lose outcomes."""
from datetime import datetime, timezone
import json
from pathlib import Path


class RunLog:
    def __init__(self, directory, keep=50):
        self.path = Path(directory) / 'runs.jsonl'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.keep, self.rows, self.summaries = keep, [], {}
        if self.path.exists():
            raw = self.path.read_text()
            if raw and not raw.endswith('\n'):
                with self.path.open('a') as out:
                    out.write('\n')
            for line in raw.splitlines():
                try:
                    row = json.loads(line)
                    self._remember(row)
                    self.rows.append(row)
                except (ValueError, KeyError):
                    continue  # a process may have stopped halfway through its final write
        for summary in self.summaries.values():
            if summary['status'] == 'running':
                summary['status'] = 'interrupted'

    def _remember(self, row):
        run_id = row['run_id']
        if row['kind'] == 'start':
            self.summaries[run_id] = {k: row.get(k) for k in
                ('run_id', 'timestamp', 'mode', 'task', 'url', 'goal', 'seed', 'agent', 'helpers', 'scaffold_v2')}
            self.summaries[run_id].update(status='running', agents={})
        summary = self.summaries.get(run_id)
        if summary is None:
            return
        if row.get('goal'):
            summary['goal'] = row['goal']
        if row['kind'] == 'outcome':
            summary['agents'][row['agent']] = {k: row.get(k) for k in
                ('outcome', 'steps', 'seconds', 'reward', 'action_count', 'page_url', 'blocked_reason')}
        if row['kind'] == 'complete':
            summary['status'] = 'complete'
            summary['ended_at'] = row['timestamp']

    def append(self, run_id, data):
        summary = self.summaries.get(run_id, {})
        row = {k: summary.get(k) for k in ('mode', 'task', 'url', 'goal', 'seed', 'helpers', 'scaffold_v2')}
        row.update(agent=None, step=None, actions=[], error=None, llm_s=None,
                   mirage_s=None, seconds=None, outcome=None)
        row.update({k: v for k, v in data.items() if k != 'image'})
        results = data.get('results', [])
        if not row['actions']:
            row['actions'] = ([data['action']] if 'action' in data else
                              [r['action'] for r in results])
        row['errors'] = [r['error'] for r in results if r.get('error')]
        if row.get('error'):
            row['errors'].append(row['error'])
        if row['step'] is None:
            row['step'] = data.get('steps')
        row.update(run_id=run_id, timestamp=datetime.now(timezone.utc).isoformat())
        self._remember(row)
        self.rows.append(row)
        with self.path.open('a') as out:
            out.write(json.dumps(row, ensure_ascii=True) + '\n')
        if data['kind'] == 'start':
            where = row['task'] if row['mode'] == 'miniwob' else row['url']
            print(f'RUN {run_id} start {row["mode"]} {where!r} agents={row["agent"]}', flush=True)
        elif data['kind'] == 'complete':
            agents = self.summaries[run_id]['agents']
            text = ' '.join(f'{name}={r["outcome"]} steps={r["steps"]} '
                            f'seconds={r["seconds"]:.2f}' for name, r in agents.items())
            print(f'RUN {run_id} end {text}', flush=True)
        if len(self.summaries) > self.keep:
            ids = list(self.summaries)[-self.keep:]
            self.summaries = {key: self.summaries[key] for key in ids}
            self.rows = [r for r in self.rows if r['run_id'] in self.summaries]
            temporary = self.path.with_suffix('.tmp')
            temporary.write_text(''.join(json.dumps(r) + '\n' for r in self.rows))
            temporary.replace(self.path)

    def recent(self):
        return list(reversed(list(self.summaries.values())))[:20]
