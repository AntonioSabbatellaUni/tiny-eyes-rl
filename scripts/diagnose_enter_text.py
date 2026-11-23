"""Classify enter-text traces; classes overlap (one episode can hit several)."""
import ast
import collections
import json
import re
import sys


def classify(row):
    classes = set()
    filled = False
    goal = re.search(r'Enter "(.*?)"', row.get('goal', ''))
    example = None
    for turn in row.get('log', []):
        objects = {}
        for line in turn['obs'].splitlines():
            m = re.match(r'\[(\d+)\] (.*?) @ \((\d+), (\d+)\)', line)
            if m:
                objects[int(m[1])] = (m[2], int(m[3]), int(m[4]), line)
        submits = [o for o in objects.values() if '"Submit"' in o[0]]
        for action in turn.get('actions', []):
            m = re.match(r'(fill|click)\((\d+)(?:,\s*(.*))?\)', action)
            if not m:
                continue
            obj = objects.get(int(m[2]))
            if m[1] == 'click' and not filled and obj and any(abs(obj[1]-s[1]) <= 8 and abs(obj[2]-s[2]) <= 8 for s in submits):
                classes.add('d')
            if m[1] != 'fill' or filled:
                continue
            filled = True
            fake = obj and any(abs(obj[1]-s[1]) <= 8 and abs(obj[2]-s[2]) <= 8 for s in submits)
            classes.add('a' if fake else 'b')
            try:
                typed = ast.literal_eval(m[3])
            except (ValueError, SyntaxError):
                typed = m[3]
            if goal and typed != goal[1]:
                classes.add('c')
            example = {'seed': row['seed'], 'success': row['success'], 'answer': turn['answer'],
                       'obs': [o[3] for o in objects.values() if o == obj or o in submits]}
        if turn.get('natural') is False:
            classes.add('f')
    if not filled:
        classes.add('e')
    return classes, example


def main(path):
    counts = collections.Counter()
    successes = collections.Counter()
    examples = []
    rows = [r for r in map(json.loads, open(path)) if r['task'] == 'miniwob.enter-text' and r['success'] is not None]
    for row in rows:
        classes, example = classify(row)
        counts.update(classes)
        if row['success']:
            successes.update(classes)
        if example and len(examples) < 3:
            examples.append(example)
    print(json.dumps({'file': path, 'n': len(rows), 'classes': {c: {'count': counts[c], 'success': successes[c]} for c in 'abcdef'}, 'examples': examples}, indent=2))


if __name__ == '__main__':
    for path in sys.argv[1:]:
        main(path)
