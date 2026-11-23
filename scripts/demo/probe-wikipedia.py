"""Idle-only diagnostic: DOM visibility check is NOT an agent observation or training input."""
import argparse
import asyncio
import json
from pathlib import Path
import time

from idle import get, models_idle
from tiny_eyes.fastenv import Browser


async def main(width, dsf):
    if get('http://127.0.0.1:8090/api/status')['active'] or not models_idle():
        raise SystemExit('Busy; no probe started')
    browser = await Browser().start()
    slot = await browser.slot(viewport={'width': width, 'height': 800}, dsf=dsf)
    try:
        start = time.perf_counter()
        obs = await slot.open('https://it.wikipedia.org/wiki/Pagina_principale',
                              "cerca la pagina di gabriele d'annunzio")
        # Diagnostic only: selectors are never sent to the policy or used to act.
        inputs = await slot.page.locator('input[type=search]').evaluate_all('''els => els.map(e => {
          const r=e.getBoundingClientRect(),s=getComputedStyle(e);
          return {placeholder:e.placeholder,visible:r.width>0 && r.height>0 &&
                  s.visibility!=='hidden' && s.display!=='none',
                  box:[r.x,r.y,r.width,r.height]};
        })''')
        stem = f'/logs/wiki-probe-{width}-dsf{dsf}'
        obs.screenshot.save(stem + '.png')
        result = {'viewport': [width, 800], 'dsf': dsf,
                  'policy_size': list(obs.screenshot.size), 'mirage_s': obs.mirage_s,
                  'total_s': time.perf_counter()-start, 'search_inputs': inputs,
                  'elements': obs.text}
        Path(stem + '.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        await slot.close()
        await browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--dsf', type=float, default=1.5)
    args = parser.parse_args()
    asyncio.run(main(args.width, args.dsf))
