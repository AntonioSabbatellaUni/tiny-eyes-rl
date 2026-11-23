"""Build verl parquet datasets: one row per (task, seed). Train and val seeds never overlap.

Rows: prompt (placeholder, the agent loop builds the real one), agent_name, extra_info.
"""
import os
import sys

import pandas as pd

from tiny_eyes.prompt import sample_variant

TASKS = ["miniwob.click-button", "miniwob.click-link", "miniwob.enter-text"]


def rows(seeds, eval_mode, extra=None):
    for task in TASKS:
        for seed in (extra or {}).get(task, seeds):
            variant, fmt = sample_variant(seed, eval_mode)
            yield {"data_source": task, "agent_name": "tiny_eyes_agent",
                   "prompt": [{"role": "user", "content": f"{task} seed {seed}"}],
                   "extra_info": {"task": task, "seed": seed, "variant": variant, "fmt": fmt,
                                  "index": seed}}


out = sys.argv[1] if len(sys.argv) > 1 else "data"
# Task mix = number of train seeds per task, e.g. TEXT_SEEDS=3000 LINK_SEEDS=2000 (button 1000)
# -> 50% enter-text, 33% click-link, 17% click-button of the sampled prompts.
n = {t: int(os.environ.get(f"{t.split('-')[-1].upper()}_SEEDS", "1000")) for t in TASKS}
pd.DataFrame(rows(None, eval_mode=False, extra={t: range(0, k) for t, k in n.items()})
             ).to_parquet(f"{out}/train.parquet")
pd.DataFrame(rows(range(100_000, 100_020), eval_mode=True)).to_parquet(f"{out}/val.parquet")
print("ok", out)
