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
# TEXT_SEEDS=2000 gives enter-text 2000 of 4000 train rows (50% of sampled prompts)
text = range(0, int(os.environ.get("TEXT_SEEDS", "1000")))
pd.DataFrame(rows(range(0, 1000), eval_mode=False, extra={"miniwob.enter-text": text})
             ).to_parquet(f"{out}/train.parquet")
pd.DataFrame(rows(range(100_000, 100_020), eval_mode=True)).to_parquet(f"{out}/val.parquet")
print("ok", out)
