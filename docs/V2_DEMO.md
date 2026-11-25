# v2 comparison demo

BrowserGym observation (flattened AXTree, bids), frozen v2 prompt and parser from
`src/tiny_eyes/v2_policy.py`. MiniWoB task+seed and free URL+goal episodes are supported.
Both mode runs the original and RL-trained checkpoints sequentially with greedy decoding;
only one checkpoint is resident. Screenshots use `initial+on_demand`.
The v1 Mirage demo (`tiny_eyes.demo.server`, port 8090) is unchanged and still runs separately.

## Run locally (M5)

Requirements: the smoke venv (`runs/v2-smoke/venv`) with `browsergym-core==0.14.3`,
`browsergym-miniwob==0.14.3`, and `playwright` installed, and a Chromium build. On the M5 the cached
`~/Library/Caches/ms-playwright/chromium-1217` is found automatically; otherwise set
`V2_CHROMIUM_PATH` or pass `--chromium-path`.
For MiniWoB, set `TINY_EYES_V2_ENV_URL` to use the v2 env pool (local or tunneled); without it,
set `MINIWOB_URL` to a local MiniWoB HTML root for direct BrowserGym use.

```sh
cd /Users/antoniosb/projects/tiny-eyes-rl
PYTHONPATH=src runs/v2-smoke/venv/bin/python -m tiny_eyes.v2_demo --port 8093 \
  --model original=runs/v2-smoke/hf \
  --model trained=runs/weights/hf_v2pilot2_step20 --device auto
# open http://127.0.0.1:8093
```

Models are a selector: `--model NAME=PATH` loads a local HF checkpoint (MPS/CPU); 
`--model NAME=http://host:port/v1` points at an OpenAI-compatible server (llama.cpp, vLLM).
Pass two `--model` flags for Both mode. The order maps to Original then RL-trained. The loader
releases the first checkpoint and clears MPS cache before loading the second.

MiniWoB mode uses `browsergym/miniwob.<task>` and resets both runs with the same seed. URL mode
opens the same URL and goal in two fresh BrowserGym sessions. Both runs use the same decision
limit and greedy decoding. Each column follows live decisions and lists the page actions below.
Use the step slider to scrub both columns together. **Export HTML** saves the decisions, action
lists, and inline WebP screenshots under `runs/v2-demo/compare/`. Post-action thumbnails are for
display only. The model receives its initial screenshot and any permitted on-demand screenshots.

Single episode from the shell (no server):

```sh
PYTHONPATH=src runs/v2-smoke/venv/bin/python -m tiny_eyes.v2_demo.cli \
  --url https://example.com --goal "open the More information link" --run-id my-run
```

Batch comparison CLI accepts MiniWoB and URL/goal items. It also accepts WebShop test items
(`{"mode":"webshop","task_id":0}`), which use the configured v2 env pool and require that
pool to run with `TINY_EYES_V2_EVAL_ONLY=1`; WebShop uses the training-compatible AXTree-only
policy.

```sh
PYTHONPATH=src runs/v2-smoke/venv/bin/python -m tiny_eyes.v2_demo.compare_cli \
  --items runs/v2-demo/items.json \
  --model original=runs/v2-smoke/hf --model trained=runs/weights/hf_v2pilot2_step20
```

The command writes one static HTML comparison containing all items. Trajectories are written to `runs/v2-demo/trajectories/<run-id>/trajectory.jsonl`
(`type` = start | step | outcome; step records hold the AXTree, thinking, reply, action,
errors) with `screenshots/step-NNN.png` for the initial and requested screenshots.

## Tests

```sh
PYTHONPATH=src runs/v2-smoke/venv/bin/python -m pytest -q
```

The v2 tests use fakes for the model and browser; they need neither torch nor Playwright.

## Deploy note (2019 Mac, not done in this change)

The live v1 deployment (`ssh 100.82.143.17`, container `tey-demo-app` on :8090, llama-servers
on :8091/:8092) was not touched. To add the v2 demo there later, run it as a separate
container on a new port (for example 8093) from the same image, mounting the trajectory
directory, and point `--model` at an existing llama-server (`NAME=http://host:8091/v1`) or
at a checkpoint. Do not reuse port 8090 or stop the existing containers. Playwright needs
the Chromium install step (`playwright install chromium`) in that image.

## Known limits

- Free-URL episodes are unscored; outcomes are judged from the final URL and title, or from
  the MiniWoB `WOB_REWARD_GLOBAL` when the page exposes it.
- The model's thinking is off by default (training used `enable_thinking=False`); pass
  `--enable-thinking` to show a thinking block, but that changes the prompt template.
- BrowserGym captures a screenshot for every observation; the initial screenshot and later
  requested screenshots are sent to the model and shown in the page. WebShop tasks are AXTree-only.
