# v2 free-URL demo (M0)

BrowserGym observation (flattened AXTree, bids), frozen v2 prompt and parser from
`src/tiny_eyes/v2_policy.py`, screenshot only after the model emits `get_screenshot()`.
The v1 Mirage demo (`tiny_eyes.demo.server`, port 8090) is unchanged and still runs separately.

## Run locally (M5)

Requirements: the smoke venv (`runs/v2-smoke/venv`) with `browsergym-core==0.14.3` and
`playwright` installed, and a Chromium build. On the M5 the cached
`~/Library/Caches/ms-playwright/chromium-1217` is found automatically; otherwise set
`V2_CHROMIUM_PATH` or pass `--chromium-path`.

```sh
cd /Users/antoniosb/projects/tiny-eyes-rl
PYTHONPATH=src runs/v2-smoke/venv/bin/python -m tiny_eyes.v2_demo --port 8093 \
  --model qwen3.5-0.8b=runs/v2-smoke/hf --device auto
# open http://127.0.0.1:8093
```

Models are a selector: `--model NAME=PATH` loads a local HF checkpoint (MPS/CPU); 
`--model NAME=http://host:port/v1` points at an OpenAI-compatible server (llama.cpp, vLLM).
Pass several `--model` flags to choose between them in the page. Only one model is resident.

Single episode from the shell (no server):

```sh
PYTHONPATH=src runs/v2-smoke/venv/bin/python -m tiny_eyes.v2_demo.cli \
  --url https://example.com --goal "open the More information link" --run-id my-run
```

Trajectories are written to `runs/v2-demo/trajectories/<run-id>/trajectory.jsonl`
(`type` = start | step | outcome; step records hold the AXTree, thinking, reply, action,
errors) with `screenshots/step-NNN.png` only for requested screenshots.

## Tests

```sh
docker run --rm -v "$PWD":/w -w /w tiny-eyes-env sh -c 'pip install -q pytest; PYTHONPATH=src python -m pytest -q tests'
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
- BrowserGym captures a screenshot for every observation; only requested ones are sent to
  the model or shown in the page.
