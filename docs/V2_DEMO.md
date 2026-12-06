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
cd tiny-eyes-rl  # repo root
PYTHONPATH=src runs/v2-smoke/venv/bin/python -m tiny_eyes.v2_demo --port 8093 \
  --model Base=runs/v2-smoke/hf \
  --model v2pilot3-Step-10=runs/weights/hf_v2pilot3_step10 --device auto
# open http://127.0.0.1:8093
```

Models are a selector: `--model NAME=PATH` loads a local HF checkpoint (MPS/CPU); 
`--model NAME=http://host:port/v1` points at an OpenAI-compatible server (llama.cpp, vLLM).
Pass two `--model` flags to compare the same URL and goal side by side. Runs execute in order,
with one local checkpoint resident at a time. The page also supports individual runs.

## Where the model and the browser run

The browser always runs inside the demo process, so it runs wherever you start the demo. The
model runs wherever each `--model` points: a local path (this process) or any `http(s)://.../v1`
endpoint. Endpoint calls send `TINY_EYES_MODEL_TOKEN` as the bearer token when it is set.

| Setup | Browser + page | Model | Command |
|---|---|---|---|
| local | this Mac | this Mac (HF/MPS) | the command above |
| local + MLX server | this Mac | `scripts/v2/model_server_up.sh` | `--model Base=http://127.0.0.1:8100/v1` |
| Modal models | this Mac | Modal GPU (A10G), one vLLM server per checkpoint | `scripts/v2/modal_demo_up.sh` (one command) |
| all on Modal | Modal GPU container | same container | `MODE=all modal deploy scripts/v2/modal_demo.py` |

`modal_demo_up.sh` deploys the endpoints, finds their URLs, starts the page and opens it;
Ctrl-C stops the page and the Modal app. The manual steps are in `scripts/v2/modal_demo.py`. Upload the
checkpoints once with `modal run scripts/v2/modal_demo.py::upload`. Idle containers stop after
10 minutes (the first call after that waits ~7 min for vLLM to start); when any model is on Modal the page shows **Stop Modal GPUs**, which stops the app
at once (`modal app stop -y tiny-eyes-v2-demo`). Deploy again to bring it back.
With thinking on, the endpoint client budget-forces vLLM itself (think up to the token budget,
close `</think>`, then up to 48 action tokens), as the benchmark client does.

### Native tool calls (`TINY_EYES_ACTION_FORMAT=tools`)

Export `TINY_EYES_ACTION_FORMAT=tools` before starting the page (local or `modal_demo_up.sh`).
The demo then uses the training/eval tool contract (`tool_contract("miniwob", policy)`), sends the
tools with each chat request, converts the model's `<tool_call>` with `tool_call_to_action`, keeps
the raw reply in history and sends each action's feedback plus the next observation in one `tool`
turn (rejected calls: `BID_ERROR` + the training reject reason). Endpoints need a vLLM server
with thinking on (the Modal setup); local HF checkpoints get the tools in their chat template.
Unset, text mode is unchanged. The step log shows the raw `<tool_call>` for rejected replies and
the converted action for valid ones.

`DEMO_MODELS` paths are relative to the `runs/` of the checkout you run from. The tools
checkpoints live in the `te-smoke-tools` worktree (`.claude/worktrees/te-smoke-tools/runs/weights`),
so upload them from there. Then start the demo from a checkout that contains this change and
has `runs/v2-smoke/venv` (the page's Python; the models are read from the volume, not locally):

```sh
export TINY_EYES_ACTION_FORMAT=tools
export DEMO_MODELS=v2pilot8-s20=weights/hf_v2pilot8_step20,v2tools-p1-s10=weights/hf_v2tools-p1_step10,v2tools-p1-s30=weights/hf_v2tools-p1_step30
(cd .claude/worktrees/te-smoke-tools && modal run scripts/v2/modal_demo.py::upload)  # once, where the weights are
scripts/v2/modal_demo_up.sh   # from a checkout with this change; then turn thinking on in the page
```

(`v2pilot8-s20` was trained in text mode; in tools mode it is an off-contract baseline.)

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

The live v1 deployment (`ssh mac2019`, container `tey-demo-app` on :8090, llama-servers
on :8091/:8092) was not touched. To add the v2 demo there later, run it as a separate
container on a new port (for example 8093) from the same image, mounting the trajectory
directory, and point `--model` at an existing llama-server (`NAME=http://host:8091/v1`) or
at a checkpoint. Do not reuse port 8090 or stop the existing containers. Playwright needs
the Chromium install step (`playwright install chromium`) in that image.

## Known limits

- Free-URL episodes are unscored; outcomes are judged from the final URL and title, or from
  the MiniWoB `WOB_REWARD_GLOBAL` when the page exposes it.
- The page starts with thinking enabled for both models. Toggle Thinking to use the
  same setting for both runs. Local inference uses the demo's sampled MPS decoding.
- BrowserGym captures a screenshot for every observation; only requested ones are sent to
  the model or shown in the page.
