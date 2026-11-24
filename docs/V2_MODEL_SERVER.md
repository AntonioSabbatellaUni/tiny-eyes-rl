# v2 model server: one model process on the M5, the envs on the 2019 Mac

Status: **live** on the M5 (MLX engine, `model_server_up.sh`), verified from the 2019 Mac. Results at the end.

## Why

Every v2 driver used to load its own copy of Qwen3.5-0.8B on MPS. Several agents at once meant
several copies on the M5, and the M5 lagged. The decision (owner, 24/11): the M5 runs exactly
**one** model process, a server. Browsers, MiniWoB/WebShop/WebArena environments and episode drivers
run on the 2019 Mac (`100.82.143.17`, OrbStack). The drivers reach the model over HTTP.

```
 2019 Mac (OrbStack)                                  M5 (this machine)
 ┌──────────────────────────────────────┐            ┌──────────────────────────────────────┐
 │ tey-model-screen-NAME (container)    │            │ model server  (one process, MLX)     │
 │   miniwob_screen.py --worker process │            │   0.0.0.0:8100  /v1/chat/completions │
 │   Chromium + MiniWoB (local)         │            │                                      │
 │   --model-url http://host.internal:8100/v1 ──────► │ ssh -R 127.0.0.1:8100 ◄──── tunnel  │
 │                                      │  Mac       │   (ssh -N from the M5)               │
 │ tey-env-server, tey-webshop-server   │  loopback  └──────────────────────────────────────┘
 │ (live, untouched)                    │
 └──────────────────────────────────────┘
```

The M5 side is `scripts/v2/model_server_up.sh`: the server and the reverse tunnel, with pid files.
`host.internal` (OrbStack) reaches the Mac's loopback, where the tunnel lands; this was checked
with a probe against the running `tey-env-server` (HTTP 401 from `127.0.0.1:19201`, so the route
works). No sshd change and no socat are needed.

## Files

| file | role |
|---|---|
| `src/tiny_eyes/v2_model_server.py` | the server: request parsing, one FIFO queue and one worker thread, bearer token, `MLXEngine` (default) and `HFEngine` (`--engine hf`) |
| `src/tiny_eyes/v2_model_client.py` | stdlib client: `ModelClient`, `RemoteSampler` (the `rollout_model.Sampler` contract), `RemoteGenerator` (the demo / day-to-day contract) |
| `scripts/v2/model_server_up.sh` | start the server (MLX by default) and the tunnel; `status` |
| `scripts/v2/model_server_down.sh` | stop both, only the pids it recorded |
| `scripts/v2/miniwob_screen_mac2019.sh` | Mac side: sync the code, run one `tey-model-screen-NAME` container, fetch the jsonl |
| `scripts/v2/mlx_parity.py` | parity (greedy replies) and speed, HF vs MLX, through the server's own engine classes |
| `runs/v2-mlx/` | MLX venv (`uv`, Python 3.12) and converted weights; gitignored with `runs/` |
| `runs/v2-model-server/` | `server.pid`, `tunnel.pid`, `server.log`, `tunnel.log` |

## Setup

### MLX venv (no global installs)

```sh
uv venv --python 3.12 runs/v2-mlx/venv
uv pip install --python runs/v2-mlx/venv/bin/python mlx-vlm pillow torch torchvision
```

`torch` and `torchvision` are CPU-only use here: the processor (`Qwen2VLImageProcessorFast`) needs
them for image preprocessing. Nothing is loaded to MPS by the MLX path. mlx-vlm 0.8.1, mlx 0.32.4,
transformers 5.24.1 at the time of writing.

### Convert a checkpoint to MLX

The owner's rule: convert the exact training checkpoint, bf16, no quantization first.

```sh
runs/v2-mlx/venv/bin/python -m mlx_vlm convert \
  --hf-path runs/v2-smoke/hf --mlx-path runs/v2-mlx/models/v2-smoke-hf-bf16 --dtype bfloat16
```

The output directory name must be `runs/v2-mlx/models/<last two checkpoint path parts>-bf16`,
which is what `default_mlx_path()` derives. For `runs/weights/<name>` that is
`runs/v2-mlx/models/weights-<name>-bf16`. Pass `MLX_PATH=...` to override.

The converted directory's own processor metadata does not load in transformers, so the server
takes the prompt renderer and image preprocessing from the source checkpoint, whose processor
files are the same. The rendered prompts were checked to match the HF renderer exactly, for a
text-only message, for an image message, and with thinking off and on.

## Run

```sh
scripts/v2/model_server_up.sh            # server (MLX) + tunnel, waits for /health
scripts/v2/model_server_up.sh status     # pids, tunnel, health, other model processes
scripts/v2/model_server_down.sh          # stops the supervisor, then the tunnel, then the server (SIGTERM, 30 s, then KILL)
scripts/v2/model_server_up.sh keep       # supervisor: restarts the server and the tunnel if they die
```

`keep` is the one to leave running. A loop (every 15 s, `KEEP_INTERVAL`) restarts the server when its
process is gone, restarts it after 3 failed `/health` checks while the process is still alive, and
restarts the tunnel when its process is gone. Once a minute it checks that the 2019 Mac reaches the
server through the tunnel, and restarts the tunnel after 2 failures. Log: `runs/v2-model-server/keep.log`.
Restarts by `keep` do not apply the "another model process is running" refusal: this server is the shared
model, and a restart should not leave every client without it. A warning line is logged when that happens.
Tested in an isolated copy of the repo on port 8199 with a stand-in model: `kill -9` of the server and of the
tunnel were each restored within about 15 s, and `down` stopped the whole stack without restarts.

Environment for `up`: `CHECKPOINT` (default `runs/v2-smoke/hf`), `ENGINE=mlx|hf`, `MLX_PATH`,
`MODEL_NAME`, `PORT` (8100), `MAC` (100.82.143.17), `MAC_PORT` (8100), `NO_TUNNEL=1`, `NO_TOKEN=1`.

`up` refuses to start when another model process is running on the M5 (a process that runs a
model: python or llama-server with one of the v2 entry points). That rule is the point of the
server. `ALLOW_OTHER_MODELS=1` overrides it on purpose.

To switch checkpoint, `down` and then `up` with a new `CHECKPOINT`. One process serves one
checkpoint.

### Token

`up` creates `~/.config/tiny-eyes/model_server_token` (48 hex, chmod 600, outside the repo) the
first time. The server reads it with `--token-file`; `/v1/*` then needs `Authorization: Bearer`.
`/health` is open. Clients read `TINY_EYES_MODEL_TOKEN` from the environment. The token never goes
on a command line: `up` and `status` pass it to curl through a file descriptor, and the Mac side
gets it in an env file written 600 over ssh stdin.

The server binds `0.0.0.0` as asked, so it is reachable on the LAN too. The token is what keeps it
closed to anyone else there.

## API

OpenAI-compatible subset, on the M5 at `http://127.0.0.1:8100` (or `http://host.internal:8100` from
the Mac, through the tunnel).

- `GET /health` → `{"status":"ok","model","device","queue_depth","served","errors","uptime_s"}`
- `GET /v1/models` → the one served id (default: the checkpoint's last two path parts, e.g. `v2-smoke/hf`)
- `POST /v1/chat/completions`

Request fields: `messages` (text and `image_url` parts with a base64 `data:image/png|jpeg|webp` URI),
`max_tokens` (1–512, the server cap), `temperature` (0–2; 0 means greedy), `top_p` (0–1),
`n` (1–8, samples of one prompt), `stop` (up to 4 extra strings), `seed`, `enable_thinking`
(also accepted as `chat_template_kwargs.enable_thinking`; default off).

Response: `choices[i].message.content`, `finish_reason` (`stop` or `length`), `usage`, and per choice
`generated_tokens` (counted like the local drivers, including the stop token). `model` is not
enforced: one process serves one checkpoint, and the demo sends its own label.

Behaviour:

- Requests are queued FIFO and served by one worker thread. Two requests never run together.
  A full queue (32) returns 503 and the client retries. A request older than the timeout (900 s)
  returns 504.
- `n > 1` is sequential sampling on MLX (one prompt, `n` seeded draws, seed + index). On HF it is one
  `generate` call with `num_return_sequences=n`.
- `seed` sets the sampler's RNG before generation. A seeded remote call draws the same way as the seeded
  local call, given identical logits.
- Replies are cut at the first `<|im_end|>` or `<|endoftext|>` (the same rule as the local drivers), then at
  any extra stop string. Thinking tags are not special tokens here, so `<think>…</think>` survives.
- Not supported: streaming, logprobs, tools, more than one model per process.
- The server logs one line per request (method, path, status) and never the messages.

Errors: `{"error":{"message","type","code"}}`, status 400 (bad request), 401 (token), 404 (path),
503 (queue full), 504 (timeout), 500 (generation failed).

## Which scripts accept `--model-url`

Each takes an OpenAI-compatible base URL (`http://host:8100/v1`), the token from
`TINY_EYES_MODEL_TOKEN`, and runs without a local checkpoint.

| script | flag | notes |
|---|---|---|
| `scripts/v2/miniwob_screen.py` | `--model-url`, `--model-name`, `--worker docker\|process` | `--worker process` runs the browser in the current interpreter, for a `tey-*` container on the Mac (no docker socket there). Each record gets `generator` (`model_server` or `local_hf`) and `served_model`. |
| `scripts/v2/webshop_rollouts.py` | `--model-url`, `--model-name` | `--base` is the WebShop server, unchanged. |
| `scripts/v2/webarena_rollouts.py` | `--model-url`, `--model-name` | the browser and site paths are still the M5 ones (`webarena_smoke.py`); running it on the Mac needs those made configurable first. Not verified on the Mac. |
| `scripts/v2/daytoday_bench.py` | `--model-url` | greedy decoding (temperature 0). Skips the MPS slot wait. |
| `src/tiny_eyes/v2_demo` (`python -m tiny_eyes.v2_demo`) | `--model NAME=http://…/v1` (already there) | the registry now sends `TINY_EYES_MODEL_TOKEN` too. |

## Run a MiniWoB screen on the Mac through the tunnel

```sh
scripts/v2/model_server_up.sh                      # on the M5, the server must be up
scripts/v2/miniwob_screen_mac2019.sh sync          # code, manifest and token file to the Mac
scripts/v2/miniwob_screen_mac2019.sh run click-button-remote \
    --tasks browsergym/miniwob.click-button --seeds 42 --group-size 2
```

The container is `tey-model-screen-<NAME>`, created with `--rm` and removed by name if left over. It
gets `--cpus 2 --memory 3g`. Results come back to `results/v2/<NAME>.jsonl`.

## Verification

Run on 2026-11-24, after the day-to-day bench released the M5 model slot.

**Server.** `scripts/v2/model_server_up.sh` started the MLX engine on `runs/v2-smoke/hf` (converted to
`runs/v2-mlx/models/v2-smoke-hf-bf16`). `/health` → `device: mlx`, `model: v2-smoke/hf`. A real completion
on a MiniWoB prompt returned `click('12')` (finish `stop`, 6 tokens). Without the bearer token `/v1/models`
returns 401. The tunnel is up, and from the 2019 Mac `http://127.0.0.1:8100/health` returns HTTP 200.

**Parity, HF (transformers, MPS) vs MLX (mlx-vlm), greedy, thinking off.** Seven prompts built from real
MiniWoB observations (`scripts/v2/mlx_parity.py prompts`): five text-only (policy `on_demand`) and two with
the first screenshot. Output: `runs/v2-mlx/parity/{hf,mlx}.jsonl`.

| prompt | task, seed | HF reply | MLX reply | same |
|---|---|---|---|---|
| p0 | click-button, 42 | `click('12')` | `click('12')` | yes |
| p1 | enter-text, 42 | `click('15')` | `click('15')` | yes |
| p2 | login-user, 42 | `click('16', 'value')`… | `fill('16', 'augus')`… | **no** (first-action verb differs; near-tie in bf16 numerics) |
| p3 | click-dialog, 42 | `click('20')` | `click('20')` | yes |
| p4 | form-sequence, 42 | `click('24')` | `click('24')` | yes |
| p5 | click-button, 43 (screenshot) | `click('15')` | `click('15')` | yes |
| p6 | click-dialog, 43 (screenshot) | `click('20')` | `click('20')` | yes |

Greedy replies identical: **6/7**.

**Speed, one ~3.6k-token text prompt, same machine (M5), one engine at a time.**

| engine | prefill tok/s (ttft) | decode tok/s (64 tokens) |
|---|---|---|
| HF, MPS bf16 | 3,222 (1.12 s) | 24.5 |
| MLX, bf16 | 7,669 (0.47 s) | 105.2 |

**MiniWoB screen through the tunnel, from the 2019 Mac.** One family (click-button), seed 42, two samples,
policy = the M5 MLX server (`--model-url http://host.internal:8100/v1`, `--worker process`), browser in
`tey-model-screen-mlx-click-button-s42` on the Mac: `results/v2/mlx-click-button-s42.jsonl`.
Both episodes: reward 1.0, terminated, one action `click('12')`, `generator: model_server`,
`served_model: v2-smoke/hf`.

**Control, same server, browser in the M5's docker worker:** `results/v2/mlx-click-button-s42-m5docker.jsonl`,
reward 1.0 on both samples. So the browser location (Mac container vs M5 docker) does not change the reward here.

**Compared with the older local result** (`results/v2/miniwob_screen_local_click-button.jsonl`, reward 0.0 on
seed 42, two samples, prompt `browsergym-bid-v3`): not a like-for-like comparison. The stored run used an
older prompt version and worker, and it ended on `done()` after `click('12')` without termination. The current
code terminates on the click in both remote and M5-docker runs. Stated plainly: the reward changed, and the
stored reference predates the current prompt and worker.

Unit tests: `tests/test_v2_model_server.py` and `tests/test_v2_model_client.py` (fake engine, no model). Full suite in
`tiny-eyes-env`: 354 passed, 1 skipped.

## Limits and notes

- MLX `n > 1` is sequential; HF is batched. Seeds differ between the two, so compare greedy replies or
  reward, not samples.
- MLX and HF are different numerics on MPS and Metal. Greedy replies can differ after a few tokens;
  the parity table reports exactly how many matched.
- The `generated_tokens` for MLX come from mlx-vlm's counter, which may differ from HF's by the stop token.
- The MLX processor is loaded as mlx-vlm's `load_processor(checkpoint, eos_token_ids=...)`, with the detokenizer attached; it needs torch and torchvision in the MLX venv (for image preprocessing only).
- Owner's rule still applies: stopping other workloads on the 2019 Mac needs the list first and a restart after.
  This server does not touch them.
