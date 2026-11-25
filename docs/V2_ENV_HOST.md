# v2 environment host: the 2019 Intel Mac

Environments run on the 2019 Intel Mac (OrbStack, `100.82.143.17`, 4 CPUs, Docker VM ~16 GB per the owner).
Only model inference stays on the M5. The live v1 demo (`tey-demo-app`, llama-servers on 8091/8092) and
`tey-wa-shopping-admin` must keep running; the scripts below check for them and never stop them.

## What runs where

| Where | What | Port (Mac side → local) | Restart | Notes |
|---|---|---|---|---|
| Mac, `tey-env-server` | MiniWoB env pool, `tiny_eyes.v2_env_server`, 2 Chromium workers × 8 contexts (N=16) | `127.0.0.1:19201` → `127.0.0.1:19201` | `unless-stopped` | bearer token, `--cpus 3 --mem 2g` |
| Mac, `tey-webshop-server` | WebShop human goals (eval only) | `127.0.0.1:3300` → `127.0.0.1:3310` | existing service | Never used for training |
| Mac, `tey-webshop-synth` | WebShop synthetic goals (training) | `127.0.0.1:3301` → `127.0.0.1:3311` | existing service | Train indices are checked against the manifest |
| Mac, `~/tey-driver` | episode driver (`miniwob_screen.py`) run via `run_screen_mac2019.sh` | none (loopback only) | on demand | venv with Pillow; stdlib otherwise |
| M5, shared model server | OpenAI-compatible policy endpoint | Mac `127.0.0.1:8100` ← reverse tunnel | owned by the model-server session | not created here |
| M5, `scripts/v2/miniwob_screen.py` | local driver with a local checkpoint (fallback) | none | on demand | local Docker worker mode, default |

Local port `3300` on the M5 is held by OrbStack, so the WebShop tunnels use `3310` for human goals and
`3311` for synthetic training goals. The Mac-side ports are `3300` and `3301` respectively.
The env-server container proxies WebShop actions to `TINY_EYES_V2_WEBSHOP_URL` (default
`http://host.docker.internal:3301`); the synthetic container stays on its existing Docker network.

## Tunnel (M5 → Mac)

```sh
scripts/v2/tunnel_mac2019.sh up       # forwards 19201, 3310 and 3311; prints health
scripts/v2/tunnel_mac2019.sh status
scripts/v2/tunnel_mac2019.sh down     # kills only the SSH processes with these service forwards
```

The bearer token lives at `~/.config/tiny-eyes/env_pool_token` (outside the repo, chmod 600, created on first
deploy). The Mac keeps a copy in `~/tey-env-server/env` (chmod 600, read via `--env-file`), so the token
never appears in a command line.

## Start, stop, status

```sh
scripts/v2/env_service_mac2019.sh deploy          # sync server, refresh tey-env-server, start both
scripts/v2/env_service_mac2019.sh start|stop|status|logs [env|webshop|all]
```

`deploy` refuses to run unless `tey-demo-app`, `tey-wa-shopping-admin` and both llama-servers are up. It
only ever creates, removes or stops `tey-env-server` and `tey-webshop-server` by name. `status` prints
container state, `docker stats` for the env, WebShop, demo and shopping-admin containers, uptime, and both
health checks (the env health check runs on the Mac with the Mac's own token).

Knobs: `ENV_WORKERS` (2), `ENV_CONTEXTS` (8 per worker), `ENV_CPUS` (3), `ENV_MEM` (2g), `WEB_CPUS` (1),
`WEB_MEM` (2g).

## Running a screen on the Mac

```sh
scripts/v2/run_screen_mac2019.sh <name> --tasks browsergym/miniwob.click-button --seeds 42 --group-size 8
```

It syncs the driver bundle to `~/tey-driver`, runs `miniwob_screen.py --model-url http://127.0.0.1:8100/v1
--env-url http://127.0.0.1:19201` on the Mac, and copies `results/v2/mac2019/<name>.jsonl` back. It needs the
model server reachable on the Mac at `127.0.0.1:8100` (the model-server session's reverse tunnel). Without
it the run fails on the first model call.

Local fallback on the M5, unchanged: `miniwob_screen.py <checkpoint>` (default: local Docker worker). Remote
env from the M5: `--env-url http://127.0.0.1:19201` with `TINY_EYES_V2_ENV_TOKEN` set.

## Measured

Env pool (`results/v2/env_pool_bench/summary`, 3 reps each, 90 s + 15 s warmup, run by the other agent):

| N (workers × contexts) | steps/s | step p50 | step p95 | reset p50 |
|---|---|---|---|---|
| 4 (2×2) | 3.1–3.7 | 0.9–1.1 s | 1.4–1.7 s | 0.28–0.30 s |
| 8 (2×4) | 5.3–5.5 | 1.2–1.3 s | 1.8–2.1 s | 0.34–0.38 s |
| **16 (2×8), deployed** | 5.4–6.1 | 2.2–2.4 s | 3.6–4.5 s | 0.82 s |
| 32 (2×16) | 6.5–7.3 | 4.2–4.6 s | 5.8–6.1 s | 1.5–1.7 s |

N=16 keeps about 80% of the N=32 throughput at about half the step latency, so it is the default. The Mac
has 4 CPUs shared with llama-server, which is why throughput is far below what the 4 contexts-per-CPU
arithmetic suggests.

RAM and CPU (`docker stats`, Mac, during the checks above): `tey-env-server` ~240 MB idle, ~610–680 MB under
bench load; `tey-webshop-server` ~475 MB; `tey-wa-shopping-admin` ~1.0 GB; `tey-demo-app` ~175 MB.

## Verification

- **WebShop, through the tunnel (`127.0.0.1:3310`), `scripts/v2/webshop_smoke.py`, indices 0–4:** instruction
  determinism 5/5 (same index, new session, same text). Native rewards in [0,1] for all 10 episodes (good:
  1.0, 0.67, 0.75, 1.0, 1.0; bad: 0.67, 0.67, 0.5, 0.75, 1.0). Good > bad on 3/5 indices. Median step
  latency 0.49 s, search ~1.9 s mean. The Mac's container logged 72 requests during the run, which confirms
  the remote target. Output: `results/v2/webshop_smoke_mac2019.jsonl`.
- **Env parity, same seed (42), click-button, M5 Docker worker vs Mac env pool:** the first observation is
  identical (goal, AXTree, BIDs). `click('12')` gives reward 1.0 and `terminated=true` on both.
- **Driver on the Mac:** `miniwob_screen.py --model-url` with a mock OpenAI endpoint over a temporary reverse
  tunnel and the env on loopback: 2/2 episodes, reward 1.0.
- **Test suite:** `tests` in the `tiny-eyes-env` container: 207 passed, 1 skipped. The remote shim has its own
  tests in `tests/test_v2_screen_remote.py`.
- **Screen, local vs remote, same code, click-button, seed 42, 2 samples** (`results/v2/miniwob_screen_{local,remote}_click-button.jsonl`): both transports 2/2 at reward 1.0, each episode one `click('12')`. An earlier pair of runs disagreed (local 0/2, remote 2/2), but those were launched from different versions of the screen script while another session was editing it; with the same code both agree. The isolated step probe (`click('12')` on seed 42, local and remote) also gave reward 1.0 on both.

## Known gaps

- The WebShop image is `linux/arm64` (built on the M5) and runs under emulation on the x86 Mac. It works, but
  steps are slower (median 0.49 s). Rebuilding for `linux/amd64` is the fix.
- Loading an image straight into the Mac's Docker VM failed with "no space left on device". The image was
  staged as a tar in the Mac's host disk and loaded with `docker load -i`; the tar was removed afterwards.
- `tests/test_v2_screen_remote.py` covers the shim only; the Mac path (`run_screen_mac2019.sh`) has no
  automated test.
