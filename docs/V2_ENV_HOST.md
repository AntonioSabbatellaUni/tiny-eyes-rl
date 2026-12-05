# v2 environment host: the 2019 Intel Mac

The Mac runs the BrowserGym environment pool and WebShop services. The M5 runs model inference and reaches the Mac through SSH forwards; the GPU box reaches both through the M5. The launcher brings up these forwards with `scripts/v2/tunnel_box.sh`.

## Services

| Service | Mac address | Purpose |
|---|---|---|
| `tey-env-server` | `127.0.0.1:19201` | BrowserGym lease pool, including MiniWoB and WebShop sessions |
| `tey-webshop-server` | `127.0.0.1:3300` | Held-out human WebShop goals |
| `tey-webshop-synth`, `-synth2`, `-synth3` | `127.0.0.1:3301`-`3303` | Synthetic WebShop training goals (`SYNTH_REPLICAS=3`) |
| WebArena shopping admin | `127.0.0.1:7780` | WebArena evaluation |

The env-server container reaches the synthetic WebShop replicas at `http://host.docker.internal:3301`-`3303` (one per worker group). The human and synthetic WebShop services are forwarded to M5 ports 3310 and 3311 respectively. All SSH forwards bind to loopback.

## Deploy and manage

```sh
scripts/v2/env_service_mac2019.sh deploy
scripts/v2/env_service_mac2019.sh status
scripts/v2/tunnel_mac2019.sh up
scripts/v2/tunnel_mac2019.sh status
```

`env_service_mac2019.sh deploy` syncs the pool code and starts the managed containers. It refuses to stop or replace the existing demo and shopping-admin services. `tunnel_mac2019.sh` forwards the env pool and WebShop ports to the M5. The launcher adds the WebArena and synthetic WebShop forwards before connecting the GPU box.

The pool bearer token is stored in `~/.config/tiny-eyes/env_pool_token` and copied to the Mac in a mode-600 env file. It is read from the environment by the remote client and is never placed on a command line.

The pool defaults to eight Chromium workers with eight isolated contexts each (64 contexts). `ENV_WORKERS`, `ENV_CONTEXTS`, `SYNTH_REPLICAS`, `ENV_CPUS`, and `ENV_MEM` configure the env service. The M5 side uses `TINY_EYES_V2_ENV_URL=http://127.0.0.1:19201` and `TINY_EYES_V2_ENV_TOKEN`.

## Limits

The Mac-side service needs Docker and the configured WebShop services. The automated tests cover the remote env client and server protocol; they do not start the Mac containers or exercise the live SSH tunnels.
