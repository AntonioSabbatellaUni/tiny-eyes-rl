# WebShop Small smoke test (tiny-eyes v2)

Date: 2026-11-24 · Host: Apple Silicon (M5), Docker Desktop, linux/arm64 container
Final run: `runs/v2-webshop/smoke-run3.log` · raw rows: `results/v2/webshop_smoke.jsonl` (10 rows: good + bad per index; every HTTP action with its time)

## Reproduce

```bash
cd /Users/antoniosb/projects/tiny-eyes-rl
# 1. build (context = docker/env; final image from build-7.log)
DOCKER_BUILDKIT=1 docker build -f docker/env/Dockerfile.webshop-small -t tiny-eyes-webshop-small docker/env
# 2. start the server container (loopback port 3300)
docker run -d --name tey-webshop-server -p 127.0.0.1:3300:3000 tiny-eyes-webshop-small
# 3. smoke: 5 indices, good + bad trajectories, determinism check (stdlib only, runs on the host)
python3 scripts/v2/webshop_smoke.py --base http://127.0.0.1:3300 --indices 0,1,2,3,4
# 4. stop our container
docker rm -f tey-webshop-server
```

## Setup decisions (what changed from the draft)

- **Data source:** upstream Google Drive links return 404. The three small-set files come from the public HF dataset `YWZBrandon/webshop-data` at revision `ce990fff5aee388db2706f07820c578ab68e0453`, with SHA-256 checks. A second mirror (`HongbangYuan/webshop`) is byte-identical.
  - items_shuffle_1000.json `30a4765c3a327af72d9a9a95a6b2486d516f0fa1d3ecd83681901ce82a21b269`
  - items_ins_v2_1000.json `f88a36314a397b53b3d9c3fa5878e5f7b26d35019a51ec83fbedeca61a948f6f`
  - items_human_ins.json `cf78667548a71786e1d9049c24b802e48e1084ad4bb021cae56ce1f6d96954a3`
- **Server:** upstream Flask app `web_agent_site.app` at `princeton-nlp/WebShop@64fa2a5`. Reset-by-index uses its `fixed_<tag>_<index>` session ids. The reward comes from the server's `/done` route (native reward, unchanged).
- **Determinism fix (build-7):** upstream draws price bounds with the unseeded global `random` inside `get_goals()`, before its own `random.seed(233)`. So the instruction text changed on every container start (same target product, different price). The container CMD now seeds `random` with 233 before importing the app. Verified: the instruction texts for indices 0–4 are identical across two container restarts.
- **Pins needed on arm64 / Python 3.8.20:**
  - `faiss-cpu==1.7.2`: pyserini 0.17 imports faiss at load.
  - `pydantic==1.10.13`: spaCy 3.3 pulls pydantic 1.8.2, which crashes on Python 3.8.20's `typing`. spaCy's metadata caps pydantic below 1.9, so pydantic is installed last and the spaCy model with `--no-deps`.
- **Dropped:** pandas, scikit-learn, transformers, gdown (not on the server path). `torch==1.11.0` is kept because the text env imports it.
- **Index:** Lucene over the 1000-product set only (`indexes`).

## Results (5 indices, final run)

| idx | instruction (price bound) | good reward | bad reward | bought ASIN (good / bad) |
|---|---|---|---|---|
| 0 | blue toothbrushes, under $50 | **1.00** | 0.67 | B09MW563KN / B09MW563KN |
| 1 | 12 blue diamond almonds, gluten free, pecan, under $50 | 0.67 | 0.67 | B003I567W4 / B003I567W4 |
| 2 | men's size 10.5 black loafers, rubber soles, under $60 | **0.75** | 0.50 | B07HP6LVRS / B07HP6LVRS |
| 3 | folding storage ottoman, faux leather, 60x40x40cm, under $180 | **1.00** | 0.75 | B09NTCCVGX / B09NTCCVGX |
| 4 | gluten-free vegan protein shake, soy-free, under $50 | 1.00 | 1.00 | B07FYPSNH8 / B07FYPSNH8 |

- Good > bad on 3/5. Ties on 1 and 4: both policies bought the same product, so only the option choice differed and the reward didn't change. The good policy is a simple heuristic (top-3 title overlap, option overlap), not an oracle.
- All rewards in [0, 1] (checked). Same index under a second session gives the identical instruction on all 5 (within a run), and across restarts after the build-7 fix.

## Timings (single run, HTTP round-trips to the local server, not browser time)

- Server init (first request, lazy load): **0.06 s**
- Reset: mean **0.0022 s** over 15 resets
- Per action, 46 actions: mean **0.019 s**, median 0.011 s
  - click_result n=20 mean 0.008 s · choose_option n=6 mean 0.007 s · search n=10 mean 0.037 s · buy (computes reward) n=10 mean 0.031 s

Indicative only: one run, and Docker Desktop on the Mac adds overhead.

## Image and memory

- Image `tiny-eyes-webshop-small`: **1.93 GB** on disk.
- Server container RAM during the run: **~370 MiB** (`docker stats`), Docker VM limit 7.8 GiB.

## Caveats

- Only the scripted good and bad policies were run, not a learned policy.
- Reward values are the server's native `get_reward`, unchanged.
- The data is a third-party HF mirror of the upstream small set. The upstream Drive files are gone; the mirror's files are checksum-pinned and match a second mirror, but are not verified against the original release.
- Build warnings: spaCy's metadata complains about the pydantic pin (expected; runtime verified); `thefuzz` warns about the slow SequenceMatcher (speed only).
