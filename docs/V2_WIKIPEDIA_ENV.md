# v2 Wikipedia env (Kiwix on the 2019 Mac)

## What runs where
- **Host**: 2019 Mac, `100.82.143.17` (OrbStack docker at `/usr/local/bin/docker`).
- **ZIM**: `~/tey-wiki/zim/wikipedia_en_top_maxi_2026-09.zim` on the host, 6.99 GB,
  sha256 `7c08d2a7…a6b0a` (matches Kiwix's published `.sha256`).
  Chosen as the largest full-text English variant ≤ 15 GB. Full `all_nopic`/`all_maxi` are 49–119 GB;
  `all_mini` (13 GB) is lead-section only.
- **Server**: `ghcr.io/kiwix/kiwix-serve:latest`, container `tey-wiki-kiwix`, host port **8895** → 8080.
- **Base URLs**:
  - article: `http://100.82.143.17:8895/content/wikipedia_en_top_maxi_2026-09/<Article_Title>`
  - search: `http://100.82.143.17:8895/search?books.name=wikipedia_en_top_maxi_2026-09&pattern=<q>`
- Other containers on the host are not touched (`tey-demo-app`, `tey-wa-shopping-admin`, `tey-*`, `fervent_kepler`).

## Start / stop / status
From the M5, repo root:
```
scripts/v2/wiki_env.sh start    # docker run tey-wiki-kiwix (refuses if the ZIM is missing)
scripts/v2/wiki_env.sh status   # container state + HTTP check
scripts/v2/wiki_env.sh stop     # stops and removes tey-wiki-kiwix only
```
Environment overrides: `TEY_WIKI_HOST`, `TEY_WIKI_PORT`, `TEY_WIKI_ZIM`, `TEY_WIKI_REMOTE_DIR`.

## Re-download / verify the ZIM
```
ssh 100.82.143.17 'mkdir -p ~/tey-wiki/zim && curl -sSL -C - -o ~/tey-wiki/zim/wikipedia_en_top_maxi_2026-09.zim \
  https://download.kiwix.org/zim/wikipedia/wikipedia_en_top_maxi_2026-09.zim'
ssh 100.82.143.17 'shasum -a 256 ~/tey-wiki/zim/wikipedia_en_top_maxi_2026-09.zim'
```

## Tasks and checks
- `manifests/v2_wikipedia_tasks.json`: native WebArena-Verified tasks referencing wikipedia (23),
  none runnable on a wikipedia-only env (17 need map, 6 need gitlab). Article presence is recorded.
  No derived or custom infobox tasks.
- `scripts/v2/wiki_native_tasks.py` regenerates the native block.
- `scripts/v2/wiki_smoke.py` runs AXTree sizes and native AgentResponseEvaluator rewards; output in
  `results/v2/wikipedia_env_smoke.{md,json}`.
- `src/tiny_eyes/v2_wiki.py` holds the exact-match normalisation and reward helpers. Its tests are in
  `tests/test_v2_wiki.py`.

## Limits
- Native end-to-end wiki reward needs the map/gitlab sites, which are not served here.
- AXTree per article page is about 65k–73k approximate tokens, so compression is mandatory before use.
- Port 8895 binds `0.0.0.0` on the Mac (read-only wiki content, no auth).
