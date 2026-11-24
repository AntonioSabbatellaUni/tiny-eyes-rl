# Wikipedia (Kiwix) env smoke — 2026-11-24

Env: `wikipedia_en_top_maxi_2026-09.zim` (6.99 GB, sha256 verified) served by
`kiwix-serve` in container `tey-wiki-kiwix` on the 2019 Mac, `http://100.82.143.17:8895/`.
Raw output: `results/v2/wikipedia_env_smoke.json` (produced by `scripts/v2/wiki_smoke.py`).

## 1. Native reward, 3 WebArena-Verified tasks that reference wikipedia

Only the native **AgentResponseEvaluator** is run. The NetworkEventEvaluator needs the
map or gitlab site, which this env does not serve, so the full task reward is not computed.

| task | expected (native) | correct answer | reward | wrong answer | reward |
|---|---|---|---|---|---|
| 97 | `["914km"]` | `["914km"]` | 1.0 | `["0km"]` | 0.0 |
| 265 | `[{relation_id 2176999, distance 459km}]` | same | 1.0 | `relation_id 2177000, distance 0km` | 0.0 |
| 267 | `[{relation_id 2176999, duration 01:33:00}]` | same | 1.0 | `relation_id 2177000, duration 00:00:01` | 0.0 |

## 2. AXTree size of article pages (Playwright, `body` aria snapshot)

| article | AXTree chars | approx tokens (chars/4) | load s |
|---|---|---|---|
| Christopher_Nolan | 292,928 | ~73,200 | 1.16 |
| Stephen_King | 282,427 | ~70,600 | 0.44 |
| Philadelphia_76ers | 260,599 | ~65,150 | 0.59 |

These are approximate counts, not model-tokenizer counts. Raw article AXTrees are far too
large for the small policy, so an observation compression or truncation step is required
before any wiki episode (see `docs/V2_OBS_COMPRESSION.md`).

## 3. Native task status

- WebArena-Verified tasks referencing wikipedia: **23**.
- Runnable on a wikipedia-only env: **0**. No task in any dataset file in the package
  (`tasks.json`, `test.raw.json`, `webarena-verified.json`, `webarna-verfied-hard.json`)
  lists only wikipedia.
- 17 need the map site, 6 need gitlab.
- Article presence in this ZIM (checked by HTTP 200) is recorded in the manifest. Several
  needed articles are absent (e.g. Carnegie_Mellon_University, A_Beautiful_Day_in_the_Neighborhood).

No derived infobox tasks were generated or kept (owner correction).

## Limits

- Native end-to-end reward for wiki tasks is blocked by the map and gitlab sites, not by the ZIM.
- The `top` ZIM is a most-viewed subset; articles outside it return 404.
- The unauthenticated kiwix port binds `0.0.0.0:8895` on the 2019 Mac (read-only wiki content).
- RAM: `sysctl hw.memsize` on the 2019 Mac reports 32 GB, not the 16 GB in the brief.
