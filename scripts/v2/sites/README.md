# WebShop Small and WebArena-Verified

## WebShop Small

The adapter uses the official `princeton-nlp/WebShop` source at commit
`64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd` and the upstream `-d small` Google
Drive files (1,000 products plus the associated human-goal data). It uses the
upstream 1k Lucene search index and `WebAgentTextEnv`'s native scorer. The pinned
Python 3.8 image follows the upstream ARM setup's smaller spaCy model; the 100
and 100k search indexes and human trajectories are not needed by this adapter.

Run from the repo root on the Intel Docker host:

```sh
WEBSHOP_SMALL_DATA_DIR=/Users/antonio/datasets/tiny-eyes-webshop-small \
  bash scripts/v2/sites/run_webshop_small.sh
```

The script creates `prepare.json`, `splits.json`, and `group8.json` under
`results/v2/sites/webshop-small/`. It pins product-level split membership
(80/10/10) by stable ASIN hash, so all instructions for the same product stay in
one split. Native goal indices are recorded for the upstream deterministic
session API. `group8.json` is an eight-worker concurrent isolated-session smoke,
not an agent baseline. Scorer calibration uses exact-product, partial-price,
and mismatched-product cases and is explicitly not a policy evaluation.

The Google Drive files are upstream's published official small data set; their
SHA256 and byte sizes are recorded by `prepare.json` after download. Large
human demonstration trajectories are not downloaded or used.

The same image contains the official Flask site. For BrowserGym/Playwright
smoke, start it on an isolated Docker network (no published host ports):

```sh
docker network create tey-v2-sites
docker run -d --name tey-v2-webshop-small --network tey-v2-sites \
  --cpus=2 --memory=4g \
  -v /Users/antonio/datasets/tiny-eyes-webshop-small:/opt/webshop/data \
  -v /Users/antonio/datasets/tiny-eyes-webshop-small/indexes_1k:/opt/webshop/search_engine/indexes_1k \
  tiny-eyes-webshop-small python -m web_agent_site.app --attrs
```

After `splits.json` exists, run the BrowserGym group smoke from the existing
`tiny-eyes-env` image, attached to the same private network and mounting only
the adapter scripts and manifest. `webshop_browsergym.py` registers a Gym task
around a fixed native goal index; each of eight environments gets a unique
`fixed_<session>_<goal-index>` ID, separate BrowserContext, and the native
reward rendered by the upstream purchase page. `tey-v2-webshop-small` is the
dedicated backend container and can be stopped after the run with
`docker stop tey-v2-webshop-small`; do not use `docker compose down` on the
shared host.

## WebArena-Verified

Pin the native task dataset/evaluator to `ServiceNow/webarena-verified` v1.2.3
(commit `6473f72db5dcefc97b5725b59e734504edc28a21`) and BrowserGym integration
to `browsergym-webarena-verified==0.14.3` (BrowserGym v0.14.3). The verified
package includes the versioned task data and deterministic evaluator. BrowserGym
also requires `browsergym-webarena==0.14.3` and NLTK's `punkt_tab` tokenizer
resource. Do not start a task environment until its configured `WA_*` host URL
has passed a health check; the Gym task reset invokes real site navigation.

Selected official containers and task subsets must match the workloads that can
be supported. The smallest official Wikipedia and Map task data options are still
materially larger than the other backends; avoid downloading either dataset as
part of setup. Official docs: [BrowserGym WebArena-Verified](https://github.com/ServiceNow/BrowserGym/tree/v0.14.3/browsergym/webarena_verified),
[WebArena-Verified environments](https://servicenow.github.io/webarena-verified/v1.2.3/environments/),
[WebShop](https://github.com/princeton-nlp/WebShop).
