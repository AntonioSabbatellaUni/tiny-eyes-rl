# v2 observation compression and observation tools

Status: implemented on `feat/browsergym-rl-v2` (uncommitted). Numbers: `results/v2/2026-11-24_obs_compression.md`.

## What the model sees

One module, `src/tiny_eyes/v2_obs.py`, is used by the env pool (training, `v2_env_server`, and the
local worker in `scripts/v2/miniwob_screen.py`) and by the demo (`v2_demo/browser.py`).

Input: BrowserGym's standard `flatten_axtree_to_str` text, `extra_element_properties` (bbox,
visibility, clickable) and the focused BID. If the standard text is within the budget it is returned
unchanged. Otherwise the stages below run in order, each one only while the text is still over budget:

| stage | what it does |
|---|---|
| 1 truncate | a long text name (StaticText, paragraph-like) keeps its first and last 20 words: `[… N words omitted, read_element('<bid>')]`. The BID is the node's own or its nearest ancestor's. |
| 2 structure | drop `generic`/`none`/`presentation` lines with neither name nor BID; drop a StaticText already printed above. |
| 3 spatial | drop non-interactive content, lowest priority first: text and structure that are off the viewport (or have no position), then visible text bottom-up. |
| 4 omit | drop interactive elements: off-viewport first, then visible bottom-up. The focused element is never dropped. |

Any omission ends with `[… K nodes omitted; use find_text(query) or scroll]`.

Guarantees: kept lines are byte-identical to the standard output (BIDs are never renumbered); no
interactive element is dropped while non-interactive text is still shown; roles, labels, values and
states of kept nodes are unchanged (only a truncated text name changes). Visibility comes from
BrowserGym's own `visibility` (>= 0.5 is in the viewport); the order uses the bbox top (document
coordinates).

Budget: `DEFAULT_BUDGET_TOKENS = 3000`, counted on the accessibility-tree text only (not the goal,
URL or system prompt) with the model's tokenizer (`runs/v2-smoke/hf/tokenizer.json`). Override with
`TINY_EYES_OBS_BUDGET_TOKENS` or `TINY_EYES_OBS_TOKENIZER`. If the tokenizer cannot be loaded the
count falls back to chars/4 and the result's `token_counter` says `chars/4 fallback (...)`.

## Observation tools

| call | answer |
|---|---|
| `read_element('<bid>')`, `read_element('<bid>', offset, limit)` | full text of one node, in character chunks (limit default 500, max 2000); the trailer names the next call |
| `find_text('<query>')` | up to 10 matching snippets, each with its nearest BID (`[bid] role: …snippet…`) |

Both are observation-only: no page change, no `obs_version` change, not counted as browser steps.
The full texts live server-side (or in the demo/worker process) in an `ObsIndex` built from the same
standard text. Parsing: `tiny_eyes.v2_policy.parse_observation_call`. A BID in `read_element` must be
in the current tree or in an earlier tool result of the same observation; otherwise the call is an
invalid action, as for any other BID.

Prompt: `PROMPT_VERSION` is `browsergym-bid-v4` (v3 was the first-valid-call parser; v4 adds these two
tools). The screenshot policies (`v2_prompt_variants`) are unchanged.

Training loop (`train/v2_agent_loop.py`): a tool call is a decision (counts in `actions` and turns);
its text is appended as a `tool` message (loss mask 0), and the next policy turn sees it.
`env.request` returns `{"type": "tool_result", "text": ...}` (local worker and remote pool alike).

Demo (`v2_demo`): tool output is added to the next user message until the page changes; past turns keep
one summary line instead of the tree.

## Trajectory history

`HISTORY_MODES = ("full", "latest")`.

* `full`: every earlier observation stays in the prompt (old behaviour).
* `latest`: only the newest observation is kept whole; each earlier one becomes
  `[earlier page omitted: <url> "<title>"; action taken: <action>]`. `cap_history` applies it to a
  message list; the demo already keeps only summary lines, and `scripts/v2/miniwob_screen.py` applies
  it per turn.

Defaults: `HISTORY_DEFAULT = "latest"` (demo and screening, selected with `TINY_EYES_V2_OBS_HISTORY`).
Training keeps `"full"`: `latest` raises `NotImplementedError` in the loop. Training appends tokens
incrementally, so an earlier observation cannot be replaced without re-tokenizing the prompt and
re-attaching the sampled tokens of earlier turns. This needs a token-level rebuild that is not built
yet (see the report in `results/v2/2026-11-24_obs_compression.md`).

## Benchmark

`scripts/v2/obs_compression_bench.py` runs in the env image on the 2019 Mac (`tey-obs-bench`
container; browsers are not run on the M5). It reads pages through `observe_page`, the function the
env pool uses, and reports: original and compressed tokens, stages, interactive and all BIDs kept,
compression latency, and whether omitted content is retrievable (`find_text` for omitted elements and
text, `read_element` for truncation markers).
