# SPEC_V2 workstreams and coordinator checklist (archived 2026-12-05)

Moved from docs/SPEC_V2.md sections 14-16. Historical plan from 2026-11; not maintained.

## 14. Workstreams, dependencies, and execution order

| ID | Workstream | Dependencies | Output |
|---|---|---|---|
| W0 | Freeze/inventory | — | manifest + branch v2 |
| W1 | BrowserGym native obs/actions + screenshot tool | W0 | G1, unit/e2e tests |
| W2 | Expanded MiniWoB + WebShop + WebArena-Verified | W0; W1 for integration | G2, task manifests |
| W3 | Mac benchmark and pool | W1; W2 for realistic load | G3, scaling report |
| W4 | Remote protocol | W1, W3 | G4, tunnel/e2e |
| W5 | Baseline screening | W1, W2 | G5, train/eval splits |
| W6 | Vast offers/sizing | W0; W3/W4 metrics | G6, approval request |
| W7 | veRL multimodal smoke | W1, W4, W6 approval | G7, training correctness |
| W8 | GPU throughput | W7 | G8, cost profile |
| W9 | Pilot RL + held-out eval | W5, W7, W8, approved budget | G9, report + checkpoint |

W1/W2/W3 and W7 preparation may proceed in parallel while respecting ownership. Avoid duplicate work or simultaneous edits to the same files without coordination. First local milestone: stock BrowserGym AXTree + screenshots on demand, 3 historical families plus new MiniWoB families, a WebShop Small smoke test, and Mac scaling. Deploy WebArena in parallel after inventory. Move on to cloud spending only after that. Get initial functional results before fully optimizing the Mac.
<a name="15-deliverables-obbligatori-e-reporting"></a>
## 15. Required deliverables and reporting

Proposed names to adapt to the repo:

```text
SPEC_V2.md / README.md                 # architecture and setup
configs/v2/{env,rollout,train}.yaml    # versioned
manifests/{versions,tasks,splits}.json # provenance
scripts/v2/bench_env_pool.py              # scaling
scripts/eval_policy.py                 # paired eval
scripts/profile_training.py            # throughput
results/v2/{baseline,pilot,infra}/     # raw JSONL/CSV + summary
runs/<run_id>/                        # configs, logs, checkpoints
```

For each episode, record run_id, policy checkpoint/hash, task ID, seed, split, group/rollout ID, action/observation timestamps, prompt/obs hash and sanitized trace, request IDs, raw/parsed/executed tool action, whether the screenshot was requested/captured/transferred/visible to the model, visual/text tokens, raw reward, verifier version, terminated/truncated, error class, and time breakdown. Save images as separate artifacts with hashes and keep base64 images out of JSONL logs. Do not save secrets or PII. Version manifests, raw records, and reports. Write a short daily report with the next action and blockers. Update DIARY/TODO/STATUS without erasing earlier history.

Definition of done: automated tests (parser, observation, screenshot gate, task adapter/reward, state isolation, lease lifecycle, loss mask, and checkpoint reload), reproducible end-to-end smoke tests, raw baseline/evaluation data, and documented profiling and cost. Report each gate as PASS/FAIL/BLOCKED with evidence, commit, command, and output path. Label estimates as estimates.
<a name="16-prime-istruzioni-eseguibili-per-il-coordinatore"></a>
## 16. First actionable instructions for the coordinator

1. Assign inventory/freeze and stock BrowserGym integration. Leave the live demo alone until the idle gate is met.
2. Implement the AXTree + `get_screenshot()` contract and test that no images are sent automatically. Before working on complex sites, try the 3 historical tasks and verify native rewards.
3. In parallel, inventory MiniWoB tasks, install WebShop Small, and verify the WebArena-Verified package. Choose a small-footprint read-only backend. No custom sites.
4. Prepare a stock Mac benchmark, obtain approval to stop only the identified workloads, measure 1→8→16→32→48→64 contexts as stability allows, and optimize only measured bottlenecks.
5. Validate isolation with the same seed/goal and distinct sessions. Prepare the remote protocol and a local smoke test.
6. Run the original baseline with and without the screenshot tool, screening for pass@8 and reward variance. Freeze the splits and curriculum. Keep step40 for comparison.
7. Present G0–G5 status, throughput, ready tasks, and a Vast shortlist with budget and risks to the project owner. Obtain approval before rental and the pilot.
8. After approval, run a multimodal RL smoke test, compare GPU throughput and cost, run a 10–20 update pilot, and report and decide before proceeding.
<a name="17-fonti-e-punti-ancora-da-verificare"></a>
