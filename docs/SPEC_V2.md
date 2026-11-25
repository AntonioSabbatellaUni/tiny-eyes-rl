# Tiny-Eyes v2 — spec
<a name="decisioni-del-proprietario-24112026--prevalgono-sul-testo-sotto"></a>
## Owner decisions (24/11/2026) — take precedence over the text below

1. **Goal:** use RL to obtain the smallest possible efficient model that runs locally and can use a browser. Dropping Mirage and the "pixels only" constraint is acceptable. Use a text AXTree plus screenshots on demand.
2. **WebArena-Verified stays in the training mix.** If screening yields no signal, increase the thinking budget and context (the 3090 has room) before reducing its share.
3. **2019 Mac as the environment host:** other workloads (the harness-rsi container and the user's llama-server) may be stopped for benchmarks and runs. List them and record how to restart them before stopping them. Restart them afterward for human testing.
4. **Test vision early:** run this gate immediately. Verify that the HF weights include the vision encoder, vLLM serves the image, the model can read a real screenshot, and veRL can handle a multi-step turn with an image in the tool response.
5. **v1 is closed** with tag `v1` (commit 347666c). The v1→v5b real-site benchmark is in [tag v1](https://github.com/AntonioSabbatellaUni/tiny-eyes-rl/blob/v1/results/2026-11-24_realsite_bench_v2.md) (removed from main; see tag v1).
6. **Screenshot (evening decision, 24/11/2026): initial screenshot + on demand.** This overrides §0 and §4.3 for the multimodal variant. The policy automatically receives ONE screenshot with the FIRST observation of each episode, then receives others only after `get_screenshot()`. The `max_screenshots` budget (4 per episode) includes the initial screenshot. Set `screenshot_policy: initial+on_demand`. The `on_demand` and `none` options remain available (AXTree variant). Evidence: [image action probe](https://github.com/AntonioSabbatellaUni/tiny-eyes-rl/blob/3181e571ce304f011034f60ba21180dd3a09aa5e/results/v2/2026-11-24_image_action_probe.md) (screenshot+AXTree 12/15 vs. AXTree-only 10/15). Sending pixels at every step or after resets or errors without a request remains prohibited. The initial image is never included in the loss mask.

---

# Tiny-Eyes v2 — Technical specification & implementation roadmap

**Date:** 24 November 2026 · **Status:** working proposal, ready for review and implementation · **Audience:** development agents and coordinator
<a name="0-mandato-e-decisioni-architetturali"></a>
## 0. Mandate and architectural decisions

Train a lightweight web agent based on Qwen3.5-0.8B that generalizes, using only RL with verifiable rewards. The project contributes the policy and training efficiency. Rebuilding the browser and creating new benchmarks are outside its scope.

**Requirements:**
- Proposed starting point: Qwen3.5-0.8B (the original post-trained checkpoint, excluding the pretrained `-Base` model). Keep the Mirage step40 model for comparison.
- RL-only / GRPO. No SFT, teachers, distillation, or trajectory generation for supervised training.
- Remove Mirage from the v2 pipeline and keep it in the v1 baseline.
- Use BrowserGym as the primary interface for observations, actions, and tasks. Use Playwright to execute actions. Reuse the native implementations.
- Use text AXTree by default. **Send no screenshot, pixel, image embedding, or visual token to the policy unless it explicitly requested `get_screenshot()`.** This also applies to resets, errors, navigation, prefill, and retries.
- Provide screenshots on demand through the native vision encoder. Preserve the ability to reason and act in text mode without images.
- Use existing environments: expanded MiniWoB++, WebShop Small, and WebArena-Verified. No new synthetic site. VisualWebArena/WorkArena and live-web benchmarks remain possible extensions.
- Use original rewards, with no LLM judge in initial training and no custom reward shaping.
- Candidate environment host: 2019 Intel Mac (8 cores, 32 GB RAM). Candidate GPU host: Vast.ai. Measure whether separating the hosts is more efficient.
- Start with read-only or session-isolated tasks. Rollouts must share no mutable backend state.
- Rent GPUs, stop external processes, destroy instances, or delete checkpoints only with explicit authorization. Local tests must leave ongoing user sessions uninterrupted.

**Conventions:** MUST = requirement. SHOULD = preference with a rationale. DEFAULT = proposal that can change before the first run and has yet to be measured. Adapt the proposed project file and API names to the actual repository. Declare a phase complete only when there is evidence.
<a name="1-baseline-stato-e-principi-di-comparazione"></a>
## 1. Baseline, status, and comparison principles

From DIARY.md and STATUS.log on 24/11:
- v1: 3 MiniWoB families, Qwen3.5-0.8B, GRPO, through step40. Held-out: 125/300 for the base model with perception merging vs. 210/300 for step40 (95 button, 59 link, 56 text). Step30 = 203/300. Step40 was not significantly better. Step40 branched from step20 with the optimizer reinitialized.
- Real-site v1: 0/6 base, 1/6 trained. Issues included stale actions after navigation, discarded `done`, and the URL verifier. The supplied logs do not show that v2 of that benchmark finished.
- FastEnv v2: persistent browsers and isolated contexts were already explored. Mirage was much slower on x86 than on ARM: about 7 s/call on the Intel Mac (measured under contention) and ~6 s/call on the Vast Xeon. Intel browser only: goto+seed 127 ms and high-resolution screenshot 221 ms. Remeasure on an idle machine.
- Full FT on the RTX 3090 ran out of memory during log-prob/entropy and required optimizer offload. Earlier runs hit RAM, Ray, and PID/thread limits. Keep the mitigations and verify them again with longer trajectories.
- The HF checkpoints and logs were reported to be local. The previous optimizer states were lost when the instances were destroyed. Check what is available before relying on it.

A direct v1/v2 comparison cannot isolate the effect of weights because observations, action space, and potentially timing all change. To estimate the effect of RL, compare the original and trained models **in the same v2 harness**. To estimate the contribution of the architecture, compare complete pipelines on common tasks with identical goals and verifiers.
<a name="2-architettura-target"></a>
## 2. Target architecture

```text
                           VAST GPU HOST
  ┌──────────────────────────────────────────────────────────┐
  │ veRL GRPO (actor + optimizer)                            │
  │     ↕ weight sync / rollout orchestration                │
  │ vLLM multimodal, continuous batching                     │
  │     ↕ async agent loop + environment client              │
  └───────────────────────────┬──────────────────────────────┘
                              │ authenticated private tunnel
                              │ text observations / actions
                              │ image ONLY on explicit request
  ┌───────────────────────────▼──────────────────────────────┐
  │ MAC INTEL: environment gateway, leases, metrics          │
  │ browser workers → isolated Playwright browser contexts   │
  │ BrowserGym observation / native actions / validation     │
  │ MiniWoB++ | WebShop adapter | WebArena-Verified adapter   │
  │ local site backends (or separate host if justified)       │
  └──────────────────────────────────────────────────────────┘
```

Separate three layers: benchmark tasks and rewards, browser runtime and observation serialization, and rollout/training. Use stock BrowserGym as the initial reference implementation. Introduce a complex fork only if measurements reveal bottlenecks. Current BrowserGym code uses synchronous Playwright APIs. For browser reuse across contexts, maintain consistent ownership by worker, thread, or process, or explicitly migrate to async with parity tests. Share synchronous Playwright objects across threads only with appropriate ownership.
<a name="3-fase-0--inventory-freeze-e-setup-riproducibile-p0"></a>
## 3. Phase 0 — Inventory, freeze, and reproducible setup (P0)

1. Inspect the repository, branch, working tree, M5 machine and Intel Mac, ports, services, and resource quotas. Do NOT use kill/rm indiscriminately. Identify v1 demo processes and other jobs, and list those proposed for shutdown.
2. Save a manifest of commits, models, checksums, and versions of Python, BrowserGym, Playwright/Chromium, veRL, vLLM, and Torch/CUDA/Transformers. Verify that the original and step40 HF weights include the full vision encoder. Verify this independently of the earlier text-only GGUFs.
3. Create a separate v2 branch (e.g., `feat/browsergym-rl-v2`). Keep the runnable v1 baseline, logs, results, and recorder. Preserve prior results as recorded.
4. Pin dependencies and use a lockfile. Avoid unnecessary simultaneous upgrades. Test compatibility in an isolated environment. Document the host/VM/container platform and CPU, RAM, and PID quotas.
5. Define directories for configs, task manifests, results, metrics, tests, and artifacts. Keep credentials and sensitive data out of the repository.

**Gate G0:** verified manifest, unchanged v1 tests, v2 branch available, original model loaded, and no interruption to external services. If a machine or weights are unavailable, record the blocker and proceed with what is available.
<a name="4-fase-1--browsergym-stock-observation-e-action-contract-p0"></a>
## 4. Phase 1 — Stock BrowserGym: observation and action contract (P0)

### 4.1 Bootstrap

Install and pin `browsergym-core` and `browsergym-miniwob`, then `browsergym-webarena-verified` and its dependency. Install Chromium compatible with Playwright. Use the official Gymnasium APIs: `reset(seed=...)`, `step(action)`, `close()`. Verify environment IDs and kwargs against the installed version.

```python
# Illustrative example, unverified against the local repo.
obs, info = env.reset(seed=task_seed)
obs, reward, terminated, truncated, info = env.step(action)
```
<a name="42-observation-testuale"></a>
### 4.2 Text observations

Default: use `axtree_object` with BrowserGym's native formatter (flattening + BID) and essential metadata: goal, active URL, title/tab, focus, accessible state/values, previous action, and its error. Use visibility and interactivity properties when available. Omit full raw HTML from the baseline. Keep the DOM snapshot available on the server for diagnostics and metadata. Preserve relevant offscreen content, headings, and static text because question-answering and scrolling tasks need semantic context.

```text
Goal: Find the article about Alan Turing.
URL: https://example.test/wiki
Active tab: 0
[12] textbox "Search Wikipedia" value=""
[13] button "Search"
[14] heading "Welcome"
Last action: none
```

Use the BIDs actually produced by the installed version (strings). Format deterministically, set explicit token limits, indicate truncation, and preserve interactive elements and state. Sanitize secrets and passwords and distinguish untrusted page data from system instructions. Keep rewards, task internals, reference answers, and evaluator information out of observations.
<a name="43-screenshot-on-demand--requisito-critico"></a>
### 4.3 Screenshots on demand — critical requirement

Expose only one custom tool, `get_screenshot()`, with no page mutation. Return a real image of the active page as a multimodal tool response along with viewport size, observation version and, if useful, a short current AXTree. DEFAULT: raw screenshot. Keep BID/SoM overlays as a separate experimental variant, using native helpers where available. Use multimodal input supported by the processor and avoid base64 text for model input.

- Default reset/step: observation without an image URL, image, or placeholder that activates the vision encoder. Set `vision_mode=on_demand` and use `off` as an experimental control. Keep always-on out of the default. A future comparison requires a separate decision.
- The model decides when to call `get_screenshot()`. It is never an automatic recovery action. It must not click, step the benchmark, change rewards, or reset timers. It counts toward the total decision budget.
- The image stays in rollout history under the model's normal context rules. Each step adds no new copy. Whether the vision encoder runs again depends on caching and implementation. Record visual token and image counts.
- Stock BrowserGym captures screenshots on every observation. For the MVP, filter them before serialization to the client. Track `screenshots_captured`, `screenshots_transferred`, and `images_added_to_model_context` separately. The recorder may save debug images. It must never pass them automatically to the policy. After profiling, add lazy capture behind a flag. Capture live only on request and keep the Gym schema or use a separate adapter, with parity tests. Never use cached screenshots after the state changes.
- Initial limit: max 4 requests/episode. Set the visual token budget and resize settings after smoke tests. This is provisional. Report how many episodes reach the limit. Apply no reward penalty per request during the pilot.
- Exclude tasks with image goals from the first curriculum. Providing goal images would require an explicit contract decision. Do not silently convert or exclude multimodal goals in official evaluations.

**Required tests:** zero images in the initial payload and after ordinary clicks, fills, and errors; one image only after an explicit call; consistent viewport and coordinates; no image mix-ups between two contexts; unchanged reward and timing semantics; no new image sent on an unrequested automatic retry; a real image the model can decode; audit logs for the request and images.

### 4.4 Action space

Reuse BrowserGym's safe native groups: BID, coordinate, keyboard, tab, navigation, and misc/chat (verify the actual subset names in the pinned version). Example actions:

| Group | Primitives to expose |
|---|---|
| BID | click, dblclick, fill, clear, focus, hover, press, select_option, drag_and_drop |
| Coordinate | mouse_click, mouse_dblclick, mouse_move, mouse_up/down if available, mouse_drag_and_drop |
| Keyboard | keyboard_press, keyboard_type, keyboard_down/up, text insertion if available |
| Navigation | goto, go_back, go_forward |
| Tabs | new_tab, tab_close, tab_focus |
| Misc / chat | scroll, noop, send_msg_to_user, native report_infeasible if available |
| Custom | get_screenshot() |

Generate the schema and prompt from the native definition and avoid duplicating the signature and implementation. Baseline: one action call per decision (`multiaction=False` where supported, otherwise use a parser that rejects multiple actions without executing them). The model can choose any enabled primitive. Never chain actions on stale IDs. Update the observation after every action. An invalid action returns feedback and consumes budget without a hidden retry. Do not truncate responses to N actions and discard `done`.

Use native termination semantics, including `send_msg_to_user(text)` when a task requires an answer. If a wrapper `finish` is needed, specify its mapping and always validate through the task evaluator. Never declare success automatically by URL. Once the environment terminates natively, execute no further actions.

**Security and reward integrity:** disallow Python subsets, arbitrary JS/DOM mutation, `eval`/`exec`, file://, admin APIs, filesystem, shell, verifier endpoints, and secrets. Restrict `goto` to permitted benchmark hosts, covering redirects and network egress policy. Block direct access to the admin backend. Keep oracle selectors and target BIDs out of the policy. Browser actions must not allow arbitrary HTTP calls to the backend.

**Gate G1:** run all 3 historical MiniWoB tasks on stock BrowserGym and confirm scripted success and rewards match the official implementation. Pass tests for parsing, stale IDs, navigation, termination, errors, and vision requests. Use the recorder to confirm there are no unrequested images. Document the CLI and prompt.
<a name="5-fase-2--environment-expansion-e-reward-p0"></a>
## 5. Phase 2 — Environment expansion and rewards (P0)
<a name="51-miniwob-esteso"></a>
### 5.1 Expanded MiniWoB++

List the tasks registered in the pinned version. Start with 15–25 available families (proposed), including consideration of tasks Mirage did not support. Check these candidates: click-button, click-link, enter-text, login-user, search-engine, choose-list, enter-password, enter-text-2, click-checkboxes, click-dialog, click-menu, click-tab, use-autocomplete, navigate-tree. Include some multistep, form, scrolling, disambiguation, and state-checking tasks. Add visual tasks only after screenshot support and goal verification.

Per-task manifest: ID, preliminary difficulty, horizon, skill tags, seed range/split, action requirements, task backend, isolation class, reward semantics, baseline success, timeout, and oracle validation. Keep a historical subset of 300 episodes for regression testing. Reserve entire families and new seeds for the test set and keep it out of tuning.

### 5.2 WebShop Small

Use the original repo and official `./setup.sh -d small` configuration after checking dependencies and assets. Run the actual website and avoid a text-only environment. If there is no compatible BrowserGym integration, write a thin adapter for session reset, official goal, Playwright page + BrowserGym observation/action, original reward, and terminal state. Verify that the small set has valid goals for the smaller catalog. Record goal IDs and splits in the manifest. Use a unique browser/session ID for each rollout while sharing the goal and initial state within the GRPO group.

WebShop reward: use the native continuous score and separately record exact success (official definition, typically full score), partial score, and timeout. Retrieve the verified server-side result through the adapter. Never infer a reward arbitrarily from page text. Verify reward equivalence with the official implementation on correct, partial, and incorrect cases. Load the full catalog only after small is stable. Measure server and index RAM usage.

### 5.3 WebArena-Verified

Use the official BrowserGym package and compatible WebArena-Verified release. Prefer one low-footprint backend with verifiable read-only tasks, for example a shopping, Reddit, or GitLab site, after taking inventory of images, RAM, and available tasks. Download only benchmark images and containers required by the chosen tasks, checking cross-site dependencies. Include a health check, official reset, and URL mapping for deployment.

Start with 20–40 read-only or session-state candidate tasks covering information search, navigation, filters, comparisons, and data extraction. Exclude backend mutations, cross-site tasks with undeployed dependencies, and dependencies that break isolation. Verify each task against a scripted or human reference when available. Keep references out of the policy. Exclude original WebArena with nondeterministic judges from initial training.
<a name="54-reward-e-terminazione-comuni"></a>
### 5.4 Common rewards and termination

| Environment | Reward source | Status |
|---|---|---|
| MiniWoB | `env.step()` / official task.validate | Native integration |
| WebShop | Official session scorer / adapter | To implement and validate |
| WebArena-Verified | Official evaluator through BrowserGym | Integration available, pending verification |

The adapter returns `reward_raw`, `terminated`, `truncated`, `reward_valid`, `terminal_reason`, and trainer-only information. Use the episodic value under native semantics as the training reward. Check each task's spec and avoid summing repeated rewards when they represent state scores. If the terminal score requires an answer or final validation call, follow the contract exactly. Preserve the native score without shaping or screenshot-count penalties. If the scale differs from [0,1], state the mapping before training. For policy timeouts, use the benchmark's reward rules and distinguish them from infrastructure failures. Infrastructure failures do not automatically receive zero reward.

**Gate G2:** validate scripted or known successes and known failures for each adapter. Verifiers must be inaccessible to the policy. MiniWoB and WebShop must each have at least one runnable multistep set. Smoke-test WebArena-Verified with a deployed backend and valid tasks. If WebArena is blocked, a MiniWoB+WebShop pilot may proceed only as a separate, explicitly labeled run. The full multi-environment requirement remains open.
<a name="6-fase-3--environment-server-e-parallelismo-sul-mac-intel-p0"></a>
## 6. Phase 3 — Environment server and parallelism on the Intel Mac (P0)
<a name="61-resource-audit-e-reference-benchmark"></a>
### 6.1 Resource audit and reference benchmark

Record CPU model, effective cores/threads, available RAM, memory pressure/swap, disk space, Docker/VM quota, processes and ports, CPU temperature/frequency, and PID/file descriptor limits. Track the cost of WebShop/WebArena backends separately from browser cost. Before stopping services, obtain approval for the exact list and shut them down gracefully within that scope. Leave other user apps and jobs running.

Benchmark stock BrowserGym on an idle machine and compare against historical FastEnv v2. Measure cold/warm resets, navigation, actions, DOM/AXTree extraction, screenshots, reward validation, serialization, throughput, and resource use. Separate model, browser, and backend costs. Evaluate `slow_mo`, pre-observation delay, and wait policy only with equivalence tests. Keep waits needed by dynamic pages.
<a name="62-pool-architetturale"></a>
### 6.2 Pool architecture

- Use one or a few persistent Chromium processes per worker. Use new or cleared Playwright contexts per episode. Only one rollout controls a context at any given time.
- Reuse the project's lifecycle and lease pool if correct. If 4 browsers with multiple contexts suffice, avoid creating 32 browser processes.
- Stock BrowserGym relaunches Chromium during reset. If this is a bottleneck, introduce a minimal, versioned browser-lifecycle adapter or patch. Preserve official task setup/teardown, actions, observations, and validation. Test parity with fixed seeds before enabling optimizations.
- Use a worker-owned thread/process, per-context lock, bounded queue, TTL, cancellation, lease generation, and crash recovery. Reassign a context only after teardown completes. Default to a fresh context per episode.
- Avoid rigid 1 context = 1 core affinity. Oversubscribe I/O-bound workloads up to actual saturation. Benchmark before promising 4 contexts/core.

| Configuration | Workers | Contexts per worker | Total |
|---|---:|---:|---:|
| S0 | 1 | 1 | 1 |
| S1 | 2 | 4 | 8 |
| S2 | 4 | 4 | 16 |
| S3 | 4 | 8 | 32 |
| S4 | 4 | 12 | 48 |
| S5 | 4 | 16 | 64 |

Repeat with a mix of tasks under both continuous scripted load and intermittent load like real rollouts. If sustainable, run at least 3 repetitions of 3–5 minutes per level after warm-up. These are proposed defaults. Move up only when stable. Measure obs/s, episodes/s, p50/p95/p99 step/reset latency, errors, RSS/memory pressure, swap growth, CPU, temperature, PIDs/threads, and backend query latency. Record screenshot request rates in tests (0%, 10%, and 30% of decisions as scenarios, not measured data). Compare stock and lazy screenshot capture and persistent browser lifecycle only if implemented.

Choose the knee of the throughput/concurrency curve over the maximum context count. DEFAULT guardrails: zero cross-contamination, <1% infrastructure errors, no persistent swap growth, ~20% memory headroom, no progressive PID/RSS growth, and p95 latency compatible with GPU saturation. Reduce concurrency if RAM is limiting or thermal throttling occurs. Treat swap as an emergency fallback.
<a name="63-isolamento-incognito-vs-backend"></a>
### 6.3 Isolation: incognito vs. backend

A nonpersistent Playwright context isolates cookies, storage, and browser session. Databases and servers are outside that isolation. MiniWoB: use the same seed/goal in distinct contexts and verify that an action on A leaves B unchanged. WebShop: unique session ID per rollout and reset, with the same goal/catalog snapshot per GRPO group. WebArena-Verified: read-only with a common baseline backend. Check tracking, history, counters, implicit state, and evaluators that depend on initial state. A mutation can affect even a read-only evaluator. Verify isolation per task as well as per site.

Parallel test: use at least 8 contexts with the same task/seed and check the goal and initial state. Execute the successful path on A alone. Observe B–H and verify none gets a reward or final state as a result of A's actions. Repeat concurrent reset and evaluation with alternating successes and failures. Check session IDs and read-only backend invariants. Avoid global resets while other rollouts are active. If needed, exclude the task or provision isolated backends, namespaces, or accounts. Avoid masking the issue with indiscriminate resets.

**Gate G3:** reproducible profile and scaling chart, evidence-based concurrency choice, passing isolation tests, and a proposed soak test of at least 30 min without leaks, OOM, or crashes. Report any backends to move off the Mac. Measure before assuming 32/64 contexts are sustainable.
<a name="7-fase-4--remote-environment-protocol-p0p1"></a>
## 7. Phase 4 — Remote environment protocol (P0/P1)

Reuse the existing HTTP lease interface where possible. The contract below is a proposed schema to adapt and has yet to be implemented:

```text
GET  /health
POST /leases                      {task_id, seed, rollout_id}
POST /leases/{lease_id}/reset      {request_id}
POST /leases/{lease_id}/step       {request_id, obs_version, action}
POST /leases/{lease_id}/screenshot {request_id, obs_version}
POST /leases/{lease_id}/release    {request_id}
GET  /metrics                     (orchestrator only)
```

A normal response contains observation text, obs_version, terminal flags, error class, timing, reward, and orchestrator-only information. Only the screenshot tool response contains image bytes, MIME type, dimensions, and hash. Prefer binary transfer or compression over base64 on the wire if useful. The trainer/client passes only policy-visible fields into the model context. Logging images use a separate channel or stay local.

Requirements: private tunnel (SSH reverse tunnel or equivalent VPN already authorized), authentication, private binding, TLS where needed, URL allowlist, persistent connections, bounded request sizes, timeouts, rate limiting, and backpressure. Keep credentials in secrets or environment variables and out of logs. Use idempotent request IDs so retries never duplicate clicks or submissions. Reject stale obs_version values and expired leases. When an outcome is uncertain, avoid blindly repeating mutations. Mark crashes/timeouts as `infra_error`, cancel and release in `finally`, and recover the worker. The server-side reward must be inaccessible to browser tools.

Measure RTT, end-to-end p50/p95 latency, inbound/outbound bandwidth, bytes per observation and screenshot, compression, egress cost, errors, and timeouts under concurrency. Compare loopback, local network, and the Vast tunnel. If WAN egress or latency dominates, run an A/B comparison with environments on the GPU host. Keep site backends close to browsers unless separation is needed.

**Gate G4:** end-to-end lease→reset→step→screenshot on demand→release, 8/16/32 concurrent operations per G3, idempotent retries, isolation, cleanup, and an authenticated connection. Normal payloads to the policy contain no images. Report latency and bandwidth.
<a name="8-fase-5--baseline-del-modello-e-task-selection-p0p1"></a>
## 8. Phase 5 — Model baseline and task selection (P0/P1)

Goal: find tasks with an RL signal without using SFT. The original post-trained checkpoint is the reference policy. Also evaluate Mirage step40 in the same harness if technically compatible. No automatic warm start.

Mode A: AXTree-only, with the screenshot tool disabled. Mode B (target): AXTree + screenshots on demand, with all safe actions. Use the same tasks, seeds, prompt as far as possible, budgets, sampling, and verifier. Only tool availability and the corresponding prompt/schema vary. Include some tasks likely to benefit from visual information that have text goals. The target pipeline has no always-present screenshot. An always-on comparison is outside the initial scope.

Proposed protocol:
1. Run a greedy smoke test on 3 historical tasks and 3–5 multistep tasks. Verify parsing, text responses, termination, the action loop, and requested images.
2. Screen ~5–10 instances per candidate MiniWoB family and ~20–40 goals per available realistic environment. Use non-greedy sampling to estimate difficulty. Keep the final test out of task selection.
3. For a promising subset, run n=8 stochastic rollouts per task/seed and repeat across multiple seeds. Keep raw rewards and entire groups as well as aggregate pass@8. If there are zero successes, increase exploration or horizon when justified or use easier tasks in the same environment. Avoid inventing dense rewards at this stage.
4. Hold out seeds, entire families, and goal IDs before tuning. Use disjoint, fixed, versioned manifests. For WebArena, distinguish the internal split from official benchmark evaluation because the subset covers only part of the benchmark.

Metrics: greedy success, stochastically estimated pass@1, pass@8, mean native score, mixed-group fraction, reward variance, screenshot request rate, visual tokens, token/action counts, invalid actions, truncation, goal reached vs. final success (diagnostic only, if measurable without changing the scorer), and infrastructure errors. For binary reward, the theoretical mixed-group probability is 1−p^8−(1−p)^8 assuming independent rollouts. For WebShop, monitor actual continuous reward variance alongside binary success.

Select tasks for useful signal and skill coverage beyond easy successes. Keep some nearly solved tasks for regression testing and limit their share of training. Initial DEFAULT: at least two multistep families with nonzero-variance groups. Proposed operating target: >=25% informative groups aggregated in each candidate environment, to be validated with sufficient samples and intervals. If the target is missed, report it and adjust the curriculum before long training runs.

**Gate G5:** baseline table per task and split, frozen dataset manifest, failure taxonomy (perception/grounding/planning/execution/termination/infra), and a decision on tasks and initial policy. Run long-term training only after this gate.
<a name="9-fase-6--vastai-sizing-e-benchmark-gpu-p1"></a>
## 9. Phase 6 — Vast.ai: GPU sizing and benchmarks (P1)

Remote environments avoid the need for a GPU server with dozens of CPUs, but Ray/veRL/vLLM, model loading, image preprocessing, optimizer, and checkpoints still need host resources. Vast offers machines with CPU/RAM/GPU bundles. GPUs are physically attached. Filter current offers by single GPU, VRAM, effective CPUs, host RAM, disk, driver/CUDA, reliability, region, bandwidth, and total cost beyond the GPU rate.

Candidates: RTX 3090 24 GB (low-cost reference), RTX A40/A6000 48 GB (reduce VRAM pressure and offload), and possibly 4090/5090 if there is a measurable benefit. Initial sizing estimates: 8–16 effective vCPUs, at least 32 GB host RAM (prefer 48–64 GB with offload), 60–100 GB storage or storage sized using the checkpoint/cache manifest, and an EU connection close to the Mac if available. Validate these sizing assumptions before treating them as requirements. Check PID/thread quotas, actual available RAM, and kernel compatibility. Previous smoke tests failed due to RAM/PID limits despite sufficient GPU capacity.

Read-only search examples (check the installed CLI syntax and units):

```bash
vastai search offers 'num_gpus=1 gpu_name=RTX_3090 rentable=True reliability>0.98' --order=dph_total --raw
vastai search offers 'num_gpus=1 gpu_name=RTX_A6000 rentable=True reliability>0.98' --order=dph_total --raw
```

Save the offer ID, UTC, CPU/RAM/GPU/disk/region, compute rate, storage, egress, and cost cap before requesting approval. Never create instances automatically. Before the pilot, compare effective cost and throughput for the same trajectory mix in addition to hourly rates. Budget = compute + storage while running and stopped + network + setup overhead. Stop or destroy instances only after verifying checkpoint export and obtaining approval.

**Gate G6:** shortlist with live prices, estimated budget, and recommended option. Obtain user approval before spending. Present previous indicative prices separately from current offers.
<a name="10-fase-7--verl-multimodale-e-correttezza-del-training-p1"></a>
## 10. Phase 7 — Multimodal veRL and training correctness (P1)

Keep GRPO and the async agent loop. Verify multi-turn handling of images in tool responses with the pinned veRL/vLLM versions. Upstream support alone cannot establish local compatibility. Use the complete multimodal Qwen3.5 processor and chat template. Keep vision enabled in the service. Keep image data, image grid and metadata, token positions, tool calls, and logprobs aligned throughout the trajectory. Select and pin versions verified to work together. Apply a minimal patch and test if needed.

- The rollout model and actor must share tokenization, templates, vision preprocessing, and context limits. Avoid recomputing images with different preprocessing. Verify logits/logprobs on a small controlled batch and check rollout/actor mismatch before and after an update. Measure and state acceptable numerical differences without inventing a universal absolute threshold.
- Loss mask = 1 only for policy-sampled tokens, including tool selection, and 0 for system/user prompts, observations, tool outputs, image placeholders, and inserted or forced tokens. Keep the previous forced thinking budget fix. Test normal completion, forced close, truncation, tool errors, and screenshots. Exclude environment text and images from training.
- Use rollout logprobs where supported and state any fallback explicitly. `calculate_log_probs=False` does not verify correctness. Test advantage, clipping, and weight sync. An update must change trainable weights and keep vision working.
- Freeze the vision encoder initially (proposed default). Document trainable and nontrainable parameters and FSDP compatibility. Continue the pilot with full FT of the language component and start with AdamW. Keep Muon and LoRA as efficiency options after the baseline stabilizes, and vary them separately.
- GRPO group: same initial prompt/task/seed and semantic state, with distinct rollout IDs. Later observations naturally differ. Generate concurrently with a bounded environment pool. Process async requests without silently making training off-policy. Version policy weights for each group/update.
- Infrastructure errors: discard or regenerate the group with the same policy and seed under a predefined rule. Track these separately from ordinary zero rewards and record the group and lost cost. Invalid actions and timeouts attributable to the policy are part of the task. Retain them without selective deletion.
- Limit episode turns, tool calls, generated tokens, context tokens, visual tokens, and wall-clock time. Never silently truncate terminal reward. If history overflows, terminate or truncate according to the stated policy. Reconstruct the generation context retroactively only if the training tokens can be reproduced.

Validate this proposed initial configuration through profiling:

| Parameter | Proposed default |
|---|---|
| Model | Qwen/Qwen3.5-0.8B, original post-trained |
| Algorithm | GRPO |
| Group size | 8 |
| Prompts/update | 4 (32 rollouts/update), then tune |
| Temperature | 0.8 for rollouts, greedy for eval. Keep sampling fixed across comparisons |
| Learning rate | 1e-6 as a historical reference, pending validation |
| Optimizer | AdamW |
| Precision | bf16 if supported |
| KL | Off initially, as in the historical pilot. Log drift and reassess |
| Browser horizon | 12–20 actions/task, adapted to tasks and the same for baseline and trained |
| Think budget | 512 as a reference. Measure truncation and enforce only if compatible with the tool protocol |
| Max screenshot requests | 4/episode, provisional |
| Context/response budget | Determine from token profiling and VRAM capacity. Reuse the v1 limit of 3072 only if justified |
| Vision encoder | Frozen if implemented correctly |
| Checkpoint / eval | Every 10 updates (default), plus step0 |

Incremental smoke tests: 1 text-only rollout, 1 forced rollout with the screenshot tool for infrastructure testing only (exclude from training data), 1 mixed group, 1 end-to-end text-only update, 1 update with the screenshot tool actually chosen by the policy or a separate controlled fixture, 3 complete multitask updates, and checkpoint save/reload with multimodal inference. Verify peak VRAM, CPU RAM, finite numerical values, weight sync, logprobs/masks, and reward provenance.

**Gate G7:** at least one correct RL update on a trajectory with an image and one without, no training on tool or observation tokens, no critical mismatch, finite gradients, correct rewards, a reloadable checkpoint, and zero unrequested images. If vision fails, proceed only with an explicitly labeled text-only pilot. Completion of on-demand v2 requires a working vision path.
<a name="11-fase-8--throughput-tuning-e-confronto-24-gb-vs-48-gb-p1"></a>
## 11. Phase 8 — Throughput tuning and 24 GB vs. 48 GB comparison (P1)

Saturate the GPU with concurrent rollouts, continuous batching, and asynchronous requests. Environment concurrency and GPU batch size are distinct. Maintain a controlled queue of ready rollouts, overlap browser waits with generation, and avoid unnecessary barriers within rollouts. Change the algorithm only by explicit decision.

Profile rollout generation, environment/queue waiting, image preprocessing/transfer, prefill/decode, actor logprob/entropy, update_actor, optimizer offload, checkpoints, and weight sync separately. Use `nvidia-smi` or GPU telemetry and vLLM metrics (running/waiting requests, KV cache, prefill/decode throughput). Report rollout and update GPU utilization separately. GPU idle time during a transition alone cannot establish an environment bottleneck. The previous optimization shifted the bottleneck from rollout to update_actor/offload.

Controlled benchmark: hold model, mixture, budget, and n fixed. Compare (a) 24 GB offload-on, (b) 48 GB offload-off if it fits, and (c) dynamic token batching/entropy chunking where supported. If the budget is approved, measure at least 3 steps per config after warm-up. Verify whether multimodal inputs fit with offload disabled. Monitor peaks and headroom and avoid OOM. Only then evaluate Muon/LoRA in separate experiments with the same budget.

Main metrics: useful mixed groups/hour, valid rollouts/hour, generated tokens/s, seconds/update, cost/1,000 valid rollouts, cost/mixed group, and native success improvement per GPU-hour. Cost/rollout = total run cost / valid rollouts. Show the cost of errors as well. DEFAULT diagnostic target: environment wait <20% of rollout wall time and no chronic shortage of GPU requests. If the target is missed, use profiling to decide whether to increase contexts or optimize networking or browsers. Avoid indiscriminately increasing batch size.

**Gate G8:** justify the recommended configuration by cost and throughput as well as VRAM or GPU utilization. Report remaining bottlenecks, including hardware differences.
<a name="12-fase-9--pilot-rl-e-curriculum-p1p2"></a>
## 12. Phase 9 — RL pilot and curriculum (P1/P2)

Before the run, fix the approved config and budget. Use the original post-trained checkpoint unless the G5 baseline gives a reason to warm-start from step40. If tested, keep warm-start as a separate run. Account for task difficulty in the curriculum. The initial proposal is 30% expanded MiniWoB, 40% WebShop Small, and 30% WebArena-Verified, only if all three have informative groups. If WebArena yields no signal, reduce its share or temporarily set it to zero, documenting the reason and new mixture. With only 4 prompts/update, the mixture is a distribution over time and batch percentages can vary.

Proposed pilot: 10 updates → evaluation/diagnosis → 20 updates if stable → 40/60 only after a decision based on results and an approved budget. Avoid chasing noisy training rewards. For each checkpoint, save train/validation scores by environment, mix, sample count, screenshot use, truncation, action errors, infrastructure failures, timing, and GPU/CPU telemetry. Record the reward distribution for each group and the fraction of informative groups.

Stop/go: stop on repeated OOM, contamination, reward exploits, rollout/actor mismatch, image leakage, substantial regression, or a persistent lack of useful signal. Evaluate multistep tasks and generalization beyond click-button. Avoid changing reward, action space, prompt, and optimizer together halfway through a comparison. Create a new identifiable run. Never extend automatically beyond budget.

Checkpoints: save the full checkpoint for exact resumption and a complete HF export (including processor/config/vision). Verify the checksum and local copy before stopping/destroying the instance. Verify reload and real inference. Document whether resumption resets the optimizer. Preserve optimizer states unless there is a deliberate decision to discard them.

**Gate G9:** report step0 vs. trained on a fixed validation set, CIs and paired outcomes, comparison on multistep tasks, errors/efficiency, and costs. Decide explicitly whether to train further. Higher training reward alone is insufficient to promote a checkpoint.
<a name="13-evaluation-finale-e-generalizzazione-p1p2"></a>
## 13. Final evaluation and generalization (P1/P2)

Split training, validation, and held-out test before the pilot. Adapt these proposed sizes to available tasks: keep the historical 300 MiniWoB episodes (regression only, previously used in the project), a new held-out MiniWoB set with unused seeds/families, ~50–100 independent WebShop goals, and ~30–50 held-out WebArena-Verified tasks. Keep 15–30 real read-only tasks unused for tuning as a separate external test, including Wikipedia searches. Use a robust verifier beyond URL substring matching. Keep live sites out of initial RL training. Separate external blocks, CAPTCHAs, and network errors from policy failures. Avoid claiming official WebArena performance from a subset.

Use the same policy/action contract and budget for comparisons. State whether evaluation uses greedy decoding, sampling, or both. Pair runs by task/seed and report raw denominators, CIs, and paired differences. Use exact McNemar for paired binary success and paired bootstrap for continuous scores and differences, clustering by task family/goal if there are correlated replicates. Treat 100 seeds from one template as correlated, not as 100 independent families. Leave the final evaluation untouched by tuning.

| Metric | Meaning |
|---|---|
| Native episodic reward | Value from the official verifier |
| Exact success rate | Benchmark definition of success |
| Goal reached vs final success | Drift/termination diagnostics, where measurable |
| Multistep success by horizon | Compositional ability |
| Unseen family/site success | Generalization |
| Action validity / recovery | Robustness |
| Screenshot request rate / visual tokens | Adaptive use of vision |
| Tokens, actions, latency per success | Product efficiency |
| Infra failure rate | System reliability, measured separately from policy reliability |
| Cost per valid rollout / useful group | Training efficiency |

Proposed success criterion: evidence of improvement over the original model **on held-out multistep tasks in the same architecture**, with infrastructure errors under control and no substantial regressions on atomic skills. Live-web generalization is a separate goal. Establish a baseline before promising any percentage. If AXTree-only is equally effective and cheaper, keep it as a deployment option. The on-demand target remains available.
<a name="14-workstreams-dipendenze-e-ordine-di-esecuzione"></a>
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
## 17. Sources and items still to verify

Project context: DIARY.md (especially lines 42–90), STATUS.log (last lines 50–58), and user decisions from 24/11/2026. Historical results and numbers come from those logs and predate any new runs.

Upstream references consulted on 24/11/2026:
- BrowserGym repository: https://github.com/ServiceNow/BrowserGym
- BrowserGym action space: https://browsergym.readthedocs.io/latest/core/action_space.html
- BrowserGym env implementation (observation extraction, validation, lifecycle): https://github.com/ServiceNow/BrowserGym/blob/main/browsergym/core/src/browsergym/core/env.py
- BrowserGym WebArena-Verified integration: https://github.com/ServiceNow/BrowserGym/tree/main/browsergym/webarena_verified
- WebArena-Verified: https://github.com/ServiceNow/webarena-verified
- Environment control: https://servicenow.github.io/webarena-verified/1.1.1/environments/environment_control/
- WebShop: https://github.com/princeton-nlp/WebShop (small setup, verify native scorer/session semantics in the pinned version)
- Playwright BrowserContext: https://playwright.dev/python/docs/api/class-browsercontext
- Qwen3.5-0.8B: https://huggingface.co/Qwen/Qwen3.5-0.8B
- veRL multi-turn tool loop: https://github.com/verl-project/verl/blob/main/verl/experimental/agent_loop/tool_agent_loop.py
- Vast offer search: https://github.com/vast-ai/docs/blob/main/api-reference/openapi/yaml/search_offers.yaml

**Limitations and proposed decisions:** the local repository was not inspected and no new benchmarks were run. The machines and Vast offers were not queried. Curriculum shares, turn/screenshot budgets, operating thresholds, task counts, GPU configurations, and quantitative gates are proposed starting values. Verify and explicitly revise them based on measurements. Stock BrowserGym as reference, one action per decision, a frozen vision encoder, and starting from the original post-trained model are technical recommendations. Version compatibility, exact APIs, backend RAM, reward isolation, WAN overhead, and multimodal VRAM remain the main potential technical blockers.
