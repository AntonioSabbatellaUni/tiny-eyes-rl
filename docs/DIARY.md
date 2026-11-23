# Diary

One line per event: what we tried, and whether it worked.

## 2026-11-22
- Repo + CI (ruff, pytest) created; observation formatter for Mirage output added. ✅
- `env` container (Chromium + BrowserGym MiniWoB + Mirage) built on OrbStack, 1 vCPU / 4 GB. ✅
- `python:3.12-slim` (Debian 13) breaks Playwright 1.44 deps → switched to bookworm. ✅
- Mirage took 10–16 s/screenshot under 1 vCPU (thread thrashing) → `cactus.set_threads(1)`: 0.3 s. ✅
- Scripted baseline: click-button 10/10, click-link 0→8/10 after adding `click_text`, enter-text 4/10. ✅
- Added `fill`, `scroll`, `zoom` actions; zoom recovers both perception misses. ✅
- Qwen3.5-0.8B MLX "OptiQ" fails to load in LM Studio → Q8 GGUF works. ✅
- LM Studio has no thinking budget and no logprobs → manual budget forcing via `/completions`. ✅
- 0.8B closes `</think>` on its own only 17–27% of the time at a 128–256 budget; chose budget 512. ✅
- First 0.8B baseline (prompt v1): 15/30; never zooms, loops, confuses ids and text. ⚠️
- enter-text pass@8 = 0 with v1 → prompt v2 + up to 3 actions per turn: pass@8 3/5, success 9/40. ✅
- Full baseline with v2: 20/30 (vs 15/30), on par with the scripted policy. ✅
- vast.ai: first host stuck pulling the image → switched host. ✅
- 9B ceiling on the vast vLLM template: 10/10, 8/10, 2/10; never zooms either. ✅
- Scripted policy + zoom fallback: click-link 9/10, zero perception misses. ✅
- Muon + aux AdamW optimizer implemented and tested (pilot stays on AdamW). ✅
- vast setup: Playwright 1.44 `--with-deps` fails on Ubuntu 24.04 (t64 renames) → deps by hand. ✅
- verl needs transformers <5.17, vLLM 0.32 needs ≥5.16.1 → pinned 5.16.1. ✅
- Template's vLLM kept 20 GB of GPU after `supervisorctl stop` → killed the orphan processes. ✅
- 8 env workers + lease pool running on vast; `reset` returns Mirage obs. ✅
- GRPO smoke test: template `RAY_ADDRESS` invalid → `RAY_ADDRESS=local`. ✅
- verl main needs `TransferQueue` → installed. ✅
- No FlashAttention2 for torch 2.13/CUDA 13 → SDPA attention, `use_remove_padding=False`. ✅
- vLLM rollout defaulted to tensor parallel 2 on 1 GPU → set TP=1. ✅
- Host RAM OOM (28.5/30 GB): verl spawns 8 agent + 8 reward + 8 dataloader workers by default → 2/1/2. ✅
- First rollout started (8 envs leased) but agent-loop workers were silently killed at ~27/31 GB RAM → TransferQueue storage units 8→1, Ray object store 9→2 GB, no KL/ref model. ✅
- Envs returned HTTP 500 and `fork` failed: hit the container's 3840 pids+threads cap; my env server kept one Chromium per task per worker (24 browsers) → one browser per worker, 4 workers, fewer OMP/tokenizer threads. ✅ (~2600/3840 pids)
- **First full rollout completed** (GPU 95% while generating). ✅
- CUDA OOM in log-prob: entropy over a 248k vocab × ~5k tokens at once → micro-batch 1, chunked + checkpointed entropy. ✅ (log-prob pass now fits)
- One env returned HTTP 500 and failed a whole GRPO group → env errors become wasted steps, reset retries on another worker, server logs tracebacks. ✅
- verl expects `rollout_log_probs`, our agent loop doesn't return them yet → `calculate_log_probs=False` for now (TODO: return them for mismatch metrics). ⏳ (outcome unknown)
- Instance became unreachable mid-rollout (SSH timeout, console stuck on "Connecting", GPU 97%, CPU 16/16) → stopped and restarted by hand; smoke result lost. ❌
- Next attempt: cores 0-1 kept free (taskset + Ray num_cpus = nproc-3), remote log tail mirrored to `runs/vast_live.log` every 60 s. ⏳
- Log of the lost run: **first GRPO update completed** (advantages, backward, weight sync); crashed after, in metrics: our agent loop dropped vLLM's `min/max_global_steps` → merged into extra_fields. ✅
- After restart the instance moved to 181.95.71.207 (same port); disk intact; template vLLM auto-restarted with the 9B. ⏳
- Relaunch died at once: `nproc` honours OMP_NUM_THREADS=2, so the core list became "2-1" → `nproc --all`. ✅
- **Step 1 of GRPO completed and logged**: reward 0.156, 274 s/step (rollout 134 s, update 103 s, log-prob 23 s); 25% of responses hit 4096 tokens. ✅
- Step 2: CUDA OOM in entropy (needs 4.2 GB) on ~4.7k-token sequences → max_response_length 3072, expandable_segments. ❌ (step 1 again OK: reward 0.125, 228 s; step 2 OOM again, 3.7 GB short)
- Plan (env v2): one persistent Chromium per worker for any task, K isolated browser contexts per worker served async, native 3× rendering (device_scale_factor) instead of Lanczos upscale, reward read from MiniWoB JS; validate against BrowserGym on the same seeds; screenshots saved at 1×. 📝
- Root cause: the FSDP trainer alone holds ~19.6 GB of 24 (0.8B full fine-tune: bf16 weights + grads + fp32 Adam ≈ 13 GB, plus activations/logits). Next: optimizer offload to CPU or Muon (half the state) or LoRA, and/or smaller entropy chunks. 📝
- Session closed: logs copied to `runs/vast_smoke/`, instance stopped via API (disk kept). ✅
- ✅ Bench v1 on Mac (OrbStack, 1 vCPU): step 1.06 s, reset 0.88 s, Mirage 0.28 s, Lanczos upscale only 6 ms — the cost is BrowserGym (browser launch per reset, 0.5 s sleep, slow_mo, DOM/AXTree).
- ✅ Env v2 (`fastenv.py`: one Chromium, K contexts, native 4.5x render, reward from JS): step 0.44 s, reset 0.35 s, task switch = goto.
- ✅ v2 validated vs v1: same goal 30/30 seeds; scripted 20 vs 22 successes, both diffs are Mirage reading the native render differently (not timing).
- ✅ Throughput on 1 vCPU: K=1 2.45 obs/s, K=2 3.0, K=4 3.0, K=8 2.9 — CPU-bound on Mirage, so more tabs only help up to ~2 per core.
- ✅ Server v2: asyncio stdlib HTTP, one Chromium + one Mirage per process, K slots at `/s/<k>/`; pool leases slot URLs; `start_envs.sh P K`.
- ✅ HTTP e2e (`scripts/e2e_envs.py`, lease→reset/step→release): 10/7/3 on 10 seeds, same as direct v2, 0 env errors.
- ⚠️ Test-script bug: lowercased target broke enter-text (case-sensitive) → fixed.
- ⚠️ `pkill` missing in slim container, so the old worker kept the port → /proc-scan fallback in `start_envs.sh`.
- ✅ Mirage pixel-hash cache: 8 samples/seed → 80% hits, 1 vCPU goes 3.1 → 8.3 obs/s (scripted = upper bound).
- ❌ Mirage on x86 (i9-9880H, AVX2): 7 s/call at 1 thread, 2.2 s at 4 — ~25x slower than M5 (0.27 s); likely also the real vast bottleneck (vast is x86).
- ✅/❌ 2019 Mac (x86, 3 cores, 3 procs x 2 slots): works, 0 env errors, but 0.20 obs/s (0.65 with 8-sample cache) vs 3.0 / 8.3 on ONE M5 vCPU — env CPUs must be ARM.
- ✅ Browser-only (no Mirage), 1 vCPU: M5 goto+seed 38 ms / hi-res screenshot 75 ms; i9-2019 127 / 221 ms → ~3x (matches single-core gap); Mirage gap is 25x because x86 libcactus fast path is AVX-512 (i9 lacks it), ARM uses NEON sdot. Full v2 bench on i9 hung past 30 min (not investigated).
- ❌ x86 numbers on the 2019 Mac were taken under contention (user llama-server ~800% CPU + harness-rsi container); my blanket `docker rm -f` there likely killed harness run PC01_sop_bootstrap_05 at 23:10 CET. Re-measure x86 on an idle machine.
- ✅ Fix (found by Astra review): forced/inserted tokens were trained — "

" after </think> had mask 1 and an early stop without </think> counted as natural; now mask 1 = only sampled ids, tests for the 3 endings.
- 📝 Pilot launcher: optimizer offload, greedy val (n=1) before training and every 10 steps, checkpoint every 10.
- ⏳ Rented vast 62148579: RTX 3090 + Xeon Gold 6252 (VNNI), 24 cores, 186 GB RAM, $0.28/h.
- ❌ Mirage on vast Xeon Gold 6252 (AVX-512 VNNI, idle): 6.0 s/call at 1 thread, 6.55 at 2 → the x86 build is slow on any x86, not only without AVX-512 (correcting the earlier guess). Also explains the old rollout time. Container cap 23 cores (sees 48), pids 5888.
- ❌ pilot1 try 1: Ray thread creation failed (pids cap 5888); 20x2 envs used ~2900 pids → 10x3 envs use ~1100. ✅ relaunched.
- ✅ pilot1 step-0 val (60 held-out, greedy, env v2): click-button 0.55, click-link 0.40, enter-text 0.05 = 20/60; pids 5205/5888 during val (tight).
- ✅ pilot1 steps 1–2 done, no OOM (optimizer offload): gen 28–30 s (was 112–134), update_actor 176–204 s (was 83–103, offload cost) → ~4–4.5 min/step; reward 0.06 → 0.34 (noisy, 4 prompts).
- ✅ pilot1 step-10 val: button 0.55, link 0.55 (+0.15), text 0.05 = 23/60 vs 20/60 at step 0 (not significant yet); truncation 19% → 3%.
- ✅ MILESTONE pilot1 step-20 val: button 0.90, link 0.55, text 0.10 = 31/60 vs 20/60 at step 0 (+11; unpaired z≈2.0, p≈0.04; per-episode outcomes not dumped, so no exact paired test). 20 steps in ~75 min, ~$0.6; ckpts at steps 10/20 (11 GB each, on the instance).
