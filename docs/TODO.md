# TODO (2026-11-23, after pilot1 + Luna/Astra review)

1. [x] **Fix multi-action ID bug** (done 2026-11-23; real check: on 8 enter-text pages
   Submit stays id 1 after a fill, only object ids move, so small effect here) — in `fill(4,"x"); click(2)` the 2nd id is resolved on the
   obs re-perceived after the fill (ids are re-sorted by score). Resolve every action of a reply
   against the obs the model saw (`step(action, same_reply=True)`), in fastenv, env v1, server,
   HttpEnv, episode loop, llm_eval. Unit tests. Keep a switch to reproduce the old behaviour.
2. [~] **Fix eval traces** — (pre-action obs now saved as `obs`, `obs_after` too) llm_eval saved the obs *after* the actions; save the obs the model
   decided on (pre-action), resolved click coords, per-turn think-limit hit.
3. [x] **Paired eval step 0 vs step 20** — greedy, think 512, seeds 100020–100119 per task
   (300 episodes/checkpoint), per-episode dump, exact McNemar + paired diffs; run step 20 with
   and without fix #1. Plus enter-text diagnosis on 20 seeds (wrong field / shifted Submit id /
   premature submit).
4. [ ] **Benchmark update_actor** — replay step-20-like batches: pilot config vs
   `actor.use_dynamic_bsz=True actor.ppo_max_token_len_per_gpu=4608` (offload on). Measure update
   s, tokens/s, peak VRAM.
2b. [~] **enter-text perception** (merge done, 0 fields lost on 44 pages; eval pending) — real pages: Mirage puts a `<text box>` exactly on the Submit
   text (93,165) and labels the real input `text box`/`white rectangle`/`rectangle`; typed text
   never appears in the obs. Likely main cause: the model fills the "text box" that is Submit.
   Check in the eval traces (#3) and consider: drop objects overlapping a text element, show
   focused-field value (DOM-free: zoom/OCR on the field), prompt hint.
5. [x] **Resume training to step 30** — from step 20 ckpt, 4 prompts/update (2 text, 1 button,
   1 link), n=8, lr 1e-6, KL off; log fraction of mixed (success+failure) groups per task.
   Go to 60 only if text groups give signal and clicks hold.
