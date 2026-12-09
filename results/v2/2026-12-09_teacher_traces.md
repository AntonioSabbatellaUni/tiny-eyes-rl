# Teacher traces for the SFT stage (2026-12-09)

**Setup**
- Teacher: Qwen/Qwen3.5-35B-A3B-FP8, served by vLLM on a Modal A100-80GB.
- Environment: MiniWoB env pool on the M5 Mac.
- Decoding: tools mode, thinking on, 512 new tokens, 12 steps, temperature 0.8.
- Observations: `TINY_EYES_V2_OBS_HISTORY=full` (as in training) and screenshots only on demand.
- Seeds: train seeds 2000-2307.
- Raw data lives in `runs/sft-teacher/` (not in git).

## Screen (seeds 42/43 x 4 samples, history `latest`)

The screen picks the families worth collecting. Its traces are not used for SFT because their history format
differs from training.

| family | r10 screen (p) | teacher |
|---|---|---|
| social-media-some | 0.00 | 6/7 |
| use-autocomplete | 1/10 frozen eval | 3/8 |
| book-flight-nodelay | 0.00 | 2/8 |
| click-menu | 2/10 frozen eval | 0/8 |
| book-flight, copy-paste, enter-date, enter-time, grid-coordinate, hot-cold, number-checkboxes, terminal, text-editor | 0.00 | 0 |

The run stopped at 88/104 episodes: the Modal container ended mid-run. Thinking hit the 512-token cap in 37 of
628 decisions, so truncation is not what makes the teacher fail.

## Collection (history `full`)

| family | seeds x samples | successes | kept in SFT set |
|---|---|---|---|
| use-autocomplete | 16 x 2 | 11/32 | 10 |
| book-flight-nodelay | 24 x 2 | 12/48 | 10 |
| click-menu | 8 x 2 | 6/16 | 6 |
| social-media-some | 14 x 1 | 2/14 | 2 |

The SFT set `teacher_sft_v1.jsonl` has 28 episodes and 154 assistant turns. It is the output of
`build_sft_data.py` (cap 10 per family), with MiniWoB URLs rewritten to the box path.

- In the use-autocomplete traces the teacher clicks Submit after `fill()`; r10 skips that step.
- With full history, click-menu goes from 0/8 to 6/16. social-media-some goes from 6/7 to 2/14.

**Still to do (on the box, with the SFT run)**
- Self-distillation from r10 on the low-p families (copy-paste-2, daily-calendar, form-sequence-2/3, tic-tac-toe,
  stock-market, ...).
- Perfect WebShop purchases from r10.
- Then a LoRA from r10@step30, and the frozen eval on the new split against r10.

**Cost:** about 2 h of Modal GPU (one failed L40S boot plus A100 runs), roughly $3.5 of Modal credit.
