# Image → action probe, original Qwen3.5-0.8B (2026-11-24)

Greedy, thinking off, BF16 on MPS, BrowserGym MiniWoB 0.14.3, seeds 42–46, fresh reset per
episode, max 3–4 decisions. Script: `scripts/v2/image_action_probe.py` (`VARIANTS=` env).

- **A_px** screenshot + goal → `mouse_click(x,y)` in pixels
- **A_norm** same, 0–1000 grid
- **A_bbox** Qwen-VL native grounding: `{"bbox_2d": [...], "type_text": ...}`, click at centre
- **B** screenshot + goal + AXTree → `click('bid')` / `fill('bid', text)`
- **C** AXTree only (text control)

| variant | click-button | click-dialog | enter-text | total |
|---|---|---|---|---|
| A_px | 0/5 | 0/5 | 0/5 | 0/15 |
| A_norm | 1/5 | 1/5 | 0/5 | 2/15 |
| A_bbox | 0/5 | 1/5 | 1/5 | 2/15 |
| B | 5/5 | 5/5 | 2/5 | 12/15 |
| C | 5/5 | 5/5 | 0/5 | 10/15 |

## Findings

- **Pixels alone do not work for the base model.** A_px copies the prompt example's
  coordinates (`mouse_click(310, 205)` in 11/15 episodes); A_norm and A_bbox hover around fixed
  top-left points; their 2+2 successes look like chance hits.
- **The image helps only on enter-text** (B 2/5 vs C 0/5): with the tree only, the model refills
  the field forever; with the screenshot it twice clicks Submit after filling. Click tasks are
  5/5 with or without the image.
- Main failure in B/C: `fill('15','Submit')` — typing into the Submit button instead of clicking.
  Same "submit" confusion as v1; a target for RL, not for the prompt.
- Consequence for v2: keep AXTree + bid actions as the default; screenshot on demand as an
  extra input, not coordinate actions. Pixel grounding would need RL from ~0% (no GRPO signal).
