# Day-to-day live-web bench — baseline-mlx — 2026-11-24

Protocol: v2 demo episode loop (`tiny_eyes.v2_demo.episode.run_free_url`), BrowserGym AXTree observation, frozen v2 prompt (`browsergym-bid-v4`) with the screenshot policy `initial+on_demand`, greedy decoding, at most 15 decisions, 256 new tokens per decision, one episode per task (seed 0), headless Chromium, live public sites. Answer tasks get the suffix that asks for `send_msg_to_user('<answer>')`; the checker matches the captured answer. Navigation tasks pass when the final URL matches the pattern.

Observation version: v2_demo BrowserGym flatten_axtree (uncompressed; v2_obs.py not in use). Pipeline fingerprint `5ddc6f86441f8a98` (files copied next to the jsonl). Model: `qwen3.5-0.8b-original` (`runs/v2-smoke/hf`).

Single trial per task: a diagnostic sample, not a success rate. Live sites can change between runs; a changed answer shows up as a failure tagged `wrong-answer`/`premature-done`.

## Dev tasks (per-task)

| id | site | kind | success | decisions | wall s | prompt tok/decision | observation tok | failure tag | secondary | answer / final URL |
|---|---|---|---|---|---|---|---|---|---|---|
| d01 | en.wikipedia.org | answer | ✗ | 2 | 9.34 | None | None | wrong-answer | — | N/A - No matches found for 'Alan Turing' in the provided tree. |
| d02 | en.wikipedia.org | answer | ✗ | 3 | 7.96 | None | None | wrong-answer | — | click('232') |
| d03 | de.wikipedia.org | answer | ✗ | 15 | 38.24 | None | None | step-limit | invalid-replies | None |
| d04 | en.wikipedia.org | navigation | ✗ | 3 | 9.5 | None | None | stuck-repeat | — | https://en.wikipedia.org/wiki/Main_Page |
| d05 | github.com | answer | ✓ | 2 | 5.29 | None | None | ok | — | BSD-3-Clause license |
| d06 | github.com | answer | ✓ | 2 | 5.66 | None | None | ok | — | Apache-2.0 |
| d07 | github.com | answer | ✗ | 15 | 11.97 | None | None | step-limit | invalid-replies | None |
| d08 | github.com | navigation | ✓ | 4 | 11.77 | None | None | ok | — | https://github.com/psf/requests/issues?q=is%3Aissue+state%3Aopen |
| d09 | huggingface.co | answer | ✗ | 4 | 17.12 | None | None | wrong-answer | — | The license identifier for google-bert/bert-base-uncased is not explicitly liste |
| d10 | huggingface.co | navigation | ✗ | 5 | 20.81 | None | None | stuck-repeat | — | https://huggingface.co/ |
| d11 | arxiv.org | answer | ✗ | 15 | 22.35 | None | None | step-limit | invalid-replies | None |
| d12 | arxiv.org | answer | ✗ | 15 | 21.46 | None | None | step-limit | invalid-replies | None |
| d13 | arxiv.org | navigation | ✗ | 4 | 12.55 | None | None | stuck-repeat | action-errors | https://arxiv.org/login?next_page=/submit/ |
| d14 | docs.python.org | answer | ✗ | 15 | 26.75 | None | None | step-limit | invalid-replies | None |
| d15 | docs.python.org | answer | ✗ | 15 | 23.27 | None | None | step-limit | invalid-replies | None |
| d16 | docs.python.org | navigation | ✗ | 3 | 9.57 | None | None | stuck-repeat | — | https://docs.python.org/3/# |
| d17 | www.openstreetmap.org | navigation | ✗ | 15 | 12.34 | None | None | step-limit-wrong-page | invalid-replies | https://www.openstreetmap.org/#map=8/46.823/8.223 |
| d18 | pypi.org | answer | ✓ | 3 | 8.56 | None | None | ok | — | 10.3.0 |
| d19 | books.toscrape.com | answer | ✗ | 13 | 13.35 | None | None | wrong-answer | — | The book "A Light in the Attic" is not found in the current page. The page appea |
| d20 | quotes.toscrape.com | answer | ✓ | 2 | 5.21 | None | None | ok | — | Albert Einstein |

Dev success: **5/20**; mean decisions 7.8; mean wall 14.7 s; mean prompt tokens/decision None; mean observation tokens None.

## Test tasks (aggregate only)

Per-task test results are kept in the jsonl and are not reported here.

- Test success: **0/10**
- answer tasks: 0/6; navigation tasks: 0/4
- mean decisions 4.9; mean wall 8.1 s; mean prompt tokens/decision None; mean observation tokens None

## Failure tags (counts)

| tag | dev | test |
|---|---|---|
| site-blocked | 0 | 1 |
| step-limit | 6 | 1 |
| step-limit-wrong-page | 1 | 1 |
| stuck-repeat | 4 | 2 |
| wrong-answer | 4 | 5 |

Secondary tags (all tasks): invalid-replies 9, action-errors 2
