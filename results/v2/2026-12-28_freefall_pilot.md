# Freefall pilot: a large model plays mock apps, its good steps become training data (2026-12-28)

**Goal.** Teach Qwen3.5-0.8B to use a computer through [Freefall](https://github.com/walidboulanouar/freefall) (MIT), an open-source desktop agent.
At every step the model gets the page as text plus one screenshot, and answers with commands such as `press #41` or `click 500 320`.

**Setup.** Nine mock web apps (CUA-Gym-Hub) and Freefall run in containers with no internet on the 2019 Mac. The teacher is DeepSeek V4.1 Flash
(OpenRouter, low reasoning). Reward 1 only if the requested change was saved and nothing else changed.

| Run | Tasks | Solved |
|---|---|---|
| First run, pixel coordinates (not used for training) | 42 train + 18 exam | 32/42 and 17/18 |
| Pilot, 0-1000 grid | 77 train | 62 on the first try, 71 after the second |

**Data.** 83 solved episodes, including 12 from a small retest, gave 321 rows on 72 of the 77 train tasks: Zendesk 81, QuickBooks 55, BambooHR 54,
Airtable 48, Trello 47, Calendar 36. A row is one step that worked; steps that only look, fail or change nothing are dropped. The rows hold
commands only, not the teacher's reasoning. No dev or exam task is in them. Total spend for the day: about $0.48.

**What the traces show** (89 pilot episodes, 650 calls)
- Long reasoning is a sign of trouble: median 62 tokens per step in solved episodes, 126 in unsolved ones.
- 88% of the output tokens are reasoning; 46% of the steps contain a zoom.
- Solved episodes have a median of 5 steps, unsolved ones 14. Part of this gap is ours: training episodes are stopped once solved.

**Untrained model (2026-12-30).** Stock Qwen3.5-0.8B, thinking on, 1,600 tokens per step, one try: **0 of 18 dev and 0 of 18 exam tasks**.
None of its 152 calls was cut or failed for technical reasons. In 30 calls it thought until the limit and gave no command, in 73 at least one
command had a wrong format, and in 49 all commands were valid but the task was not solved.

**Rows with reasoning (2026-12-30).** The model should think before it acts, so the rows were rebuilt with the teacher's saved reasoning: 271 rows on
the same 72 tasks. 199 hold the teacher's own text, 72 a short fixed sentence. Steps with confused or very long reasoning were dropped.

**Not known yet.** Whether these rows help: no model has been trained on them. Next: train the stock model on the 271 rows and repeat the same 36 tasks.
Collect more only if at least 4 of the 18 dev tasks are solved.

**Weak points.** Calendar creates duplicate events (a full day hides new ones), Airtable has a wide table, one BambooHR task ends too early.
