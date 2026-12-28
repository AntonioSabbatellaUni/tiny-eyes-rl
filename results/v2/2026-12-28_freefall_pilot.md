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

**Not known yet.** Whether these rows help the small model: no model has been trained on them. Next: score the untrained model on 18 dev and 18 exam
tasks, train on the 321 rows, score again. Collect more only if at least 4 more dev tasks are solved.

**Weak points.** Calendar creates duplicate events (a full day hides new ones), Airtable has a wide table, one BambooHR task ends too early.
