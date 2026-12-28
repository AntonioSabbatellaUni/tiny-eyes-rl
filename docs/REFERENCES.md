# References

Papers we use or may use when planning experiments. The notes come from the abstracts
(collected 2026-12-21; full papers not yet read). "Use" says what we could take from each.

## Distillation from large teachers into small students
- **Small Models Struggle to Learn from Strong Reasoners** (2025) — https://arxiv.org/abs/2502.12143
  Models of about 3B parameters or fewer learn poorly from long chains of thought written by strong teachers; short or mixed chains work better ("Mix Distillation").
  Use: test whether teacher style affects r13a. Keep teacher reasoning short, or let the student write its own.
- **On-Policy Distillation of Language Models (GKD)** (2023, ICLR 2024) — https://arxiv.org/abs/2306.13649
  The student is trained on its own generated sequences, with token-level teacher feedback.
  Use: `scripts/v2/gkd_train.py` (prepared, never run on GPU).
- **Distilling LLM Agent into Small Models with Retrieval and Code Tools** (2025, NeurIPS 2025) — https://arxiv.org/abs/2505.17612
  Agent distillation into 0.5B–3B models; a "first-thought prefix" improves teacher trajectories; self-consistent action sampling at test time.
  Use: majority vote over sampled actions as a cheap test against loops.

## Self-improvement for web and GUI agents
- **WebRL: Self-Evolving Online Curriculum RL** (2024, ICLR 2025) — https://arxiv.org/abs/2411.02337
  New tasks are generated from failed attempts; with an outcome reward model and RL, Llama-3.1-8B goes from 4.8% to 42.4% on WebArena-Lite.
  Use: variants of training tasks for weak skills, instead of repeating the same task.
- **WebAgent-R1: End-to-End Multi-Turn RL for Web Agents** (2025, EMNLP 2025) — https://arxiv.org/abs/2505.16421
  Binary success reward and asynchronous rollouts; Qwen-2.5-3B goes from 6.1% to 33.9% on WebArena-Lite; a behavior-cloning warm-up matters.
  Use: closest small-model recipe; proposed DAgger rounds could be the warm-up before RL.
- **Agent Q** (2024) — https://arxiv.org/abs/2408.07199
  Guided MCTS, self-critique and off-policy DPO on successful and failed branches; beats behavior cloning on WebShop.
  Use: DPO pairs from saved failures (bad action vs good action from the same page).
- **PAE: Proposer-Agent-Evaluator** (2024) — https://arxiv.org/abs/2412.13194
  The agent proposes its own practice tasks; a VLM judge gives the reward.
  Use: same pattern as our teacher-proposed tasks plus judge.
- **OpenWebVoyager** (2024) — https://arxiv.org/abs/2410.19609
  Imitation learning, then rounds of exploration, judging and training on well-judged trajectories.
  Use: the round structure of the proposed batched DAgger loop.

## Teacher hints and guided exploration
- **LUFFY: Learning to Reason under Off-Policy Guidance** (2025) — https://arxiv.org/abs/2504.14945
  Mixes teacher traces with the model's own rollouts in RL with verifiable rewards; trains weak models where plain RL fails. Math, not agents.
  Use: hints on unsolved tasks without pure imitation.
- **QuestA: Expanding Reasoning Capacity via Question Augmentation** (2025, ICLR 2026) — https://arxiv.org/abs/2507.13266
  Partial solutions in the prompt make hard problems learnable for RL. Math, not agents.
  Use: hint length as a curriculum (full hint, then first step only).
- **DAgger: A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning** (Ross, Gordon, Bagnell, 2011) — https://arxiv.org/abs/1011.0686
  The expert labels the states the learner itself reaches, which fixes the compounding errors of plain behavior cloning.
  Use: proposed method — the teacher chooses one action at A's first mistake.
- **STaR: Bootstrapping Reasoning With Reasoning** (2022) — https://arxiv.org/abs/2203.14465
  "Rationalization": given the correct answer as a hint, the model writes its own reasoning toward it; training then drops the hint.
  Use: A writes its own reasoning for the teacher's corrective action.

## Error recovery and loops
- **Agent-R: Training LM Agents to Reflect via Iterative Self-Training** (2025) — https://arxiv.org/abs/2501.11425
  MCTS finds the first error; the bad trajectory is spliced with a correct sibling path from the same parent state; improves recovery and avoids loops.
  Use: loop splices (A's episode up to the loop, then a successful continuation from the same page).

## MiniWoB and prompting
- **Synapse: Trajectory-as-Exemplar Prompting with Memory** (2023, ICLR 2024) — https://arxiv.org/abs/2306.07863
  99.2% on 64 MiniWoB++ tasks with state abstraction, trajectory exemplars and retrieval (large models).
  Use: state abstraction of the accessibility tree; retrieval of similar trajectories.

## Activation steering (idea only, not planned)
- **Activation Addition (ActAdd)** (2023) — https://arxiv.org/abs/2308.10248
- **Representation Engineering** (2023) — https://arxiv.org/abs/2310.01405
- **Steering Llama 2 via Contrastive Activation Addition (CAA)** (2023, ACL 2024) — https://arxiv.org/abs/2312.06681
  Steering vectors added to activations change general behavior (honesty, tone, refusals).
  Use: a research idea for biasing reasoning toward a chosen action.

## RL for small multi-turn agents (added 2026-12-27; abstracts read, result tables where available)
- **A Learning-Rate-Gated Failure of GRPO in a Small Language and Vision-Language Model Web Agent** (2026) — https://arxiv.org/abs/2607.12640
  4B-8B web agents on MiniWoB: GRPO after SFT adds no credible gain on mastered tasks or on tasks with 20-80% success; +22 points on 10 tasks where sampling beats greedy; higher learning rates make it worse.
  Use: look for tasks where sampled tries succeed and the greedy one fails; keep 1e-6.
- **Learning to Reason at the Frontier of Learnability** (2025) — https://arxiv.org/abs/2502.12272
  Many training questions are solved by all tries or by none and give no signal; sampling those solved sometimes trains better. Math, not agents.
  Use: choose RL tasks by mixed results, and screen again when the starting model changes.
- **GiGPO: Group-in-Group Policy Optimization** (2025) — https://arxiv.org/abs/2505.10978
  Compares single steps taken from the same page state; Qwen2.5-1.5B on WebShop: GRPO 56.8% success, GiGPO 67.4%, 150 updates at 1e-6.
  Use: size of a full run; step-level credit as a later idea.
- **SPEAR: Self-imitation with Progressive Exploration** (2025) — https://arxiv.org/abs/2509.22601
  Replays the agent's own good episodes during RL; 1.5B on WebShop: 56.8% to 74.2% with replay alone, 77.5% in full.
  Use: keep and replay perfect episodes.
- **ATOD: Annealed Turn-Aware On-Policy Distillation** (2026) — https://arxiv.org/abs/2606.27814
  Distillation first, then more and more RL; best average of the methods compared for 0.6B, 1.7B and 4B students, with a teacher trained on the same tasks.
  Use: order of phases if `gkd_train.py` works; needs a teacher that beats the student.
- **TCOD: Temporal Curriculum On-Policy Distillation** (2026) — https://arxiv.org/abs/2604.24005
  Plain on-policy distillation becomes unstable over many turns with small students; starting from short episodes helps.
  Use: start distillation on short tasks.
- **VH-GPO: Verified Handoff** (2026) — https://arxiv.org/abs/2610.14000
  When all tries fail, a teacher rescues the episode and hands control back early; kept only if the task succeeds.
  Use: a way to learn from groups where all 8 tries fail.
- **RLDM: Reinforcement Learning with Decision Models** (2026) — https://arxiv.org/abs/2611.27068
  A yes/no question per step gives step-level reward; over 10 points above GRPO on WebShop at 1.5B.
  Use: for example, "are all requested options selected?" before buying.
