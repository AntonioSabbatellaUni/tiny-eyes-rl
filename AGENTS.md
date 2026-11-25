# AGENTS.md — tiny-eyes-rl

GRPO RL of a small Qwen model as a browser agent (v2: BrowserGym AXTree + bid actions).
Done means: `ruff check .` and `pytest -q` pass (CI runs both on every PR).

## Commands
- Tests: `runs/v2-smoke/venv/bin/python -m pytest -q` (Python 3.12 venv; `.venv` is 3.14 and lacks browsergym)
- Lint: `ruff check .` · Hooks: `pre-commit install` once, then they run on every commit
- GPU run: `scripts/v2/vast_pilot.sh --help` (renting a GPU needs the owner's OK)

## Before implementing
- Search first: reuse what exists (tag `v1`, `scripts/`, `docs/DIARY.md`, earlier PRs). Say what you reused.
- Ponytail: smallest change that fully solves it; no new abstractions or unused options; delete dead code.
- Plan briefly, then code. Risky changes get a review by an agent that did not write them.

## What goes into git
- Docs, comments and commit messages are in English.
- Only code, the scripts actually needed, configs, short docs and `.md` result summaries.
- Never: logs, raw results (`*.jsonl`, `*.csv`, GPU logs, trajectories, screenshots), weights, data dumps,
  one-off benchmark scripts. They stay in `runs/` or ignored `results/` locally; important raw data goes to a
  private HF dataset. Hooks and `.gitignore` enforce this.
- Never tokens. Secrets live in `~/.config/tiny-eyes/` (700/600).

## Commits and PRs
- PR description: follow `.github/pull_request_template.md` (2–3 sentence summary first).
- Conventional Commits: `feat(train): …`, `fix(env): …`, `chore: …`, `docs: …`, `test: …`. PR title the same.
- One topic per PR; refactors separate from features. ~100–1000 changed lines is normal;
  **over ~3k is a red flag** (CI fails unless the PR has the `large-ok` label): check for logs/data first.
- `main` is protected: PR only, CI green, squash merge, branch deleted after merge.

## Tests
- A risky change (parser, reward, rollout grouping, launcher, data writes) gets one good test.
- Keep the suite lean: when adding a test, merge or delete one that it makes redundant. Tests should not
  outgrow the code they cover.
