<!-- Title: Conventional Commits + an imperative sentence that stands alone in `git log`,
     e.g. "feat(train): add thinking with v1 budget forcing". Not "fix bug" / "phase 1". -->

## What and why
<!-- 2–3 plain sentences a non-expert can follow: the problem, what changes, why this approach.
     Must make sense without opening links (links rot). Re-read before merging: it is the permanent record. -->

## Changes
<!-- Short bullets. Point reviewers to the lines that matter most: `path/file.py:L120`. -->
-

## How it was tested
<!-- Commands run and results (e.g. `pytest -q` 380 passed; dry-run; GPU smoke). Say what was NOT tested. -->
-

## Limits, risk and rollback
<!-- Known shortcomings of this approach; what could break (training run, env pool, eval numbers)
     and how to undo it. "Low: docs only" is fine. -->

## Checklist
- [ ] One topic; under ~3k added lines (otherwise split, or label `large-ok` with a reason)
- [ ] No logs, raw results, weights or tokens committed (summaries only)
- [ ] Reused existing code where possible (searched `v1`, scripts, earlier PRs)
- [ ] Tests: one good test for risky logic; redundant tests merged or removed
- [ ] Docs/comments in English; AGENTS.md or docs updated if behavior changed
