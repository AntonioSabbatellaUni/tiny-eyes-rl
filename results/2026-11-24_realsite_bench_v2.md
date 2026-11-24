# Real-site bench, scaffold iterations v1 → v5 — 2026-11-24

Same protocol as [the Phase D bench](2026-11-24_realsite_bench.md): six goals, seed 42, max six
decisions, 1280 viewport, helpers on, CPU Q8_0 models on the 2019 Mac (base :8091, trained
step 40 :8092), site-containment stop. Free-URL demo mode only: MiniWoB prompt/parser/env
sources are hash-pinned in `tests/test_scaffold.py` and unchanged. Single trials per cell —
diagnostic, not a success rate.

## Scaffold versions

| ver | change (cumulative) |
|---|---|
| v1 | Phase C demo (commit cfd9c6e): 3-action cap, `done()` dropped beyond it, actions keep running after navigation |
| v2 | Phase E: whole reply parsed, `done()` outside the cap; stop the reply at URL change and re-perceive; repeat guard; blocked/error-page stop; DOM roles on Mirage boxes (`input`/`button`/`link`), controls first, ~30-element cap; history lines prefixed with the decision; `done()` after a navigation deferred with a "page changed to … call done() again" note |
| v3 | roles shown in **training vocabulary** (`text box`, `button`, links as plain `text`); one element per real field/button (Mirage boxes the field, its icon and its placeholder separately); buttons nearest a field listed right after it |
| v4 | kept box inherits the dropped duplicate's OCR text (v3 left `Ricerca` as an unnamed `<button>`), DOM name as last resort; same-row buttons first |
| v5 | `done()` honoured only when it is the whole reply; after other actions the result is shown and the model asked to confirm |
| v5b | v5 + a `done()` anywhere in the reply that answers a confirmation request ends the episode without re-running the rest of that reply (**deployed demo version**) |

## Outcomes (final URL check; ✓ = check passes, ✓done = and the model called `done()` there)

| task | agent | v1 | v2 | v3 | v4 |
|---|---|---|---|---|---|
| wikipedia-it | original | ✗ | ✗ | ✗ | ✗ |
| wikipedia-it | trained | ✗ (reached bio at d1, lost) | ✗ (Speciale:Ricerca) | ✗ | **✓done (2 dec.)** |
| wikipedia-en | original | ✗ | ✗ | ✗ | ✗ |
| wikipedia-en | trained | ✗ | **✓done (2)** | ✗ | **✓done (3)** |
| duckduckgo-html | both | ✗ 6 dec. on error page | blocked, 0 dec. | blocked | blocked |
| duckduckgo | original | ✗ | ✗ | (v3 stopped) | blocked (418 after its search) |
| duckduckgo | trained | ✗ (418) | ✗ premature done | (v3 stopped) | ✗ premature done |
| example | original | ✗ | ✓ (no done) | (v3 stopped) | ✓ example-domains (no done) |
| example | trained | ✓ (no done) | ✓ iana /help/abuse (no done) | (v3 stopped) | ✓ example-domains (no done) |
| hackernews | both | ✗ left site | ✗ left site | (v3 stopped) | ✗ left site |

Trained: **1/6 → 4/6** URL checks, and the two Wikipedia searches go from 0 to 2 clean
`done()` finishes. Original stays weak (2/6 in v4, both without `done()`), which matches the
training result: the scaffold now presents pages the way the trained policy learned to act.

v3 was stopped after four tasks once its unnamed-button regression was clear (en-wiki trained
regressed from v2's success); its partial playbacks are kept in `runs/demo/playback-v3/`.

## What each version taught

- **v1 → v2 (mechanics).** The trained policy was already right at Wikipedia-it decision 1;
  the 3-action cap dropped its `done()` and a post-navigation refill opened autocomplete.
  Stopping at navigation and keeping `done()` fixed en-wiki immediately. Blocked pages now
  cost 0 decisions instead of 6.
- **v2 regression (vocabulary).** With the field shown as `input` the trained model skipped
  the fill and clicked `Ricerca` directly; in training, fields are `<text box> (text box)`
  (37/58 successful enter-text fills at step 40). Unknown kinds break the learned habit.
- **v3 → v4 (labels).** Deduplication kept the unlabelled button frame and dropped the
  `Ricerca` text, so the model saw `[2] <button>` and clicked the `WIKIPEDIA` logo instead.
- **Ordering matters.** The trained policy's MiniWoB habit is `fill(field); click(next id)`.
  Putting the same-row submit right after the field turns that habit into the right action
  (DuckDuckGo v2: `click(2)` hit "Set As Default Search"; v4: `click(2)` hits the search button).
- **Premature `done()` (→ v5).** On DuckDuckGo the trained reply was `fill; click(search);
  done()`; the page did not change (silent bot block), and v4 honoured `done()`.

## Still open

1. **Never-ending successes.** example.com: both agents reach the right IANA page but never
   call `done()`; no page-level "goal reached?" cue exists in the prompt.
2. **Hacker News "new"**: Mirage reads the nav bar as one line
   (`Hacker News new | past | comments | …`), so `new` has no element. Needs splitting a text box
   by the DOM links inside it (adds sub-targets, unlike the current annotate-only rule).
3. **DuckDuckGo** blocks the headless browser (403 html, 418 standard): replace it in the bench.
4. **Original model** still exhausts its 512-token budget copying the list (Phase D: 30/31
   decisions); scaffolding alone does not rescue it.
5. Single trials; a repeated-seed bench is needed before quoting rates.

## v5 / v5b check (tasks 1, 2, 4)

| task | agent | v4 | v5 | v5b |
|---|---|---|---|---|
| wikipedia-it | original | ✗ | ✗ | ✗ (empty Speciale:Ricerca) |
| wikipedia-it | trained | ✓done (2) | ✗ (reached bio at d1, lost it) | **✓done (3)** |
| wikipedia-en | original | ✗ | (stopped) | ✓ Alan_Turing (no done) |
| wikipedia-en | trained | ✓done (3) | (stopped) | **✓done (4)** |
| duckduckgo | original | blocked 418 | (stopped) | blocked 418 |
| duckduckgo | trained | ✗ premature done (1) | (stopped) | ✗ done confirmed on homepage (2) |

v5 failed because the trained model rewrites its whole plan every turn: asked to confirm on
the D'Annunzio page it answered `fill(1,…); click(2); scroll; done()`, and running that plan
again clicked away. v5b treats the `done()` in the answer to a confirmation as the
confirmation. Cost: one extra decision on successes. DuckDuckGo is unchanged — the model
re-confirms on a silently blocked homepage; nothing in the observation says the search did
not run.

Playbacks: `runs/demo/playback{,-v2,-v3,-v4,-v5}/*/index.html` (gitignored, synced from
`~/tiny-eyes-demo/` on the 2019 Mac).
