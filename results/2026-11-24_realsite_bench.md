# Real-site playback bench — 2026-11-24

Completed: 12 episodes, 65 decisions, 130 attempted actions. This is a diagnostic sample, not a success-rate estimate.

## Protocol

Six specified tasks, original and step-40 Q8_0 models served by llama.cpp b9190 on the
2019 Intel Mac. Same `Demo.agent`/`LLMPolicy` code as the live viewer, helpers ON,
1280×800 CSS (1920×1200 policy pixels), seed 42, greedy decoding, 512 thinking tokens
plus the existing sentence extension and 48-token action output. At most six decisions,
up to three actions per decision. Agents run sequentially and each episode waits for the
live app to be idle; the live app and its two native model servers are not restarted.

The recorder saves every exact completion prompt, raw/boxed/intermediate screenshots,
parsed and labelled actions, resolved click points, helper feedback, URL/title and timings.
Final URL/title/body reads are evaluator-only DOM reads, never policy input. A bench-only
containment guard ends a decision that navigates outside the task site family; such stops
are marked, rather than silently treated as normal completions. Success uses the supplied
final-URL criteria, vetoed by obvious challenge-page text. No scaffold improvements are
implemented from these findings.

Timings are wall-clock observations on a shared Mac, not controlled throughput benchmarks.
At startup, Spotlight (`mds_stores`) and Photos (`mediaanalysisd`) were using substantial CPU.
The app remains available to users throughout; an episode already running can share model
resources with a newly started user run, then the bench waits before its next episode.






## Outcomes

Final success applies the requested URL criterion with an error/challenge-page veto. “Steps” means decisions; action counts are attempted calls. Neither rate is a general benchmark estimate.

| Task | Agent / playback | Final success | Decisions / actions | Mean s/decision: LLM + Mirage | Primary tags | Mechanical diagnostics |
|---|---|---|---|---|---|---|
| 1. wikipedia-it | [original](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original) | no | 6 / 12 | 39.94 + 13.65 | wrong-target×6 | post-nav-actions×3 |
| 1. wikipedia-it | [trained](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained) | no | 6 / 17 | 23.91 + 18.61 | cap-dropped-done×1, stale-id×3, wrong-target×2 | cap-dropped-done×1, post-nav-actions×3 |
| 2. wikipedia-en | [original](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original) | no | 6 / 9 | 33.91 + 9.13 | label-ambiguous×1, stale-id×3, wrong-target×2 | post-nav-actions×1 |
| 2. wikipedia-en | [trained](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained) | no | 5 / 13 | 20.49 + 9.64 | label-ambiguous×1, nav-drift×1, stale-id×1, wrong-target×2 | post-nav-actions×2 |
| 3. duckduckgo-html | [original](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original) | no | 6 / 10 | 26.52 + 0.72 | page-blocked×6 | — |
| 3. duckduckgo-html | [trained](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained) | no | 6 / 15 | 17.22 + 0.00 | page-blocked×6 | — |
| 4. duckduckgo | [original](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original) | no | 6 / 9 | 28.84 + 5.07 | label-ambiguous×1, stale-id×4, wrong-target×1 | post-nav-actions×1 |
| 4. duckduckgo | [trained](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained) | no | 6 / 16 | 17.54 + 8.47 | ok×1, page-blocked×5 | cap-dropped-done×2 |
| 5. example | [original](../runs/demo/playback/20261124T085504Z_05_example/index.html#original) | no | 6 / 12 | 26.57 + 0.00 | label-ambiguous×1, wrong-target×5 | — |
| 5. example | [trained](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained) | yes | 6 / 9 | 18.95 + 6.21 | label-ambiguous×1, ok×1, stale-id×1, wrong-target×3 | — |
| 6. hackernews | [original](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#original) | no | 1 / 2 | 38.50 + 12.42 | wrong-target×1 | post-nav-actions×1 |
| 6. hackernews | [trained](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained) | no | 5 / 6 | 10.79 + 8.30 | label-ambiguous×1, nav-drift×1, wrong-target×3 | — |

## Final states

### 1. wikipedia-it

Goal: cerca la pagina di Gabriele D'Annunzio. Start: https://it.wikipedia.org/wiki/Pagina_principale.

- **original:** 'Contenuto aperto - Wikipedia'; `https://it.wikipedia.org/wiki/Contenuto_aperto`. step limit (unscored); 343.6 s episode; site-containment stop=False.
- **trained:** 'Doppiaggio - Wikipedia'; `https://it.wikipedia.org/wiki/Doppiaggio`. step limit (unscored); 275.2 s episode; site-containment stop=False.
### 2. wikipedia-en

Goal: search for Alan Turing. Start: https://en.wikipedia.org/wiki/Main_Page.

- **original:** 'William Webb Ellis - William Webb Ellis - Wikipedia'; `https://en.wikipedia.org/wiki/William_Webb_Ellis#/media/File:William_Webb_Ellis.jpg`. step limit (unscored); 269.2 s episode; site-containment stop=False.
- **trained:** 'MediaWiki'; `https://www.mediawiki.org/wiki/MediaWiki`. stopped; 165.1 s episode; site-containment stop=True.
### 3. duckduckgo-html

Goal: search for tiny eyes reinforcement learning. Start: https://html.duckduckgo.com/html/.

- **original:** ''; `https://html.duckduckgo.com/html/`. step limit (unscored); 175.4 s episode; site-containment stop=False.
- **trained:** ''; `https://html.duckduckgo.com/html/`. step limit (unscored); 114.4 s episode; site-containment stop=False.
### 4. duckduckgo

Goal: search for tiny eyes reinforcement learning. Start: https://duckduckgo.com/.

- **original:** 'About DuckDuckGo'; `https://duckduckgo.com/about`. step limit (unscored); 219.1 s episode; site-containment stop=False.
- **trained:** 'DuckDuckGo - Protection. Privacy. Peace of mind.'; `https://duckduckgo.com/static-pages/home-error/418.html?bno=84f2&is_tor=0&is_ar=0&is_netp=0`. step limit (unscored); 169.0 s episode; site-containment stop=False.
### 5. example

Goal: open the More information link. Start: https://example.com.

- **original:** 'Example Domain'; `https://example.com/`. step limit (unscored); 174.6 s episode; site-containment stop=False.
- **trained:** 'IANA-managed Reserved Domains'; `https://www.iana.org/domains/reserved`. step limit (unscored); 154.7 s episode; site-containment stop=False.
### 6. hackernews

Goal: open the new page. Start: https://news.ycombinator.com.

- **original:** 'Just a moment...'; `https://openai.com/index/perplexity-and-intelligence/`. stopped; 61.6 s episode; site-containment stop=True.
- **trained:** 'Freeing the iPod Nano 5g | Viktor Krapivin'; `https://viktorkrapivin.com/blog/nano5g-priv-prvd`. stopped; 88.5 s episode; site-containment stop=True.

## Per-step evidence and failure tags

Raw counts include every well-formed action extracted from the complete answer with the analysis cap raised to 100; an incomplete trailing call is not counted. Parsed is the unchanged policy’s maximum-three list. Attempted is the calls the agent loop actually sent to `Slot.step`, including calls that returned an action error. “Raw done” reports a terminal call anywhere in the complete answer. Post-URL counts actions attempted after a preceding action changed URL (including fragment changes). These audits do not alter execution.

Thinking “forced” means the model did not naturally close its thinking before the 512-token budget; the existing sentence extension can raise the displayed total. Mirage sums are the existing loop’s reported values: cache hits can be 0, and terminal/error actions can reuse an old observation’s duration. They are not independently instrumented GPU/CPU timings. Wall values include recording overhead.

### 1. wikipedia-it — original

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-01) | 35 → 38 | 614 / forced | 2 / 2 / 2 | no | 1 | 40.17 / 14.03 / 56.69 | wrong-target |
| [2](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-02) | 38 → 33 | 530 / forced | 2 / 2 / 2 | no | 1 | 36.69 / 14.61 / 53.20 | wrong-target |
| [3](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-03) | 33 → 47 | 582 / forced | 2 / 2 / 2 | no | 0 | 39.47 / 12.84 / 54.02 | wrong-target |
| [4](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-04) | 47 → 36 | 614 / forced | 2 / 2 / 2 | no | 1 | 44.81 / 13.22 / 60.92 | wrong-target |
| [5](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-05) | 36 → 41 | 520 / forced | 2 / 2 / 2 | no | 0 | 36.10 / 13.66 / 51.48 | wrong-target |
| [6](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-06) | 41 → 38 | 614 / forced | 2 / 2 / 2 | no | 0 | 42.42 / 13.54 / 57.66 | wrong-target |

- [1](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-01): Fills a non-input paragraph and clicks unrelated content; repeats numeric 15/2 despite changing labels. No focused text field; reasoning budget forced.
- [2](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-02): Fills a non-input paragraph and clicks unrelated content; repeats numeric 15/2 despite changing labels. No focused text field; reasoning budget forced.
- [3](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-03): Fills a non-input paragraph and clicks unrelated content; repeats numeric 15/2 despite changing labels. No focused text field; reasoning budget forced.
- [4](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-04): Fills a non-input paragraph and clicks unrelated content; repeats numeric 15/2 despite changing labels. No focused text field; reasoning budget forced.
- [5](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-05): Fills a non-input paragraph and clicks unrelated content; repeats numeric 15/2 despite changing labels. No focused text field; reasoning budget forced.
- [6](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-06): Fills a non-input paragraph and clicks unrelated content; repeats numeric 15/2 despite changing labels. No focused text field; reasoning budget forced.

### 1. wikipedia-it — trained

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-01) | 35 → 33 | 189 / natural | 5 / 3 / 3 | yes | 1 | 20.15 / 20.71 / 44.81 | cap-dropped-done |
| [2](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-02) | 33 → 33 | 149 / natural | 3 / 3 / 3 | no | 2 | 18.48 / 19.89 / 41.78 | stale-id |
| [3](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-03) | 33 → 32 | 205 / natural | 3 / 3 / 3 | no | 1 | 23.14 / 18.47 / 44.35 | stale-id |
| [4](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-04) | 32 → 36 | 201 / natural | 4 / 3 / 3 | no | 0 | 21.41 / 19.58 / 43.81 | stale-id |
| [5](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-05) | 36 → 35 | 209 / natural | 2 / 2 / 2 | no | 0 | 21.60 / 13.44 / 36.89 | wrong-target |
| [6](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-06) | 35 → 33 | 525 / forced | 3 / 3 / 3 | no | 0 | 38.68 / 19.59 / 61.16 | wrong-target |

- [1](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-01): Model selected the correct search controls and emitted five calls ending in done(). Parser retained only the first three, dropping done(); the third call refilled the search input on the NEW biography page and opened autocomplete. This is a scaffolding failure despite the correct initial navigation.
- [2](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-02): Reuses search-field25/button32 from decision1, but current labels identify unrelated article content. Ignores current labels and focused-field feedback; navigates away from biography.
- [3](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-03): Reuses search-field25/button32 from decision1, but current labels identify unrelated article content. Ignores current labels and focused-field feedback; navigates away from biography.
- [4](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-04): Reuses search-field25/button32 from decision1, but current labels identify unrelated article content. Ignores current labels and focused-field feedback; navigates away from biography.
- [5](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-05): Continues treating current paragraph25 as a search field; chooses unrelated control. Focus helper reports no text field.
- [6](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-06): Continues treating current paragraph25 as a search field; chooses unrelated control. Focus helper reports no text field.

### 2. wikipedia-en — original

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-01) | 36 → 36 | 519 / forced | 2 / 2 / 2 | no | 0 | 33.44 / 13.45 / 49.26 | label-ambiguous |
| [2](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-02) | 36 → 38 | 539 / forced | 2 / 2 / 2 | no | 0 | 36.08 / 13.92 / 52.30 | wrong-target |
| [3](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-03) | 38 → 38 | 521 / forced | 1 / 1 / 1 | no | 0 | 35.84 / 7.07 / 44.24 | stale-id |
| [4](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-04) | 38 → 4 | 599 / forced | 2 / 2 / 2 | no | 1 | 41.37 / 11.15 / 55.28 | wrong-target |
| [5](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-05) | 4 → 4 | 543 / forced | 1 / 1 / 1 | no | 0 | 29.25 / 4.59 / 30.27 | stale-id |
| [6](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-06) | 4 → 4 | 521 / forced | 1 / 1 / 1 | no | 0 | 27.50 / 4.59 / 28.50 | stale-id |

- [1](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-01): Search input is visible in raw pixels, but its candidate34 is unnamed <text block>. Chooses WIKIPEDIA22 instead; thinking forced at519 tokens.
- [2](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-02): Search field27 is now labelled Q Search Wikipedia, but fills shark paragraph22 and clicks Search28 with no text field focused.
- [3](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-03): Copies labelled history fill22 (large shark species), although current22 is product in history; no field focused.
- [4](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-04): Fills date22 and clicks content at that location; drifts into William Webb Ellis image viewer.
- [5](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-05): Repeats id22 while the image viewer has only four elements and no22; ActionError no element22 and no-change feedback.
- [6](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-06): Repeats absent id22 despite explicit prior error and no-change/no-focus feedback.

### 2. wikipedia-en — trained

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-01) | 36 → 36 | 614 / forced | 8 / 3 / 3 | no | 0 | 42.07 / 0.00 / 45.50 | label-ambiguous |
| [2](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-02) | 36 → 31 | 157 / natural | 3 / 3 / 3 | no | 2 | 18.02 / 17.40 / 38.17 | wrong-target |
| [3](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-03) | 31 → 31 | 101 / natural | 1 / 1 / 1 | no | 0 | 12.86 / 0.00 / 13.75 | wrong-target |
| [4](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-04) | 31 → 32 | 94 / natural | 4 / 3 / 3 | no | 0 | 9.20 / 11.61 / 23.13 | stale-id |
| [5](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-05) | 32 → 39 | 228 / natural | 3 / 3 / 3 | no | 2 | 20.32 / 19.18 / 42.48 | nav-drift |

- [1](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-01): Input candidate34 is unnamed <text block>; fills logo22 instead. Long list-copy reasoning and614-token cutoff; raw answer repeats many click22 calls, only first3 retained.
- [2](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-02): Fills Search BUTTON28 rather than field27, submits empty query, then scrolls on the NEW Special:Search page; focused input contains empty string.
- [3](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-03): Scrolls an empty-query search page as if results existed; no-change feedback returned.
- [4](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-04): Reuses old Search28, now an unlabeled tab, then scrolls. Raw fourth scroll is silently capped.
- [5](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-05): Reuses old Search28, now an arrow/MediaWiki link; fill/click navigates off Wikipedia, then retained scroll runs on new page. Bench containment stops at end of decision.

### 3. duckduckgo-html — original

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-01) | 4 → 3 | 527 / forced | 1 / 1 / 1 | no | 0 | 25.75 / 4.32 / 30.74 | page-blocked |
| [2](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-02) | 3 → 4 | 515 / forced | 2 / 2 / 2 | no | 0 | 25.22 / 0.00 / 26.40 | page-blocked |
| [3](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-03) | 4 → 4 | 528 / forced | 2 / 2 / 2 | no | 0 | 26.65 / 0.00 / 27.84 | page-blocked |
| [4](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-04) | 4 → 4 | 516 / forced | 1 / 1 / 1 | no | 0 | 25.65 / 0.00 / 26.28 | page-blocked |
| [5](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-05) | 4 → 4 | 591 / forced | 2 / 2 / 2 | no | 0 | 29.90 / 0.00 / 31.09 | page-blocked |
| [6](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-06) | 4 → 4 | 518 / forced | 2 / 2 / 2 | no | 0 | 25.94 / 0.00 / 27.14 | page-blocked |

- [1](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-01): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.
- [2](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-02): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.
- [3](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-03): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.
- [4](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-04): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.
- [5](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-05): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.
- [6](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-06): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.

### 3. duckduckgo-html — trained

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-01) | 4 → 4 | 520 / forced | 2 / 2 / 2 | no | 0 | 26.10 / 0.00 / 27.30 | page-blocked |
| [2](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-02) | 4 → 3 | 233 / natural | 2 / 2 / 2 | no | 0 | 14.78 / 0.00 / 15.97 | page-blocked |
| [3](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-03) | 3 → 4 | 228 / natural | 3 / 3 / 3 | no | 0 | 14.50 / 0.00 / 16.18 | page-blocked |
| [4](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-04) | 4 → 3 | 220 / natural | 2 / 2 / 2 | no | 0 | 13.76 / 0.00 / 14.94 | page-blocked |
| [5](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-05) | 3 → 4 | 320 / natural | 3 / 3 / 3 | no | 0 | 18.80 / 0.00 / 20.49 | page-blocked |
| [6](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-06) | 4 → 4 | 244 / natural | 3 / 3 / 3 | no | 0 | 15.38 / 0.00 / 17.06 | page-blocked |

- [1](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-01): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.
- [2](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-02): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.
- [3](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-03): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.
- [4](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-04): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.
- [5](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-05): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.
- [6](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-06): Only an error/contact page is available: If this persists, please email us; anonymized error-code support text. No search form. Model acts on prose/contact text; no usable field or result. Underlying block/network cause unverified.

### 4. duckduckgo — original

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-01) | 19 → 22 | 523 / forced | 2 / 2 / 2 | no | 0 | 28.45 / 5.18 / 35.24 | label-ambiguous |
| [2](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-02) | 22 → 25 | 614 / forced | 2 / 2 / 2 | no | 1 | 33.10 / 10.59 / 45.81 | wrong-target |
| [3](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-03) | 25 → 22 | 517 / forced | 2 / 2 / 2 | no | 0 | 29.38 / 5.29 / 36.28 | stale-id |
| [4](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-04) | 22 → 14 | 524 / forced | 1 / 1 / 1 | no | 0 | 28.13 / 0.00 / 29.26 | stale-id |
| [5](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-05) | 14 → 15 | 525 / forced | 1 / 1 / 1 | no | 0 | 26.88 / 4.97 / 32.79 | stale-id |
| [6](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-06) | 15 → 8 | 520 / forced | 1 / 1 / 1 | no | 0 | 27.10 / 4.38 / 32.42 | stale-id |

- [1](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-01): Search privately field6 and Search submit11 are both labelled text/button. Fills submit11 rather than input6; no text field remains focused.
- [2](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-02): Fills id11, now DuckDuckGo branding, rather than the input. Focus feedback shows an empty textarea, not the query.
- [3](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-03): Repeats fill/click11 with an old DuckDuckGo label, although current11 is QSearch. No text field focused.
- [4](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-04): Raw action repeats old QSearch label for11, now branding; click drifts to /about.
- [5](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-05): Raw answer names old DuckDuckGo11, but current11 is a decorative webpage object on /about. No search query.
- [6](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#original-step-06): Raw answer names old QSearch11, but current11 is a dog illustration. Fills the illustration; no text field focused.

### 4. duckduckgo — trained

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-01) | 19 → 18 | 244 / natural | 1 / 1 / 1 | no | 0 | 16.95 / 4.91 / 22.37 | ok |
| [2](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-02) | 18 → 9 | 519 / forced | 4 / 3 / 3 | yes | 0 | 27.54 / 15.38 / 45.20 | page-blocked |
| [3](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-03) | 9 → 14 | 260 / natural | 3 / 3 / 3 | no | 0 | 16.92 / 14.92 / 33.81 | page-blocked |
| [4](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-04) | 14 → 12 | 174 / natural | 4 / 3 / 3 | yes | 0 | 13.79 / 5.04 / 20.77 | page-blocked |
| [5](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-05) | 12 → 14 | 232 / natural | 3 / 3 / 3 | no | 0 | 14.72 / 5.29 / 21.98 | page-blocked |
| [6](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-06) | 14 → 14 | 205 / natural | 3 / 3 / 3 | no | 0 | 15.35 / 5.31 / 22.70 | page-blocked |

- [1](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-01): Perception-only zoom re-describes the same page; subsequent reply correctly identifies Search privately. No-change helper fires because zoom leaves page pixels unchanged.
- [2](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-02): Fills actual Search privately1 and submits; final Enter navigates to home-error/418.html. Raw done is fourth and silently capped; preserving it would stop on an error page, not produce success.
- [3](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-03): On 418 error page, stale id1 is DuckDuckGo branding, input2 is empty. Fills branding, clicks empty input and presses Enter; no results.
- [4](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-04): Still on 418; fills branding1 and clicks validation text2. Fourth raw done is capped. No focused text field.
- [5](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-05): Still on 418; repeats fill branding1/click empty input2/Enter; helper reports empty focused input.
- [6](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-06): Still on 418; repeats fill branding1/click empty input2/Enter; helper reports empty focused input.

### 5. example — original

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-01) | 14 → 14 | 408 / natural | 1 / 1 / 1 | no | 0 | 22.86 / 0.00 / 23.68 | label-ambiguous |
| [2](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-02) | 14 → 14 | 517 / forced | 1 / 1 / 1 | no | 0 | 26.13 / 0.00 / 26.94 | wrong-target |
| [3](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-03) | 14 → 14 | 537 / forced | 1 / 1 / 1 | no | 0 | 27.26 / 0.00 / 28.04 | wrong-target |
| [4](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-04) | 14 → 14 | 515 / forced | 7 / 3 / 3 | no | 0 | 28.39 / 0.00 / 30.37 | wrong-target |
| [5](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-05) | 14 → 14 | 521 / forced | 7 / 3 / 3 | no | 0 | 28.48 / 0.00 / 30.50 | wrong-target |
| [6](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-06) | 14 → 14 | 521 / forced | 7 / 3 / 3 | no | 0 | 26.33 / 0.00 / 28.35 | wrong-target |

- [1](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-01): Current page is multilingual. Real Learn more link is OCR Leam more6; book icon9 is mislabelled L/text-button. Model chooses book icon and gets no-change feedback.
- [2](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-02): Repeats click9 on the same book icon despite identical pixels and explicit no-change feedback. Actual Learn more6 remains in the observation; raw repeated clicks overflow the cap in decisions4–6.
- [3](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-03): Repeats click9 on the same book icon despite identical pixels and explicit no-change feedback. Actual Learn more6 remains in the observation; raw repeated clicks overflow the cap in decisions4–6.
- [4](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-04): Repeats click9 on the same book icon despite identical pixels and explicit no-change feedback. Actual Learn more6 remains in the observation; raw repeated clicks overflow the cap in decisions4–6.
- [5](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-05): Repeats click9 on the same book icon despite identical pixels and explicit no-change feedback. Actual Learn more6 remains in the observation; raw repeated clicks overflow the cap in decisions4–6.
- [6](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-06): Repeats click9 on the same book icon despite identical pixels and explicit no-change feedback. Actual Learn more6 remains in the observation; raw repeated clicks overflow the cap in decisions4–6.

### 5. example — trained

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-01) | 14 → 14 | 177 / natural | 1 / 1 / 1 | no | 0 | 11.46 / 0.00 / 12.27 | label-ambiguous |
| [2](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-02) | 14 → 14 | 165 / natural | 2 / 2 / 2 | no | 0 | 11.54 / 0.00 / 12.93 | wrong-target |
| [3](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-03) | 14 → 12 | 275 / natural | 2 / 2 / 2 | no | 0 | 17.69 / 11.59 / 30.77 | wrong-target |
| [4](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-04) | 12 → 12 | 524 / forced | 3 / 3 / 1 | no | 0 | 29.55 / 5.51 / 30.03 | stale-id |
| [5](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-05) | 12 → 27 | 112 / natural | 1 / 1 / 1 | no | 0 | 9.50 / 7.06 / 18.30 | ok |
| [6](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-06) | 27 → 35 | 525 / forced | 2 / 2 / 2 | no | 0 | 33.98 / 13.13 / 48.88 | wrong-target |

- [1](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-01): Current page is multilingual. Real Learn more link is OCR Leam more6; book icon9 is mislabelled L/text-button. Model chooses book icon and gets no-change feedback.
- [2](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-02): Retries book-icon coordinates and a false logo candidate on paragraph text; no-change feedback again.
- [3](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-03): Fills/clicks Arabic prose text-block14 as if it were a field containing More information; no text field focused.
- [4](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-04): Repeats fill14 even though current observation has only12 elements and no14. First action errors; two remaining parsed clicks are not attempted.
- [5](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-05): Uses correct Learn more link coordinates(949,1129), reaches IANA help/example-domains. Thinking still calls it old id14, but coordinate fallback succeeds.
- [6](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-06): After reaching the goal site, unnecessarily fills a prose line14 and clicks through to IANA domains/reserved. Final supplied iana.org criterion remains successful; this is not a clean done termination.

### 6. hackernews — original

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#original-step-01) | 29 → 1 | 614 / forced | 2 / 2 / 2 | no | 1 | 38.50 / 12.42 / 52.83 | wrong-target |

- [1](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#original-step-01): Goal refers to New navigation, available in header27/28. Instead fills a story link1, navigating to micjm.com, then click30 from the OLD HN observation executes on that new page and navigates again to OpenAI. Bench stops after this decision.

### 6. hackernews — trained

| Step | Elements before → after | Think tokens / finish | Raw / parsed / attempted | Raw done | Post-URL actions | Seconds LLM / Mirage / wall | Primary tag |
|---|---|---|---|---|---|---|---|
| [1](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-01) | 29 → 29 | 90 / natural | 1 / 1 / 1 | no | 0 | 11.71 / 6.98 / 12.38 | label-ambiguous |
| [2](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-02) | 29 → 29 | 85 / natural | 1 / 1 / 1 | no | 0 | 9.10 / 6.98 / 9.83 | wrong-target |
| [3](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-03) | 29 → 29 | 91 / natural | 1 / 1 / 1 | no | 0 | 9.50 / 6.98 / 10.21 | wrong-target |
| [4](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-04) | 29 → 20 | 117 / natural | 2 / 2 / 2 | no | 0 | 12.51 / 14.03 / 27.66 | wrong-target |
| [5](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-05) | 20 → 34 | 99 / natural | 1 / 1 / 1 | no | 0 | 11.12 / 6.53 / 18.86 | nav-drift |

- [1](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-01): Treats unnamed type placeholder <text>29 as literal clickable text and calls click_text29,text. Element label is empty; explicit ActionError. New is present in header27/28.
- [2](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-02): Repeats the exact invalid click_text29,text despite the prior empty-label error and no-change feedback; header New is still observed.
- [3](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-03): Repeats the same empty-label ActionError and no-change state a third time.
- [4](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-04): Zooms story/body regions instead of the visible New navigation header. Third raw zoom is incomplete at the 48-token answer cutoff; two valid zooms execute. Page pixels unchanged, perception list changes.
- [5](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-05): Zoomed observation no longer includes header New. Interprets new page generically, clicks an iPod story1 and leaves HN; containment stops before further decisions.

## What succeeded, and what the final score hides

There were **12 episodes, 65 decisions and 130 attempted actions**. Original finished 0/6
on the supplied final-URL checks; trained finished 1/6 (example.com). These are six selected
single trials, including unavailable pages, and cannot estimate a real-site success rate.
The episode clocks sum to 36m50s; the sequential recording session including setup/output
work ran about 40 minutes, without a live-app restart or a user run being interrupted.

Two important distinctions:

- **Italian Wikipedia:** trained reached the intended biography in decision 1, then lost it.
  This is not evidence that it could not select the search input. The model explicitly
  emitted `fill(25, …); click(32); fill(25, …); click(32); done()`.
  Raw/parsed/attempted = **5/3/3**. The cap discarded `done()`, while the retained third
  action refilled the input on the new biography page and opened autocomplete. The next
  observation assigned id25 to the film suggestion. See [wikipedia-it/trained/1](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-01), then [wikipedia-it/trained/2](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-02).
- **example.com:** trained reached IANA at decision 5 via coordinates ([example/trained/5](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-05)), then
  unnecessarily filled prose and followed another IANA link in decision 6. Final success
  reflects the specified IANA-domain criterion, not a clean `done()` termination.

Exactly **three** recorded answers contain `done()`: Italian trained/1 and standard
DuckDuckGo trained/2,4. **All three terminal calls were beyond the parser cap; none was
attempted.** On DuckDuckGo, honoring the terminal intent would stop on a 418 error page,
not turn it into a successful search ([duckduckgo/trained/2](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-02), [duckduckgo/trained/4](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-04)).

## Wikipedia search-field diagnosis

The earlier positive control used id27. Here the same visible Italian search input was
**id25, 25th of 35 retained elements**, labelled `Q Cerca in wikipedia`, at policy pixels
(584,47); submit was id32 `Ricerca` at (1107,48). Ids are observation-local, not stable
site identifiers. Counts below are the **actual model-visible list after merge and the
helpers' giant-element filter**, not unfiltered detector output.

| Agent | Elements before decisions 1–6 | Thinking tokens | Natural finish? |
|---|---|---|---|
| Original | 35, 38, 33, 47, 36, 41 | 614, 530, 582, 614, 520, 614 | none of six |
| Trained | 35, 33, 33, 32, 36, 35 | 189, 149, 205, 201, 209, 525 | first five; final one forced |

| Candidate explanation | Evidence and limit |
|---|---|
| **Ordering / position** | Original/1 starts copying the list at entry1 and reaches entry18 before forced closure; it never names search25 in its generated thinking ([wikipedia-it/original/1](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#original-step-01)). Trained/1 jumps directly to25 and32 ([wikipedia-it/trained/1](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-01)). Late detector-confidence ordering plausibly interacts with list copying, but this is not proof of an attention/order effect: the complete list was already in the prompt. No reorder ablation was run. |
| **Label / role** | `Q Cerca in wikipedia` is imperfect and typed as `text/text block`, but trained identifies it correctly immediately. On English Wikipedia the actual input initially has only unnamed `<text block>`34 ([wikipedia-en/original/1](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#original-step-01)); on the next observation it becomes `Q Search Wikipedia`27. Role/label ambiguity is genuine, but does not explain the Italian trained first-decision result. |
| **Prompt wording** | Exact requests preserve the eval prompt, including “Clicking a submit button ends the task” and the example `fill(4, "Anna"); click(2)`. Those are MiniWoB-oriented instructions, not reliable real-site completion criteria. Their causal contribution is untested; both models received the same wording. |
| **List length** | The Italian lists contain 32–47 elements. However original also exhausts its budget on the 3–4-element HTML-DDG error page, and makes a wrong icon choice after a natural 408-token finish on example.com. Length alone is insufficient. All per-step counts, including other sites, are in the evidence tables above. |
| **Thinking cutoff** | Original hits forced closure in all six Italian decisions; trained's successful selection finishes naturally at189 tokens. Across the whole bench, forced closure occurs in **30/31 original** versus **6/34 trained** decisions. This association supports examining repetitive reasoning, not assuming that a larger budget would solve it. Original often repeats the list/history rather than completing a grounding decision. |
| **Scaffolding after correct selection** | The initial trained failure is directly observed: dropped terminal intent plus an action on the new document. The third refill produces suggestions; search input/submit are absent from the next33-element list, while old id25 now labels `film del 1987 diretto da Sergio Nasca`. Thinking still calls25 a field and32 a search button although32 is a portrait. The focused-field helper says the real search input contains the query, but does not bind that field to a current Mirage id. |

For the focused-field helper, all six original Italian replies report
`(no text field is focused)`. Trained/1 reports an input of type search, placeholder
`Cerca in Wikipedia`, containing `Gabriele D'Annunzio`; trained/2–6 report no text field.
No Italian reply gets the no-change note: scrolling, selection and navigation change
pixels despite failing to advance the goal. Thus pixel change is not a success signal.
A field losing focus after navigation also does not prove that an earlier fill failed;
the intermediate screenshots are needed to distinguish those cases.

The initial-selection hypotheses need counterbalanced **list order**, **label/role
presentation**, and **free-URL prompt** ablations on identical saved observations before
causal conclusions. None was run here and no such change was deployed.

## Top five scaffolding proposals — review only

Ranked by **observed failure decisions an intervention could handle**, not by a promised
number of rescued tasks. Counts overlap and are not additive. “Handle” can mean stopping
an unavailable task accurately or refusing redundant/invalid actions; it does not imply
completing the goal. The parser and navigation defects have stronger direct evidence
than any claim about prompt wording or observation ordering. All proposals are for
free-URL mode; **MiniWoB training/eval must remain unchanged**.

| Rank | Concrete proposal | Observed coverage | Evidence / practical limit |
|---|---|---|---|
| 1 | Detect an error/block page before initial action and after navigation; report `blocked` and stop instead of acting on support prose. | **17 blocked decision states; 16 further decisions avoidable**: all12 HTML-DDG decisions begin on the error page, plus standard-DDG trained decisions3–6 follow its first418 encounter. | [duckduckgo-html/original/1](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#original-step-01), [duckduckgo-html/trained/2](../runs/demo/playback/20261124T084345Z_03_duckduckgo-html/index.html#trained-step-02), [duckduckgo/trained/2](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-02). This saves wasted turns and distinguishes environment failure; it does not bypass a block or make search succeed. HTML endpoint's underlying cause is unverified; standard endpoint explicitly uses a418 error path. |
| 2 | Enforce the existing no-change feedback: do not repeat a previously ineffective nonterminal action against the same pixels; return an actionable error/replan. Exclude perception-only zoom. | **15 decisions** repeat a prior ineffective action on the same unannotated frame. This is a conservative cross-decision count, excluding repetitions within one reply. | Original example/2–6 ([example/original/2](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-02), [example/original/6](../runs/demo/playback/20261124T085504Z_05_example/index.html#original-step-06)); trained HN/2–3 ([hackernews/trained/2](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-02)); repeated HTML-DDG prose actions. Match uses frame PNG hash plus action kind/resolved point and typed text (or exact unresolved action). This prevents repetition; it does not identify the correct alternative. |
| 3 | Validate the complete reply before executing a prefix; keep terminal `done()` separate from the browser-action budget, and expose overflow/incomplete tails explicitly. | **12 decisions**:9 raw-action overflows plus4 incomplete action tails, with1 overlap. Includes **3 cap-dropped terminal calls** and **1 clearly lost successful trajectory**. | [wikipedia-it/trained/1](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-01), [wikipedia-en/trained/1](../runs/demo/playback/20261124T083630Z_02_wikipedia-en/index.html#trained-step-01), [duckduckgo/trained/2](../runs/demo/playback/20261124T084836Z_04_duckduckgo/index.html#trained-step-02), [hackernews/trained/4](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-04). Do not simply raise the cap: English trained/1 has eight completed calls plus an incomplete ninth. Some capped actions are harmful repetition. Italian trained/1 is the strongest direct evidence that silently losing `done()` changed termination. |
| 4 | Version/de-emphasize numeric ids in history and require current-observation grounding for every id-based action. Preserve coordinate fallback when the target has no usable current id. | **12 primary stale-id decisions**, a conservative manual count; additional stale behavior on blocked pages is not included. | [wikipedia-it/trained/2](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-02); English original/5–6; standard-DDG original/3–6; example trained/4. Existing labelled history and the renumbering warning are insufficient. [example/trained/5](../runs/demo/playback/20261124T085504Z_05_example/index.html#trained-step-05) succeeds through coordinates despite hallucinating old id14, so banning all fallback actions would remove a real recovery. |
| 5 | After a URL change, abort the remaining **browser-mutating** actions in that reply and re-perceive; retain terminal intent rather than replaying old coordinates on the new document. | **11 decisions** execute a further browser-mutating action after an earlier URL change. Includes fragment changes; excludes `done()`/zoom. | [wikipedia-it/trained/1](../runs/demo/playback/20261124T082450Z_01_wikipedia-it/index.html#trained-step-01); English trained/2,5; [hackernews/original/1](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#original-step-01). In HN original/1, filling a story link navigates to micjm.com, then old HN click30 runs on that article and navigates to OpenAI. This prevents acting on stale page context, not the initial wrong navigation. |

Coverage lists and aggregate counts are in
[analysis.json](../runs/demo/playback/analysis.json). These are diagnostic counts from
saved playbacks, not results of applying the proposals.

## Observation limits and validation

The 35%-of-image giant-box cutoff does not remove every misleading wrapper. HN's unnamed
`<text>`29 covers about33% of the image and remains model-visible ([hackernews/trained/1](../runs/demo/playback/20261124T090034Z_06_hackernews/index.html#trained-step-01)); the model
mistakes its type placeholder for literal text, despite `click_text` reporting that the
actual label is empty. Standard DDG's input `Search privately` and its submit are both
initially typed as `text/button`. Example.com's real link is OCR `Leam more`, while a
book icon is `L (text/button)`. These are concrete perception/presentation defects, but
this bench did not measure how relabelling or filtering them would affect success.

No run crashed: episodes ended at the six-decision cap or the documented site-containment
guard. Three episodes were containment-stopped: English trained, HN original and HN
trained. The guard is evaluation-only, limits further off-task interaction, and means
those results are not unconstrained six-decision rollouts. All65 decisions are manually
tagged; mechanical parser/URL diagnostics are separate. Per-run `index.html` files embed
all screenshots and exact request text, so they can be opened without a server.

Validation: **52 tests pass, one existing torch-dependent module is skipped** in the env
image. Added tests cover exact completion prompts and policy reuse, translucent overlays,
success/error-page checks, the decision cap and helper history, self-contained/escaped
HTML, raw/parsed/attempted counts, dropped terminal calls and post-navigation diagnostics.
No production prompt, parser, training/eval environment, model backend, or running app
was changed or restarted. Existing `server.py` gains optional recorder hooks and a
harness-only decision-limit override; with neither supplied, its behavior is unchanged.
