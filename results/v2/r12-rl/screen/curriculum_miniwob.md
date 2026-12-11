# Curriculum screen -> sampling manifest: r12-rl

MiniWoB part only, screened with r12sft@step32 (seeds 42, 43 x 8, full obs history). The committed manifest
`manifests/v2_curriculum_r12-rl.json` halves these MiniWoB weights and adds the 48 WebShop entries of
`v2_curriculum_r11-more-miniwob.json` (mix 50/50).

Target mix: miniwob 50%, webshop 35%, webarena 15%. Achieved: miniwob 100%.
Max success: 0.9 (tasks at or above are dropped_easy).
Reallocated away from: webshop 35%, webarena 15%.

| env | task | rollouts | success | all-success | all-fail | mixed | status | weight | reason |
|---|---|---|---|---|---|---|---|---|---|
| miniwob | book-flight | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | book-flight-nodelay | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | buy-ticket | 16 | 0.81 | 0 | 0 | 2 | train | 0.0387 | 2 mixed group(s) |
| miniwob | click-collapsible-2 | 16 | 0.62 | 0 | 0 | 2 | train | 0.0595 | 2 mixed group(s) |
| miniwob | click-collapsible-2-nodelay | 16 | 0.81 | 0 | 0 | 2 | train | 0.0387 | 2 mixed group(s) |
| miniwob | click-collapsible-nodelay | 16 | 0.94 | 1 | 0 | 1 | dropped_easy | 0.0000 | success >= 0.9 |
| miniwob | click-menu | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | click-option | 16 | 0.88 | 0 | 0 | 2 | train | 0.0278 | 2 mixed group(s) |
| miniwob | click-test-2 | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | click-test-transfer | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | click-widget | 16 | 0.94 | 1 | 0 | 1 | dropped_easy | 0.0000 | success >= 0.9 |
| miniwob | copy-paste | 16 | 0.31 | 0 | 0 | 2 | train | 0.0545 | 2 mixed group(s) |
| miniwob | copy-paste-2 | 16 | 0.31 | 0 | 0 | 2 | train | 0.0545 | 2 mixed group(s) |
| miniwob | daily-calendar | 16 | 0.06 | 0 | 1 | 1 | train | 0.0149 | 1 mixed group(s) |
| miniwob | enter-date | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | enter-password | 16 | 0.75 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | enter-text | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | enter-text-2 | 16 | 0.75 | 1 | 0 | 1 | train | 0.0476 | 1 mixed group(s) |
| miniwob | enter-text-dynamic | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | enter-time | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | find-greatest | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | find-word | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | focus-text-2 | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | form-sequence-2 | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | form-sequence-3 | 16 | 0.56 | 0 | 0 | 2 | train | 0.0624 | 2 mixed group(s) |
| miniwob | generate-number | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | grid-coordinate | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | guess-number | 16 | 0.50 | 0 | 0 | 2 | train | 0.0634 | 2 mixed group(s) |
| miniwob | hot-cold | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | login-user | 16 | 0.81 | 0 | 0 | 2 | train | 0.0387 | 2 mixed group(s) |
| miniwob | login-user-popup | 16 | 0.75 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | multi-layouts | 16 | 0.56 | 1 | 0 | 1 | train | 0.0624 | 1 mixed group(s) |
| miniwob | multi-orderings | 16 | 0.88 | 1 | 0 | 1 | train | 0.0278 | 1 mixed group(s) |
| miniwob | number-checkboxes | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | phone-book | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | read-table | 16 | 0.94 | 1 | 0 | 1 | dropped_easy | 0.0000 | success >= 0.9 |
| miniwob | read-table-2 | 16 | 0.44 | 0 | 0 | 2 | train | 0.0624 | 2 mixed group(s) |
| miniwob | simple-algebra | 16 | 0.75 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | simple-arithmetic | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | social-media | 16 | 0.25 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | social-media-some | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | stock-market | 16 | 0.69 | 0 | 0 | 2 | train | 0.0545 | 2 mixed group(s) |
| miniwob | terminal | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | text-editor | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | tic-tac-toe | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | use-autocomplete | 16 | 0.69 | 0 | 0 | 2 | train | 0.0545 | 2 mixed group(s) |
| miniwob | use-spinner | 16 | 0.25 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
