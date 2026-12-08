> Intermediate MiniWoB-only screen report (uniform weights, 100% MiniWoB). The final r11 curriculum is manifests/v2_curriculum_r11-more-miniwob.json: MiniWoB weights by learnability p(1-p), 50/50 with WebShop.

# Curriculum screen -> sampling manifest: r11-more-miniwob

Target mix: miniwob 50%, webshop 50%. Achieved: miniwob 100%.
Max success: 0.9 (tasks at or above are dropped_easy).
Reallocated away from: webshop 50%.

| env | task | rollouts | success | all-success | all-fail | mixed | status | weight | reason |
|---|---|---|---|---|---|---|---|---|---|
| miniwob | book-flight | 15 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | book-flight-nodelay | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | buy-ticket | 16 | 0.94 | 1 | 0 | 1 | dropped_easy | 0.0000 | success >= 0.9 |
| miniwob | click-collapsible-2 | 16 | 0.38 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | click-collapsible-2-nodelay | 16 | 0.38 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | click-collapsible-nodelay | 16 | 0.69 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | click-option | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | click-test-2 | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | click-test-transfer | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | click-widget | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | copy-paste | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | copy-paste-2 | 15 | 0.07 | 0 | 1 | 1 | train | 0.0476 | 1 mixed group(s) |
| miniwob | daily-calendar | 16 | 0.06 | 0 | 1 | 1 | train | 0.0476 | 1 mixed group(s) |
| miniwob | enter-date | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | enter-password | 16 | 0.88 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | enter-text | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | enter-text-2 | 16 | 0.75 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | enter-text-dynamic | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | enter-time | 15 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | find-greatest | 16 | 0.75 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | find-word | 16 | 0.75 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | focus-text-2 | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | form-sequence-2 | 16 | 0.06 | 0 | 1 | 1 | train | 0.0476 | 1 mixed group(s) |
| miniwob | form-sequence-3 | 16 | 0.12 | 0 | 1 | 1 | train | 0.0476 | 1 mixed group(s) |
| miniwob | generate-number | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | grid-coordinate | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | guess-number | 16 | 0.38 | 0 | 1 | 1 | train | 0.0476 | 1 mixed group(s) |
| miniwob | hot-cold | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | login-user | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | login-user-popup | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | multi-layouts | 16 | 0.50 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | multi-orderings | 15 | 0.67 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | number-checkboxes | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | phone-book | 16 | 0.94 | 1 | 0 | 1 | dropped_easy | 0.0000 | success >= 0.9 |
| miniwob | read-table | 16 | 0.75 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | read-table-2 | 16 | 0.56 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | simple-algebra | 16 | 0.81 | 1 | 0 | 1 | train | 0.0476 | 1 mixed group(s) |
| miniwob | simple-arithmetic | 16 | 1.00 | 2 | 0 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_success) |
| miniwob | social-media | 16 | 0.38 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | social-media-some | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | stock-market | 15 | 0.33 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
| miniwob | terminal | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | text-editor | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | tic-tac-toe | 16 | 0.12 | 0 | 1 | 1 | train | 0.0476 | 1 mixed group(s) |
| miniwob | use-spinner | 16 | 0.69 | 0 | 0 | 2 | train | 0.0476 | 2 mixed group(s) |
