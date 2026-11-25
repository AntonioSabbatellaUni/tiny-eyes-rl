# Curriculum screen -> sampling manifest: v2pilot1

Target mix: miniwob 50%, webshop 35%, webarena 15%. Achieved: miniwob 59%, webshop 41%.
Reallocated away from: webarena 15%.

| env | task | rollouts | success | all-success | all-fail | mixed | status | weight | reason |
|---|---|---|---|---|---|---|---|---|---|
| miniwob | click-color | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | click-widget | 16 | 0.94 | 1 | 0 | 1 | train | 0.0840 | 1 mixed group(s) |
| miniwob | enter-text | 0 | - | 0 | 0 | 0 | unscreened | 0.0000 | no screening rollouts yet |
| miniwob | enter-text-2 | 16 | 0.25 | 0 | 0 | 2 | train | 0.0840 | 2 mixed group(s) |
| miniwob | enter-text-dynamic | 16 | 0.50 | 0 | 0 | 2 | train | 0.0840 | 2 mixed group(s) |
| miniwob | guess-number | 16 | 0.19 | 0 | 1 | 1 | train | 0.0840 | 1 mixed group(s) |
| miniwob | login-user | 0 | - | 0 | 0 | 0 | unscreened | 0.0000 | no screening rollouts yet |
| miniwob | login-user-popup | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | multi-layouts | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | number-checkboxes | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | phone-book | 16 | 0.81 | 1 | 0 | 1 | train | 0.0840 | 1 mixed group(s) |
| miniwob | read-table | 16 | 0.62 | 0 | 0 | 2 | train | 0.0840 | 2 mixed group(s) |
| miniwob | simple-algebra | 16 | 0.06 | 0 | 1 | 1 | train | 0.0840 | 1 mixed group(s) |
| miniwob | simple-arithmetic | 0 | - | 0 | 0 | 0 | unscreened | 0.0000 | no screening rollouts yet |
| miniwob | social-media | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | social-media-all | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| miniwob | social-media-some | 16 | 0.00 | 0 | 2 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal1085 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal1203 | 4 | 0.25 | 0 | 0 | 1 | train | 0.1029 | 1 mixed group(s) |
| webshop | webshop/goal1212 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal1220 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal1225 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal1235 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal1245 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal1253 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal1322 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal1417 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal163 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal185 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal237 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal264 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal280 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal294 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal297 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal303 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal31 | 4 | 0.25 | 0 | 0 | 1 | train | 0.1029 | 1 mixed group(s) |
| webshop | webshop/goal370 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal378 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal382 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal395 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal500 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal526 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal54 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal540 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal63 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal630 | 4 | 0.25 | 0 | 0 | 1 | train | 0.1029 | 1 mixed group(s) |
| webshop | webshop/goal656 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal657 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal660 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal662 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal75 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal770 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal780 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal782 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal8 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
| webshop | webshop/goal847 | 4 | 0.25 | 0 | 0 | 1 | train | 0.1029 | 1 mixed group(s) |
| webshop | webshop/goal955 | 4 | 0.00 | 0 | 1 | 0 | dropped_no_variance | 0.0000 | no mixed group (all_fail) |
