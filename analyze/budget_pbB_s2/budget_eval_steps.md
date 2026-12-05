## Equal-budget comparison (steps); validation-selected checkpoints

Run totals (steps): pbB_r8_conv_s2 26300, ctrl_pbB_r8_conv_s2 26300, lora_r15_conv_s2 26300

| budget | run | selected | val (selection) | test | BLEU |
|---|---|---|---|---|---|
| 6575 | pbB_r8_conv_s2 | r0064.pt | 1.3188 | 1.3400 | 60.35 |
| 6575 | ctrl_pbB_r8_conv_s2 | r0064.pt | 1.3188 | 1.3400 | 60.35 |
| 6575 | lora_r15_conv_s2 | r0062.pt | 1.2882 | 1.3110 | 62.68 |
| 13150 | pbB_r8_conv_s2 | r0080.pt | 1.3065 | 1.3354 | 61.56 |
| 13150 | ctrl_pbB_r8_conv_s2 | r0124.pt | 1.2734 | 1.2990 | 61.50 |
| 13150 | lora_r15_conv_s2 | r0124.pt | 1.2371 | 1.2593 | 62.41 |
| 19725 | pbB_r8_conv_s2 | r0194.pt | 1.2723 | 1.2987 | 61.30 |
| 19725 | ctrl_pbB_r8_conv_s2 | r0194.pt | 1.2424 | 1.2699 | 60.71 |
| 19725 | lora_r15_conv_s2 | r0194.pt | 1.2004 | 1.2248 | 63.79 |
| 26300 | pbB_r8_conv_s2 | r0253.pt | 1.2450 | 1.2703 | 62.51 |
| 26300 | ctrl_pbB_r8_conv_s2 | r0253.pt | 1.2210 | 1.2466 | 61.62 |
| 26300 | lora_r15_conv_s2 | r0257.pt | 1.1826 | 1.2029 | 63.15 |
