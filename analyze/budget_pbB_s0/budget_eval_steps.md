## Equal-budget comparison (steps); validation-selected checkpoints

Run totals (steps): pbB_r8_conv_s0 29500, ctrl_pbB_r8_conv_s0 29500, lora_r15_conv_s0 29500

| budget | run | selected | val (selection) | test | BLEU |
|---|---|---|---|---|---|
| 7375 | pbB_r8_conv_s0 | r0073.pt | 1.2895 | 1.3237 | 61.41 |
| 7375 | ctrl_pbB_r8_conv_s0 | r0073.pt | 1.2895 | 1.3237 | 61.41 |
| 7375 | lora_r15_conv_s0 | r0072.pt | 1.2374 | 1.2702 | 62.43 |
| 14750 | pbB_r8_conv_s0 | r0103.pt | 1.2694 | 1.2988 | 61.34 |
| 14750 | ctrl_pbB_r8_conv_s0 | r0142.pt | 1.2453 | 1.2757 | 62.30 |
| 14750 | lora_r15_conv_s0 | r0142.pt | 1.2042 | 1.2291 | 62.56 |
| 22125 | pbB_r8_conv_s0 | r0103.pt | 1.2694 | 1.2988 | 61.34 |
| 22125 | ctrl_pbB_r8_conv_s0 | r0214.pt | 1.2184 | 1.2499 | 61.95 |
| 22125 | lora_r15_conv_s0 | r0214.pt | 1.1818 | 1.2060 | 63.36 |
| 29500 | pbB_r8_conv_s0 | r0285.pt | 1.2294 | 1.2582 | 62.27 |
| 29500 | ctrl_pbB_r8_conv_s0 | r0285.pt | 1.1961 | 1.2218 | 62.35 |
| 29500 | lora_r15_conv_s0 | r0285.pt | 1.1650 | 1.1826 | 64.28 |
