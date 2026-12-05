## Equal-budget comparison (steps); validation-selected checkpoints

Run totals (steps): pbA_r8_conv_s0 29500, ctrl_pbA_r8_conv_s0 29500, lora_r10_conv_s0 29500, nlora_A_conv_s0 29500

| budget | run | selected | val (selection) | test | BLEU |
|---|---|---|---|---|---|
| 7375 | pbA_r8_conv_s0 | r0073.pt | 1.2895 | 1.3237 | 61.41 |
| 7375 | ctrl_pbA_r8_conv_s0 | r0073.pt | 1.2895 | 1.3237 | 61.41 |
| 7375 | lora_r10_conv_s0 | r0073.pt | 1.2778 | 1.3136 | 61.08 |
| 7375 | nlora_A_conv_s0 | r0073.pt | 1.2784 | 1.3136 | 61.23 |
| 14750 | pbA_r8_conv_s0 | r0103.pt | 1.2694 | 1.2988 | 61.34 |
| 14750 | ctrl_pbA_r8_conv_s0 | r0142.pt | 1.2453 | 1.2757 | 62.30 |
| 14750 | lora_r10_conv_s0 | r0142.pt | 1.2371 | 1.2685 | 62.62 |
| 14750 | nlora_A_conv_s0 | r0142.pt | 1.2362 | 1.2673 | 62.20 |
| 22125 | pbA_r8_conv_s0 | r0214.pt | 1.2366 | 1.2685 | 62.44 |
| 22125 | ctrl_pbA_r8_conv_s0 | r0214.pt | 1.2118 | 1.2422 | 62.27 |
| 22125 | lora_r10_conv_s0 | r0214.pt | 1.2044 | 1.2345 | 63.47 |
| 22125 | nlora_A_conv_s0 | r0214.pt | 1.2060 | 1.2355 | 62.08 |
| 29500 | pbA_r8_conv_s0 | r0285.pt | 1.2118 | 1.2392 | 62.39 |
| 29500 | ctrl_pbA_r8_conv_s0 | r0285.pt | 1.1947 | 1.2197 | 62.21 |
| 29500 | lora_r10_conv_s0 | r0285.pt | 1.1878 | 1.2105 | 63.57 |
| 29500 | nlora_A_conv_s0 | r0285.pt | 1.1897 | 1.2145 | 62.83 |
