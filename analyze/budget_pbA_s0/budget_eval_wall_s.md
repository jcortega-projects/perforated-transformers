## Equal-budget comparison (wall_s); validation-selected checkpoints

Run totals (wall_s): pbA_r8_conv_s0 1870, ctrl_pbA_r8_conv_s0 1368, lora_r10_conv_s0 1363, nlora_A_conv_s0 1383

| budget | run | selected | val (selection) | test | BLEU |
|---|---|---|---|---|---|
| 341 | pbA_r8_conv_s0 | r0058.pt | 1.2954 | 1.3254 | 61.22 |
| 341 | ctrl_pbA_r8_conv_s0 | r0073.pt | 1.2895 | 1.3237 | 61.41 |
| 341 | lora_r10_conv_s0 | r0073.pt | 1.2778 | 1.3136 | 61.08 |
| 341 | nlora_A_conv_s0 | r0072.pt | 1.2789 | 1.3110 | 60.92 |
| 681 | pbA_r8_conv_s0 | r0103.pt | 1.2694 | 1.2988 | 61.34 |
| 681 | ctrl_pbA_r8_conv_s0 | r0142.pt | 1.2453 | 1.2757 | 62.30 |
| 681 | lora_r10_conv_s0 | r0142.pt | 1.2371 | 1.2685 | 62.62 |
| 681 | nlora_A_conv_s0 | r0142.pt | 1.2362 | 1.2673 | 62.20 |
| 1022 | pbA_r8_conv_s0 | r0103.pt | 1.2694 | 1.2988 | 61.34 |
| 1022 | ctrl_pbA_r8_conv_s0 | r0214.pt | 1.2118 | 1.2422 | 62.27 |
| 1022 | lora_r10_conv_s0 | r0214.pt | 1.2044 | 1.2345 | 63.47 |
| 1022 | nlora_A_conv_s0 | r0214.pt | 1.2060 | 1.2355 | 62.08 |
| 1363 | pbA_r8_conv_s0 | r0214.pt | 1.2366 | 1.2685 | 62.44 |
| 1363 | ctrl_pbA_r8_conv_s0 | r0285.pt | 1.1947 | 1.2197 | 62.21 |
| 1363 | lora_r10_conv_s0 | r0285.pt | 1.1878 | 1.2105 | 63.57 |
| 1363 | nlora_A_conv_s0 | r0285.pt | 1.1897 | 1.2145 | 62.83 |
