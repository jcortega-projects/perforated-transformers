## Equal-budget comparison (steps); validation-selected checkpoints

Run totals (steps): pbA_r8_conv_s2 18000, ctrl_pbA_r8_conv_s2 18000, lora_r10_conv_s2 18000, nlora_A_conv_s2 18000

| budget | run | selected | val (selection) | test | BLEU |
|---|---|---|---|---|---|
| 4500 | pbA_r8_conv_s2 | r0044.pt | 1.3293 | 1.3528 | 60.72 |
| 4500 | ctrl_pbA_r8_conv_s2 | r0044.pt | 1.3293 | 1.3528 | 60.72 |
| 4500 | lora_r10_conv_s2 | r0044.pt | 1.3220 | 1.3444 | 60.34 |
| 4500 | nlora_A_conv_s2 | r0044.pt | 1.3291 | 1.3525 | 60.67 |
| 9000 | pbA_r8_conv_s2 | r0080.pt | 1.3065 | 1.3354 | 61.56 |
| 9000 | ctrl_pbA_r8_conv_s2 | r0080.pt | 1.3065 | 1.3354 | 61.56 |
| 9000 | lora_r10_conv_s2 | r0077.pt | 1.2974 | 1.3227 | 60.09 |
| 9000 | nlora_A_conv_s2 | r0080.pt | 1.3061 | 1.3351 | 61.48 |
| 13500 | pbA_r8_conv_s2 | r0080.pt | 1.3065 | 1.3354 | 61.56 |
| 13500 | ctrl_pbA_r8_conv_s2 | r0135.pt | 1.2720 | 1.2996 | 60.28 |
| 13500 | lora_r10_conv_s2 | r0135.pt | 1.2616 | 1.2882 | 60.45 |
| 13500 | nlora_A_conv_s2 | r0135.pt | 1.2715 | 1.2993 | 60.16 |
| 18000 | pbA_r8_conv_s2 | r0170.pt | 1.2710 | 1.2977 | 62.65 |
| 18000 | ctrl_pbA_r8_conv_s2 | r0170.pt | 1.2423 | 1.2688 | 62.84 |
| 18000 | lora_r10_conv_s2 | r0176.pt | 1.2339 | 1.2633 | 62.22 |
| 18000 | nlora_A_conv_s2 | r0170.pt | 1.2466 | 1.2730 | 62.82 |
