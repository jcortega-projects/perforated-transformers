## Equal-budget comparison (wall_s); validation-selected checkpoints

Run totals (wall_s): pbA_r8_conv_s2 1102, ctrl_pbA_r8_conv_s2 822, lora_r10_conv_s2 920, nlora_A_conv_s2 936

| budget | run | selected | val (selection) | test | BLEU |
|---|---|---|---|---|---|
| 205 | pbA_r8_conv_s2 | r0037.pt | 1.3415 | 1.3644 | 59.95 |
| 205 | ctrl_pbA_r8_conv_s2 | r0044.pt | 1.3293 | 1.3528 | 60.72 |
| 205 | lora_r10_conv_s2 | r0040.pt | 1.3329 | 1.3546 | 60.85 |
| 205 | nlora_A_conv_s2 | r0037.pt | 1.3412 | 1.3641 | 59.79 |
| 411 | pbA_r8_conv_s2 | r0077.pt | 1.3075 | 1.3330 | 60.03 |
| 411 | ctrl_pbA_r8_conv_s2 | r0080.pt | 1.3065 | 1.3354 | 61.56 |
| 411 | lora_r10_conv_s2 | r0077.pt | 1.2974 | 1.3227 | 60.09 |
| 411 | nlora_A_conv_s2 | r0074.pt | 1.3074 | 1.3332 | 60.83 |
| 616 | pbA_r8_conv_s2 | r0080.pt | 1.3065 | 1.3354 | 61.56 |
| 616 | ctrl_pbA_r8_conv_s2 | r0124.pt | 1.2734 | 1.2990 | 61.50 |
| 616 | lora_r10_conv_s2 | r0118.pt | 1.2693 | 1.2971 | 62.54 |
| 616 | nlora_A_conv_s2 | r0116.pt | 1.2814 | 1.3094 | 61.04 |
| 822 | pbA_r8_conv_s2 | r0080.pt | 1.3065 | 1.3354 | 61.56 |
| 822 | ctrl_pbA_r8_conv_s2 | r0170.pt | 1.2423 | 1.2688 | 62.84 |
| 822 | lora_r10_conv_s2 | r0154.pt | 1.2416 | 1.2667 | 62.19 |
| 822 | nlora_A_conv_s2 | r0154.pt | 1.2534 | 1.2810 | 61.44 |
