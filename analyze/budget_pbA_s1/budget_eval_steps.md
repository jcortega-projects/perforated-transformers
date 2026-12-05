## Equal-budget comparison (steps); validation-selected checkpoints

Run totals (steps): pbA_r8_conv_s1 28900, ctrl_pbA_r8_conv_s1 28900, lora_r10_conv_s1 28900, nlora_A_conv_s1 28900

| budget | run | selected | val (selection) | test | BLEU |
|---|---|---|---|---|---|
| 7225 | pbA_r8_conv_s1 | r0070.pt | 1.2875 | 1.3158 | 60.96 |
| 7225 | ctrl_pbA_r8_conv_s1 | r0070.pt | 1.2875 | 1.3158 | 60.96 |
| 7225 | lora_r10_conv_s1 | r0070.pt | 1.2610 | 1.2908 | 61.33 |
| 7225 | nlora_A_conv_s1 | r0070.pt | 1.2874 | 1.3157 | 60.99 |
| 14450 | pbA_r8_conv_s1 | r0143.pt | 1.2542 | 1.2830 | 62.29 |
| 14450 | ctrl_pbA_r8_conv_s1 | r0143.pt | 1.2542 | 1.2830 | 62.29 |
| 14450 | lora_r10_conv_s1 | r0143.pt | 1.2254 | 1.2569 | 63.28 |
| 14450 | nlora_A_conv_s1 | r0143.pt | 1.2538 | 1.2828 | 62.29 |
| 21675 | pbA_r8_conv_s1 | r0160.pt | 1.2459 | 1.2733 | 62.28 |
| 21675 | ctrl_pbA_r8_conv_s1 | r0216.pt | 1.2285 | 1.2534 | 61.95 |
| 21675 | lora_r10_conv_s1 | r0205.pt | 1.2046 | 1.2322 | 62.64 |
| 21675 | nlora_A_conv_s1 | r0216.pt | 1.2279 | 1.2529 | 61.89 |
| 28900 | pbA_r8_conv_s1 | r0279.pt | 1.2272 | 1.2569 | 62.66 |
| 28900 | ctrl_pbA_r8_conv_s1 | r0279.pt | 1.2064 | 1.2346 | 61.60 |
| 28900 | lora_r10_conv_s1 | r0279.pt | 1.1883 | 1.2148 | 62.38 |
| 28900 | nlora_A_conv_s1 | r0279.pt | 1.2058 | 1.2342 | 61.65 |
