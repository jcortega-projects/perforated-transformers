## Equal-budget comparison (wall_s); validation-selected checkpoints

Run totals (wall_s): pbA_r8_conv_s1 1597, ctrl_pbA_r8_conv_s1 1292, lora_r10_conv_s1 1292, nlora_A_conv_s1 1321

| budget | run | selected | val (selection) | test | BLEU |
|---|---|---|---|---|---|
| 323 | pbA_r8_conv_s1 | r0063.pt | 1.2957 | 1.3238 | 60.81 |
| 323 | ctrl_pbA_r8_conv_s1 | r0070.pt | 1.2875 | 1.3158 | 60.96 |
| 323 | lora_r10_conv_s1 | r0070.pt | 1.2610 | 1.2908 | 61.33 |
| 323 | nlora_A_conv_s1 | r0070.pt | 1.2874 | 1.3157 | 60.99 |
| 646 | pbA_r8_conv_s1 | r0130.pt | 1.2616 | 1.2855 | 61.78 |
| 646 | ctrl_pbA_r8_conv_s1 | r0143.pt | 1.2542 | 1.2830 | 62.29 |
| 646 | lora_r10_conv_s1 | r0143.pt | 1.2254 | 1.2569 | 63.28 |
| 646 | nlora_A_conv_s1 | r0140.pt | 1.2580 | 1.2834 | 63.19 |
| 969 | pbA_r8_conv_s1 | r0160.pt | 1.2459 | 1.2733 | 62.28 |
| 969 | ctrl_pbA_r8_conv_s1 | r0216.pt | 1.2285 | 1.2534 | 61.95 |
| 969 | lora_r10_conv_s1 | r0205.pt | 1.2046 | 1.2322 | 62.64 |
| 969 | nlora_A_conv_s1 | r0205.pt | 1.2303 | 1.2562 | 62.55 |
| 1292 | pbA_r8_conv_s1 | r0160.pt | 1.2459 | 1.2733 | 62.28 |
| 1292 | ctrl_pbA_r8_conv_s1 | r0279.pt | 1.2064 | 1.2346 | 61.60 |
| 1292 | lora_r10_conv_s1 | r0279.pt | 1.1883 | 1.2148 | 62.38 |
| 1292 | nlora_A_conv_s1 | r0279.pt | 1.2058 | 1.2342 | 61.65 |
