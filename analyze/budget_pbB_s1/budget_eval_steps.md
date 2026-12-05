## Equal-budget comparison (steps); validation-selected checkpoints

Run totals (steps): pbB_r8_conv_s1 38500, ctrl_pbB_r8_conv_s1 38500, lora_r15_conv_s1 38500

| budget | run | selected | val (selection) | test | BLEU |
|---|---|---|---|---|---|
| 9625 | pbB_r8_conv_s1 | r0095.pt | 1.2770 | 1.3013 | 59.80 |
| 9625 | ctrl_pbB_r8_conv_s1 | r0095.pt | 1.2770 | 1.3013 | 59.80 |
| 9625 | lora_r15_conv_s1 | r0095.pt | 1.2311 | 1.2579 | 63.05 |
| 19250 | pbB_r8_conv_s1 | r0160.pt | 1.2459 | 1.2733 | 62.28 |
| 19250 | ctrl_pbB_r8_conv_s1 | r0189.pt | 1.2379 | 1.2673 | 62.46 |
| 19250 | lora_r15_conv_s1 | r0189.pt | 1.1935 | 1.2188 | 63.28 |
| 28875 | pbB_r8_conv_s1 | r0160.pt | 1.2459 | 1.2733 | 62.28 |
| 28875 | ctrl_pbB_r8_conv_s1 | r0279.pt | 1.2086 | 1.2369 | 62.01 |
| 28875 | lora_r15_conv_s1 | r0279.pt | 1.1713 | 1.1938 | 64.73 |
| 38500 | pbB_r8_conv_s1 | r0375.pt | 1.2213 | 1.2487 | 64.48 |
| 38500 | ctrl_pbB_r8_conv_s1 | r0375.pt | 1.1897 | 1.2140 | 63.22 |
| 38500 | lora_r15_conv_s1 | r0375.pt | 1.1553 | 1.1723 | 63.79 |
