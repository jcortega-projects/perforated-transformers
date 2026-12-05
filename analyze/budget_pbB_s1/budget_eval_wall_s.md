## Equal-budget comparison (wall_s); validation-selected checkpoints

Run totals (wall_s): pbB_r8_conv_s1 3273, ctrl_pbB_r8_conv_s1 1760, lora_r15_conv_s1 1761

| budget | run | selected | val (selection) | test | BLEU |
|---|---|---|---|---|---|
| 440 | pbB_r8_conv_s1 | r0080.pt | 1.2829 | 1.3144 | 60.98 |
| 440 | ctrl_pbB_r8_conv_s1 | r0095.pt | 1.2770 | 1.3013 | 59.80 |
| 440 | lora_r15_conv_s1 | r0095.pt | 1.2311 | 1.2579 | 63.05 |
| 880 | pbB_r8_conv_s1 | r0160.pt | 1.2459 | 1.2733 | 62.28 |
| 880 | ctrl_pbB_r8_conv_s1 | r0189.pt | 1.2379 | 1.2673 | 62.46 |
| 880 | lora_r15_conv_s1 | r0189.pt | 1.1935 | 1.2188 | 63.28 |
| 1320 | pbB_r8_conv_s1 | r0160.pt | 1.2459 | 1.2733 | 62.28 |
| 1320 | ctrl_pbB_r8_conv_s1 | r0279.pt | 1.2086 | 1.2369 | 62.01 |
| 1320 | lora_r15_conv_s1 | r0279.pt | 1.1713 | 1.1938 | 64.73 |
| 1760 | pbB_r8_conv_s1 | r0160.pt | 1.2459 | 1.2733 | 62.28 |
| 1760 | ctrl_pbB_r8_conv_s1 | r0375.pt | 1.1897 | 1.2140 | 63.22 |
| 1760 | lora_r15_conv_s1 | r0375.pt | 1.1553 | 1.1723 | 63.79 |
