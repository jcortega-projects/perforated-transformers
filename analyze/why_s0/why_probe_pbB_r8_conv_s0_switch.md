## E0: trained dendrites (pbB_r8_conv_s0)

Rebuild check: val 1.2294 vs recorded 1.2294

Dendrite on A: input x (768), weights Ad, output weights vA.  Dendrite on B: input h = A x (8), weights Bd, output weights vB (columns keep the A names).

| layer | side | Ad/Bd |w| mean | A/B |w| mean | vA/vB |w| mean | z std | frac |z|<1 | nonlinearity | dendrite/LoRA rms | varying part / LoRA rms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | B | 0.1289 | 0.0232 | 0.0060 | 0.388 | 0.971 | 0.0864 | 0.0598 | 0.00959 |
| 1 | B | 0.1629 | 0.0175 | 0.0039 | 0.711 | 0.657 | 0.1210 | 0.0332 | 0.00463 |
| 2 | B | 0.1739 | 0.0156 | 0.0036 | 1.237 | 0.176 | 0.2985 | 0.0209 | 0.00252 |
| 3 | B | 0.1434 | 0.0181 | 0.0039 | 0.837 | 0.583 | 0.1874 | 0.0253 | 0.00380 |
| 4 | B | 0.1523 | 0.0186 | 0.0041 | 1.182 | 0.421 | 0.3508 | 0.0219 | 0.00363 |
| 5 | B | 0.1519 | 0.0180 | 0.0038 | 1.483 | 0.304 | 0.4510 | 0.0181 | 0.00299 |
| 6 | B | 0.1840 | 0.0193 | 0.0040 | 1.933 | 0.194 | 0.7286 | 0.0175 | 0.00251 |
| 7 | B | 0.1542 | 0.0211 | 0.0040 | 1.902 | 0.225 | 0.7115 | 0.0135 | 0.00248 |
| 8 | B | 0.1815 | 0.0195 | 0.0038 | 2.355 | 0.122 | 0.9141 | 0.0127 | 0.00178 |
| 9 | B | 0.1667 | 0.0185 | 0.0043 | 2.755 | 0.087 | 1.0627 | 0.0121 | 0.00174 |
| 10 | B | 0.1513 | 0.0186 | 0.0039 | 2.428 | 0.098 | 0.9215 | 0.0103 | 0.00161 |
| 11 | B | 0.1444 | 0.0178 | 0.0037 | 2.687 | 0.052 | 1.0763 | 0.0085 | 0.00101 |

## E1: is the leftover error predictable from the layer input? (pbB_r8_conv_s0_switch_adapter.pt (round 113))

Rebuild check: val 1.2694 vs recorded 1.2694. Held-out R^2 (1 = perfect, 0 = no better than the mean).

| layer | target | max_abs_corr | mean_abs_corr | max_abs_corr_null_mean | max_abs_corr_null_max | linear | linear+sigmoid_s0.01 | linear+sigmoid_s0.1 | linear+sigmoid_s0.5 | dendrite_like | mlp | mlp_shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | 0.0471 | 0.0073 | 0.0198 | 0.0209 | -0.0002 | -0.0003 | -0.0006 | -0.0013 | -0.0002 | -0.0021 | -0.0065 |
| 0 | h->dY (PB on B, 2304 errors) | 0.1176 | 0.0116 | 0.0215 | 0.0230 | 0.0014 | 0.0014 | 0.0024 | 0.0048 | 0.0014 | 0.0036 | -0.0004 |
| 0 | x->dY (reference, 2304 errors) | 0.1986 | 0.0077 | 0.0271 | 0.0284 | 0.0028 | 0.0028 | 0.0028 | 0.0028 | 0.0028 | 0.0012 | -0.0031 |
| 5 | x->dA (PB on A, 8 errors) | 0.0792 | 0.0059 | 0.0207 | 0.0226 | 0.0006 | 0.0006 | 0.0005 | 0.0002 | 0.0006 | -0.0054 | -0.0087 |
| 5 | h->dY (PB on B, 2304 errors) | 0.0970 | 0.0110 | 0.0202 | 0.0208 | 0.0007 | 0.0007 | 0.0016 | 0.0018 | 0.0007 | 0.0016 | -0.0003 |
| 5 | x->dY (reference, 2304 errors) | 0.2203 | 0.0057 | 0.0261 | 0.0268 | -0.0022 | -0.0022 | -0.0025 | -0.0033 | -0.0022 | -0.0010 | -0.0032 |
| 11 | x->dA (PB on A, 8 errors) | 0.0656 | 0.0108 | 0.0198 | 0.0213 | 0.0165 | 0.0165 | 0.0174 | 0.0177 | 0.0165 | 0.0126 | -0.0064 |
| 11 | h->dY (PB on B, 2304 errors) | 0.1526 | 0.0145 | 0.0196 | 0.0207 | 0.0007 | 0.0007 | 0.0016 | 0.0029 | 0.0007 | 0.0019 | -0.0003 |
| 11 | x->dY (reference, 2304 errors) | 0.2599 | 0.0072 | 0.0261 | 0.0280 | 0.0023 | 0.0022 | 0.0025 | 0.0022 | 0.0023 | 0.0010 | -0.0031 |

### PB-inspired normalised-correlation probe (not PB's exact algorithm): held-out |corr(unit_j, error_j)|, mean over error columns (max 64), vs the same with the pairing shuffled

| layer | target | unit | test mean | null mean | test max | null max |
|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | linear | 0.0663 | 0.0071 | 0.0831 | 0.0080 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0617 | 0.0078 | 0.0693 | 0.0105 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0527 | 0.0074 | 0.0634 | 0.0098 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0629 | 0.0082 | 0.0693 | 0.0110 |
| 0 | h->dY (PB on B, 2304 errors) | linear | 0.0180 | 0.0068 | 0.0456 | 0.0076 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0278 | 0.0068 | 0.1256 | 0.0077 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0321 | 0.0068 | 0.1256 | 0.0075 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0324 | 0.0067 | 0.1256 | 0.0072 |
| 5 | x->dA (PB on A, 8 errors) | linear | 0.0494 | 0.0066 | 0.0962 | 0.0076 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0437 | 0.0060 | 0.0833 | 0.0064 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0381 | 0.0080 | 0.0836 | 0.0105 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0427 | 0.0075 | 0.0836 | 0.0076 |
| 5 | h->dY (PB on B, 2304 errors) | linear | 0.0297 | 0.0068 | 0.0511 | 0.0095 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0365 | 0.0068 | 0.0813 | 0.0092 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0405 | 0.0064 | 0.0864 | 0.0078 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0400 | 0.0065 | 0.0864 | 0.0084 |
| 11 | x->dA (PB on A, 8 errors) | linear | 0.1243 | 0.0063 | 0.2069 | 0.0079 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.1270 | 0.0072 | 0.2245 | 0.0077 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.1202 | 0.0058 | 0.2242 | 0.0064 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.1270 | 0.0065 | 0.2245 | 0.0088 |
| 11 | h->dY (PB on B, 2304 errors) | linear | 0.0101 | 0.0065 | 0.0281 | 0.0076 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0177 | 0.0063 | 0.0587 | 0.0069 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0191 | 0.0063 | 0.0597 | 0.0075 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0198 | 0.0064 | 0.0597 | 0.0075 |
