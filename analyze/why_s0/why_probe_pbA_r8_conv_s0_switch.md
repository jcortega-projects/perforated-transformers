## E0: trained dendrites (pbA_r8_conv_s0)

Rebuild check: val 1.2118 vs recorded 1.2118

Dendrite on A: input x (768), weights Ad, output weights vA.  Dendrite on B: input h = A x (8), weights Bd, output weights vB (columns keep the A names).

| layer | side | Ad/Bd |w| mean | A/B |w| mean | vA/vB |w| mean | z std | frac |z|<1 | nonlinearity | dendrite/LoRA rms | varying part / LoRA rms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | A | 0.0292 | 0.0455 | 0.0067 | 0.400 | 0.881 | 0.0969 | 0.0080 | 0.00080 |
| 1 | A | 0.0271 | 0.0347 | 0.0047 | 0.569 | 0.548 | 0.1777 | 0.0034 | 0.00054 |
| 2 | A | 0.0235 | 0.0329 | 0.0081 | 0.967 | 0.648 | 0.2116 | 0.0024 | 0.00037 |
| 3 | A | 0.0236 | 0.0436 | 0.0084 | 0.502 | 0.085 | 0.3085 | 0.0033 | 0.00032 |
| 4 | A | 0.0291 | 0.0471 | 0.0101 | 0.625 | 0.088 | 0.3503 | 0.0048 | 0.00040 |
| 5 | A | 0.0294 | 0.0463 | 0.0125 | 1.907 | 0.295 | 0.7239 | 0.0041 | 0.00065 |
| 6 | A | 0.0292 | 0.0467 | 0.0066 | 1.630 | 0.389 | 0.4298 | 0.0017 | 0.00044 |
| 7 | A | 0.0345 | 0.0503 | 0.0097 | 1.508 | 0.436 | 0.4535 | 0.0022 | 0.00078 |
| 8 | A | 0.0455 | 0.0462 | 0.0161 | 1.769 | 0.357 | 0.5024 | 0.0037 | 0.00122 |
| 9 | A | 0.0278 | 0.0586 | 0.0113 | 1.038 | 0.254 | 0.4776 | 0.0026 | 0.00033 |
| 10 | A | 0.0377 | 0.0596 | 0.0269 | 1.604 | 0.341 | 0.5154 | 0.0032 | 0.00148 |
| 11 | A | 0.0378 | 0.0498 | 0.0179 | 1.889 | 0.312 | 0.6033 | 0.0019 | 0.00090 |

## E1: is the leftover error predictable from the layer input? (pbA_r8_conv_s0_switch_adapter.pt (round 113))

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
