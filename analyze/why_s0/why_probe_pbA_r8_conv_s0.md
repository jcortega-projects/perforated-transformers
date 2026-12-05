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

## E1: is the leftover error predictable from the layer input? (ctrl_pbA_r8_conv_s0_adapter.pt (final))

Rebuild check: val 1.1947 vs recorded 1.1947. Held-out R^2 (1 = perfect, 0 = no better than the mean).

| layer | target | max_abs_corr | mean_abs_corr | max_abs_corr_null_mean | max_abs_corr_null_max | linear | linear+sigmoid_s0.01 | linear+sigmoid_s0.1 | linear+sigmoid_s0.5 | dendrite_like | mlp | mlp_shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | 0.0688 | 0.0077 | 0.0215 | 0.0244 | 0.0011 | 0.0011 | 0.0008 | 0.0007 | 0.0011 | -0.0013 | -0.0053 |
| 0 | h->dY (PB on B, 2304 errors) | 0.1080 | 0.0108 | 0.0213 | 0.0243 | 0.0014 | 0.0014 | 0.0024 | 0.0046 | 0.0014 | 0.0037 | -0.0004 |
| 0 | x->dY (reference, 2304 errors) | 0.1981 | 0.0075 | 0.0275 | 0.0283 | 0.0040 | 0.0040 | 0.0040 | 0.0041 | 0.0040 | 0.0010 | -0.0032 |
| 5 | x->dA (PB on A, 8 errors) | 0.0726 | 0.0053 | 0.0203 | 0.0229 | 0.0016 | 0.0016 | 0.0017 | 0.0017 | 0.0016 | -0.0032 | -0.0103 |
| 5 | h->dY (PB on B, 2304 errors) | 0.0736 | 0.0084 | 0.0204 | 0.0219 | 0.0004 | 0.0004 | 0.0010 | 0.0011 | 0.0004 | 0.0012 | -0.0004 |
| 5 | x->dY (reference, 2304 errors) | 0.2341 | 0.0052 | 0.0258 | 0.0273 | -0.0029 | -0.0029 | -0.0032 | -0.0041 | -0.0029 | -0.0014 | -0.0033 |
| 11 | x->dA (PB on A, 8 errors) | 0.0741 | 0.0107 | 0.0192 | 0.0198 | 0.0167 | 0.0167 | 0.0175 | 0.0170 | 0.0167 | 0.0153 | -0.0071 |
| 11 | h->dY (PB on B, 2304 errors) | 0.1432 | 0.0129 | 0.0202 | 0.0211 | 0.0009 | 0.0009 | 0.0024 | 0.0040 | 0.0009 | 0.0035 | -0.0004 |
| 11 | x->dY (reference, 2304 errors) | 0.2392 | 0.0072 | 0.0272 | 0.0310 | 0.0040 | 0.0040 | 0.0042 | 0.0037 | 0.0040 | 0.0027 | -0.0031 |

### PB-inspired normalised-correlation probe (not PB's exact algorithm): held-out |corr(unit_j, error_j)|, mean over error columns (max 64), vs the same with the pairing shuffled

| layer | target | unit | test mean | null mean | test max | null max |
|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | linear | 0.0701 | 0.0066 | 0.0820 | 0.0086 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0555 | 0.0067 | 0.0793 | 0.0100 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0485 | 0.0070 | 0.0685 | 0.0075 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0510 | 0.0068 | 0.0739 | 0.0075 |
| 0 | h->dY (PB on B, 2304 errors) | linear | 0.0198 | 0.0067 | 0.0558 | 0.0073 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0199 | 0.0068 | 0.0570 | 0.0072 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0245 | 0.0065 | 0.0691 | 0.0068 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0226 | 0.0064 | 0.0691 | 0.0067 |
| 5 | x->dA (PB on A, 8 errors) | linear | 0.0573 | 0.0057 | 0.0846 | 0.0070 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0531 | 0.0070 | 0.0837 | 0.0086 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0467 | 0.0075 | 0.0705 | 0.0082 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0536 | 0.0062 | 0.0837 | 0.0066 |
| 5 | h->dY (PB on B, 2304 errors) | linear | 0.0207 | 0.0072 | 0.0448 | 0.0081 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0278 | 0.0068 | 0.0693 | 0.0073 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0309 | 0.0067 | 0.0757 | 0.0070 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0305 | 0.0066 | 0.0757 | 0.0071 |
| 11 | x->dA (PB on A, 8 errors) | linear | 0.1191 | 0.0055 | 0.2130 | 0.0078 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.1157 | 0.0065 | 0.2287 | 0.0077 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.1053 | 0.0064 | 0.2249 | 0.0087 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.1174 | 0.0062 | 0.2287 | 0.0077 |
| 11 | h->dY (PB on B, 2304 errors) | linear | 0.0285 | 0.0076 | 0.0560 | 0.0090 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0988 | 0.0078 | 0.3634 | 0.0095 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0764 | 0.0077 | 0.1654 | 0.0091 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0956 | 0.0078 | 0.2440 | 0.0093 |
