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

## E1: is the leftover error predictable from the layer input? (ctrl_pbB_r8_conv_s0_adapter.pt (final))

Rebuild check: val 1.1961 vs recorded 1.1961. Held-out R^2 (1 = perfect, 0 = no better than the mean).

| layer | target | max_abs_corr | mean_abs_corr | max_abs_corr_null_mean | max_abs_corr_null_max | linear | linear+sigmoid_s0.01 | linear+sigmoid_s0.1 | linear+sigmoid_s0.5 | dendrite_like | mlp | mlp_shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | 0.0681 | 0.0077 | 0.0208 | 0.0232 | 0.0003 | 0.0002 | -0.0002 | -0.0006 | 0.0003 | -0.0015 | -0.0056 |
| 0 | h->dY (PB on B, 2304 errors) | 0.1093 | 0.0108 | 0.0212 | 0.0235 | 0.0014 | 0.0014 | 0.0024 | 0.0047 | 0.0014 | 0.0038 | -0.0004 |
| 0 | x->dY (reference, 2304 errors) | 0.1987 | 0.0075 | 0.0280 | 0.0284 | 0.0043 | 0.0043 | 0.0043 | 0.0044 | 0.0043 | 0.0011 | -0.0033 |
| 5 | x->dA (PB on A, 8 errors) | 0.0836 | 0.0054 | 0.0203 | 0.0233 | 0.0003 | 0.0002 | 0.0003 | 0.0002 | 0.0003 | -0.0026 | -0.0091 |
| 5 | h->dY (PB on B, 2304 errors) | 0.0719 | 0.0084 | 0.0207 | 0.0218 | 0.0003 | 0.0003 | 0.0009 | 0.0010 | 0.0003 | 0.0010 | -0.0004 |
| 5 | x->dY (reference, 2304 errors) | 0.2302 | 0.0053 | 0.0268 | 0.0298 | -0.0030 | -0.0031 | -0.0034 | -0.0042 | -0.0030 | -0.0013 | -0.0031 |
| 11 | x->dA (PB on A, 8 errors) | 0.0717 | 0.0106 | 0.0190 | 0.0200 | 0.0161 | 0.0161 | 0.0169 | 0.0165 | 0.0161 | 0.0149 | -0.0072 |
| 11 | h->dY (PB on B, 2304 errors) | 0.1439 | 0.0129 | 0.0203 | 0.0212 | 0.0009 | 0.0009 | 0.0023 | 0.0039 | 0.0009 | 0.0034 | -0.0004 |
| 11 | x->dY (reference, 2304 errors) | 0.2386 | 0.0071 | 0.0271 | 0.0310 | 0.0040 | 0.0040 | 0.0042 | 0.0038 | 0.0040 | 0.0027 | -0.0031 |

### PB-inspired normalised-correlation probe (not PB's exact algorithm): held-out |corr(unit_j, error_j)|, mean over error columns (max 64), vs the same with the pairing shuffled

| layer | target | unit | test mean | null mean | test max | null max |
|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | linear | 0.0688 | 0.0071 | 0.0750 | 0.0097 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0532 | 0.0070 | 0.0935 | 0.0083 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0468 | 0.0059 | 0.0742 | 0.0066 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0518 | 0.0064 | 0.0820 | 0.0074 |
| 0 | h->dY (PB on B, 2304 errors) | linear | 0.0206 | 0.0066 | 0.0586 | 0.0075 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0206 | 0.0068 | 0.0582 | 0.0078 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0263 | 0.0063 | 0.0731 | 0.0069 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0240 | 0.0064 | 0.0731 | 0.0069 |
| 5 | x->dA (PB on A, 8 errors) | linear | 0.0483 | 0.0058 | 0.0686 | 0.0069 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0458 | 0.0048 | 0.0617 | 0.0069 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0413 | 0.0051 | 0.0736 | 0.0073 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0453 | 0.0052 | 0.0736 | 0.0079 |
| 5 | h->dY (PB on B, 2304 errors) | linear | 0.0199 | 0.0068 | 0.0434 | 0.0074 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0237 | 0.0067 | 0.0615 | 0.0076 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0248 | 0.0063 | 0.0615 | 0.0071 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0248 | 0.0063 | 0.0615 | 0.0071 |
| 11 | x->dA (PB on A, 8 errors) | linear | 0.1166 | 0.0044 | 0.2094 | 0.0062 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.1143 | 0.0080 | 0.2219 | 0.0084 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.1008 | 0.0060 | 0.2240 | 0.0068 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.1061 | 0.0061 | 0.2219 | 0.0074 |
| 11 | h->dY (PB on B, 2304 errors) | linear | 0.0298 | 0.0075 | 0.0550 | 0.0092 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0759 | 0.0078 | 0.1581 | 0.0090 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0759 | 0.0078 | 0.1373 | 0.0092 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0754 | 0.0078 | 0.1373 | 0.0092 |
