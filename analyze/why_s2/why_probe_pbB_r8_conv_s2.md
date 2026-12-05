## E0: trained dendrites (pbB_r8_conv_s2)

Rebuild check: val 1.2450 vs recorded 1.2450

Dendrite on A: input x (768), weights Ad, output weights vA.  Dendrite on B: input h = A x (8), weights Bd, output weights vB (columns keep the A names).

| layer | side | Ad/Bd |w| mean | A/B |w| mean | vA/vB |w| mean | z std | frac |z|<1 | nonlinearity | dendrite/LoRA rms | varying part / LoRA rms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | B | 0.1044 | 0.0212 | 0.0083 | 0.320 | 0.972 | 0.0767 | 0.0871 | 0.01074 |
| 1 | B | 0.1218 | 0.0167 | 0.0055 | 0.523 | 0.909 | 0.0752 | 0.0436 | 0.00456 |
| 2 | B | 0.1345 | 0.0143 | 0.0049 | 1.104 | 0.243 | 0.2191 | 0.0266 | 0.00276 |
| 3 | B | 0.1150 | 0.0170 | 0.0055 | 0.768 | 0.715 | 0.1696 | 0.0340 | 0.00477 |
| 4 | B | 0.1122 | 0.0177 | 0.0054 | 0.943 | 0.565 | 0.2607 | 0.0283 | 0.00432 |
| 5 | B | 0.1221 | 0.0171 | 0.0053 | 1.168 | 0.338 | 0.3036 | 0.0240 | 0.00345 |
| 6 | B | 0.1214 | 0.0178 | 0.0055 | 1.414 | 0.273 | 0.4759 | 0.0220 | 0.00279 |
| 7 | B | 0.1266 | 0.0189 | 0.0057 | 1.550 | 0.250 | 0.5314 | 0.0202 | 0.00270 |
| 8 | B | 0.1313 | 0.0185 | 0.0056 | 1.696 | 0.207 | 0.5928 | 0.0190 | 0.00258 |
| 9 | B | 0.1201 | 0.0180 | 0.0057 | 1.946 | 0.127 | 0.6523 | 0.0157 | 0.00248 |
| 10 | B | 0.1143 | 0.0173 | 0.0057 | 1.981 | 0.092 | 0.6461 | 0.0147 | 0.00195 |
| 11 | B | 0.1073 | 0.0164 | 0.0053 | 2.358 | 0.094 | 0.8637 | 0.0115 | 0.00145 |

## E1: is the leftover error predictable from the layer input? (ctrl_pbB_r8_conv_s2_adapter.pt (final))

Rebuild check: val 1.2210 vs recorded 1.2210. Held-out R^2 (1 = perfect, 0 = no better than the mean).

| layer | target | max_abs_corr | mean_abs_corr | max_abs_corr_null_mean | max_abs_corr_null_max | linear | linear+sigmoid_s0.01 | linear+sigmoid_s0.1 | linear+sigmoid_s0.5 | dendrite_like | mlp | mlp_shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | 0.1153 | 0.0083 | 0.0205 | 0.0226 | 0.0025 | 0.0025 | 0.0023 | 0.0015 | 0.0025 | -0.0005 | -0.0067 |
| 0 | h->dY (PB on B, 2304 errors) | 0.1529 | 0.0123 | 0.0213 | 0.0224 | 0.0013 | 0.0013 | 0.0021 | 0.0043 | 0.0018 | 0.0034 | -0.0003 |
| 0 | x->dY (reference, 2304 errors) | 0.2534 | 0.0085 | 0.0263 | 0.0273 | 0.0039 | 0.0039 | 0.0039 | 0.0038 | 0.0039 | 0.0022 | -0.0027 |
| 5 | x->dA (PB on A, 8 errors) | 0.1246 | 0.0050 | 0.0198 | 0.0210 | -0.0027 | -0.0027 | -0.0030 | -0.0038 | -0.0027 | -0.0065 | -0.0083 |
| 5 | h->dY (PB on B, 2304 errors) | 0.0553 | 0.0087 | 0.0206 | 0.0222 | 0.0007 | 0.0007 | 0.0014 | 0.0018 | 0.0010 | 0.0016 | -0.0003 |
| 5 | x->dY (reference, 2304 errors) | 0.2002 | 0.0051 | 0.0261 | 0.0273 | -0.0019 | -0.0019 | -0.0023 | -0.0031 | -0.0019 | -0.0006 | -0.0031 |
| 11 | x->dA (PB on A, 8 errors) | 0.0820 | 0.0084 | 0.0196 | 0.0218 | 0.0128 | 0.0128 | 0.0134 | 0.0130 | 0.0128 | 0.0080 | -0.0071 |
| 11 | h->dY (PB on B, 2304 errors) | 0.1393 | 0.0132 | 0.0204 | 0.0222 | 0.0008 | 0.0008 | 0.0022 | 0.0038 | 0.0013 | 0.0028 | -0.0003 |
| 11 | x->dY (reference, 2304 errors) | 0.3106 | 0.0070 | 0.0268 | 0.0297 | 0.0048 | 0.0048 | 0.0051 | 0.0047 | 0.0048 | 0.0024 | -0.0032 |

### PB-inspired normalised-correlation probe (not PB's exact algorithm): held-out |corr(unit_j, error_j)|, mean over error columns (max 64), vs the same with the pairing shuffled

| layer | target | unit | test mean | null mean | test max | null max |
|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | linear | 0.0672 | 0.0061 | 0.0993 | 0.0081 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0639 | 0.0055 | 0.1012 | 0.0060 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0565 | 0.0067 | 0.0779 | 0.0073 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0596 | 0.0066 | 0.0991 | 0.0075 |
| 0 | h->dY (PB on B, 2304 errors) | linear | 0.0231 | 0.0072 | 0.0462 | 0.0077 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0196 | 0.0072 | 0.0589 | 0.0077 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0192 | 0.0067 | 0.0608 | 0.0075 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0194 | 0.0071 | 0.0589 | 0.0080 |
| 5 | x->dA (PB on A, 8 errors) | linear | 0.0356 | 0.0057 | 0.0801 | 0.0079 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0167 | 0.0062 | 0.0474 | 0.0070 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0234 | 0.0075 | 0.0367 | 0.0089 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0187 | 0.0073 | 0.0367 | 0.0083 |
| 5 | h->dY (PB on B, 2304 errors) | linear | 0.0099 | 0.0069 | 0.0321 | 0.0080 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0165 | 0.0068 | 0.0459 | 0.0069 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0183 | 0.0063 | 0.0511 | 0.0065 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0176 | 0.0065 | 0.0511 | 0.0067 |
| 11 | x->dA (PB on A, 8 errors) | linear | 0.1083 | 0.0059 | 0.1772 | 0.0085 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.1020 | 0.0084 | 0.2131 | 0.0131 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0951 | 0.0054 | 0.2142 | 0.0071 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.1006 | 0.0065 | 0.2142 | 0.0083 |
| 11 | h->dY (PB on B, 2304 errors) | linear | 0.0191 | 0.0081 | 0.0377 | 0.0113 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0195 | 0.0086 | 0.0370 | 0.0118 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0265 | 0.0088 | 0.0579 | 0.0115 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0217 | 0.0087 | 0.0579 | 0.0115 |
