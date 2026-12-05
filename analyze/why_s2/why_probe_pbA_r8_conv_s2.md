## E0: trained dendrites (pbA_r8_conv_s2)

Rebuild check: val 1.2710 vs recorded 1.2710

Dendrite on A: input x (768), weights Ad, output weights vA.  Dendrite on B: input h = A x (8), weights Bd, output weights vB (columns keep the A names).

| layer | side | Ad/Bd |w| mean | A/B |w| mean | vA/vB |w| mean | z std | frac |z|<1 | nonlinearity | dendrite/LoRA rms | varying part / LoRA rms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | A | 0.0318 | 0.0373 | 0.0066 | 0.509 | 0.842 | 0.1583 | 0.0071 | 0.00125 |
| 1 | A | 0.0243 | 0.0295 | 0.0021 | 0.360 | 0.355 | 0.1547 | 0.0023 | 0.00018 |
| 2 | A | 0.0347 | 0.0288 | 0.0035 | 1.861 | 0.253 | 0.4305 | 0.0007 | 0.00037 |
| 3 | A | 0.0267 | 0.0360 | 0.0064 | 0.702 | 0.129 | 0.3796 | 0.0062 | 0.00062 |
| 4 | A | 0.0282 | 0.0412 | 0.0090 | 1.095 | 0.243 | 0.3291 | 0.0048 | 0.00053 |
| 5 | A | 0.0330 | 0.0399 | 0.0113 | 1.256 | 0.183 | 0.5781 | 0.0063 | 0.00078 |
| 6 | A | 0.0329 | 0.0406 | 0.0066 | 2.053 | 0.307 | 0.7080 | 0.0034 | 0.00033 |
| 7 | A | 0.0321 | 0.0418 | 0.0086 | 1.399 | 0.289 | 0.4244 | 0.0031 | 0.00048 |
| 8 | A | 0.0444 | 0.0402 | 0.0178 | 1.788 | 0.363 | 0.4830 | 0.0048 | 0.00115 |
| 9 | A | 0.0544 | 0.0446 | 0.0175 | 2.712 | 0.234 | 0.9460 | 0.0029 | 0.00192 |
| 10 | A | 0.0426 | 0.0483 | 0.0238 | 2.085 | 0.285 | 0.6815 | 0.0024 | 0.00129 |
| 11 | A | 0.0361 | 0.0433 | 0.0161 | 1.798 | 0.326 | 0.7207 | 0.0017 | 0.00067 |

## E1: is the leftover error predictable from the layer input? (ctrl_pbA_r8_conv_s2_adapter.pt (final))

Rebuild check: val 1.2423 vs recorded 1.2423. Held-out R^2 (1 = perfect, 0 = no better than the mean).

| layer | target | max_abs_corr | mean_abs_corr | max_abs_corr_null_mean | max_abs_corr_null_max | linear | linear+sigmoid_s0.01 | linear+sigmoid_s0.1 | linear+sigmoid_s0.5 | dendrite_like | mlp | mlp_shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | 0.0984 | 0.0089 | 0.0210 | 0.0250 | 0.0075 | 0.0075 | 0.0076 | 0.0072 | 0.0075 | 0.0029 | -0.0060 |
| 0 | h->dY (PB on B, 2304 errors) | 0.1721 | 0.0139 | 0.0220 | 0.0232 | 0.0017 | 0.0017 | 0.0026 | 0.0055 | 0.0028 | 0.0043 | -0.0003 |
| 0 | x->dY (reference, 2304 errors) | 0.2696 | 0.0094 | 0.0266 | 0.0272 | 0.0056 | 0.0056 | 0.0057 | 0.0058 | 0.0056 | 0.0037 | -0.0026 |
| 5 | x->dA (PB on A, 8 errors) | 0.0899 | 0.0046 | 0.0205 | 0.0224 | -0.0039 | -0.0040 | -0.0042 | -0.0049 | -0.0039 | -0.0058 | -0.0080 |
| 5 | h->dY (PB on B, 2304 errors) | 0.0723 | 0.0084 | 0.0217 | 0.0225 | 0.0002 | 0.0002 | 0.0006 | 0.0006 | -0.0003 | 0.0005 | -0.0003 |
| 5 | x->dY (reference, 2304 errors) | 0.2373 | 0.0051 | 0.0256 | 0.0277 | -0.0032 | -0.0032 | -0.0035 | -0.0043 | -0.0032 | -0.0015 | -0.0031 |
| 11 | x->dA (PB on A, 8 errors) | 0.1062 | 0.0088 | 0.0204 | 0.0232 | 0.0128 | 0.0128 | 0.0134 | 0.0135 | 0.0128 | 0.0104 | -0.0057 |
| 11 | h->dY (PB on B, 2304 errors) | 0.1441 | 0.0136 | 0.0212 | 0.0232 | 0.0005 | 0.0005 | 0.0014 | 0.0030 | 0.0004 | 0.0023 | -0.0003 |
| 11 | x->dY (reference, 2304 errors) | 0.3381 | 0.0074 | 0.0272 | 0.0298 | 0.0040 | 0.0040 | 0.0042 | 0.0039 | 0.0040 | 0.0027 | -0.0032 |

### PB-inspired normalised-correlation probe (not PB's exact algorithm): held-out |corr(unit_j, error_j)|, mean over error columns (max 64), vs the same with the pairing shuffled

| layer | target | unit | test mean | null mean | test max | null max |
|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | linear | 0.0823 | 0.0052 | 0.1321 | 0.0062 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0735 | 0.0061 | 0.1265 | 0.0077 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0635 | 0.0072 | 0.1013 | 0.0074 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0666 | 0.0060 | 0.1013 | 0.0073 |
| 0 | h->dY (PB on B, 2304 errors) | linear | 0.0227 | 0.0070 | 0.0512 | 0.0076 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0282 | 0.0068 | 0.1988 | 0.0073 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0278 | 0.0065 | 0.1771 | 0.0070 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0282 | 0.0066 | 0.1771 | 0.0070 |
| 5 | x->dA (PB on A, 8 errors) | linear | 0.0236 | 0.0086 | 0.0601 | 0.0127 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0208 | 0.0054 | 0.0555 | 0.0056 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0186 | 0.0088 | 0.0352 | 0.0102 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0149 | 0.0074 | 0.0324 | 0.0090 |
| 5 | h->dY (PB on B, 2304 errors) | linear | 0.0111 | 0.0062 | 0.0270 | 0.0077 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0189 | 0.0061 | 0.0568 | 0.0081 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0186 | 0.0063 | 0.0446 | 0.0080 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0193 | 0.0063 | 0.0568 | 0.0080 |
| 11 | x->dA (PB on A, 8 errors) | linear | 0.1075 | 0.0055 | 0.1918 | 0.0066 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0977 | 0.0076 | 0.2244 | 0.0088 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0993 | 0.0072 | 0.2200 | 0.0083 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.1003 | 0.0079 | 0.2200 | 0.0086 |
| 11 | h->dY (PB on B, 2304 errors) | linear | 0.0149 | 0.0079 | 0.0387 | 0.0128 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0195 | 0.0072 | 0.0581 | 0.0121 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0188 | 0.0079 | 0.0561 | 0.0103 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0188 | 0.0078 | 0.0561 | 0.0118 |
