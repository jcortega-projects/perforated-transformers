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

## E1: is the leftover error predictable from the layer input? (pbA_r8_conv_s2_switch_adapter.pt (round 84))

Rebuild check: val 1.3077 vs recorded 1.3077. Held-out R^2 (1 = perfect, 0 = no better than the mean).

| layer | target | max_abs_corr | mean_abs_corr | max_abs_corr_null_mean | max_abs_corr_null_max | linear | linear+sigmoid_s0.01 | linear+sigmoid_s0.1 | linear+sigmoid_s0.5 | dendrite_like | mlp | mlp_shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | 0.0920 | 0.0078 | 0.0198 | 0.0223 | -0.0050 | -0.0051 | -0.0056 | -0.0062 | -0.0050 | -0.0010 | -0.0075 |
| 0 | h->dY (PB on B, 2304 errors) | 0.1369 | 0.0128 | 0.0208 | 0.0219 | 0.0013 | 0.0013 | 0.0022 | 0.0044 | 0.0023 | 0.0033 | -0.0003 |
| 0 | x->dY (reference, 2304 errors) | 0.2632 | 0.0087 | 0.0275 | 0.0290 | 0.0048 | 0.0048 | 0.0048 | 0.0046 | 0.0048 | 0.0021 | -0.0027 |
| 5 | x->dA (PB on A, 8 errors) | 0.0943 | 0.0048 | 0.0197 | 0.0228 | 0.0014 | 0.0014 | 0.0013 | 0.0008 | 0.0014 | -0.0026 | -0.0091 |
| 5 | h->dY (PB on B, 2304 errors) | 0.0877 | 0.0109 | 0.0203 | 0.0233 | 0.0004 | 0.0004 | 0.0008 | 0.0009 | 0.0001 | 0.0007 | -0.0003 |
| 5 | x->dY (reference, 2304 errors) | 0.2158 | 0.0053 | 0.0278 | 0.0292 | -0.0028 | -0.0029 | -0.0032 | -0.0040 | -0.0028 | -0.0007 | -0.0031 |
| 11 | x->dA (PB on A, 8 errors) | 0.1080 | 0.0099 | 0.0212 | 0.0228 | 0.0200 | 0.0200 | 0.0209 | 0.0214 | 0.0200 | 0.0170 | -0.0060 |
| 11 | h->dY (PB on B, 2304 errors) | 0.1332 | 0.0160 | 0.0221 | 0.0244 | 0.0007 | 0.0007 | 0.0019 | 0.0041 | 0.0011 | 0.0025 | -0.0002 |
| 11 | x->dY (reference, 2304 errors) | 0.3051 | 0.0072 | 0.0266 | 0.0298 | 0.0056 | 0.0056 | 0.0059 | 0.0057 | 0.0056 | 0.0028 | -0.0032 |

### PB-inspired normalised-correlation probe (not PB's exact algorithm): held-out |corr(unit_j, error_j)|, mean over error columns (max 64), vs the same with the pairing shuffled

| layer | target | unit | test mean | null mean | test max | null max |
|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | linear | 0.0449 | 0.0058 | 0.1124 | 0.0086 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0351 | 0.0060 | 0.1095 | 0.0076 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0417 | 0.0061 | 0.1019 | 0.0062 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0376 | 0.0057 | 0.1095 | 0.0068 |
| 0 | h->dY (PB on B, 2304 errors) | linear | 0.0303 | 0.0069 | 0.0681 | 0.0080 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0360 | 0.0072 | 0.1242 | 0.0078 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0419 | 0.0073 | 0.1468 | 0.0082 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0426 | 0.0074 | 0.1468 | 0.0083 |
| 5 | x->dA (PB on A, 8 errors) | linear | 0.0508 | 0.0068 | 0.0767 | 0.0093 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0333 | 0.0065 | 0.0574 | 0.0087 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0386 | 0.0066 | 0.0764 | 0.0070 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0370 | 0.0051 | 0.0764 | 0.0058 |
| 5 | h->dY (PB on B, 2304 errors) | linear | 0.0136 | 0.0066 | 0.0377 | 0.0089 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0226 | 0.0067 | 0.1014 | 0.0084 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0233 | 0.0071 | 0.0856 | 0.0093 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0236 | 0.0068 | 0.1014 | 0.0091 |
| 11 | x->dA (PB on A, 8 errors) | linear | 0.1367 | 0.0071 | 0.1922 | 0.0093 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.1296 | 0.0069 | 0.2220 | 0.0075 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.1072 | 0.0054 | 0.2205 | 0.0065 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.1295 | 0.0052 | 0.2220 | 0.0061 |
| 11 | h->dY (PB on B, 2304 errors) | linear | 0.0190 | 0.0079 | 0.0463 | 0.0127 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0248 | 0.0079 | 0.0868 | 0.0128 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0326 | 0.0071 | 0.0907 | 0.0107 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0317 | 0.0074 | 0.0868 | 0.0116 |
