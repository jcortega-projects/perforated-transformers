## E0: trained dendrites (pbB_r8_conv_s1)

Rebuild check: val 1.2213 vs recorded 1.2213

Dendrite on A: input x (768), weights Ad, output weights vA.  Dendrite on B: input h = A x (8), weights Bd, output weights vB (columns keep the A names).

| layer | side | Ad/Bd |w| mean | A/B |w| mean | vA/vB |w| mean | z std | frac |z|<1 | nonlinearity | dendrite/LoRA rms | varying part / LoRA rms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | B | 0.2070 | 0.0247 | 0.0052 | 0.607 | 0.901 | 0.1876 | 0.0488 | 0.00988 |
| 1 | B | 0.2553 | 0.0177 | 0.0036 | 1.130 | 0.213 | 0.2604 | 0.0312 | 0.00452 |
| 2 | B | 0.2549 | 0.0160 | 0.0033 | 1.840 | 0.083 | 0.5548 | 0.0199 | 0.00258 |
| 3 | B | 0.2101 | 0.0191 | 0.0036 | 1.194 | 0.382 | 0.3896 | 0.0237 | 0.00437 |
| 4 | B | 0.2188 | 0.0194 | 0.0036 | 1.731 | 0.277 | 0.6534 | 0.0204 | 0.00360 |
| 5 | B | 0.2089 | 0.0195 | 0.0035 | 1.978 | 0.231 | 0.7258 | 0.0176 | 0.00336 |
| 6 | B | 0.2580 | 0.0205 | 0.0035 | 2.483 | 0.125 | 0.9779 | 0.0152 | 0.00280 |
| 7 | B | 0.2339 | 0.0218 | 0.0035 | 2.532 | 0.175 | 1.0179 | 0.0135 | 0.00260 |
| 8 | B | 0.2622 | 0.0207 | 0.0033 | 3.194 | 0.109 | 1.3647 | 0.0119 | 0.00188 |
| 9 | B | 0.2357 | 0.0197 | 0.0036 | 3.934 | 0.066 | 1.6685 | 0.0099 | 0.00168 |
| 10 | B | 0.2153 | 0.0194 | 0.0036 | 3.293 | 0.082 | 1.4205 | 0.0099 | 0.00177 |
| 11 | B | 0.2068 | 0.0183 | 0.0035 | 3.708 | 0.061 | 1.7520 | 0.0082 | 0.00109 |

## E1: is the leftover error predictable from the layer input? (ctrl_pbB_r8_conv_s1_adapter.pt (final))

Rebuild check: val 1.1897 vs recorded 1.1897. Held-out R^2 (1 = perfect, 0 = no better than the mean).

| layer | target | max_abs_corr | mean_abs_corr | max_abs_corr_null_mean | max_abs_corr_null_max | linear | linear+sigmoid_s0.01 | linear+sigmoid_s0.1 | linear+sigmoid_s0.5 | dendrite_like | mlp | mlp_shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | 0.0513 | 0.0082 | 0.0207 | 0.0229 | -0.0032 | -0.0032 | -0.0035 | -0.0044 | -0.0032 | -0.0079 | -0.0050 |
| 0 | h->dY (PB on B, 2304 errors) | 0.1369 | 0.0112 | 0.0210 | 0.0245 | 0.0011 | 0.0011 | 0.0021 | 0.0032 | 0.0011 | 0.0024 | -0.0003 |
| 0 | x->dY (reference, 2304 errors) | 0.2622 | 0.0079 | 0.0263 | 0.0287 | 0.0019 | 0.0019 | 0.0018 | 0.0017 | 0.0019 | 0.0002 | -0.0029 |
| 5 | x->dA (PB on A, 8 errors) | 0.0639 | 0.0053 | 0.0190 | 0.0197 | 0.0014 | 0.0014 | 0.0012 | 0.0007 | 0.0014 | -0.0053 | -0.0073 |
| 5 | h->dY (PB on B, 2304 errors) | 0.0663 | 0.0072 | 0.0204 | 0.0217 | 0.0004 | 0.0004 | 0.0011 | 0.0023 | 0.0019 | 0.0024 | -0.0003 |
| 5 | x->dY (reference, 2304 errors) | 0.2189 | 0.0050 | 0.0260 | 0.0269 | -0.0011 | -0.0012 | -0.0015 | -0.0022 | -0.0011 | -0.0004 | -0.0031 |
| 11 | x->dA (PB on A, 8 errors) | 0.0516 | 0.0095 | 0.0195 | 0.0222 | 0.0079 | 0.0079 | 0.0082 | 0.0079 | 0.0079 | -0.0013 | -0.0066 |
| 11 | h->dY (PB on B, 2304 errors) | 0.0928 | 0.0103 | 0.0215 | 0.0228 | 0.0004 | 0.0004 | 0.0017 | 0.0019 | 0.0010 | 0.0020 | -0.0004 |
| 11 | x->dY (reference, 2304 errors) | 0.2753 | 0.0067 | 0.0257 | 0.0264 | 0.0029 | 0.0029 | 0.0030 | 0.0025 | 0.0029 | 0.0021 | -0.0031 |

### PB-inspired normalised-correlation probe (not PB's exact algorithm): held-out |corr(unit_j, error_j)|, mean over error columns (max 64), vs the same with the pairing shuffled

| layer | target | unit | test mean | null mean | test max | null max |
|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | linear | 0.0533 | 0.0059 | 0.0774 | 0.0067 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0444 | 0.0064 | 0.0862 | 0.0083 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0487 | 0.0059 | 0.0658 | 0.0070 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0432 | 0.0062 | 0.0658 | 0.0081 |
| 0 | h->dY (PB on B, 2304 errors) | linear | 0.0190 | 0.0071 | 0.0485 | 0.0079 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0438 | 0.0069 | 0.1125 | 0.0079 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0462 | 0.0069 | 0.1518 | 0.0080 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0464 | 0.0072 | 0.1518 | 0.0084 |
| 5 | x->dA (PB on A, 8 errors) | linear | 0.0554 | 0.0068 | 0.0885 | 0.0089 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0467 | 0.0062 | 0.0711 | 0.0090 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0396 | 0.0061 | 0.0726 | 0.0066 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0452 | 0.0053 | 0.0711 | 0.0067 |
| 5 | h->dY (PB on B, 2304 errors) | linear | 0.0192 | 0.0067 | 0.0436 | 0.0095 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0202 | 0.0068 | 0.0453 | 0.0088 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0263 | 0.0072 | 0.0620 | 0.0097 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0266 | 0.0067 | 0.0620 | 0.0089 |
| 11 | x->dA (PB on A, 8 errors) | linear | 0.0835 | 0.0069 | 0.1350 | 0.0082 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0831 | 0.0057 | 0.1391 | 0.0067 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0752 | 0.0065 | 0.1315 | 0.0075 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0847 | 0.0061 | 0.1391 | 0.0073 |
| 11 | h->dY (PB on B, 2304 errors) | linear | 0.0207 | 0.0070 | 0.0508 | 0.0092 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0249 | 0.0066 | 0.0510 | 0.0088 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0261 | 0.0070 | 0.0562 | 0.0097 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0258 | 0.0069 | 0.0519 | 0.0095 |
