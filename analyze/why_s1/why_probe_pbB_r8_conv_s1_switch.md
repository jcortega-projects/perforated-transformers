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

## E1: is the leftover error predictable from the layer input? (pbB_r8_conv_s1_switch_adapter.pt (round 170))

Rebuild check: val 1.2459 vs recorded 1.2459. Held-out R^2 (1 = perfect, 0 = no better than the mean).

| layer | target | max_abs_corr | mean_abs_corr | max_abs_corr_null_mean | max_abs_corr_null_max | linear | linear+sigmoid_s0.01 | linear+sigmoid_s0.1 | linear+sigmoid_s0.5 | dendrite_like | mlp | mlp_shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | 0.0572 | 0.0074 | 0.0190 | 0.0233 | -0.0036 | -0.0036 | -0.0038 | -0.0047 | -0.0036 | -0.0058 | -0.0061 |
| 0 | h->dY (PB on B, 2304 errors) | 0.1521 | 0.0135 | 0.0201 | 0.0210 | 0.0012 | 0.0012 | 0.0025 | 0.0036 | 0.0012 | 0.0030 | -0.0003 |
| 0 | x->dY (reference, 2304 errors) | 0.2654 | 0.0088 | 0.0260 | 0.0295 | 0.0025 | 0.0025 | 0.0025 | 0.0025 | 0.0025 | 0.0012 | -0.0029 |
| 5 | x->dA (PB on A, 8 errors) | 0.0874 | 0.0050 | 0.0184 | 0.0203 | 0.0026 | 0.0026 | 0.0024 | 0.0020 | 0.0026 | -0.0028 | -0.0083 |
| 5 | h->dY (PB on B, 2304 errors) | 0.0879 | 0.0084 | 0.0202 | 0.0216 | 0.0005 | 0.0005 | 0.0018 | 0.0023 | 0.0013 | 0.0021 | -0.0003 |
| 5 | x->dY (reference, 2304 errors) | 0.2197 | 0.0050 | 0.0259 | 0.0264 | -0.0024 | -0.0024 | -0.0028 | -0.0035 | -0.0024 | -0.0030 | -0.0033 |
| 11 | x->dA (PB on A, 8 errors) | 0.0567 | 0.0104 | 0.0206 | 0.0246 | 0.0114 | 0.0114 | 0.0120 | 0.0111 | 0.0114 | 0.0093 | -0.0052 |
| 11 | h->dY (PB on B, 2304 errors) | 0.1242 | 0.0131 | 0.0205 | 0.0218 | 0.0005 | 0.0005 | 0.0019 | 0.0035 | 0.0010 | 0.0026 | -0.0003 |
| 11 | x->dY (reference, 2304 errors) | 0.3132 | 0.0073 | 0.0255 | 0.0265 | 0.0043 | 0.0043 | 0.0046 | 0.0042 | 0.0043 | 0.0027 | -0.0031 |

### PB-inspired normalised-correlation probe (not PB's exact algorithm): held-out |corr(unit_j, error_j)|, mean over error columns (max 64), vs the same with the pairing shuffled

| layer | target | unit | test mean | null mean | test max | null max |
|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | linear | 0.0552 | 0.0053 | 0.0740 | 0.0069 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0484 | 0.0062 | 0.0644 | 0.0077 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0386 | 0.0064 | 0.0545 | 0.0090 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0435 | 0.0061 | 0.0547 | 0.0094 |
| 0 | h->dY (PB on B, 2304 errors) | linear | 0.0103 | 0.0065 | 0.0325 | 0.0071 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0375 | 0.0062 | 0.0938 | 0.0070 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0419 | 0.0063 | 0.0979 | 0.0068 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0409 | 0.0064 | 0.0979 | 0.0069 |
| 5 | x->dA (PB on A, 8 errors) | linear | 0.0646 | 0.0065 | 0.1092 | 0.0071 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0529 | 0.0064 | 0.0919 | 0.0079 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0484 | 0.0061 | 0.0799 | 0.0083 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0523 | 0.0073 | 0.0919 | 0.0095 |
| 5 | h->dY (PB on B, 2304 errors) | linear | 0.0204 | 0.0064 | 0.0369 | 0.0069 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0205 | 0.0068 | 0.0365 | 0.0075 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0226 | 0.0067 | 0.0420 | 0.0072 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0219 | 0.0068 | 0.0420 | 0.0070 |
| 11 | x->dA (PB on A, 8 errors) | linear | 0.0976 | 0.0063 | 0.1690 | 0.0084 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0938 | 0.0063 | 0.1717 | 0.0071 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0844 | 0.0079 | 0.1719 | 0.0096 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0930 | 0.0075 | 0.1717 | 0.0081 |
| 11 | h->dY (PB on B, 2304 errors) | linear | 0.0243 | 0.0082 | 0.0404 | 0.0096 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0238 | 0.0082 | 0.0475 | 0.0097 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0237 | 0.0079 | 0.0398 | 0.0094 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0238 | 0.0081 | 0.0398 | 0.0096 |
