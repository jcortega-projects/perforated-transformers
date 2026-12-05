## E0: trained dendrites (pbA_r8_conv_s1)

Rebuild check: val 1.2272 vs recorded 1.2272

Dendrite on A: input x (768), weights Ad, output weights vA.  Dendrite on B: input h = A x (8), weights Bd, output weights vB (columns keep the A names).

| layer | side | Ad/Bd |w| mean | A/B |w| mean | vA/vB |w| mean | z std | frac |z|<1 | nonlinearity | dendrite/LoRA rms | varying part / LoRA rms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | A | 0.0342 | 0.0434 | 0.0026 | 0.526 | 0.779 | 0.1689 | 0.0028 | 0.00046 |
| 1 | A | 0.0257 | 0.0308 | 0.0020 | 0.533 | 0.392 | 0.1882 | 0.0008 | 0.00014 |
| 2 | A | 0.0207 | 0.0293 | 0.0016 | 0.529 | 0.197 | 0.2639 | 0.0004 | 0.00003 |
| 3 | A | 0.0308 | 0.0428 | 0.0019 | 1.012 | 0.135 | 0.4322 | 0.0011 | 0.00021 |
| 4 | A | 0.0294 | 0.0440 | 0.0028 | 0.675 | 0.097 | 0.3598 | 0.0011 | 0.00016 |
| 5 | A | 0.0324 | 0.0455 | 0.0044 | 1.143 | 0.068 | 0.6443 | 0.0018 | 0.00023 |
| 6 | A | 0.0444 | 0.0466 | 0.0035 | 1.906 | 0.178 | 0.6012 | 0.0011 | 0.00043 |
| 7 | A | 0.0299 | 0.0496 | 0.0048 | 1.576 | 0.238 | 0.4328 | 0.0020 | 0.00031 |
| 8 | A | 0.0365 | 0.0470 | 0.0043 | 1.797 | 0.116 | 0.7586 | 0.0020 | 0.00026 |
| 9 | A | 0.0351 | 0.0555 | 0.0069 | 1.521 | 0.298 | 0.6114 | 0.0009 | 0.00033 |
| 10 | A | 0.0472 | 0.0548 | 0.0103 | 2.420 | 0.220 | 0.7567 | 0.0012 | 0.00078 |
| 11 | A | 0.0397 | 0.0474 | 0.0069 | 2.150 | 0.280 | 0.8010 | 0.0009 | 0.00035 |

## E1: is the leftover error predictable from the layer input? (pbA_r8_conv_s1_switch_adapter.pt (round 170))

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
