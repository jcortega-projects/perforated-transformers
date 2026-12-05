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

## E1: is the leftover error predictable from the layer input? (ctrl_pbA_r8_conv_s1_adapter.pt (final))

Rebuild check: val 1.2064 vs recorded 1.2064. Held-out R^2 (1 = perfect, 0 = no better than the mean).

| layer | target | max_abs_corr | mean_abs_corr | max_abs_corr_null_mean | max_abs_corr_null_max | linear | linear+sigmoid_s0.01 | linear+sigmoid_s0.1 | linear+sigmoid_s0.5 | dendrite_like | mlp | mlp_shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | 0.0495 | 0.0083 | 0.0189 | 0.0212 | -0.0038 | -0.0038 | -0.0039 | -0.0047 | -0.0038 | -0.0083 | -0.0056 |
| 0 | h->dY (PB on B, 2304 errors) | 0.1368 | 0.0122 | 0.0211 | 0.0223 | 0.0012 | 0.0012 | 0.0024 | 0.0035 | 0.0012 | 0.0029 | -0.0003 |
| 0 | x->dY (reference, 2304 errors) | 0.2652 | 0.0084 | 0.0259 | 0.0275 | 0.0015 | 0.0015 | 0.0014 | 0.0013 | 0.0015 | 0.0004 | -0.0029 |
| 5 | x->dA (PB on A, 8 errors) | 0.0566 | 0.0059 | 0.0184 | 0.0205 | 0.0018 | 0.0018 | 0.0016 | 0.0011 | 0.0018 | -0.0031 | -0.0075 |
| 5 | h->dY (PB on B, 2304 errors) | 0.0754 | 0.0089 | 0.0204 | 0.0212 | 0.0006 | 0.0006 | 0.0017 | 0.0034 | 0.0025 | 0.0034 | -0.0003 |
| 5 | x->dY (reference, 2304 errors) | 0.2429 | 0.0056 | 0.0259 | 0.0266 | -0.0001 | -0.0001 | -0.0004 | -0.0010 | -0.0001 | 0.0005 | -0.0031 |
| 11 | x->dA (PB on A, 8 errors) | 0.0629 | 0.0100 | 0.0191 | 0.0227 | 0.0067 | 0.0066 | 0.0071 | 0.0062 | 0.0067 | -0.0024 | -0.0059 |
| 11 | h->dY (PB on B, 2304 errors) | 0.1064 | 0.0116 | 0.0206 | 0.0221 | 0.0003 | 0.0003 | 0.0015 | 0.0017 | 0.0003 | 0.0018 | -0.0003 |
| 11 | x->dY (reference, 2304 errors) | 0.2969 | 0.0071 | 0.0255 | 0.0278 | 0.0025 | 0.0025 | 0.0027 | 0.0021 | 0.0025 | 0.0011 | -0.0031 |

### PB-inspired normalised-correlation probe (not PB's exact algorithm): held-out |corr(unit_j, error_j)|, mean over error columns (max 64), vs the same with the pairing shuffled

| layer | target | unit | test mean | null mean | test max | null max |
|---|---|---|---|---|---|---|
| 0 | x->dA (PB on A, 8 errors) | linear | 0.0511 | 0.0061 | 0.0804 | 0.0077 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0523 | 0.0063 | 0.0655 | 0.0093 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0458 | 0.0056 | 0.0588 | 0.0065 |
| 0 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0488 | 0.0059 | 0.0624 | 0.0064 |
| 0 | h->dY (PB on B, 2304 errors) | linear | 0.0139 | 0.0063 | 0.0343 | 0.0065 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0364 | 0.0063 | 0.1027 | 0.0070 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0369 | 0.0067 | 0.1007 | 0.0078 |
| 0 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0368 | 0.0068 | 0.1027 | 0.0076 |
| 5 | x->dA (PB on A, 8 errors) | linear | 0.0563 | 0.0065 | 0.0863 | 0.0090 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0447 | 0.0080 | 0.0599 | 0.0109 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0415 | 0.0062 | 0.0580 | 0.0083 |
| 5 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0433 | 0.0074 | 0.0598 | 0.0116 |
| 5 | h->dY (PB on B, 2304 errors) | linear | 0.0214 | 0.0062 | 0.0480 | 0.0074 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0274 | 0.0068 | 0.0736 | 0.0075 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0298 | 0.0067 | 0.0758 | 0.0078 |
| 5 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0290 | 0.0065 | 0.0758 | 0.0071 |
| 11 | x->dA (PB on A, 8 errors) | linear | 0.0817 | 0.0071 | 0.1199 | 0.0087 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.01 | 0.0830 | 0.0057 | 0.1181 | 0.0074 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_s0.1 | 0.0724 | 0.0048 | 0.1016 | 0.0067 |
| 11 | x->dA (PB on A, 8 errors) | sigmoid_best | 0.0830 | 0.0043 | 0.1181 | 0.0054 |
| 11 | h->dY (PB on B, 2304 errors) | linear | 0.0113 | 0.0068 | 0.0280 | 0.0092 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.01 | 0.0152 | 0.0070 | 0.0600 | 0.0088 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_s0.1 | 0.0157 | 0.0069 | 0.0472 | 0.0090 |
| 11 | h->dY (PB on B, 2304 errors) | sigmoid_best | 0.0164 | 0.0070 | 0.0600 | 0.0091 |
