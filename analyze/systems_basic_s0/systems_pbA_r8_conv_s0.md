## Inference systems: pbA_r8_conv_s0 vs ctrl_pbA_r8_conv_s0 (NVIDIA A100-SXM4-80GB)

Rebuild verified: activation `sigmoid`, val 1.2118 vs recorded 1.2118. PAI-wrapped PB (in-training measurement, bs 8, 64 tokens): 850 ms = 13.28 ms/token.

| variant | val | test | BLEU | ms/tok bs1 | ms/tok bs8 | ms/tok bs32 | kernels/token | kernel-time/wall | prefill ms | model MiB | generate extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_unmerged | 1.1947 | 1.2197 | – | 13.62 | 14.05 | 13.82 | 398 | 0.20 | 19.9 | 476 | 61 |
| lora_merged | 1.1947 | 1.2197 | 62.21 | 14.07 | 14.20 | 14.10 | 350 | 0.16 | 18.3 | 475 | 61 |
| pb_eager | 1.2118 | 1.2392 | 62.39 | 17.96 | 18.38 | 18.98 | 446 | 0.21 | 22.4 | 476 | 61 |
| pb_fused | 1.2118 | 1.2392 | – | 18.03 | 18.09 | 18.19 | 434 | 0.17 | 24.3 | 476 | 61 |
| pb_folded | 1.2119 | 1.2394 | 62.39 | 14.21 | 14.16 | 14.16 | 350 | 0.17 | 18.4 | 475 | 61 |
| pb_folded_fit | 1.2118 | 1.2393 | 62.39 | 14.22 | 14.48 | 14.26 | 350 | 0.14 | 18.3 | 475 | 61 |
| pb_pruned_3 | 1.2115 | 1.2390 | 62.18 | 17.08 | 16.99 | 17.11 | 410 | 0.20 | 20.3 | 476 | 61 |
| pb_pruned_6 | 1.2115 | 1.2391 | 62.06 | 17.52 | 17.44 | 17.74 | 422 | 0.20 | 21.0 | 476 | 61 |
| pb_pruned_all_merged | 1.2116 | 1.2391 | 62.03 | 15.15 | 15.16 | 14.73 | 350 | 0.14 | 18.7 | 475 | 61 |

PAI-wrapped PB (timed in train.py, same method, compare only if the PB run trained on this GPU type: NVIDIA A100-SXM4-80GB): bs1 12.86 ms/tok = 0.72x pb_eager; bs8 13.92 ms/tok = 0.76x pb_eager; bs32 13.25 ms/tok = 0.70x pb_eager

Slowdown vs lora_merged (decode ms/token ratio): lora_unmerged: bs1 0.97x, bs8 0.99x, bs32 0.98x; pb_eager: bs1 1.28x, bs8 1.29x, bs32 1.35x; pb_fused: bs1 1.28x, bs8 1.27x, bs32 1.29x; pb_folded: bs1 1.01x, bs8 1.00x, bs32 1.00x; pb_folded_fit: bs1 1.01x, bs8 1.02x, bs32 1.01x; pb_pruned_3: bs1 1.21x, bs8 1.20x, bs32 1.21x; pb_pruned_6: bs1 1.25x, bs8 1.23x, bs32 1.26x; pb_pruned_all_merged: bs1 1.08x, bs8 1.07x, bs32 1.04x

Decode ms/token = (generate 64 tokens - generate 1 token) / 63, so prefill is excluded. kernel-time/wall = summed GPU kernel time per decode token / decode time measured without the profiler (bs 8, same token count). Low = the GPU waits on the CPU. model MiB = this model's own weights; generate extra MiB = memory a generate() call needs on top (KV cache, activations).

Equivalence (max |logit diff|, must be <= 0.001 except folded): pb_eager vs pb_fused: 0.0e+00; lora_unmerged vs lora_merged: 1.2e-03; pb_pruned_all vs pb_pruned_all_merged: 8.1e-04; pb_eager vs pb_folded (approximation): 1.5e+00; pb_eager vs pb_folded_fit (approximation): 1.6e-01

Per-block dendrite ablation (val loss increase when that block's dendrite is removed):
block 0: -0.00004, block 1: -0.00001, block 2: -0.00000, block 3: +0.00001, block 4: +0.00001, block 5: +0.00007, block 6: +0.00000, block 7: -0.00005, block 8: -0.00000, block 9: -0.00000, block 10: -0.00004, block 11: -0.00012
