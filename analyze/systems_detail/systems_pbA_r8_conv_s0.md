## Inference systems: pbA_r8_conv_s0 vs ctrl_pbA_r8_conv_s0 (NVIDIA A100 80GB PCIe)

Rebuild verified: activation `sigmoid`, val 1.2118 vs recorded 1.2118. PAI-wrapped PB (in-training measurement, bs 8, 64 tokens): 850 ms = 13.28 ms/token.

| variant | val | test | BLEU | ms/tok bs1 | ms/tok bs8 | ms/tok bs32 | kernels/token | kernel-time/wall | prefill ms | model MiB | generate extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_unmerged | 1.1947 | 1.2197 | 62.21 | 7.85 | 8.06 | 8.04 | 398 | 0.34 | 18.7 | 476 | 62 |
| lora_merged | 1.1947 | 1.2197 | 62.21 | 8.32 | 8.38 | 8.27 | 350 | 0.24 | 18.0 | 475 | 62 |
| pb_eager | 1.2118 | 1.2392 | 62.39 | 10.82 | 10.65 | 10.72 | 446 | 0.32 | 18.9 | 476 | 62 |
| pb_fused | 1.2118 | 1.2392 | 62.39 | 10.22 | 10.61 | 10.68 | 434 | 0.27 | 18.7 | 476 | 62 |
| pb_folded | 1.2119 | 1.2394 | 62.39 | 8.23 | 8.43 | 8.16 | 350 | 0.24 | 18.1 | 475 | 62 |
| pb_folded_fit | 1.2118 | 1.2393 | 62.39 | 8.02 | 8.17 | 8.27 | 350 | 0.25 | 18.0 | 475 | 62 |
| pb_pruned_3 | 1.2115 | 1.2390 | 62.18 | 10.46 | 9.87 | 9.81 | 410 | 0.29 | 18.7 | 476 | 62 |
| pb_pruned_6 | 1.2115 | 1.2391 | 62.06 | 10.04 | 10.32 | 10.12 | 422 | 0.30 | 18.8 | 476 | 62 |
| pb_pruned_all_merged | 1.2116 | 1.2391 | 62.03 | 8.32 | 8.28 | 8.07 | 350 | 0.25 | 18.0 | 475 | 62 |
| lora_merged_compiled | 1.1947 | 1.2197 | 62.21 | 3.69 | 3.83 | 3.82 | 239 | 0.43 | 16.5 | 475 | 108 |
| pb_eager_compiled | 1.2118 | 1.2392 | 62.39 | 4.54 | 7.52 | 7.51 | 299 | 0.39 | 17.0 | 476 | 104 |

PAI-wrapped PB (timed in train.py, same method, compare only if the PB run trained on this GPU type: NVIDIA A100 80GB PCIe): bs1 12.86 ms/tok = 1.19x pb_eager; bs8 13.92 ms/tok = 1.31x pb_eager; bs32 13.25 ms/tok = 1.24x pb_eager

Slowdown vs lora_merged (decode ms/token ratio): lora_unmerged: bs1 0.94x, bs8 0.96x, bs32 0.97x; pb_eager: bs1 1.30x, bs8 1.27x, bs32 1.30x; pb_fused: bs1 1.23x, bs8 1.27x, bs32 1.29x; pb_folded: bs1 0.99x, bs8 1.01x, bs32 0.99x; pb_folded_fit: bs1 0.96x, bs8 0.98x, bs32 1.00x; pb_pruned_3: bs1 1.26x, bs8 1.18x, bs32 1.19x; pb_pruned_6: bs1 1.21x, bs8 1.23x, bs32 1.22x; pb_pruned_all_merged: bs1 1.00x, bs8 0.99x, bs32 0.98x; lora_merged_compiled: bs1 0.44x, bs8 0.46x, bs32 0.46x; pb_eager_compiled: bs1 0.55x, bs8 0.90x, bs32 0.91x

torch.compile: lora_merged: default+dynamic_cache; pb_eager: default+dynamic_cache

Decode ms/token = (generate 64 tokens - generate 1 token) / 63, so prefill is excluded. kernel-time/wall = summed GPU kernel time per decode token / decode time measured without the profiler (bs 8, same token count). Low = the GPU waits on the CPU. model MiB = this model's own weights; generate extra MiB = memory a generate() call needs on top (KV cache, activations).

Equivalence (max |logit diff|, must be <= 0.001 except folded): pb_eager vs pb_fused: 0.0e+00; lora_unmerged vs lora_merged: 1.2e-03; pb_pruned_all vs pb_pruned_all_merged: 8.1e-04; pb_eager vs pb_folded (approximation): 1.5e+00; pb_eager vs pb_folded_fit (approximation): 1.6e-01; lora_merged vs lora_merged_compiled: 5.6e-04; pb_eager vs pb_eager_compiled: 7.2e-04

Per-block dendrite ablation (val loss increase when that block's dendrite is removed):
block 0: -0.00004, block 1: -0.00001, block 2: -0.00000, block 3: +0.00001, block 4: +0.00001, block 5: +0.00007, block 6: +0.00000, block 7: -0.00005, block 8: -0.00000, block 9: -0.00000, block 10: -0.00004, block 11: -0.00012
