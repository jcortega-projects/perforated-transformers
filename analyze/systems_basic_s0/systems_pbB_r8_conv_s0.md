## Inference systems: pbB_r8_conv_s0 vs ctrl_pbB_r8_conv_s0 (NVIDIA A100-SXM4-80GB)

Rebuild verified: activation `sigmoid`, val 1.2294 vs recorded 1.2294. PAI-wrapped PB (in-training measurement, bs 8, 64 tokens): 689 ms = 10.76 ms/token.

| variant | val | test | BLEU | ms/tok bs1 | ms/tok bs8 | ms/tok bs32 | kernels/token | kernel-time/wall | prefill ms | model MiB | generate extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_unmerged | 1.1961 | 1.2218 | – | 14.00 | 14.31 | 14.31 | 398 | 0.22 | 23.0 | 476 | 61 |
| lora_merged | 1.1961 | 1.2218 | 62.35 | 14.55 | 14.89 | 14.64 | 350 | 0.14 | 18.4 | 475 | 61 |
| pb_eager | 1.2294 | 1.2582 | 62.27 | 18.58 | 19.91 | 20.43 | 446 | 0.17 | 22.2 | 477 | 61 |
| pb_fused | 1.2294 | 1.2582 | – | 19.59 | 20.17 | 19.01 | 446 | 0.16 | 21.7 | 477 | 61 |
| pb_folded | 1.2292 | 1.2583 | 62.41 | 14.70 | 14.74 | 14.63 | 350 | 0.15 | 18.4 | 475 | 61 |
| pb_folded_fit | 1.2294 | 1.2583 | 62.20 | 14.63 | 15.36 | 14.95 | 350 | 0.14 | 18.5 | 475 | 61 |
| pb_pruned_3 | 1.2306 | 1.2586 | 62.09 | 17.90 | 19.15 | 18.08 | 410 | 0.16 | 20.9 | 476 | 61 |
| pb_pruned_6 | 1.2298 | 1.2584 | 62.72 | 18.12 | 18.27 | 18.23 | 422 | 0.17 | 22.3 | 476 | 61 |
| pb_pruned_all_merged | 1.2323 | 1.2600 | 61.96 | 14.65 | 15.14 | 15.06 | 350 | 0.14 | 18.4 | 475 | 61 |

PAI-wrapped PB (timed in train.py, same method, compare only if the PB run trained on this GPU type: NVIDIA A100-SXM4-80GB): bs1 10.52 ms/tok = 0.57x pb_eager; bs8 10.71 ms/tok = 0.54x pb_eager; bs32 10.81 ms/tok = 0.53x pb_eager

Slowdown vs lora_merged (decode ms/token ratio): lora_unmerged: bs1 0.96x, bs8 0.96x, bs32 0.98x; pb_eager: bs1 1.28x, bs8 1.34x, bs32 1.40x; pb_fused: bs1 1.35x, bs8 1.35x, bs32 1.30x; pb_folded: bs1 1.01x, bs8 0.99x, bs32 1.00x; pb_folded_fit: bs1 1.01x, bs8 1.03x, bs32 1.02x; pb_pruned_3: bs1 1.23x, bs8 1.29x, bs32 1.24x; pb_pruned_6: bs1 1.25x, bs8 1.23x, bs32 1.25x; pb_pruned_all_merged: bs1 1.01x, bs8 1.02x, bs32 1.03x

Decode ms/token = (generate 64 tokens - generate 1 token) / 63, so prefill is excluded. kernel-time/wall = summed GPU kernel time per decode token / decode time measured without the profiler (bs 8, same token count). Low = the GPU waits on the CPU. model MiB = this model's own weights; generate extra MiB = memory a generate() call needs on top (KV cache, activations).

Equivalence (max |logit diff|, must be <= 0.001 except folded): pb_eager vs pb_fused: 0.0e+00; lora_unmerged vs lora_merged: 7.5e-04; pb_pruned_all vs pb_pruned_all_merged: 1.8e-03; pb_eager vs pb_folded (approximation): 4.7e+00; pb_eager vs pb_folded_fit (approximation): 3.5e+00

Per-block dendrite ablation (val loss increase when that block's dendrite is removed):
block 0: +0.00002, block 1: -0.00005, block 2: +0.00018, block 3: +0.00011, block 4: +0.00005, block 5: +0.00019, block 6: +0.00039, block 7: +0.00018, block 8: +0.00031, block 9: +0.00040, block 10: +0.00012, block 11: +0.00023
