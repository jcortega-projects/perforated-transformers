## Inference systems: pbB_r8_conv_s1 vs ctrl_pbB_r8_conv_s1 (NVIDIA A100-SXM4-80GB)

Rebuild verified: activation `sigmoid`, val 1.2213 vs recorded 1.2213. PAI-wrapped PB (in-training measurement, bs 8, 64 tokens): 967 ms = 15.10 ms/token.

| variant | val | test | BLEU | ms/tok bs1 | ms/tok bs8 | ms/tok bs32 | kernels/token | kernel-time/wall | prefill ms | model MiB | generate extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_unmerged | 1.1897 | 1.2140 | – | 8.89 | 11.06 | 9.47 | 398 | 0.24 | 18.5 | 476 | 61 |
| lora_merged | 1.1897 | 1.2140 | 63.22 | 9.53 | 9.18 | 8.65 | 350 | 0.22 | 17.9 | 475 | 61 |
| pb_eager | 1.2213 | 1.2487 | 64.48 | 11.46 | 11.67 | 11.19 | 446 | 0.24 | 19.5 | 477 | 61 |
| pb_fused | 1.2213 | 1.2487 | – | 11.32 | 11.35 | 11.30 | 446 | 0.25 | 19.1 | 477 | 61 |
| pb_folded | 1.2214 | 1.2489 | 64.16 | 8.83 | 8.92 | 8.88 | 350 | 0.22 | 17.9 | 475 | 61 |
| pb_folded_fit | 1.2211 | 1.2488 | 64.30 | 9.11 | 8.85 | 8.96 | 350 | 0.23 | 17.9 | 475 | 61 |
| pb_pruned_3 | 1.2218 | 1.2491 | 63.51 | 10.22 | 10.85 | 10.56 | 410 | 0.25 | 18.7 | 476 | 61 |
| pb_pruned_6 | 1.2212 | 1.2488 | 63.69 | 10.52 | 10.82 | 10.69 | 422 | 0.25 | 18.8 | 476 | 61 |
| pb_pruned_all_merged | 1.2231 | 1.2501 | 63.19 | 8.80 | 8.96 | 8.98 | 350 | 0.22 | 17.9 | 475 | 61 |

PAI-wrapped PB (timed in train.py, same method, compare only if the PB run trained on this GPU type: NVIDIA A100-SXM4-80GB): bs1 15.31 ms/tok = 1.34x pb_eager; bs8 14.64 ms/tok = 1.25x pb_eager; bs32 14.23 ms/tok = 1.27x pb_eager

Slowdown vs lora_merged (decode ms/token ratio): lora_unmerged: bs1 0.93x, bs8 1.20x, bs32 1.10x; pb_eager: bs1 1.20x, bs8 1.27x, bs32 1.29x; pb_fused: bs1 1.19x, bs8 1.24x, bs32 1.31x; pb_folded: bs1 0.93x, bs8 0.97x, bs32 1.03x; pb_folded_fit: bs1 0.96x, bs8 0.96x, bs32 1.04x; pb_pruned_3: bs1 1.07x, bs8 1.18x, bs32 1.22x; pb_pruned_6: bs1 1.10x, bs8 1.18x, bs32 1.24x; pb_pruned_all_merged: bs1 0.92x, bs8 0.98x, bs32 1.04x

Decode ms/token = (generate 64 tokens - generate 1 token) / 63, so prefill is excluded. kernel-time/wall = summed GPU kernel time per decode token / decode time measured without the profiler (bs 8, same token count). Low = the GPU waits on the CPU. model MiB = this model's own weights; generate extra MiB = memory a generate() call needs on top (KV cache, activations).

Equivalence (max |logit diff|, must be <= 0.001 except folded): pb_eager vs pb_fused: 0.0e+00; lora_unmerged vs lora_merged: 1.3e-03; pb_pruned_all vs pb_pruned_all_merged: 1.6e-03; pb_eager vs pb_folded (approximation): 9.0e+00; pb_eager vs pb_folded_fit (approximation): 5.2e+00

Per-block dendrite ablation (val loss increase when that block's dendrite is removed):
block 0: -0.00012, block 1: -0.00005, block 2: +0.00005, block 3: +0.00009, block 4: +0.00021, block 5: +0.00007, block 6: +0.00019, block 7: +0.00017, block 8: +0.00035, block 9: +0.00014, block 10: +0.00002, block 11: -0.00006
