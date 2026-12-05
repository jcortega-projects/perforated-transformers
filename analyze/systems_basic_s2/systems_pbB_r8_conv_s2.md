## Inference systems: pbB_r8_conv_s2 vs ctrl_pbB_r8_conv_s2 (NVIDIA A100-SXM4-80GB)

Rebuild verified: activation `sigmoid`, val 1.2450 vs recorded 1.2450. PAI-wrapped PB (in-training measurement, bs 8, 64 tokens): 699 ms = 10.92 ms/token.

| variant | val | test | BLEU | ms/tok bs1 | ms/tok bs8 | ms/tok bs32 | kernels/token | kernel-time/wall | prefill ms | model MiB | generate extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_unmerged | 1.2210 | 1.2466 | – | 8.57 | 9.03 | 9.09 | 398 | 0.30 | 18.5 | 476 | 61 |
| lora_merged | 1.2210 | 1.2466 | 61.62 | 8.69 | 9.13 | 9.20 | 350 | 0.22 | 18.7 | 475 | 61 |
| pb_eager | 1.2450 | 1.2703 | 62.51 | 11.94 | 11.66 | 11.65 | 446 | 0.24 | 19.2 | 477 | 61 |
| pb_fused | 1.2450 | 1.2703 | – | 11.39 | 11.71 | 11.71 | 446 | 0.24 | 19.2 | 477 | 61 |
| pb_folded | 1.2450 | 1.2706 | 62.91 | 8.93 | 10.00 | 10.78 | 350 | 0.20 | 18.0 | 475 | 61 |
| pb_folded_fit | 1.2451 | 1.2705 | 62.44 | 9.08 | 9.28 | 9.26 | 350 | 0.22 | 18.1 | 475 | 61 |
| pb_pruned_3 | 1.2468 | 1.2706 | 61.56 | 10.61 | 11.15 | 10.85 | 410 | 0.24 | 18.9 | 476 | 61 |
| pb_pruned_6 | 1.2455 | 1.2697 | 61.99 | 11.22 | 11.36 | 11.25 | 422 | 0.24 | 18.9 | 476 | 61 |
| pb_pruned_all_merged | 1.2497 | 1.2732 | 61.03 | 9.34 | 9.41 | 9.25 | 350 | 0.21 | 17.9 | 475 | 61 |

PAI-wrapped PB (timed in train.py, same method, compare only if the PB run trained on this GPU type: NVIDIA A100-SXM4-80GB): bs1 10.64 ms/tok = 0.89x pb_eager; bs8 10.81 ms/tok = 0.93x pb_eager; bs32 10.87 ms/tok = 0.93x pb_eager

Slowdown vs lora_merged (decode ms/token ratio): lora_unmerged: bs1 0.99x, bs8 0.99x, bs32 0.99x; pb_eager: bs1 1.37x, bs8 1.28x, bs32 1.27x; pb_fused: bs1 1.31x, bs8 1.28x, bs32 1.27x; pb_folded: bs1 1.03x, bs8 1.09x, bs32 1.17x; pb_folded_fit: bs1 1.05x, bs8 1.02x, bs32 1.01x; pb_pruned_3: bs1 1.22x, bs8 1.22x, bs32 1.18x; pb_pruned_6: bs1 1.29x, bs8 1.24x, bs32 1.22x; pb_pruned_all_merged: bs1 1.08x, bs8 1.03x, bs32 1.01x

Decode ms/token = (generate 64 tokens - generate 1 token) / 63, so prefill is excluded. kernel-time/wall = summed GPU kernel time per decode token / decode time measured without the profiler (bs 8, same token count). Low = the GPU waits on the CPU. model MiB = this model's own weights; generate extra MiB = memory a generate() call needs on top (KV cache, activations).

Equivalence (max |logit diff|, must be <= 0.001 except folded): pb_eager vs pb_fused: 0.0e+00; lora_unmerged vs lora_merged: 2.0e-03; pb_pruned_all vs pb_pruned_all_merged: 6.1e-04; pb_eager vs pb_folded (approximation): 1.9e+00; pb_eager vs pb_folded_fit (approximation): 3.3e+00

Per-block dendrite ablation (val loss increase when that block's dendrite is removed):
block 0: -0.00015, block 1: -0.00004, block 2: +0.00015, block 3: +0.00026, block 4: +0.00042, block 5: +0.00014, block 6: +0.00059, block 7: +0.00019, block 8: +0.00036, block 9: +0.00044, block 10: +0.00021, block 11: +0.00008
