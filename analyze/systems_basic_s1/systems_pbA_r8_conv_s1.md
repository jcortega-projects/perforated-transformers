## Inference systems: pbA_r8_conv_s1 vs ctrl_pbA_r8_conv_s1 (NVIDIA A100-SXM4-80GB)

Rebuild verified: activation `sigmoid`, val 1.2272 vs recorded 1.2272. PAI-wrapped PB (in-training measurement, bs 8, 64 tokens): 691 ms = 10.79 ms/token.

| variant | val | test | BLEU | ms/tok bs1 | ms/tok bs8 | ms/tok bs32 | kernels/token | kernel-time/wall | prefill ms | model MiB | generate extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_unmerged | 1.2064 | 1.2346 | – | 8.51 | 8.90 | 9.00 | 398 | 0.30 | 18.6 | 476 | 61 |
| lora_merged | 1.2064 | 1.2346 | 61.60 | 9.85 | 9.58 | 9.33 | 350 | 0.21 | 17.9 | 475 | 61 |
| pb_eager | 1.2272 | 1.2569 | 62.66 | 11.71 | 13.32 | 11.95 | 446 | 0.25 | 18.9 | 476 | 61 |
| pb_fused | 1.2272 | 1.2569 | – | 11.76 | 11.76 | 11.83 | 434 | 0.23 | 18.8 | 476 | 61 |
| pb_folded | 1.2273 | 1.2570 | 62.65 | 9.06 | 9.08 | 9.32 | 350 | 0.22 | 18.0 | 475 | 61 |
| pb_folded_fit | 1.2272 | 1.2569 | 62.66 | 9.64 | 9.52 | 9.20 | 350 | 0.21 | 17.9 | 475 | 61 |
| pb_pruned_3 | 1.2272 | 1.2568 | 62.59 | 11.11 | 11.02 | 10.99 | 410 | 0.26 | 18.7 | 476 | 61 |
| pb_pruned_6 | 1.2272 | 1.2568 | 62.70 | 11.07 | 11.49 | 11.25 | 422 | 0.26 | 18.8 | 476 | 61 |
| pb_pruned_all_merged | 1.2272 | 1.2569 | 62.61 | 9.02 | 9.04 | 9.10 | 350 | 0.22 | 17.9 | 475 | 61 |

PAI-wrapped PB (timed in train.py, same method, compare only if the PB run trained on this GPU type: NVIDIA A100-SXM4-80GB): bs1 10.48 ms/tok = 0.89x pb_eager; bs8 11.08 ms/tok = 0.83x pb_eager; bs32 11.01 ms/tok = 0.92x pb_eager

Slowdown vs lora_merged (decode ms/token ratio): lora_unmerged: bs1 0.86x, bs8 0.93x, bs32 0.97x; pb_eager: bs1 1.19x, bs8 1.39x, bs32 1.28x; pb_fused: bs1 1.19x, bs8 1.23x, bs32 1.27x; pb_folded: bs1 0.92x, bs8 0.95x, bs32 1.00x; pb_folded_fit: bs1 0.98x, bs8 0.99x, bs32 0.99x; pb_pruned_3: bs1 1.13x, bs8 1.15x, bs32 1.18x; pb_pruned_6: bs1 1.12x, bs8 1.20x, bs32 1.21x; pb_pruned_all_merged: bs1 0.92x, bs8 0.94x, bs32 0.98x

Decode ms/token = (generate 64 tokens - generate 1 token) / 63, so prefill is excluded. kernel-time/wall = summed GPU kernel time per decode token / decode time measured without the profiler (bs 8, same token count). Low = the GPU waits on the CPU. model MiB = this model's own weights; generate extra MiB = memory a generate() call needs on top (KV cache, activations).

Equivalence (max |logit diff|, must be <= 0.001 except folded): pb_eager vs pb_fused: 0.0e+00; lora_unmerged vs lora_merged: 1.0e-03; pb_pruned_all vs pb_pruned_all_merged: 8.7e-04; pb_eager vs pb_folded (approximation): 7.3e-01; pb_eager vs pb_folded_fit (approximation): 1.2e-01

Per-block dendrite ablation (val loss increase when that block's dendrite is removed):
block 0: -0.00002, block 1: -0.00000, block 2: +0.00000, block 3: +0.00001, block 4: -0.00002, block 5: +0.00001, block 6: +0.00002, block 7: +0.00000, block 8: +0.00001, block 9: -0.00000, block 10: -0.00003, block 11: +0.00001
