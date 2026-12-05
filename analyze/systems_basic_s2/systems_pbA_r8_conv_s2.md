## Inference systems: pbA_r8_conv_s2 vs ctrl_pbA_r8_conv_s2 (NVIDIA A100-SXM4-80GB)

Rebuild verified: activation `sigmoid`, val 1.2710 vs recorded 1.2710. PAI-wrapped PB (in-training measurement, bs 8, 64 tokens): 851 ms = 13.29 ms/token.

| variant | val | test | BLEU | ms/tok bs1 | ms/tok bs8 | ms/tok bs32 | kernels/token | kernel-time/wall | prefill ms | model MiB | generate extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_unmerged | 1.2423 | 1.2688 | – | 8.62 | 8.46 | 8.29 | 398 | 0.32 | 18.5 | 476 | 61 |
| lora_merged | 1.2423 | 1.2688 | 62.84 | 8.89 | 8.91 | 8.86 | 350 | 0.23 | 17.9 | 475 | 61 |
| pb_eager | 1.2710 | 1.2977 | 62.65 | 11.16 | 11.35 | 11.56 | 446 | 0.29 | 18.9 | 476 | 61 |
| pb_fused | 1.2710 | 1.2977 | – | 11.11 | 11.28 | 11.18 | 434 | 0.24 | 18.8 | 476 | 61 |
| pb_folded | 1.2710 | 1.2977 | 62.58 | 8.89 | 9.15 | 9.02 | 350 | 0.22 | 18.5 | 475 | 61 |
| pb_folded_fit | 1.2710 | 1.2977 | 62.62 | 8.82 | 11.55 | 8.97 | 350 | 0.17 | 17.9 | 475 | 61 |
| pb_pruned_3 | 1.2706 | 1.2973 | 62.59 | 11.24 | 10.77 | 11.00 | 410 | 0.26 | 18.6 | 476 | 61 |
| pb_pruned_6 | 1.2706 | 1.2973 | 62.69 | 10.88 | 11.08 | 10.95 | 422 | 0.27 | 18.7 | 476 | 61 |
| pb_pruned_all_merged | 1.2706 | 1.2974 | 62.48 | 9.21 | 9.17 | 8.92 | 350 | 0.22 | 17.9 | 475 | 61 |

PAI-wrapped PB (timed in train.py, same method, compare only if the PB run trained on this GPU type: NVIDIA A100-SXM4-80GB): bs1 12.83 ms/tok = 1.15x pb_eager; bs8 13.07 ms/tok = 1.15x pb_eager; bs32 13.29 ms/tok = 1.15x pb_eager

Slowdown vs lora_merged (decode ms/token ratio): lora_unmerged: bs1 0.97x, bs8 0.95x, bs32 0.94x; pb_eager: bs1 1.26x, bs8 1.27x, bs32 1.31x; pb_fused: bs1 1.25x, bs8 1.27x, bs32 1.26x; pb_folded: bs1 1.00x, bs8 1.03x, bs32 1.02x; pb_folded_fit: bs1 0.99x, bs8 1.30x, bs32 1.01x; pb_pruned_3: bs1 1.27x, bs8 1.21x, bs32 1.24x; pb_pruned_6: bs1 1.22x, bs8 1.24x, bs32 1.24x; pb_pruned_all_merged: bs1 1.04x, bs8 1.03x, bs32 1.01x

Decode ms/token = (generate 64 tokens - generate 1 token) / 63, so prefill is excluded. kernel-time/wall = summed GPU kernel time per decode token / decode time measured without the profiler (bs 8, same token count). Low = the GPU waits on the CPU. model MiB = this model's own weights; generate extra MiB = memory a generate() call needs on top (KV cache, activations).

Equivalence (max |logit diff|, must be <= 0.001 except folded): pb_eager vs pb_fused: 0.0e+00; lora_unmerged vs lora_merged: 6.6e-04; pb_pruned_all vs pb_pruned_all_merged: 1.7e-03; pb_eager vs pb_folded (approximation): 3.1e-01; pb_eager vs pb_folded_fit (approximation): 1.3e-01

Per-block dendrite ablation (val loss increase when that block's dendrite is removed):
block 0: -0.00015, block 1: -0.00001, block 2: +0.00001, block 3: +0.00002, block 4: +0.00002, block 5: +0.00003, block 6: -0.00002, block 7: -0.00003, block 8: -0.00007, block 9: -0.00003, block 10: -0.00009, block 11: -0.00001
