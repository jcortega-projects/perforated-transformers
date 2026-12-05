# PB + LoRA on GPT-2 (E2E NLG)

**Question:** Does adding Perforated Backpropagation (PB) dendrites to LoRA improve GPT-2 fine-tuning
compared with plain LoRA at the same parameter and compute budget? And where in the adapter and in
the model does it help?

## Files

| file | what it does |
|---|---|
| `lora.py` | LoRA wrapper for GPT-2's `Conv1D`, injection into chosen sublayers/blocks, merging, parameter arithmetic (`python lora.py` prints the matched ranks) |
| `test_vs_peft.py` | trains our LoRA and Hugging Face PEFT side by side (same init, batches, dropout masks); every difference must be ~0 |
| `test_lora.py` | 4 offline checks: B=0 gives the original model, correct param count, frozen backbone stays bit-identical, merged model matches |
| `data.py` | E2E NLG loading (`MR || text<eos>`, loss on the text only), validation loss, greedy decoding + multi-reference BLEU |
| `pb_setup.py` | PB config from your working notebook (explicit A/B module ids, `[-1,-1,0]`, fixed schedule) + reduced checkpoint saving |
| `train.py` | one run: rounds of 50 steps → val loss → (PB) report to tracker → new optimizer on phase change; logs time, memory, latency to JSON |
| `run_matrix.py` | the run list (tiers), one process per run, skips finished runs, LoRA controls copy PB's round budget and reset points |
| `analyze.py` | tables: all configs (mean ± std), and PB − LoRA paired by seed under 4 fairness rules |
| `analyze_conv.py` | tables for the corrected protocol (Tier 5): PB vs step/reset/rollback-matched control, r10, dendrite ablation |
| `dendrite_lora.py` | plain-PyTorch PB-on-LoRA layer (no PAI at inference): eager, fused [A;Ad] GEMM, fold (linearised dendrite merged into W), pruning |
| `systems_bench.py` | inference systems: verifies the rebuild reproduces the recorded loss, per-block ablation, then quality + decode ms/token (bs 1/8/32), kernels/token, prefill, memory for LoRA merged/unmerged and PB eager/fused/pruned/folded |
| `profile_train.py` | training systems: ms/step, kernels, GPU->CPU syncs, .item() calls, CPU vs GPU time for LoRA vs PB (LoRA phase / forced dendrite phase / with dendrite); PAI report call cProfile; full vs adapter-only checkpoint cost |
| `run_colab.ipynb` | thin runner: install → licence → tests → timing gate → tiers → tables |

## Fixed setup (same for every run)

GPT-2 small, FP32, AdamW lr 2e-4 (no decay), batch 8, alpha/rank = 2. Data: full train set (42,061 rows),
500 val rows, 300 unique test MRs (all references) for BLEU. Fixed subsets for all runs; the
seed changes the init and the batch order.
Round = 100 steps, then a validation check. Plateau = 3 rounds in a row without a 0.1% improvement
(PAI's own improvement test). PB (original procedure, `DOING_HISTORY`): train LoRA to a plateau →
reload best → dendrite phase (length decided by PB) → train again to a plateau → repeat; stop when a
new dendrite no longer improves; capped at 1 dendrite per layer for the time budget (`--dendrites`). The dendrite phase
uses PB's own defaults (ends after 2 rounds without candidate improvement, at most as long as the LoRA phase).
`lora_r8` is not a separate run: each PB run records plain LoRA (val loss + BLEU) at its first switch, where the two are identical. Plain LoRA: train to a plateau, keep the best round.

## Runs

| tier | runs | answers |
|---|---|---|
| 0 | `pbA_r8_s0` alone | is the PAI report call fast now? |
| 1 (×3 seeds) | pbA_r8, pbB_r8, lora_r8, lora_r10, lora_r15, lora_r8_restart | does PB beat converged LoRA, at equal params, and vs LoRA given the same restarts? |
| 2 (seed 0) | pbAB_r8 + lora_r17; pbA on blocks 0-3 / 4-7 / 8-11; LoRA on attn+fc with PB on attn vs fc | where does it help? |
| 3 (seed 0) | pbA with dendrite LR ×10 | are dendrites just learning too slowly? |
