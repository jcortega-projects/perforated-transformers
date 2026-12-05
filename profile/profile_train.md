## Training profile (per optimizer step, batch 8)

| mode | ms_per_step | tokens_per_s | kernels_per_step | syncs_per_step | d2h_copies_per_step | item_calls_per_step | cpu_ms_per_step | gpu_ms_per_step | peak_gib | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|
| lora | 30.7 | 15,424.0 | 851.6 | 4.4 | 56.0 | 52.0 | 39.6 | 27.1 | 1.5 | 294,912 |
| pb_n | 44.5 | 10,642.0 | 970.6 | 64.4 | 176.0 | 112.0 | 42.3 | 27.2 | 2.0 | 294,912 |
| pb_p | 86.3 | 5,489.6 | 2,494.6 | 196.4 | 416.0 | 220.0 | 80.4 | 31.6 | 2.0 | 368,640 |
| pb_n_dend | 52.5 | 9,021.6 | 1,282.6 | 136.4 | 368.0 | 232.0 | 53.4 | 28.5 | 2.0 | 368,736 |

PAI report call (with best-model save): 2459 ms
Checkpoint: full model 476 MB in 501 ms vs adapter-only 1.13 MB in 4.3 ms
Modes reached after force_switch: p-phase='p', after second switch='n' (dendrites integrated: 0)
Adapter parameter change during warm-up steps: lora: {'lora': 0.0020284971687942743}; pb_n: {'lora': 0.002028515562415123, 'dendrite': 0.0}; pb_p: {'lora': 0.0, 'dendrite': 0.0, 'candidate': 0.002012533601373434}; pb_n_dend: {'lora': 0.0020014047622680664, 'dendrite': 0.0019453222630545497}
