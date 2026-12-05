"""One latency method for every model (PAI-wrapped inside train.py, rebuilt variants in systems_bench.py),
so their numbers can be compared directly: same prompts, same token counts, same batch sizes, same math.

decode ms/token = (time to generate N tokens - time to generate 1 token) / (N - 1)
    Generating 1 token = prefill + first token, so the difference is N-1 pure decode steps.
with_prefill ms/token = time to generate N tokens / N   (the old metric, kept for comparison)
Prompts: the first 16 tokens of validation examples 0..bs-1 (cycled if bs > #examples).
"""
import time

import torch


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def prompts(val_rows, bs, device, length=16):
    return torch.tensor([val_rows[i % len(val_rows)]["input_ids"][:length] for i in range(bs)],
                        device=device)


def gen(model, prompt, n):
    kw = dict(max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0,
              attention_mask=torch.ones_like(prompt))
    kw.update(getattr(model, "_gen_kw", {}))               # e.g. static cache for compiled models
    return model.generate(prompt, **kw)


def median_ms(fn, reps):
    times = []
    for _ in range(reps):
        sync(); t = time.perf_counter()
        fn()
        sync(); times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return times[len(times) // 2]


@torch.no_grad()
def decode_ms_per_token(model, prompt, new_tokens=64, reps=10, warmup=1):
    model.eval()
    for _ in range(warmup):                                # compiled models need >1 (compile, graph capture)
        gen(model, prompt, new_tokens); gen(model, prompt, 1)
    t_n = median_ms(lambda: gen(model, prompt, new_tokens), reps)
    t_1 = median_ms(lambda: gen(model, prompt, 1), reps)
    return dict(decode=(t_n - t_1) / (new_tokens - 1), with_prefill=t_n / new_tokens, t_1_ms=t_1,
                t_n_ms=t_n)


def ladder(model, val_rows, device, batch_sizes=(1, 8, 32), new_tokens=64, reps=10, warmup=1):
    """decode_ms_per_token at several batch sizes, keyed by batch size."""
    return {bs: decode_ms_per_token(model, prompts(val_rows, bs, device), new_tokens, reps, warmup)
            for bs in batch_sizes}
