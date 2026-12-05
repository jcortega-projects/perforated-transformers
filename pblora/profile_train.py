"""Training-side systems profile: where does PB's training overhead come from?

  python profile_train.py --out <dir>            (real GPT-2; needs a GPU + PB licence env vars)

Profiles the SAME LoRA r8 model, same batches, in four modes:
  lora        plain LoRA (PAI never imported)
  pb_n        PAI-wrapped, LoRA-training phase, no dendrite yet (cost of PAI's wrappers/hooks)
  pb_p        dendrite-training phase (forced with force_switch=True; LoRA frozen, candidates train)
  pb_n_dend   LoRA-training phase again, now with 1 integrated dendrite
For each mode: ms/step, tokens/s, peak memory, and from torch.profiler per step:
  CUDA kernels launched, GPU->CPU syncs (cudaStreamSynchronize / cudaDeviceSynchronize),
  device->host copies, aten::item calls, and CPU time vs GPU time.
Also: one PAI report call profiled with cProfile (what dominates it), and checkpoint cost:
full-model torch.save vs adapter-only torch.save.
"""
import argparse
import cProfile
import io
import json
import os
import pstats
import time
from types import SimpleNamespace

import torch

SYNC_OPS = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def batches(loader, n, device):
    it, out = iter(loader), []
    for _ in range(n):
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader); b = next(it)
        out.append({k: v.to(device) for k, v in b.items()})
    return out


def train_steps(model, opt, data):
    """Same per-step work as train.py's loop, including its two GPU->CPU syncs per step
    (loss.item() and the token count), so the profile matches the workload that was timed."""
    losses, tokens = [], 0
    for b in data:
        opt.zero_grad(set_to_none=True)
        loss = model(**b).loss
        loss.backward()
        opt.step()
        losses.append(loss.item())
        tokens += int(b["attention_mask"].sum())
    return losses, tokens


def _adapter_params(model):
    """LoRA / candidate / dendrite parameters (everything adapter-side), by name."""
    return {n: p for n, p in model.named_parameters()
            if any(s in n for s in (".A.", ".B.", "candidate", "dendrite"))}


def _group(n):
    return "candidate" if "candidate" in n else ("dendrite" if "dendrite" in n else "lora")


def measure(name, model, make_opt, data, warmup, prof_steps):
    model.train()
    opt = make_opt(model)
    before = {n: p.detach().clone() for n, p in _adapter_params(model).items()}
    train_steps(model, opt, data[:warmup])
    changes = {}
    for n, p in _adapter_params(model).items():
        if n in before:
            g = _group(n)
            changes[g] = max(changes.get(g, 0.0), float((p.detach() - before[n]).abs().max()))
    del before
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    timed = data[warmup:]
    sync(); t = time.perf_counter()
    train_steps(model, opt, timed)
    sync(); ms = (time.perf_counter() - t) * 1000 / len(timed)
    tokens = sum(int(b["attention_mask"].sum()) for b in timed) / len(timed)
    r = dict(ms_per_step=ms, tokens_per_s=tokens / ms * 1000, param_change_warmup=changes,
             peak_gib=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
             trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))

    from torch.profiler import profile, ProfilerActivity
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    with profile(activities=acts) as prof:
        train_steps(model, opt, data[:prof_steps])
        sync()
    ka = prof.key_averages()
    per = lambda x: x / prof_steps
    r["kernels_per_step"] = per(sum(e.count for e in ka if e.device_type.name == "CUDA")) \
        if torch.cuda.is_available() else None
    r["syncs_per_step"] = per(sum(e.count for e in ka if e.key in SYNC_OPS))
    r["d2h_copies_per_step"] = per(sum(e.count for e in ka if e.key == "aten::_local_scalar_dense"
                                       or "DtoH" in e.key or "Memcpy DtoH" in e.key))
    r["item_calls_per_step"] = per(sum(e.count for e in ka if e.key == "aten::item"))
    r["cpu_ms_per_step"] = per(sum(e.self_cpu_time_total for e in ka) / 1000)
    r["gpu_ms_per_step"] = per(sum(getattr(e, "self_device_time_total", 0) for e in ka
                                   if e.device_type.name == "CUDA") / 1000) \
        if torch.cuda.is_available() else None
    r["top_cpu_ops"] = [(e.key, round(e.self_cpu_time_total / 1000 / prof_steps, 3))
                        for e in sorted(ka, key=lambda e: -e.self_cpu_time_total)[:8]]
    print(name, json.dumps({k: v for k, v in r.items() if k != "top_cpu_ops"}))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--prof_steps", type=int, default=5)
    ap.add_argument("--scratch", default="/content/pai_profile_scratch")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--allow_gd", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.scratch, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel
    from lora import apply_lora
    from train import build_data
    cfg = SimpleNamespace(tiny=a.tiny, model="openai-community/gpt2", n_train=2000, n_val=64, n_test=8,
                          bs=8, seed=0)
    _, train_loader, val_loader, _, _, _ = build_data(cfg, device)
    data = batches(train_loader, a.warmup + a.steps, device)

    def fresh():
        torch.manual_seed(0)
        m = (GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=64, n_head=2, vocab_size=512, n_positions=128,
                                        bos_token_id=0, eos_token_id=0)) if a.tiny
             else AutoModelForCausalLM.from_pretrained(cfg.model))
        m.config.use_cache = False
        paths = apply_lora(m, 8, 16, ("attn.c_attn",), range(2 if a.tiny else 12))
        return m, paths

    plain_opt = lambda m: torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4)
    res = {}
    m, _ = fresh()
    res["lora"] = measure("lora", m.to(device), plain_opt, data, a.warmup, a.prof_steps)

    # checkpoint cost (same model): full state_dict vs adapter-only
    def save_ms(sd, path):
        sync(); t = time.perf_counter(); torch.save(sd, path); return (time.perf_counter() - t) * 1000
    full_sd = m.state_dict()
    adapter_sd = {k: v for k, v in full_sd.items() if ".A." in k or ".B." in k
                  or k.endswith(".A.weight") or k.endswith(".B.weight")}
    res["checkpoint"] = dict(
        full_ms=save_ms(full_sd, os.path.join(a.scratch, "full.pt")),
        full_mb=os.path.getsize(os.path.join(a.scratch, "full.pt")) / 2**20,
        adapter_ms=save_ms(adapter_sd, os.path.join(a.scratch, "adapter.pt")),
        adapter_mb=os.path.getsize(os.path.join(a.scratch, "adapter.pt")) / 2**20)
    print("checkpoint", res["checkpoint"])
    del m

    # ---- PAI modes ----------------------------------------------------------------------
    os.chdir(a.scratch)
    import pb_setup
    m, paths = fresh()
    m = pb_setup.setup_pb(m, pb_setup.pb_target_ids(paths, "A"), "pai_profile", patience=3,
                          require_pb=not a.allow_gd, max_dendrites=3)
    m = m.to(device)
    pb_opt = lambda mm: pb_setup.make_pb_optimizer(mm, 2e-4)
    res["pb_n"] = measure("pb_n", m, pb_opt, data, a.warmup, a.prof_steps)

    from data import eval_loss
    # one normal report call (score improves -> PAI saves best_model): profile what it spends time on
    score = eval_loss(m, val_loader, device) - 1.0          # validation OUTSIDE the timed region
    pr = cProfile.Profile()
    sync(); t = time.perf_counter()
    pr.enable(); m, _, _ = pb_setup.report(score, m); pr.disable()
    sync(); rep_ms = (time.perf_counter() - t) * 1000
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(12)
    res["report_call"] = dict(ms=rep_ms, cprofile_top=s.getvalue()[-3000:])
    print(f"report call {rep_ms:.0f} ms")

    from perforatedai import globals_perforatedai as GPA
    for target, want in (("pb_p", "p"), ("pb_n_dend", "n")):
        m, restructured, _ = GPA.pai_tracker.add_validation_score(
            eval_loss(m, val_loader, device), m, force_switch=True)
        m = m.to(device)
        mode, integrated = pb_setup.tracker_state()
        res[f"{target}_mode"], res[f"{target}_integrated"] = mode, integrated
        if not a.allow_gd:      # licensed PB: the forced switches must land where we think they do
            assert mode == want, f"{target}: expected PAI mode '{want}', got '{mode}'"

        res[target] = measure(target, m, pb_opt, data, a.warmup, a.prof_steps)
        ch = res[target]["param_change_warmup"]
        if not a.allow_gd and target == "pb_p":   # p phase: LoRA frozen, candidates training
            assert ch.get("lora", 0.0) == 0.0, f"pb_p: LoRA weights changed ({ch})"
            assert max(ch.get("candidate", 0.0), ch.get("dendrite", 0.0)) > 0, f"pb_p: candidates did not train ({ch})"
        # PAI's 'integrated' counter lags (train.py logs show it at 0 while dendrite weights already train),
        # so check the dendrite itself: after the p->n switch its weights must exist and be trained
        if not a.allow_gd and target == "pb_n_dend":
            assert ch.get("dendrite", 0.0) > 0, f"pb_n_dend: dendrite weights did not train ({ch})"

    json.dump(res, open(os.path.join(a.out, "profile_train.json"), "w"), indent=1)
    cols = ["ms_per_step", "tokens_per_s", "kernels_per_step", "syncs_per_step", "d2h_copies_per_step",
            "item_calls_per_step", "cpu_ms_per_step", "gpu_ms_per_step", "peak_gib", "trainable_params"]
    f = lambda v: "–" if v is None else (f"{v:,.1f}" if isinstance(v, float) else f"{v:,}")
    lines = ["## Training profile (per optimizer step, batch 8)", "",
             "| mode | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for k in ("lora", "pb_n", "pb_p", "pb_n_dend"):
        lines.append(f"| {k} | " + " | ".join(f(res[k].get(c)) for c in cols) + " |")
    c = res["checkpoint"]
    lines += ["", f"PAI report call (with best-model save): {res['report_call']['ms']:.0f} ms",
              f"Checkpoint: full model {c['full_mb']:.0f} MB in {c['full_ms']:.0f} ms vs adapter-only "
              f"{c['adapter_mb']:.2f} MB in {c['adapter_ms']:.1f} ms",
              f"Modes reached after force_switch: p-phase='{res.get('pb_p_mode')}', "
              f"after second switch='{res.get('pb_n_dend_mode')}' (dendrites integrated: {res.get('pb_n_dend_integrated')})",
              f"Adapter parameter change during warm-up steps: " + "; ".join(
                  f"{k}: {res[k]['param_change_warmup']}" for k in ("lora", "pb_n", "pb_p", "pb_n_dend"))]
    open(os.path.join(a.out, "profile_train.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
