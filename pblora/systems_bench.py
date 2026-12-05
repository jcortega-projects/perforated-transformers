"""Inference systems benchmark for a finished PB run vs its plain-LoRA control.

  python systems_bench.py --results <dir> --pb_run pbA_r8_conv_s0 --lora_run ctrl_pbA_r8_conv_s0

Steps
 1. VERIFY: rebuild the PB model in plain PyTorch from <pb_run>_adapter.pt and check it reproduces
    the validation loss the PB run recorded (tries sigmoid/tanh/identity; must match to --tol 1e-4),
    and, if the run saved reference logits (<run>_ref_logits.pt, current train.py), that the logits
    match to --logit_tol. Same checks for the LoRA run. Stops with an error if anything fails.
    Then checks that variants meant to compute the same function (fused, merged, compiled, pruned
    vs pruned+merged) give the same logits; a variant that fails is dropped from timing.
 2. Per-block dendrite ablation: which blocks' dendrites matter (val loss without each one).
 3. Variants, each with quality (val/test loss, optional BLEU) and speed:
      lora_unmerged, lora_merged            plain LoRA baselines
      pb_eager                              PB math, separate matmuls (PAI without its wrappers)
      pb_fused                              [A; Ad] in one matmul
      pb_pruned_k                           dendrites kept only in the k most useful blocks
      pb_folded                             dendrite linearised (Taylor at 0) and merged into W
      pb_folded_fit                         same, with a per-neuron least-squares line fitted on the
                                            z values seen on training batches (distribution-aware)
    Speed: decode ms/token at several batch sizes (KV cache, greedy, fixed length),
    prefill ms, peak inference memory, CUDA kernels launched per decoded token.
 4. Writes systems_<pb_run>.json and .md next to the results.
The PB run's own latency (measured with PAI's wrappers inside train.py) is shown for reference.
"""
import argparse
import copy
import json
import os
import time
from types import SimpleNamespace

import torch

from dendrite_lora import load_adapter, set_mode, fold_all, drop_dendrites, ACTS, fit_fold_coeffs
from latency import decode_ms_per_token, gen as _gen, median_ms as _median_ms, prompts
from lora import apply_lora


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build_base(cfg, device):
    from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel
    torch.manual_seed(cfg["seed"])                         # tiny models are random-init: same seed
    from train import rng_list
    blocks = rng_list(cfg["blocks"])
    if cfg.get("tiny"):                                    # identical to train.py's tiny model
        m = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=64, n_head=2, vocab_size=512,
                                       n_positions=128, bos_token_id=0, eos_token_id=0))
        blocks = [b for b in blocks if b < 2]
    else:
        m = AutoModelForCausalLM.from_pretrained(cfg["model"])
    apply_lora(m, cfg["rank"], cfg["alpha"], cfg["sublayers"].split(","), blocks)
    return m.to(device).eval()


def build(cfg, state, device, act="sigmoid", dendrites=True):
    m = build_base(cfg, device)
    paths = load_adapter(m, {k: v.to(device) for k, v in state.items()}, cfg["rank"], cfg["alpha"],
                         act, dendrites)
    return m.eval(), paths


@torch.no_grad()
def prefill_ms(model, ids, reps):
    model(ids)
    return _median_ms(lambda: model(ids), reps)


@torch.no_grad()
def kernels_per_token(model, prompt, new_tokens):
    """CUDA kernels and summed GPU kernel time per DECODE token (prefill removed by profiling N and 1
    tokens and taking the difference). Use the same N as the latency measurement.
    Note: summed kernel durations are not true utilisation if kernels overlap (different streams);
    in this single-stream decode they rarely do, but the ratio built from it is labelled
    'kernel-time / wall-time', not 'GPU utilisation'."""
    if not torch.cuda.is_available():
        return dict(kernels_per_token=None, gpu_us_per_token=None)
    from torch.profiler import profile, ProfilerActivity

    def prof(n):
        _gen(model, prompt, n)
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            _gen(model, prompt, n)
        ev = [e for e in p.key_averages() if e.device_type.name == "CUDA"]
        return sum(e.count for e in ev), sum(e.self_device_time_total for e in ev)
    k_n, us_n = prof(new_tokens)
    k_1, us_1 = prof(1)
    return dict(kernels_per_token=(k_n - k_1) / (new_tokens - 1),
                gpu_us_per_token=(us_n - us_1) / (new_tokens - 1))


@torch.no_grad()
def max_logit_diff(m1, m2, batch):
    """Largest absolute difference between two models' logits on the same batch (output-level check)."""
    for m in (m1, m2):
        m.eval()
    l1 = m1(**batch).logits.float()
    return float((l1 - m2(**batch).logits.float()).abs().max()), float(l1.abs().max())


def compiled(model, prompt):
    """S5: torch.compile the forward pass. Tries 'reduce-overhead' (CUDA Graphs) with a static KV
    cache first, then plain compile. Returns (model, how) or (None, error message)."""
    attempts = [("reduce-overhead+static_cache", dict(mode="reduce-overhead"), {"cache_implementation": "static"}),
                ("default+dynamic_cache", dict(), {})]
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    errors = []
    for how, ckw, gkw in attempts:
        try:
            m = copy.deepcopy(model)
            m.forward = torch.compile(m.forward, **ckw)
            m._gen_kw = gkw
            with torch.no_grad():
                m.generate(prompt, max_new_tokens=4, min_new_tokens=4, do_sample=False, pad_token_id=0,
                           attention_mask=torch.ones_like(prompt), **gkw)
            return m, how
        except Exception as e:                             # record why, try the next option
            errors.append(f"{how}: {type(e).__name__}: {str(e)[:200]}")
    return None, " | ".join(errors)


def model_mib(model):
    """Exact size of this model's own parameters + buffers (independent of anything else on the GPU)."""
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() not in seen:
            seen.add(t.data_ptr()); total += t.numel() * t.element_size()
    return total / 2**20


def gen_extra_mib(model, prompt, new_tokens):
    """Extra GPU memory a generate() call needs on top of what is already allocated (KV cache,
    activations, workspace). Measured as peak - allocated-before, so other models resident on the
    GPU do not inflate it (max_memory_allocated alone is process-wide)."""
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _gen(model, prompt, new_tokens)
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - before) / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--pb_run", required=True)
    ap.add_argument("--lora_run", required=True)
    ap.add_argument("--batch_sizes", default="1,8,32")
    ap.add_argument("--new_tokens", type=int, default=64)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--prune_k", default="3,6", help="keep dendrites in the k most useful blocks")
    ap.add_argument("--bleu", action="store_true", help="also BLEU for every variant (slower)")
    ap.add_argument("--tol", type=float, default=1e-4, help="max |rebuilt - recorded| val loss")
    ap.add_argument("--logit_rtol", type=float, default=1e-5,
                    help="equivalent variants must match to max(logit_tol, logit_rtol * max|logits|)")
    ap.add_argument("--logit_tol", type=float, default=1e-3,
                    help="max |logit difference| allowed between models that should be identical")
    ap.add_argument("--compile", action="store_true", help="S5: also time torch.compile'd LoRA-merged and PB")
    ap.add_argument("--out", default=None, help="where to write systems_*.json/.md (default: --results)")
    ap.add_argument("--require_ref", action="store_true",
                    help="main study: fail unless reference logits AND the adapter sha256 exist and match "
                         "(without it, older runs fall back to the val-loss check only)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = a.out or a.results
    os.makedirs(out_dir, exist_ok=True)

    from train import build_data
    from data import eval_loss
    pb_j = json.load(open(os.path.join(a.results, f"{a.pb_run}.json")))
    lo_j = json.load(open(os.path.join(a.results, f"{a.lora_run}.json")))
    pb_cfg, lo_cfg = pb_j["config"], lo_j["config"]
    from integrity import check_adapter
    integrity = {r: check_adapter(a.results, r, require_hash=a.require_ref) for r in (a.pb_run, a.lora_run)}
    pb_state = torch.load(os.path.join(a.results, f"{a.pb_run}_adapter.pt"), map_location="cpu")
    lo_state = torch.load(os.path.join(a.results, f"{a.lora_run}_adapter.pt"), map_location="cpu")

    tok, train_loader, val_loader, test_loader, test, _ = build_data(SimpleNamespace(**pb_cfg), device)
    q = lambda m: dict(val=eval_loss(m, val_loader, device), test=eval_loss(m, test_loader, device))
    report = {"pb_run": a.pb_run, "lora_run": a.lora_run, "device": torch.cuda.get_device_name()
              if device == "cuda" else "cpu"}

    # ---- 1. verification ---------------------------------------------------------------
    target = pb_j["summary"]["final_val_loss"]
    tried = {}
    act = None
    for name, (_, c0, _) in ACTS.items():
        if name == "relu":
            continue
        m, paths = build(pb_cfg, pb_state, device, name)
        tried[name] = eval_loss(m, val_loader, device)
        if abs(tried[name] - target) < a.tol:
            act = name
            break
    lo_m, _ = build(lo_cfg, lo_state, device)
    lo_val = eval_loss(lo_m, val_loader, device)
    report["verify"] = dict(pb_recorded_val=target, pb_rebuilt_val=tried, activation=act,
                            lora_recorded_val=lo_j["summary"]["final_val_loss"], lora_rebuilt_val=lo_val)
    print("[verify]", json.dumps(report["verify"], indent=1))
    lora_ok = abs(lo_val - lo_j["summary"]["final_val_loss"]) < a.tol
    if act is None or not lora_ok:
        json.dump(report, open(os.path.join(out_dir, f"systems_{a.pb_run}.json"), "w"), indent=1)
        raise SystemExit("VERIFY FAILED: the plain-PyTorch rebuild does not reproduce the recorded loss. "
                         "Stopping: speed numbers for a model that is not the trained one would be meaningless.")
    pb_m, dend_paths = build(pb_cfg, pb_state, device, act)
    # Output-level check against the trained model itself (saved by train.py at the end of the run;
    # only runs trained with the current train.py have this file).
    for run, model_ in ((a.pb_run, pb_m), (a.lora_run, lo_m)):
        ref_path = os.path.join(a.results, f"{run}_ref_logits.pt")
        if os.path.exists(ref_path):
            ref = torch.load(ref_path, map_location="cpu")
            with torch.no_grad():
                got = model_(**{k: v.to(device) for k, v in ref["batch"].items()}).logits.float().cpu()
            d = float((got - ref["logits"]).abs().max())
            report["verify"][f"{run}_max_logit_diff_vs_trained"] = d
            print(f"[verify] {run}: max |logit diff| vs the trained model = {d:.2e}")
            if d > a.logit_tol:
                json.dump(report, open(os.path.join(out_dir, f"systems_{a.pb_run}.json"), "w"), indent=1)
                raise SystemExit(f"VERIFY FAILED: rebuilt {run} logits differ from the trained model by {d:.2e}")
        else:
            if a.require_ref:
                json.dump(report, open(os.path.join(out_dir, f"systems_{a.pb_run}.json"), "w"), indent=1)
                raise SystemExit(f"VERIFY FAILED: --require_ref and no reference logits for {run}")
            report["verify"][f"{run}_max_logit_diff_vs_trained"] = None
            print(f"[verify] {run}: no reference logits file -> only the val-loss check applies")
    report["verify"]["adapter_integrity"] = integrity
    print(f"VERIFIED: activation = {act}, |val diff| = {abs(tried[act] - target):.2e}")

    # ---- 2. per-block dendrite ablation --------------------------------------------------
    full = q(pb_m)
    per_block = {}
    for p in dend_paths:
        m = drop_dendrites(copy.deepcopy(pb_m), keep=set(dend_paths) - {p})
        per_block[p] = eval_loss(m, val_loader, device) - full["val"]   # > 0: this dendrite helps
        del m
    no_d = drop_dendrites(copy.deepcopy(pb_m), keep=set())
    report["ablation"] = dict(all_on=full, all_off=q(no_d), per_block_val_delta=per_block)
    print("[ablation] all off:", report["ablation"]["all_off"], "| per block:",
          {k.split(".")[2]: round(v, 5) for k, v in per_block.items()})
    ranked = sorted(per_block, key=per_block.get, reverse=True)

    # ---- 3. variants ------------------------------------------------------------------------
    variants = {
        "lora_unmerged": lo_m,
        "lora_merged": fold_all(copy.deepcopy(lo_m)),
        "pb_eager": pb_m,
        "pb_fused": set_mode(copy.deepcopy(pb_m), "fused"),
        "pb_folded": fold_all(copy.deepcopy(pb_m)),
    }
    # distribution-aware fold: per-neuron least-squares line through act(z) on the z the dendrite
    # really sees (8 TRAINING batches, so the val/test numbers below are not fitted on)
    import itertools
    coeffs = fit_fold_coeffs(pb_m, list(itertools.islice(iter(train_loader), 8)), device)
    variants["pb_folded_fit"] = fold_all(copy.deepcopy(pb_m), coeffs=coeffs)
    report["fold_fit"] = {p.split(".")[2]: {s_: dict(c0_mean=float(c[0].mean()), c1_mean=float(c[1].mean()),
                                                     c1_min=float(c[1].min()), c1_max=float(c[1].max()))
                                            for s_, c in sides.items()} for p, sides in coeffs.items()}
    for k in [int(x) for x in a.prune_k.split(",") if x]:
        if k < len(dend_paths):
            variants[f"pb_pruned_{k}"] = drop_dendrites(copy.deepcopy(pb_m), keep=set(ranked[:k]))
    # S4: remove every dendrite, then merge the remaining plain LoRA into W
    variants["pb_pruned_all_merged"] = fold_all(drop_dendrites(copy.deepcopy(pb_m), keep=set()))
    vals = [v for v in val_loader.dataset[:64]]
    compile_info = {}
    if a.compile:
        p8c = torch.tensor([vals[i]["input_ids"][:16] for i in range(8)], device=device)
        for base_name in ("lora_merged", "pb_eager"):
            cm, how = compiled(variants[base_name], p8c)
            compile_info[base_name] = how
            if cm is not None:
                variants[f"{base_name}_compiled"] = cm
        print("[compile]", compile_info)
    report["compile"] = compile_info

    # Equivalence checks: variants that compute the SAME function must give the same logits.
    # (Folding is an approximation, so its difference is reported but not required to be small.)
    eq_batch = {k: v.to(device) for k, v in next(iter(val_loader)).items()}
    eq_batch = {k: v[:4] for k, v in eq_batch.items()}
    pruned_unmerged = drop_dendrites(copy.deepcopy(pb_m), keep=set())
    pairs = {"pb_eager vs pb_fused": (pb_m, variants["pb_fused"], True),
             "lora_unmerged vs lora_merged": (lo_m, variants["lora_merged"], True),
             "pb_pruned_all vs pb_pruned_all_merged": (pruned_unmerged, variants["pb_pruned_all_merged"], True),
             "pb_eager vs pb_folded (approximation)": (pb_m, variants["pb_folded"], False),
             "pb_eager vs pb_folded_fit (approximation)": (pb_m, variants["pb_folded_fit"], False)}
    for base_name in ("lora_merged", "pb_eager"):
        if f"{base_name}_compiled" in variants:
            pairs[f"{base_name} vs {base_name}_compiled"] = (variants[base_name], variants[f"{base_name}_compiled"], True)
    report["equivalence_max_logit_diff"] = {}
    bad = []
    for label, (m1, m2, must_match) in pairs.items():
        try:
            d, scale = max_logit_diff(m1, m2, eq_batch)
        except Exception as e:
            d = scale = None
            bad.append(f"{label}: {type(e).__name__}")
        report["equivalence_max_logit_diff"][label] = d
        report.setdefault("equivalence_logit_scale", {})[label] = scale
        tol = None if scale is None else max(a.logit_tol, a.logit_rtol * scale)
        print(f"[equivalence] {label}: {d} (max|logit| {scale}, tol {tol})")
        if must_match and d is not None and d > tol:
            bad.append(f"{label}: {d:.2e} > tol {tol:.2e}")
    del pruned_unmerged
    if bad:
        # a variant that does not compute the same function must not be timed as if it did
        for label in bad:
            print("EQUIVALENCE FAILED:", label)
        for name in [n for n in variants if any(l.split(" vs ")[-1].split(":")[0] == n for l in bad)]:
            print(f"  -> dropping variant {name} from timing")
            variants.pop(name, None)
    report["equivalence_failures"] = bad
    rows = {}
    for name, m in variants.items():
        m.config.use_cache = True
        if name.endswith("_compiled"):                     # same function as the eager model (logits checked
            r = dict(quality=rows[name[:-len("_compiled")]]["quality"])   # above): reuse its quality, avoid recompiles
        else:
            r = dict(quality=q(m))
        if a.bleu or name in ("pb_eager", "pb_folded", "pb_folded_fit", "lora_merged") or name.startswith("pb_pruned"):
            from data import eval_bleu
            r["bleu"] = eval_bleu(m, tok, test, device)[0] if test else None
        r["decode_ms_per_token"] = {}
        for bs in [int(x) for x in a.batch_sizes.split(",")]:
            r["decode_ms_per_token"][bs] = decode_ms_per_token(m, prompts(vals, bs, device), a.new_tokens,
                                                               a.reps, warmup=3 if name.endswith("_compiled") else 1)
        p8 = prompts(vals, 8, device)
        r.update({f"{k}_bs8": v for k, v in kernels_per_token(m, p8, a.new_tokens).items()})
        dec8 = r["decode_ms_per_token"].get(8, {}).get("decode")
        r["kernel_time_over_wall_bs8"] = (r["gpu_us_per_token_bs8"] / (dec8 * 1000)
                                          if r["gpu_us_per_token_bs8"] is not None and dec8 else None)
        r["model_mib"] = model_mib(m)
        r["generate_extra_mib_bs8"] = gen_extra_mib(m, p8, a.new_tokens)
        ids = torch.tensor([(vals[i]["input_ids"] * 8)[:128] for i in range(8)], device=device)   # 8 x 128 tokens
        r["prefill_ms_bs8_len128"] = prefill_ms(m, ids, a.reps)
        rows[name] = r
        print(name, json.dumps(r))
    report["variants"] = rows
    report["pai_wrapped_latency_ms_bs8_64tok"] = pb_j["summary"].get("latency_ms")      # old metric (incl. prefill)
    report["pai_wrapped_decode_ladder"] = pb_j["summary"].get("decode_ladder")         # same method as below
    report["pai_same_gpu_note"] = ("compare only if the PB run trained on this GPU type: "
                                   + str(report["device"]))

    # ---- 4. write --------------------------------------------------------------------------
    json.dump(report, open(os.path.join(out_dir, f"systems_{a.pb_run}.json"), "w"), indent=1)
    bss = a.batch_sizes.split(",")
    lines = [f"## Inference systems: {a.pb_run} vs {a.lora_run} ({report['device']})", "",
             f"Rebuild verified: activation `{act}`, val {tried[act]:.4f} vs recorded {target:.4f}. "
             f"PAI-wrapped PB (in-training measurement, bs 8, 64 tokens): "
             + (f"{pb_j['summary']['latency_ms']:.0f} ms = {pb_j['summary']['latency_ms'] / 64:.2f} ms/token."
                if pb_j["summary"].get("latency_ms") else "not recorded."), "",
             "| variant | val | test | BLEU | " + " | ".join(f"ms/tok bs{b}" for b in bss) +
             " | kernels/token | kernel-time/wall | prefill ms | model MiB | generate extra MiB |", "|" + "---|" * (9 + len(bss))]
    f = lambda x, s="{:.4f}": "–" if x is None else s.format(x)
    for name, r in rows.items():
        lines.append(f"| {name} | {f(r['quality']['val'])} | {f(r['quality']['test'])} | "
                     f"{f(r.get('bleu'), '{:.2f}')} | " +
                     " | ".join(f(r['decode_ms_per_token'][int(b)]['decode'], '{:.2f}') for b in bss) +
                     f" | {f(r['kernels_per_token_bs8'], '{:.0f}')} | {f(r['kernel_time_over_wall_bs8'], '{:.2f}')}"
                     f" | {f(r['prefill_ms_bs8_len128'], '{:.1f}')}"
                     f" | {f(r['model_mib'], '{:.0f}')} | {f(r['generate_extra_mib_bs8'], '{:.0f}')} |")
    # PAI-wrapped PB, timed inside train.py with the SAME method (latency.py) - comparable only when
    # this benchmark runs on the same GPU type as that training run (the A100 'rerun' job does both)
    pai = pb_j["summary"].get("decode_ladder")
    if pai and "pb_eager" in rows:
        lines += ["", "PAI-wrapped PB (timed in train.py, same method, " + report["pai_same_gpu_note"] + "): " + "; ".join(
            f"bs{b} {pai[str(b)]['decode']:.2f} ms/tok = {pai[str(b)]['decode'] / rows['pb_eager']['decode_ms_per_token'][int(b)]['decode']:.2f}x pb_eager"
            for b in bss if str(b) in pai)]
    base_name = "lora_merged" if "lora_merged" in rows else "lora_unmerged"   # never crash after timing
    base = rows[base_name]["decode_ms_per_token"]
    lines += ["", f"Slowdown vs {base_name} (decode ms/token ratio): " + "; ".join(
        f"{name}: " + ", ".join(f"bs{b} {r['decode_ms_per_token'][int(b)]['decode'] / base[int(b)]['decode']:.2f}x" for b in bss)
        for name, r in rows.items() if name != base_name)]
    if compile_info:
        lines += ["", "torch.compile: " + "; ".join(f"{k}: {v}" for k, v in compile_info.items())]
    lines += ["", f"Decode ms/token = (generate {a.new_tokens} tokens - generate 1 token) / {a.new_tokens - 1}, so prefill is excluded. "
              "kernel-time/wall = summed GPU kernel time per decode token / decode time measured without the profiler "
              "(bs 8, same token count). Low = the GPU waits on the CPU. model MiB = this model's own weights; "
              "generate extra MiB = memory a generate() call needs on top (KV cache, activations).",
              "", "Equivalence (max |logit diff|, must be <= " + f"{a.logit_tol:g} except folded): " + "; ".join(
                  f"{k}: {'–' if v is None else f'{v:.1e}'}" for k, v in report["equivalence_max_logit_diff"].items())]
    if bad:
        lines += ["", "**Equivalence failures (variants dropped from timing):** " + "; ".join(bad)]
    lines += ["", "Per-block dendrite ablation (val loss increase when that block's dendrite is removed):",
              ", ".join(f"block {k.split('.')[2]}: {v:+.5f}" for k, v in per_block.items())]
    open(os.path.join(out_dir, f"systems_{a.pb_run}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
