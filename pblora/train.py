"""One experiment = one call:  python train.py --name pbA_r8_s0 --method pb --pb_on A --seed 0

Training is split into ROUNDS of `steps_per_round` optimizer steps. After every round we measure
validation loss; for PB runs that loss is reported to the PAI tracker, which decides when to
switch between LoRA ("n") training and dendrite ("p") training.  Results -> <out>/<name>.json
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import shutil
import time

import torch
from torch.utils.data import DataLoader

from lora import apply_lora, merge_lora, count_trainable, dendrite_params

SCAFFOLD = ("parent_module", "candidate", "dendrites_to_candidates")   # PB training-only tensors


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--method", choices=["lora", "pb", "nlora"], default="lora",
                   help="nlora = PB's dendrite architecture on LoRA, trained by plain backprop from step 0")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--rank", type=int, default=8)
    a.add_argument("--alpha", type=float, default=16)
    a.add_argument("--sublayers", default="attn.c_attn", help="comma list")
    a.add_argument("--blocks", default="0-11", help="e.g. 0-11 or 0-3")
    a.add_argument("--pb_on", default="A", choices=["A", "B", "AB"])
    a.add_argument("--pb_sublayers", default=None, help="default: same as --sublayers")
    a.add_argument("--pb_blocks", default=None, help="default: same as --blocks")
    a.add_argument("--switch", choices=["history", "fixed"], default="history",
                   help="history = switch when val loss plateaus (original PB)")
    a.add_argument("--patience", type=int, default=3,
                   help="rounds without improvement = plateau (PB switch AND LoRA early stop)")
    a.add_argument("--dendrites", type=int, default=1, help="PAI max_dendrites (official setting)")
    a.add_argument("--first_n", type=int, default=5)
    a.add_argument("--n", type=int, default=5)
    a.add_argument("--p", type=int, default=2)
    a.add_argument("--corr_batches", type=int, default=50,
                   help="PB warm-up batches at the start of a dendrite phase (default in PB: 100)")
    a.add_argument("--dendrite_lr_mult", type=float, default=None)
    a.add_argument("--reset_rounds", default="", help="LoRA: reset AdamW after these rounds")
    a.add_argument("--restarts", type=int, default=0,
                   help="LoRA control: on plateau reload best + fresh AdamW, up to N times "
                        "(stops early if a restart did not improve) = PB procedure without dendrites")
    a.add_argument("--rollback", action="store_true",
                   help="LoRA control: at --reset_rounds ALSO restore the best weights (like PB's switch)")
    a.add_argument("--sched", action="store_true",
                   help="ReduceLROnPlateau on val loss (same rule in every run; paused in PB dendrite rounds)")
    a.add_argument("--sched_patience", type=int, default=2,
                   help="LR x0.5 after this many non-improving rounds (+1). Must be < --patience")
    a.add_argument("--min_lr_frac", type=float, default=0.25, help="LR floor = lr * this (2 halvings)")
    a.add_argument("--lat_reps", type=int, default=10)
    a.add_argument("--lr", type=float, default=2e-4)
    a.add_argument("--bs", type=int, default=8)
    a.add_argument("--steps_per_round", type=int, default=100)
    a.add_argument("--max_rounds", type=int, default=200, help="safety cap only; PAI decides the end")
    a.add_argument("--no_early_stop", action="store_true", help="LoRA: train all max_rounds")
    a.add_argument("--n_train", type=int, default=42061, help="default: full E2E train set")
    a.add_argument("--n_val", type=int, default=500)
    a.add_argument("--n_test", type=int, default=300)
    a.add_argument("--model", default="openai-community/gpt2")
    a.add_argument("--out", default="results")
    a.add_argument("--keep_pai_dir", action="store_true", help="keep PAI checkpoints (~GBs)")
    a.add_argument("--no_ckpt", action="store_true", help="do NOT save the per-round adapter-only checkpoints (<out>/<name>_ckpt/)")
    a.add_argument("--tiny", action="store_true", help="offline smoke test: tiny random GPT-2")
    a.add_argument("--allow_gd", action="store_true", help="test only: allow open-source GD dendrites")
    a.add_argument("--force_gd", action="store_true",
                   help="control: PAI's open-source gradient-descent dendrites even if PB is installed")
    return a.parse_args()


def rng_list(s):
    lo, hi = s.split("-") if "-" in s else (s, s)
    return list(range(int(lo), int(hi) + 1))


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_env(model, device):
    """Reproducibility metadata recorded with every run: software, hardware and numerics settings."""
    import platform
    import transformers
    env = dict(python=platform.python_version(), torch=torch.__version__,
               transformers=transformers.__version__, cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               param_dtype=str(next(model.parameters()).dtype),
               attn_implementation=getattr(getattr(model, "config", None), "_attn_implementation", None),
               tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
               cudnn_deterministic=torch.backends.cudnn.deterministic,
               cudnn_benchmark=torch.backends.cudnn.benchmark,
               deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    for pkg in ("perforatedai", "perforatedbp", "datasets", "sacrebleu"):
        try:
            from importlib.metadata import version
            env[pkg] = version(pkg)
        except Exception:
            env[pkg] = None
    return env


def split_fingerprint(loader):
    """sha256 over the token ids of every row of a split: identical value = identical data split."""
    h = hashlib.sha256()
    for row in loader.dataset:
        h.update(str(list(row["input_ids"])).encode())
    return dict(rows=len(loader.dataset), sha256=h.hexdigest()[:16])

def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]

def effective_params(model, backbone):
    """Trainable-at-inference params: LoRA + integrated dendrites, excluding PB scaffolding."""
    return sum(p.numel() for n, p in model.named_parameters()
               if n not in backbone and not any(s in n for s in SCAFFOLD))


@torch.no_grad()
def latency_ms(model, prompt_ids, new_tokens=64, reps=10):
    """Time to generate `new_tokens` greedily for one batch (KV cache on)."""
    model.eval()
    kw = dict(max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
              pad_token_id=0, attention_mask=torch.ones_like(prompt_ids))
    model.generate(prompt_ids, **kw)                     # warm-up
    times = []
    for _ in range(reps):
        sync(); t = time.perf_counter()
        model.generate(prompt_ids, **kw)
        sync(); times.append((time.perf_counter() - t) * 1000)
    return sorted(times)[len(times) // 2]


def build_data(args, device):
    from data import make_collate
    if args.tiny:                                        # random tokens, offline
        g = torch.Generator().manual_seed(0)
        def ex():
            ids = torch.randint(0, 500, (24,), generator=g).tolist()
            return {"input_ids": ids, "labels": [-100] * 8 + ids[8:]}
        train, val, test, tok = [ex() for _ in range(400)], [ex() for _ in range(64)], [], None
        test_rows = [ex() for _ in range(64)]
    else:
        from transformers import AutoTokenizer
        from data import build_splits
        tok = AutoTokenizer.from_pretrained(args.model)
        tok.pad_token = tok.eos_token
        train, val, test, test_rows = build_splits(tok, args.n_train, args.n_val, args.n_test)
    pad = 0 if tok is None else tok.eos_token_id
    g = torch.Generator().manual_seed(args.seed)         # same batch order for every method
    train_loader = DataLoader(train, batch_size=args.bs, shuffle=True, generator=g,
                              collate_fn=make_collate(pad))
    val_loader = DataLoader(val, batch_size=32, collate_fn=make_collate(pad))
    test_loader = DataLoader(test_rows, batch_size=32, collate_fn=make_collate(pad))
    prompt = torch.tensor([v["input_ids"][:16] for v in val[:8]], device=device)
    return tok, train_loader, val_loader, test_loader, test, prompt


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    sublayers = args.sublayers.split(",")
    blocks = rng_list(args.blocks)

    # ---- model + LoRA -------------------------------------------------------------------
    from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel
    if args.tiny:
        model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=64, n_head=2, vocab_size=512,
                                           n_positions=128, bos_token_id=0, eos_token_id=0))
        blocks = [b for b in blocks if b < 2]
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model)
    model.config.use_cache = False
    lora_paths = apply_lora(model, args.rank, args.alpha, sublayers, blocks)
    if args.method == "nlora":
        from dendrite_lora import make_nonlinear
        conv = make_nonlinear(model, on_A="A" in args.pb_on, on_B="B" in args.pb_on)
        print(f"[nlora] {len(conv)} LoRA layers get a backprop-trained dendrite on {args.pb_on}")
    backbone = {n for n, p in model.named_parameters() if not p.requires_grad}
    lora_params = count_trainable(model)

    tok, train_loader, val_loader, test_loader, test, prompt = build_data(args, device)

    # ---- PB wrapping (only for PB runs) ---------------------------------------------------
    pb = args.method == "pb"
    pai_dir = f"pai_{args.name}"
    if pb:
        import pb_setup
        pb_sub = args.pb_sublayers.split(",") if args.pb_sublayers else sublayers
        pb_blk = rng_list(args.pb_blocks) if args.pb_blocks else blocks
        targets = pb_setup.pb_target_ids(lora_paths, args.pb_on, pb_sub, pb_blk)
        print(f"[PB] wrapping {len(targets)} modules, e.g. {targets[0]}")
        model = pb_setup.setup_pb(model, targets, pai_dir, args.switch, args.patience,
                                  args.first_n, args.n, args.p, args.corr_batches,
                                  args.dendrite_lr_mult, require_pb=not (args.allow_gd or args.force_gd),
                                  max_dendrites=args.dendrites, force_gd=args.force_gd)
        make_opt = lambda m: pb_setup.make_pb_optimizer(m, args.lr, args.dendrite_lr_mult)
        # PAI renames everything ('...c_proj.weight' -> '...c_proj.main_module.weight'),
        # so record the frozen set again AFTER wrapping.
        backbone = {n for n, p in model.named_parameters() if not p.requires_grad}
    else:
        make_opt = lambda m: torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                                               lr=args.lr, weight_decay=0.0)

    def keep_backbone_frozen(m):
        for n, p in m.named_parameters():
            if n in backbone:
                p.requires_grad_(False)
                p.grad = None

    def make_sched(o):
        """ReduceLROnPlateau with PAI's improvement test (0.1% relative) and a per-group LR floor.
        A fresh optimizer always starts at the initial LR (PAI's documented loop rebuilds it with
        the original arguments after a restructure), so a fresh scheduler goes with it."""
        if not args.sched:
            return None
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            o, mode="min", factor=0.5, patience=args.sched_patience, threshold=0.001,
            threshold_mode="rel", min_lr=[g["lr"] * args.min_lr_frac for g in o.param_groups])

    model = model.to(device)
    keep_backbone_frozen(model)
    opt = make_opt(model)
    sched = make_sched(opt)
    reset_rounds = {int(r) for r in args.reset_rounds.split(",") if r}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # ---- training rounds ----------------------------------------------------------------
    it = iter(train_loader)
    log, val0 = [], None
    # Plain-LoRA plateau rule = PAI's improvement test for a loss:
    # new counts as better only if new * (1 + 0.001) < best and new + 1e-5 < best.
    better = lambda new, best: new * 1.001 < best and new + 1e-5 < best
    best_val, best_round, best_state = float("inf"), 0, None
    # PAI's own "best_model" (tracker_perforatedai.check_new_best, perforatedai 4.0.2), used for the
    # matched control's rollback so it restores exactly what PAI restores at a switch:
    #   round 1 is never an "improvement" (epochs_since_cycle_switch = 0); it is saved only as a fallback,
    #   round 2 is saved unconditionally (current/global best are still 0),
    #   later rounds are saved only if they beat the saved best by the same thresholds as `better`.
    # This differs from best_state (strict best) only when round 1 is the best round.
    pai_best_val, pai_best_state = None, None
    restarts_used, last_restart = 0, 0
    at_switch = None
    from data import eval_loss
    val0 = eval_loss(model, val_loader, device)
    # Integrity reference: frozen GPT-2 weights must be bit-identical at the end.
    backbone_ref = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if n in backbone}

    def group_kinds(opt_, model_):
        name_of = {id(p): n for n, p in model_.named_parameters()}
        kinds = []
        for g_ in opt_.param_groups:
            ks = {("dendrite" if any(s_ in name_of.get(id(p), "?") for s_ in ("candidate", "dendrite"))
                   else "lora") for p in g_["params"]}
            kinds.append(ks.pop() if len(ks) == 1 else "mixed")
        return kinds

    def group(n):       # parameter groups for the per-round update check
        return "candidate" if "candidate" in n else ("dendrite" if "dendrite" in n else "lora")

    stopped_by = "max_rounds"
    switch_saved = False
    switch_info = {}                                         # first-plateau checkpoint: round + sha256

    # ---- per-round adapter-only checkpoints (for equal-budget evaluation) ----
    # <out>/<name>_ckpt/rNNNN.pt each round; on rounds where PAI's report (restructure) or the control's
    # rollback / restart changes the weights, rNNNN_pre.pt (before) and rNNNN_post.pt (after) instead.
    # Each file: round, kind, state (LoRA + dendrites; no PB candidates/scaffolding, which do not affect
    # the output), arch (tensor shapes). manifest.json lists file, sha256, val loss and budget counters.
    # Saving time is measured and EXCLUDED from cum_wall_s (it is measurement overhead, not method cost).
    ckpt_dir = os.path.join(args.out, f"{args.name}_ckpt")
    manifest, ckpt_s = [], 0.0
    if not args.no_ckpt:
        os.makedirs(ckpt_dir, exist_ok=True)

    def snapshot():
        return {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                if n not in backbone and not any(s_ in n for s_ in SCAFFOLD)}

    def save_ckpt(rnd_, kind, state, val_, row_):
        fname = f"r{rnd_:04d}{'' if kind == 'end' else '_' + kind}.pt"
        path = os.path.join(ckpt_dir, fname)
        torch.save(dict(round=rnd_, kind=kind, state=state, arch={n: list(v.shape) for n, v in state.items()}),
                   path)
        manifest.append(dict(file=fname, sha256=sha16(path), round=rnd_, kind=kind, val_loss=val_,
                             cum_steps=row_["cum_steps"], cum_train_s=row_["cum_train_s"],
                             cum_wall_s=row_["cum_wall_s"],
                             n_params=int(sum(v.numel() for v in state.values())),
                             dendrite_modules=len({n.split(".dendrites_to_top")[0] for n in state
                                                   if "dendrites_to_top" in n} |
                                                  {n.rsplit(".", 1)[0] for n in state if n.endswith((".vA", ".vB"))})))
        json.dump(dict(run=args.name, config=vars(args), checkpoints=manifest),
                  open(os.path.join(ckpt_dir, "manifest.json"), "w"), indent=1)

    def save_switch_adapter(tag_round):
        """LoRA A/B (no candidates / dendrites / scaffolding) at the FIRST plateau: the checkpoint PB's
        candidates were trained against. Saved for PB runs at the first switch and for matched controls
        at their first reset (after rollback) - the two files should be identical (same trajectory)."""
        keep = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                if n not in backbone and not any(s in n for s in SCAFFOLD + ("candidate", "dendrite"))}
        path = os.path.join(args.out, f"{args.name}_switch_adapter.pt")
        torch.save(dict(round=tag_round, state=keep), path)
        switch_info.update(round=tag_round, sha256=sha16(path))
        print(f"[save] first-plateau LoRA adapter (round {tag_round}): {len(keep)} tensors, sha {switch_info['sha256']}")

    print(f"initial val loss {val0:.4f}")
    sync(); loop_t0 = time.perf_counter()                  # end-to-end clock for budget comparisons
    cum_train_s = 0.0
    for rnd in range(1, args.max_rounds + 1):
        phase = pb_setup.tracker_state()[0] if pb else "n"
        model.train()
        keep_backbone_frozen(model)
        start = {n: p.detach().clone() for n, p in model.named_parameters() if n not in backbone}
        sync(); t0 = time.perf_counter()
        losses, tokens = [], 0
        for _ in range(args.steps_per_round):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            opt.step()
            losses.append(loss.item())
            tokens += int(batch["attention_mask"].sum())
        sync(); train_s = time.perf_counter() - t0
        cum_train_s += train_s
        param_change = {}                                   # max |change| this round, per group
        for n, p in model.named_parameters():
            if n in start:
                g_ = group(n)
                param_change[g_] = max(param_change.get(g_, 0.0), float((p.detach() - start[n]).abs().max()))
        del start

        t0 = time.perf_counter()
        val = eval_loss(model, val_loader, device)
        val_s = time.perf_counter() - t0
        pre_state = snapshot()                              # the model this round's val_loss describes

        row = dict(round=rnd, step=rnd * args.steps_per_round, phase=phase,
                   lrs=[g["lr"] for g in opt.param_groups],
                   train_loss=sum(losses) / len(losses), val_loss=val, train_s=train_s,
                   val_s=val_s, tokens_per_s=tokens / train_s, report_s=0.0, reset=False,
                   param_change=param_change,
                   opt_groups=[(len(g["params"]), int(sum(p.numel() for p in g["params"])), g["lr"])
                               for g in opt.param_groups],
                   # what each group holds: 'lora', 'dendrite' (candidate/dendrite params) or 'mixed'
                   opt_group_kinds=group_kinds(opt, model),
                   trainable=int(sum(p.numel() for p in model.parameters() if p.requires_grad)))
        done = False
        if pb:
            t0 = time.perf_counter()
            model, restructured, complete = pb_setup.report(val, model)
            row["report_s"] = time.perf_counter() - t0
            model = model.to(device)
            keep_backbone_frozen(model)
            next_phase, integrated = pb_setup.tracker_state()
            row.update(next_phase=next_phase, integrated=integrated,
                       restructured=bool(restructured))
            if row["report_s"] > 20:
                print(f"WARNING: PAI report took {row['report_s']:.0f}s")
            # Official PAI loop: stop when PAI says training is complete (a new dendrite stopped
            # helping, or max_dendrites reached); rebuild the optimizer after every restructure.
            if complete:
                done = True
                stopped_by = "pai_complete"
            elif restructured:
                if at_switch is None:
                    # First switch: PB has just reloaded the best LoRA weights and candidates don't
                    # touch the output yet, so this IS plain LoRA trained to its plateau.
                    at_switch = dict(round=rnd, val_loss=eval_loss(model, val_loader, device))
                    if test:
                        model.config.use_cache = True
                        at_switch["bleu"] = eval_bleu_safe(model, tok, test, device)[0]
                        model.config.use_cache = False
                    print(f"[PB] plain-LoRA result at first switch: {at_switch}")
                    save_switch_adapter(rnd)
                opt = make_opt(model)
                sched = make_sched(opt)
                row["reset"] = True
            elif sched is not None and phase == "n":
                sched.step(val)          # dendrite ("p") rounds: LoRA frozen, val flat -> no LR decay
        else:
            snap = lambda: {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            if rnd == 1:
                pai_best_state = snap()
            elif pai_best_val is None or better(val, pai_best_val):
                pai_best_val, pai_best_state = val, snap()
            if better(val, best_val):
                best_val, best_round = val, rnd
                best_state = snap()
            # Same test PAI uses to switch (tracker_perforatedai.py, DOING_HISTORY): `patience`
            # rounds since the last improvement AND at least patience + 2 rounds since the start
            # (or since the last restart). Checked against the real tracker with known scores.
            elif (not args.no_early_stop and rnd - best_round >= args.patience
                  and rnd - last_restart >= args.patience + 2):
                helped = restarts_used == 0 or best_round > last_restart
                if restarts_used < args.restarts and helped:
                    with torch.no_grad():                   # back to best, fresh optimizer
                        params = dict(model.named_parameters())
                        for n, v in best_state.items():
                            params[n].copy_(v)
                    opt = make_opt(model)
                    sched = make_sched(opt)
                    row["reset"] = True
                    restarts_used, last_restart, best_round = restarts_used + 1, rnd, rnd
                else:
                    done = True                             # LoRA has plateaued: stop
                    stopped_by = "plateau"
            if rnd in reset_rounds:
                # Matched control: do what PB did at this round. PB restores its best weights at a
                # switch and always starts a fresh optimizer (at the initial LR) + fresh scheduler.
                if args.rollback and pai_best_state is not None:
                    with torch.no_grad():
                        params = dict(model.named_parameters())
                        for n, v in pai_best_state.items():
                            params[n].copy_(v)
                    row["rollback"] = True
                    row["rollback_to_val"] = pai_best_val
                if not switch_saved:
                    save_switch_adapter(rnd)
                    switch_saved = True
                opt = make_opt(model)
                sched = make_sched(opt)
                row["reset"] = True
            elif sched is not None and not row["reset"]:
                sched.step(val)
        # Budget bookkeeping for equal-step / equal-time comparisons. `val_loss` is measured BEFORE
        # PAI's report (PB) or the control's rollback; `val_after` is the loss of the model that the
        # NEXT round actually starts from (differs only on restructure / rollback rounds).
        post_state = snapshot()
        changed = (post_state.keys() != pre_state.keys()
                   or any(not torch.equal(post_state[k], pre_state[k]) for k in pre_state))
        # measured, not inferred: any round where report / rollback / restart changed the weights
        row["val_after"] = eval_loss(model, val_loader, device) if changed else val
        row["weights_changed_after_val"] = changed
        sync()
        row["cum_steps"] = rnd * args.steps_per_round
        row["cum_train_s"] = cum_train_s                     # optimizer steps only
        # everything up to and including val_after (train, val, PAI report + its checkpoints, rollback),
        # minus our own per-round checkpoint saving
        row["cum_wall_s"] = time.perf_counter() - loop_t0 - ckpt_s
        if not args.no_ckpt:
            t_ck = time.perf_counter()
            if changed:
                save_ckpt(rnd, "pre", pre_state, val, row)
                save_ckpt(rnd, "post", post_state, row["val_after"], row)
            else:
                save_ckpt(rnd, "end", post_state, val, row)
            ckpt_s += time.perf_counter() - t_ck
        del pre_state, post_state
        log.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        if done:
            break

    # ---- final evaluation ---------------------------------------------------------------
    if not pb and best_state is not None:                   # always report the best checkpoint
        with torch.no_grad():                               # go back to the best round
            params = dict(model.named_parameters())
            for n, v in best_state.items():
                params[n].copy_(v)
    keep_backbone_frozen(model)
    final_val = eval_loss(model, val_loader, device)        # fresh, after any restructuring
    test_loss = eval_loss(model, test_loader, device)      # held out: never used for selection
    ablation = dendrite_ablation(model, val_loader, test_loader, device, final_val, test_loss)
    if ablation:
        print(f"[PB] dendrite ablation: {ablation}")
    peak_gib = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    bleu, samples = (None, [])
    if test:
        model.config.use_cache = True
        bleu, samples = eval_bleu_safe(model, tok, test, device)
    model.config.use_cache = True
    lat = latency_ms(model, prompt, reps=args.lat_reps)
    lat_merged = None
    # Same latency method as systems_bench.py (latency.py): decode-only ms/token at bs 1/8/32, so the
    # PAI-wrapped model and the rebuilt variants can be compared directly.
    from latency import ladder
    val_rows = val_loader.dataset
    decode_ladder = ladder(model, val_rows, device, reps=args.lat_reps)
    decode_ladder_merged = None
    if args.method == "lora":                               # nlora has a sigmoid branch: not mergeable
        merged = merge_lora(copy.deepcopy(model))
        lat_merged = latency_ms(merged, prompt, reps=args.lat_reps)
        decode_ladder_merged = ladder(merged, val_rows, device, reps=args.lat_reps)
        del merged
    # PB only: PAI's own inference cleanup (clean_perforatedai.refresh_net), timed the same way and
    # checked against the wrapped model's logits. Recorded as an error string if it does not apply.
    pai_refreshed = None
    if pb:
        try:
            from perforatedai import clean_perforatedai as CL
            ref_b = {k: v[:2].to(device) for k, v in next(iter(val_loader)).items()}
            cleaned = CL.refresh_net(copy.deepcopy(model)).to(device).eval()
            with torch.no_grad():
                d = float((cleaned(**ref_b).logits - model(**ref_b).logits).abs().max())
            # time it only if it computes the same function (same tolerance as systems_bench --logit_tol)
            pai_refreshed = dict(max_logit_diff_vs_wrapped=d, logit_tol=1e-3, equivalent=d <= 1e-3,
                                 decode_ladder=(ladder(cleaned, val_rows, device, reps=args.lat_reps)
                                                if d <= 1e-3 else None))
            del cleaned
        except Exception as e:
            pai_refreshed = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
        print(f"[PAI refresh_net] {pai_refreshed}")

    # How much did the dendrites actually do? Output weights start at 0, so tiny values here
    # mean the dendrites barely changed the network. Compare with the wrapped A/B weights.
    dend = [p.detach().abs() for n, p in model.named_parameters() if "dendrites_to_top" in n]
    # NOTE: earlier runs reported 'wrapped_weight_abs_mean', which mixed A and B weights (PAI renames
    # tracked B to '...B.main_module.weight' too). A and B are now reported separately.
    def wmean(side):
        ws = [p.detach().abs().flatten() for n, p in model.named_parameters()
              if pb and n.endswith(f".{side}.main_module.weight") and n not in backbone]
        return float(torch.cat(ws).mean()) if ws else None
    dendrite_stats = None
    if dend:
        dendrite_stats = dict(
            out_abs_mean=float(torch.cat([d.flatten() for d in dend]).mean()),
            out_abs_max=float(max(d.max() for d in dend)),
            lora_A_weight_abs_mean=wmean("A"), lora_B_weight_abs_mean=wmean("B"))
        print(f"[PB] dendrite output weights: {dendrite_stats}")
    # Keep the small trained part (LoRA + dendrites, a few MB) for later analysis.
    adapter_state = {n: p.detach().cpu() for n, p in model.named_parameters()
                     if n not in backbone and not any(s in n for s in SCAFFOLD)}
    stored_params = int(sum(v.numel() for v in adapter_state.values()))
    adapter_path = os.path.join(args.out, f"{args.name}_adapter.pt")
    torch.save(adapter_state, adapter_path)
    adapter_sha256 = hashlib.sha256(open(adapter_path, "rb").read()).hexdigest()[:16]
    # What the FINAL model contains (PAI can add and later remove dendrites; this can differ between
    # seeds, and so can the inference cost). Three different counts:
    dendrites = dendrite_census(model, args.method, val_loader, device, final_val)
    print(f"[dendrites] {dict((k, v) for k, v in dendrites.items() if k != 'per_module')}")
    # Reference logits on 2 fixed validation rows, from THIS model (PAI-wrapped for PB runs), so a
    # plain-PyTorch rebuild can later be checked output by output, not only by aggregate loss.
    ref_b = {k: v[:2].to(device) for k, v in next(iter(val_loader)).items()}
    model.eval()
    with torch.no_grad():
        ref_logits = model(**ref_b).logits.float().cpu()
    torch.save(dict(batch={k: v.cpu() for k, v in ref_b.items()}, logits=ref_logits),
               os.path.join(args.out, f"{args.name}_ref_logits.pt"))

    # Verification: how many LoRA rounds ran at the LR floor before PB's first switch?
    floor_rounds = None
    if args.sched and log:
        first = next((r["round"] for r in log if r["reset"]), None)
        floor = args.lr * args.min_lr_frac * (1 + 1e-9)
        if first:
            floor_rounds = sum(1 for r in log[:first] if r["lrs"][0] <= floor)

    # ---- integrity / procedure checks (recorded; a failure makes the run exit with code 3) ----
    # every recorded frozen tensor must still exist under the same name AND be bit-identical
    # (a name that vanished, e.g. renamed by a restructure, is a failure, not something to skip)
    final_params = dict(model.named_parameters())
    missing_backbone = sorted(n for n in backbone_ref if n not in final_params)
    changed_backbone = sorted(n for n in backbone_ref if n in final_params
                              and not torch.equal(final_params[n].detach().cpu(), backbone_ref[n]))
    checks = dict(backbone_unchanged=not missing_backbone and not changed_backbone,
                  backbone_checked=len(backbone_ref) - len(missing_backbone),
                  backbone_missing=missing_backbone[:10], backbone_changed=changed_backbone[:10])
    if pb:
        p_rows = [r for r in log if r["phase"] == "p"]
        checks["p_rounds"] = len(p_rows)
        checks["p_max_lora_change"] = max((r["param_change"].get("lora", 0.0) for r in p_rows), default=None)
        named_cand = [r["param_change"].get("candidate") for r in p_rows if "candidate" in r["param_change"]]
        checks["candidates_named"] = bool(named_cand)
        checks["p_max_candidate_change"] = (max(named_cand) if named_cand else
                                            max((r["param_change"].get("dendrite", 0.0) for r in p_rows), default=None))
        checks["lora_frozen_in_p"] = bool(p_rows) and checks["p_max_lora_change"] == 0.0
        checks["candidates_trained_in_p"] = bool(p_rows) and (checks["p_max_candidate_change"] or 0.0) > 0.0
        checks["stopped_by_pai"] = stopped_by == "pai_complete"
        if args.dendrite_lr_mult:
            # ratio of a group holding ONLY dendrite/candidate params to a group holding ONLY LoRA params
            ratios = []
            for r in log:
                kinds = r.get("opt_group_kinds") or []
                lr_d = [lr for k, lr in zip(kinds, r["lrs"]) if k == "dendrite"]
                lr_l = [lr for k, lr in zip(kinds, r["lrs"]) if k == "lora" and lr > 0]
                ratios += [d_ / l_ for d_ in lr_d for l_ in lr_l]
            checks["dendrite_lr_mult_applied"] = any(abs(x - args.dendrite_lr_mult) < 1e-6 * args.dendrite_lr_mult
                                                     for x in ratios)
    # (open-source GD dendrites, --allow_gd, have no p phase: the p checks apply to licensed PB only)
    must = ["backbone_unchanged"] + (["lora_frozen_in_p", "candidates_trained_in_p"] if pb and not (args.allow_gd or args.force_gd) else []) \
        + (["dendrite_lr_mult_applied"] if pb and args.dendrite_lr_mult else []) \
        + (["stopped_by_pai"] if pb and not args.no_early_stop and not args.tiny else [])
    checks["failed"] = [k for k in must if not checks.get(k)]
    print(f"[checks] {checks}")

    summary = dict(dendrite_stats=dendrite_stats, test_loss=test_loss, ablation=ablation,
        rounds_at_lr_floor_before_first_switch=floor_rounds,
        initial_val_loss=val0, final_val_loss=final_val, bleu=bleu, rounds=len(log),
        best_round=best_round if not pb else None,
        lora_at_switch=at_switch, dendrites_integrated=log[-1].get("integrated", 0) if pb else 0,
        switch_rounds=[r["round"] for r in log if r["reset"]],
        total_steps=len(log) * args.steps_per_round,
        normal_steps=sum(r["phase"] == "n" for r in log) * args.steps_per_round,
        pb_steps=sum(r["phase"] == "p" for r in log) * args.steps_per_round,
        optimizer_resets=sum(r["reset"] for r in log),
        lora_params=lora_params, effective_params=effective_params(model, backbone),
        expected_dendrite_params=(dendrite_params(
            args.pb_sublayers.split(",") if args.pb_sublayers else sublayers, args.rank,
            args.pb_on, len(rng_list(args.pb_blocks) if args.pb_blocks else blocks),
            log[-1].get("integrated", 0)) if pb and not args.tiny else 0),
        train_s=sum(r["train_s"] for r in log), val_s=sum(r["val_s"] for r in log),
        report_s=sum(r["report_s"] for r in log), peak_gib=peak_gib,
        latency_ms=lat, latency_merged_ms=lat_merged, decode_ladder=decode_ladder,
        decode_ladder_merged=decode_ladder_merged, stopped_by=stopped_by, checks=checks,
        pai_refreshed=pai_refreshed,
        # three different parameter counts (the audit asked to keep them apart):
        stored_adapter_params=stored_params,                       # what the saved adapter holds
        final_trainable_params=int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        max_trainable_params=max(r["trainable"] for r in log),     # e.g. LoRA + candidates in the p phase
        samples=samples,
        dendrites=dendrites,
        adapter_sha256=adapter_sha256,
        switch_adapter=switch_info or None,                 # first-plateau checkpoint: round + sha256
        checkpoints=None if args.no_ckpt else dict(dir=f"{args.name}_ckpt", count=len(manifest),
                                                   save_s=ckpt_s, manifest="manifest.json"),
        env=run_env(model, device),
        data=dict(train=split_fingerprint(train_loader), val=split_fingerprint(val_loader),
                  test=split_fingerprint(test_loader)))
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=1))
    with open(os.path.join(args.out, f"{args.name}.json"), "w") as f:
        json.dump(dict(config=vars(args), summary=summary, log=log), f, indent=1)
    if pb and not args.keep_pai_dir and os.path.isdir(pai_dir):
        shutil.rmtree(pai_dir)                              # PAI checkpoints of THIS run only
    if checks["failed"]:
        print(f"CHECKS FAILED: {checks['failed']} (results saved, but do not trust this run as-is)")
        sys.exit(3)


USEFUL_DELTA = 1e-4     # a dendrite module is "useful" if zeroing its output raises val loss by more


@torch.no_grad()
def dendrite_census(model, method, val_loader, device, val_on):
    """Three counts of dendrite modules in the FINAL model, and their parameters:
      structural : physically present (they run their matmul + sigmoid at inference, whatever their
                   output weights are) -> what inference cost depends on
      active     : output weights not all zero
      useful     : zeroing that module's output weights alone raises val loss by > USEFUL_DELTA
    PB / GD runs: dendrite = PAI's dendrite module, output weights = '...dendrites_to_top...'.
    nlora runs  : dendrite = the sigmoid branch of DendriteLoRAConv1D, output weights = vA / vB."""
    from data import eval_loss
    if method == "nlora":
        is_out = lambda n: n.endswith(".vA") or n.endswith(".vB")
        prefix = lambda n: n.rsplit(".", 1)[0]
        is_dend = lambda n: any(n.endswith(s_) for s_ in (".vA", ".vB", ".Ad.weight", ".Bd.weight"))
        dprefix = lambda n: n.rsplit(".", 2)[0] if n.endswith(".weight") else n.rsplit(".", 1)[0]
    else:
        is_out = lambda n: "dendrites_to_top" in n
        prefix = lambda n: n.split(".dendrites_to_top")[0]
        is_dend = lambda n: "dendrite" in n and not any(s_ in n for s_ in SCAFFOLD)
        dprefix = lambda n: n.split(".dendrite")[0]
    named = dict(model.named_parameters())
    outs = {}
    for n, p in named.items():
        if is_out(n):
            outs.setdefault(prefix(n), []).append(p)
    params = {}
    for n, p in named.items():
        if is_dend(n):
            params[dprefix(n)] = params.get(dprefix(n), 0) + p.numel()
    per = {}
    for m, ps in outs.items():
        active = any(float(p.abs().max()) > 0 for p in ps)
        delta = None
        if active:
            saved = [p.detach().clone() for p in ps]
            for p in ps:
                p.zero_()
            delta = eval_loss(model, val_loader, device) - val_on
            for p, s_ in zip(ps, saved):
                p.copy_(s_)
            assert all(torch.equal(p, s_) for p, s_ in zip(ps, saved)), "census restore failed"
        per[m] = dict(active=active, val_delta=delta, params=int(params.get(m, 0)))
    return dict(structural=len(per), active=sum(v["active"] for v in per.values()),
                useful=sum(1 for v in per.values() if v["val_delta"] is not None and v["val_delta"] > USEFUL_DELTA),
                useful_threshold=USEFUL_DELTA,
                params_structural=int(sum(v["params"] for v in per.values())),
                params_active=int(sum(v["params"] for v in per.values() if v["active"])),
                per_module=per)


@torch.no_grad()
def dendrite_ablation(model, val_loader, test_loader, device, val_on, test_on):
    """Same trained model, dendrite contribution switched off: zero every dendrite output weight
    (dendrites_to_top), re-measure, then restore the exact original values.
    delta = loss_without_dendrites - loss_with_dendrites  (> 0 means the dendrites help)."""
    from data import eval_loss
    params = [p for n, p in model.named_parameters() if "dendrites_to_top" in n]
    if not params:
        return None
    saved = [p.detach().clone() for p in params]
    for p in params:
        p.zero_()
    val_off = eval_loss(model, val_loader, device)
    test_off = eval_loss(model, test_loader, device)
    for p, s in zip(params, saved):
        p.copy_(s)
    assert all(torch.equal(p, s) for p, s in zip(params, saved)), "ablation restore failed"
    return dict(val_on=val_on, val_off=val_off, val_delta=val_off - val_on,
                test_on=test_on, test_off=test_off, test_delta=test_off - test_on)


def eval_bleu_safe(model, tok, test, device):
    from data import eval_bleu
    try:
        return eval_bleu(model, tok, test, device)
    except Exception as e:                                  # never lose a finished run to BLEU
        print(f"BLEU failed: {e}")
        return None, []


if __name__ == "__main__":
    main()