"""E2: positive control. Does PB, wired exactly like our GPT-2 runs (same pb_setup.setup_pb), learn a
dendrite when there IS a pattern for it to find?

  python toy_pb.py --target nonlinear --out <dir>      (needs the PB licence, like a real PB run)
  python toy_pb.py --target noise     --out <dir>

Toy model, built to mirror LoRA's A -> B:
    x (32) --lin (wrapped by PAI, 8 neurons)--> h (8) --head (tracked, trainable)--> y_hat
Both layers are linear, so before dendrites the model can only fit a LINEAR function of x.
Targets:
    nonlinear: y = a.x + 2*sigmoid(3 b.x) + 0.1*noise   -> after the linear fit plateaus, the leftover
               error is a nonlinear function of x that a sigmoid dendrite on `lin` CAN capture
    noise:     y = a.x + 0.5*noise                       -> leftover error is pure noise: nothing to learn
Inputs are shaped [batch, 4, 32] so set_output_dimensions([-1, -1, 0]) is the same as in GPT-2.
One PAI "epoch" = one full pass over the training data (the documented usage).

Also reported:
    reference: the same toy plus one sigmoid unit per neuron, trained end-to-end by plain backprop from
               a normal init -> shows the nonlinear target IS learnable with a dendrite-sized unit
    per-epoch parameter changes by group (main weights / candidates / dendrites) -> verifies that in
               PB's dendrite ("p") phase the main weights are frozen and the candidates actually train
With --check the script exits with an error unless the expected outcome happens (used by the smoke test).

E2b (--arch lora): the exact LoRA shape - frozen W0 + A (32->4) + B (4->16, zero init), PAI wraps A.
    Teacher y = W0 x + B*(A* x + v* (sigmoid(D* x) - 0.5)) (+ noise): the leftover after the best linear
    fit is exactly what one sigmoid dendrite per A neuron can represent.
    Also reported: backprop_from_plateau (plain LoRA to its plateau, then add a dendrite with PAI-like
    small init or normal init and train by plain backprop): separates "bad start" from "PB's rule".
    perforation: does dL/dx flow through the dendrite? (see perforation_test)
    --check for E2b asserts mechanics only (frozen W0, p-phase freezing, perforation sanity); the
    outcome (does the dendrite help?) is the experiment's result, not a pass/fail condition.

Reading:
    nonlinear: dendrite added, val loss drops clearly after it, ablation delta >> 0
               -> PB + our wiring work; the GPT-2 failure is about the task/placement, not the code.
               If PB fails here too -> our setup or the library is the problem.
    noise:     no gain, ablation ~ 0 (what we saw in GPT-2).
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn


class Toy(nn.Module):
    def __init__(self, d=32, r=8):
        super().__init__()
        self.lin = nn.Linear(d, r)
        self.head = nn.Linear(r, 1)

    def forward(self, x):
        return self.head(self.lin(x)).squeeze(-1)


class LoRAToy(nn.Module):
    """E2b: the exact LoRA shape. Frozen base W0 (d -> m) + trainable A (d -> r) and B (r -> m, zero
    init), no biases, like LoRAConv1D. PAI wraps A, as in the GPT-2 runs ('PB on A')."""
    def __init__(self, W0, r=4):
        super().__init__()
        m, d = W0.shape
        self.base = nn.Linear(d, m, bias=False)
        with torch.no_grad():
            self.base.weight.copy_(W0)
        self.base.weight.requires_grad_(False)
        self.A = nn.Linear(d, r, bias=False)
        self.B = nn.Linear(r, m, bias=False)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(x))


def lora_teacher(d=32, m=16, r=4, seed=0):
    """Teacher y = W0 x + B*(A* x + v* * (sigmoid(D* x) - 0.5)): the nonlinear part lives exactly where a
    dendrite on A can put it (one sigmoid unit per A neuron, routed through B)."""
    g = torch.Generator().manual_seed(seed + 123)
    return dict(W0=torch.randn(m, d, generator=g) / d ** 0.5,
                A=torch.randn(r, d, generator=g) / d ** 0.5,
                B=torch.randn(m, r, generator=g),
                D=torch.randn(r, d, generator=g) * 3 / d ** 0.5,
                v=torch.randn(r, generator=g).sign() * 1.5)


def make_lora_data(target, n, T, seq=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = T["W0"].shape[1]
    x = torch.randn(n, seq, d, generator=g)
    eps = torch.randn(n, seq, T["W0"].shape[0], generator=g)
    h = x @ T["A"].T
    if target == "nonlinear":
        # centred: sigmoid(z) - 0.5 has zero mean (z is symmetric). Uncentred, its mean 0.5*v would be a
        # constant offset that bias-free LoRA cannot fit, and the dendrite's "gain" would just be a bias.
        h = h + T["v"] * (torch.sigmoid(x @ T["D"].T) - 0.5)
        y = x @ T["W0"].T + h @ T["B"].T + 0.1 * eps
    else:
        y = x @ T["W0"].T + h @ T["B"].T + 0.5 * eps
    return x, y


def _param(model, tag):
    """Weight of submodule `tag`, wrapped by PAI ('<tag>.main_module.weight') or not ('<tag>.weight')."""
    return next(p for n, p in model.named_parameters()
                if n in (f"{tag}.weight", f"{tag}.main_module.weight"))


def perforation_test(model, x, device):
    """Does the error gradient flow back through the dendrite into the layer input x?
    PB's paper: dendrites are 'perforated' - the gradient to earlier layers skips them.
    With y = W0 x + B h and h = A x + dendrite(x):
        perforated : dL/dx = W0^T g_y + A^T g_h            (g_h = B^T g_y)
        full       : dL/dx = W0^T g_y + A^T g_h + D^T (v * sigmoid'(D x) * g_h)
    We take dL/dx from autograd on the PAI model and compare it with the perforated formula, which
    needs only W0, A, B (no knowledge of PAI's internal dendrite layout). rel_diff ~ 0 -> perforated
    (no gradient through dendrites); clearly > 0 -> gradient flows through the dendrites.
    Sanity: with the dendrite output weights zeroed the two must agree in either case."""
    pn = dict(model.named_parameters())
    W0, A, B = _param(model, "base"), _param(model, "A"), _param(model, "B")

    def grads():
        model.eval()
        xx = x.to(device).clone().requires_grad_(True)
        y = model(xx)
        y.retain_grad()
        loss = (y ** 2).sum() / y.numel()            # any loss works: the test is about the backward path
        model.zero_grad(set_to_none=True)
        loss.backward()
        g_y = y.grad
        perf = g_y @ W0 + (g_y @ B) @ A
        return xx.grad, perf
    g, perf = grads()
    out = dict(rel_diff=float(((g - perf).norm() / g.norm().clamp_min(1e-30)).detach()))
    top = [p for n, p in pn.items() if "dendrites_to_top" in n]
    if top:
        saved = [p.detach().clone() for p in top]
        with torch.no_grad():
            for p in top:
                p.zero_()
        g0, perf0 = grads()
        out["rel_diff_dendrite_output_zeroed"] = float(((g0 - perf0).norm() / g0.norm().clamp_min(1e-30)).detach())
        # Decisive version: the backward PATH does not depend on the output weights' value, but with
        # tiny trained values a real path adds almost nothing. Set them to 1 and look again.
        with torch.no_grad():
            for p in top:
                p.fill_(1.0)
        g1, perf1 = grads()
        out["rel_diff_dendrite_output_ones"] = float(((g1 - perf1).norm() / g1.norm().clamp_min(1e-30)).detach())
        out["verdict"] = ("perforated (no gradient through the dendrite)"
                          if out["rel_diff_dendrite_output_ones"] < 1e-5 else "gradient flows through the dendrite")
        with torch.no_grad():
            for p, s in zip(top, saved):
                p.copy_(s)
    return out


def make_data(target, n, d=32, seq=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(d, generator=g) / d ** 0.5
    b = torch.randn(d, generator=g) / d ** 0.5
    x = torch.randn(n, seq, d, generator=g)
    eps = torch.randn(n, seq, generator=g)
    lin = x @ a
    if target == "nonlinear":
        y = lin + 2 * torch.sigmoid(3 * (x @ b)) + 0.1 * eps
    else:
        y = lin + 0.5 * eps
    return x, y


@torch.no_grad()
def mse(model, x, y, device, bs=1024):
    model.eval()
    tot = 0.0
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs].to(device), y[i:i + bs].to(device)
        tot += float(((model(xb) - yb) ** 2).sum())
    return tot / y.numel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["nonlinear", "noise"], default="nonlinear")
    ap.add_argument("--arch", choices=["toy", "lora"], default="toy",
                    help="toy: Linear(32->8) -> head (E2). lora: frozen W0 + LoRA A,B, dendrite on A (E2b)")
    ap.add_argument("--force_gd", action="store_true",
                    help="PAI with Perforated Backpropagation forced OFF (gradient-descent dendrites)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_val", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--max_epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0,
                    help="model init + shuffling (+ references). Data and teacher stay fixed across seeds")
    ap.add_argument("--allow_gd", action="store_true", help="test only: open-source GD dendrites")
    ap.add_argument("--scratch", default=None, help="folder for PAI's own files (default: <out>/pai)")
    ap.add_argument("--check", action="store_true", help="exit with an error if the expected outcome fails")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scratch = a.scratch or os.path.join(a.out, f"pai_toy_{a.target}")
    os.makedirs(scratch, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)     # model init (data use their own fixed generators)

    if a.arch == "lora":
        T = lora_teacher()
        xtr, ytr = make_lora_data(a.target, a.n_train, T, seed=0)
        xva, yva = make_lora_data(a.target, a.n_val, T, seed=1)     # same teacher, new rows
    else:
        xtr, ytr = make_data(a.target, a.n_train, seed=0)
        xva, yva = make_data(a.target, a.n_train + a.n_val, seed=0)   # same a, b (same seed) ...
        xva, yva = xva[a.n_train:], yva[a.n_train:]                     # ... but rows not used for training

    import pb_setup
    from perforatedai import globals_perforatedai as GPA
    cwd = os.getcwd()
    os.chdir(scratch)                                     # PAI writes its files here
    model = LoRAToy(T["W0"]) if a.arch == "lora" else Toy()
    model = pb_setup.setup_pb(model, [".A" if a.arch == "lora" else ".lin"], f"toy_{a.arch}_{a.target}",
                              "history", a.patience, 5, 5, 2, 50, None,
                              require_pb=not (a.allow_gd or a.force_gd), max_dendrites=1, force_gd=a.force_gd)
    model = model.to(device)
    opt = pb_setup.make_pb_optimizer(model, a.lr)

    def group(n):
        return ("candidate" if "candidate" in n else
                "dendrite" if ("dendrite" in n) else "main")
    if a.arch == "lora":                                  # frozen base must stay frozen
        base0 = _param(model, "base").detach().clone()

    log, at_switch, completed = [], None, False
    perforation_live = None
    g = torch.Generator().manual_seed(1 + a.seed)
    for ep in range(1, a.max_epochs + 1):
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), a.bs):
            idx = perm[i:i + a.bs]
            xb, yb = xtr[idx].to(device), ytr[idx].to(device)
            loss = ((model(xb) - yb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        val = mse(model, xva, yva, device)
        phase = pb_setup.tracker_state()[0]
        change = {}
        for n, p in model.named_parameters():
            if n in before:
                k = group(n)
                change[k] = max(change.get(k, 0.0), float((p.detach() - before[n]).abs().max()))
        model, restructured, complete = pb_setup.report(val, model)
        model = model.to(device)
        nxt, integrated = pb_setup.tracker_state()
        log.append(dict(epoch=ep, phase=phase, val=val, next_phase=nxt, integrated=integrated,
                        restructured=bool(restructured), max_param_change=change,
                        s=time.perf_counter() - t0))
        print(log[-1])
        if a.arch == "lora":
            # perforation test while a dendrite is LIVE (output weights non-zero); keep the latest one.
            # (At the end PAI may have removed the dendrite, which would make the test vacuous.)
            top = [p for n, p in model.named_parameters() if "dendrites_to_top" in n]
            if top and any(float(p.detach().abs().max()) > 0 for p in top):
                perforation_live = dict(epoch=ep, phase=nxt, **perforation_test(model, xva[:256], device))
        if restructured and at_switch is None:
            at_switch = dict(epoch=ep, val=mse(model, xva, yva, device))
        if complete:
            completed = True
            break
        if restructured:
            opt = pb_setup.make_pb_optimizer(model, a.lr)
    os.chdir(cwd)

    final = mse(model, xva, yva, device)
    params = [p for n, p in model.named_parameters() if "dendrites_to_top" in n]
    abl = None
    if params:
        saved = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p in params:
                p.zero_()
        off = mse(model, xva, yva, device)
        with torch.no_grad():
            for p, s in zip(params, saved):
                p.copy_(s)
        abl = dict(val_on=final, val_off=off, delta=off - final,
                   out_w_abs_mean=float(torch.cat([s.flatten() for s in saved]).abs().mean()))
    # best possible linear fit, for reference: how much loss is nonlinear?
    X = torch.cat([xtr.reshape(-1, xtr.shape[-1]), torch.ones(xtr.shape[0] * xtr.shape[1], 1)], 1)
    Xv = torch.cat([xva.reshape(-1, xva.shape[-1]), torch.ones(xva.shape[0] * xva.shape[1], 1)], 1)
    k_out = 1 if a.arch == "toy" else ytr.shape[-1]       # lora arch: multi-output least squares
    w = torch.linalg.lstsq(X, ytr.reshape(-1, k_out)).solution
    lin_best = float(((Xv @ w) - yva.reshape(-1, k_out)).pow(2).mean())
    base_changed = None
    if a.arch == "lora":
        base_now = _param(model, "base")
        base_changed = float((base_now.detach().cpu() - base0.cpu()).abs().max())
    perforation = dict(final_model=perforation_test(model, xva[:256], device), live=perforation_live) \
        if a.arch == "lora" else None
    # reference: same model + one sigmoid unit per neuron, trained end-to-end by plain backprop
    torch.manual_seed(a.seed)

    class Ref(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin, self.dend, self.head = nn.Linear(32, 8), nn.Linear(32, 8), nn.Linear(8, 1)
            self.v = nn.Parameter(torch.full((8,), 0.1))

        def forward(self, x):
            return self.head(self.lin(x) + self.v * torch.sigmoid(self.dend(x))).squeeze(-1)

    class RefLoRA(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = LoRAToy(T["W0"])
            self.dend = nn.Linear(32, 4, bias=False)
            self.v = nn.Parameter(torch.full((4,), 0.1))

        def forward(self, x):
            c = self.core
            return c.base(x) + c.B(c.A(x) + self.v * torch.sigmoid(self.dend(x)))
    # E2b: every backprop reference gets PB's exact epoch budget (PB ran len(log) epochs, its first
    # switch at at_switch["epoch"]), so "PB vs backprop" is not a comparison of training lengths.
    # E2 keeps its original 60-epoch learnability reference.
    total_ep = len(log)
    switch_ep = at_switch["epoch"] if at_switch else min(20, total_ep)
    ref_epochs = total_ep if a.arch == "lora" else 60
    ref = (RefLoRA() if a.arch == "lora" else Ref()).to(device)
    ropt = torch.optim.Adam([p for p in ref.parameters() if p.requires_grad], lr=a.lr)
    for ep in range(ref_epochs):
        ref.train()
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), a.bs):
            idx = perm[i:i + a.bs]
            loss = ((ref(xtr[idx].to(device)) - ytr[idx].to(device)) ** 2).mean()
            ropt.zero_grad(); loss.backward(); ropt.step()
    ref_val = mse(ref, xva, yva, device)

    # E2b only: is the problem the START (a converged LoRA = stationary point) or PB's training rule?
    # Plain LoRA trained to its plateau, then a dendrite added and everything trained by plain backprop.
    #   init 'pai'   : dendrite input weights ~ N(0, 0.01^2), output weights v = 0 (PAI-like start)
    #   init 'normal': dendrite input weights ~ N(0, 1/d) (default-scale), v = 0
    def train(mdl, epochs):
        o = torch.optim.Adam([p for p in mdl.parameters() if p.requires_grad], lr=a.lr)
        for _ in range(epochs):
            mdl.train()
            perm = torch.randperm(len(xtr), generator=g)
            for i in range(0, len(xtr), a.bs):
                idx = perm[i:i + a.bs]
                loss = ((mdl(xtr[idx].to(device)) - ytr[idx].to(device)) ** 2).mean()
                o.zero_grad(); loss.backward(); o.step()
        return mse(mdl, xva, yva, device)
    from_plateau = None
    if a.arch == "lora":
        torch.manual_seed(a.seed)
        plain = LoRAToy(T["W0"]).to(device)
        plateau_val = train(plain, switch_ep)
        from_plateau = dict(plateau_val=plateau_val, plateau_epochs=switch_ep,
                            epochs_after=total_ep - switch_ep)
        for init, sd in (("pai", 0.01), ("normal", 1 / 32 ** 0.5)):
            torch.manual_seed(1 + a.seed)
            m2 = RefLoRA().to(device)
            m2.core.load_state_dict(plain.state_dict())
            with torch.no_grad():
                m2.dend.weight.normal_(0, sd)
                m2.v.zero_()
            from_plateau[init] = train(m2, total_ep - switch_ep)

    p_epochs = [r for r in log if r["phase"] == "p"]
    res = dict(target=a.target, arch=a.arch, pb_enabled=bool(GPA.pc.get_perforated_backpropagation()),
               base_max_change=base_changed, perforation=perforation, backprop_from_plateau=from_plateau,
               seed=a.seed, best_linear_val=lin_best, reference_backprop_dendrite_val=ref_val,
               reference_epochs=ref_epochs,
               at_first_switch=at_switch, final_val=final, completed=completed,
               epochs=len(log), p_epochs=len(p_epochs),
               p_phase_max_main_change=max((r["max_param_change"].get("main", 0.0) for r in p_epochs), default=None),
               # strict when PAI names its candidates '...candidate...'; otherwise fall back to any non-main
               # parameter (flagged by candidates_named=False, so the result is read with that caveat)
               candidates_named=any("candidate" in r["max_param_change"] for r in p_epochs),
               p_phase_max_candidate_change=(
                   max((r["max_param_change"].get("candidate", 0.0) for r in p_epochs), default=None)
                   if any("candidate" in r["max_param_change"] for r in p_epochs) else
                   max((max([v for k, v in r["max_param_change"].items() if k != "main"] or [0.0])
                        for r in p_epochs), default=None)),
               param_names=[n for n, _ in model.named_parameters()],
               dendrites_integrated=pb_setup.tracker_state()[1], ablation=abl, log=log)
    tag = f"{a.target}" if a.arch == "toy" else f"lora_{a.target}"
    tag += "_gd" if a.force_gd else ""
    tag += f"_s{a.seed}" if a.seed else ""
    json.dump(res, open(os.path.join(a.out, f"toy_pb_{tag}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("log", "param_names")}, indent=1))

    if a.check:
        fails = []
        if not (a.allow_gd or a.force_gd) and not res["pb_enabled"]:
            fails.append("PB is not enabled")
        if a.force_gd and res["pb_enabled"]:
            fails.append("--force_gd but PB is enabled")
        if base_changed:
            fails.append(f"frozen base W0 changed ({base_changed:.2e})")
        for k, pt in (perforation or {}).items():
            if pt and pt.get("rel_diff_dendrite_output_zeroed", 0.0) > 1e-4:
                fails.append(f"perforation test sanity failed ({k}): {pt}")
        if a.arch == "lora" and not (perforation or {}).get("live"):
            print("NOTE: no live dendrite was seen, so the perforation test did not run on one")
        if not completed and a.arch != "lora":
            fails.append("PAI never reported training complete (hit --max_epochs)")
        if not completed and a.arch == "lora":
            print("NOTE: PAI did not report complete within --max_epochs (E2b: recorded, not a failure)")
        if a.arch == "lora":
            pass        # E2b is an experiment: its outcome is the result, --check only asserts mechanics
        elif a.target == "nonlinear":
            gap = at_switch["val"] - final if at_switch else 0.0
            if res["dendrites_integrated"] < 1:
                fails.append("no dendrite integrated")
            # PB working = a clear improvement after the dendrite (10%), not necessarily a large one
            if not at_switch or final > 0.9 * at_switch["val"]:
                fails.append(f"val did not improve by >=10% after the dendrite ({at_switch} -> {final:.4f})")
            if not abl or abl["delta"] < 0.5 * gap:
                fails.append(f"ablation too small: {abl}")
            if ref_val > 0.5 * lin_best:
                fails.append(f"reference backprop dendrite did not learn the target ({ref_val:.4f})")
        elif a.target == "noise":
            if at_switch and final < 0.9 * at_switch["val"]:
                fails.append(f"unexpected gain on pure noise ({at_switch['val']:.4f} -> {final:.4f})")
        if p_epochs:                                     # only PB has a dendrite ("p") phase
            if res["p_phase_max_main_change"] and res["p_phase_max_main_change"] > 0:
                fails.append(f"main weights changed during p phase ({res['p_phase_max_main_change']:.2e})")
            if not res["p_phase_max_candidate_change"]:
                fails.append("candidates did not change during p phase")
        elif not (a.allow_gd or a.force_gd):
            fails.append("PB run had no p (dendrite) phase")
        print("CHECK", "PASS" if not fails else f"FAIL: {fails}")
        if fails:
            raise SystemExit(1)


if __name__ == "__main__":
    main()