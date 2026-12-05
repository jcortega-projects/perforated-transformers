"""Why are the PB dendrites unused?  E0 (inspect the trained dendrites) + E1 (is there anything left to learn?)

  python why_probe.py --results <dir> --pb_run pbA_r8_conv_s0 --ctrl_run ctrl_pbA_r8_conv_s0 --out <dir>

E0  - on the trained PB model (rebuilt in plain PyTorch from <pb_run>_adapter.pt):
      * size of the dendrite input weights Ad and output weights vA. The initial weights were not
        saved, so "did they move?" is answered only against the expected init scale (PAI's candidate
        init multiplier, 0.01 by default per the open-source globals - not verified in perforatedbp)
        and against A, not against the true starting values.
      * z = Ad x on real tokens: how spread out is it?  If |z| is small, sigmoid(z) ~ 0.5 + z/4,
        i.e. the dendrite is almost LINEAR -> it can only add what A (also linear in x) could add.
        nonlinearity = rms(sigmoid(z) - (0.5 + z/4)) / rms(sigmoid(z) - 0.5)   (0 = perfectly linear)
      * contribution: rms of the dendrite term vs rms of the LoRA term, both after B and scale.
E1  - on the converged plain-LoRA control (no dendrite), for a few blocks:
      x      = input of the LoRA layer (768)                 what a dendrite on A would see
      dA     = dLoss/d(A x)  (r = 8 values per token)        the error PB asks a dendrite on A to track
      dY     = dLoss/d(layer output) (2304 per token)        the error at the whole c_attn output
      Then: how much of the error can be predicted from x, on held-out tokens (R^2)?
        linear        ridge regression x -> error
        +sigmoid(s)   ridge on [x, 1024 random sigmoid(w.x + c) features], w ~ N(0, s^2)
                      s = 0.01 is about PAI's default candidate scale (z spread ~0.28), 0.1 and 0.5 larger
        mlp           768 -> 512 -> out, trained by Adam with early stopping
        mlp_shuffled  same MLP on shuffled (x, error) pairs = the noise floor (should be ~0 or below)
      and max |corr(x_i, error_j)|: near the noise floor 1/sqrt(N) means LoRA has removed all linear
      correlation (what "gradient ~ 0 at a plateau" predicts).
        dendrite_like  capacity-matched to PB: for dA, linear + one trainable sigmoid unit per output neuron
                       (exactly one dendrite per LoRA neuron); for dY, linear + 8 shared sigmoid units
                       (the rank-8 bottleneck). Trained end-to-end by Adam with normal init, so it measures
                       what a dendrite of this size COULD capture, not what PB's procedure found.
      Reading (careful wording - these are diagnostics, not proofs):
        mlp / dendrite_like > linear > shuffled -> nonlinear structure is detectable from this input;
                                                   if dendrite_like captures it, a PB-sized dendrite could too (H1).
        everything ~ shuffled  -> no structure detectable BY THESE PROBES at this sample size (supports H2,
                                  does not prove nothing is learnable).
        dY predictable, dA not -> the rank-8 projection may hide structure that exists at the full output (H3).
      Train/val/test splits are by meaning representation (MR): all references of one MR stay in one
      split, so the probes cannot score by recognising an MR they saw during fitting.
      max|corr| is compared with a permutation null (same statistic with the error rows shuffled),
      not with 1/sqrt(N): it is a max over thousands of pairs.
Added after audit 4:
  h->dY    the input a dendrite on B sees (h = A x, 8 values) vs B's output error: the PB-on-B question.
  cc       PB-inspired normalised-correlation probe: one unit per error neuron trained to maximise
           |corr(unit, error)| on train, scored on held-out MRs, vs a shuffled-pairing null. Related to
           PB's covariance-based candidate objective, NOT an exact reproduction of the licensed algorithm.
  --adapter switch   run E1 on the first-plateau weights PB's candidates actually saw (not the final ones).
Errors are per-token (loss summed over tokens, not averaged) so batches with different lengths are
on the same scale. R^2 is scale-free, so the absolute gradient scale does not matter.
"""
import argparse
import json
import os
import types
from types import SimpleNamespace

import torch
import torch.nn as nn

from dendrite_lora import ACTS


# ---------------------------------------------------------------------------------------------
# data capture
# ---------------------------------------------------------------------------------------------
def _capture_forward(self, x):
    """Same math as DendriteLoRAConv1D.forward without dendrites, but keeps x, A x and the output
    so their gradients can be read after backward."""
    h = self.A(x)
    h.retain_grad()
    y = self.base(x) + self.B(h) * self.scale
    y.retain_grad()
    self._cap = (x.detach(), h, y)
    return y


def capture(model, loader, paths, n_tokens, device, seed=0):
    """Run forward + backward on training batches; return per path: x, dA, dY (CPU float32),
    plus an MR group id per token so train/test can be split by MR (no leakage)."""
    mods = dict(model.named_modules())
    for p in paths:
        mods[p].forward = types.MethodType(_capture_forward, mods[p])
    g = torch.Generator().manual_seed(seed)
    store = {p: dict(x=[], h=[], dA=[], dY=[]) for p in paths}
    seq_ids, got = [], 0
    mr_id = {}                                              # prompt (MR) tokens -> group id
    model.eval()                                            # no dropout: stable errors
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        model.zero_grad(set_to_none=True)
        out = model(**b)
        n_lab = (b["labels"][:, 1:] != -100).sum()
        (out.loss * n_lab).backward()                       # summed loss -> per-token error scale
        mask = b["attention_mask"].bool()
        keep = mask & (torch.rand(mask.shape, generator=g).to(device) < 0.5)   # thin out tokens
        # group id = the row's MR: the prompt tokens (label -100, not padding). All references of the
        # same MR get the same id, so a train/test split by id never splits an MR.
        prompt = (b["labels"] == -100) & mask
        rows = [mr_id.setdefault(tuple(b["input_ids"][i][prompt[i]].tolist()), len(mr_id))
                for i in range(mask.shape[0])]
        sid = torch.tensor(rows, device=device)[:, None].expand_as(mask)
        seq_ids.append(sid[keep].cpu())
        for p in paths:
            x, h, y = mods[p]._cap
            store[p]["x"].append(x[keep].float().cpu())
            store[p]["h"].append(h.detach()[keep].float().cpu())
            store[p]["dA"].append(h.grad[keep].float().cpu())
            store[p]["dY"].append(y.grad[keep].float().cpu())
        got += int(keep.sum())
        if got >= n_tokens:
            break
    for p in paths:
        del mods[p].forward                                 # restore the class forward
        mods[p]._cap = None
    cat = lambda xs: torch.cat(xs)[:n_tokens]
    return {p: {k: cat(v) for k, v in d.items()} for p, d in store.items()}, cat(seq_ids)


# ---------------------------------------------------------------------------------------------
# probes
# ---------------------------------------------------------------------------------------------
def standardize(tr, te):
    mu, sd = tr.mean(0), tr.std(0).clamp_min(1e-12)
    return (tr - mu) / sd, (te - mu) / sd


def r2(pred, y):
    """Mean over output dims of 1 - SSE/SST (each dim weighted equally), on standardized targets."""
    sse = ((pred - y) ** 2).sum(0)
    sst = ((y - y.mean(0)) ** 2).sum(0).clamp_min(1e-12)
    return float((1 - sse / sst).mean())


def ridge_fit(Ftr, ytr, lam):
    """Ridge weights (last row = bias)."""
    Ftr1 = torch.cat([Ftr, torch.ones(len(Ftr), 1, device=Ftr.device)], 1)
    A = Ftr1.T @ Ftr1 + lam * len(Ftr1) * torch.eye(Ftr1.shape[1], device=Ftr.device)
    return torch.linalg.solve(A, Ftr1.T @ ytr)


def ridge(Ftr, ytr, Fte, lam):
    W = ridge_fit(Ftr, ytr, lam)
    return torch.cat([Fte, torch.ones(len(Fte), 1, device=Fte.device)], 1) @ W


def ridge_best(Ftr, ytr, Fte, yte, Fva, yva):
    """Pick lambda on the validation split, report test R^2 of the train-only fit."""
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        s = r2(ridge(Ftr, ytr, Fva, lam), yva)
        if best is None or s > best[0]:
            best = (s, lam)
    # test score from the TRAIN-only fit, so every probe (linear, sigmoid features, dendrite_like, mlp)
    # is fitted on the same data and only uses validation for selection
    return r2(ridge(Ftr, ytr, Fte, best[1]), yte), best[1]


def mlp_r2(xtr, ytr, xva, yva, xte, yte, device, epochs=150, seed=0, bs=256, patience=25):
    """768 -> 512 -> out MLP. Small batches and a long patience (25 epochs): in tests the MLP first sits
    on a plateau at the linear fit for ~20 epochs before it learns the nonlinear part, and a short
    patience stops it right there (then it would report 'nothing beyond linear' wrongly)."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(xtr.shape[1], 512), nn.GELU(), nn.Linear(512, ytr.shape[1])).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    best, best_state, bad = -1e9, None, 0
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr), device=device)
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            loss = ((net(xtr[idx]) - ytr[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            s = r2(net(xva), yva)
        if s > best:
            best, best_state, bad = s, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        return r2(net(xte), yte)


class DendriteLike(nn.Module):
    """Linear part + sigmoid units, trained jointly (as after PB integration, where A keeps training).
    The linear part starts at the ridge solution. per_output=True: output j gets its own unit
    v_j*sigmoid(w_j.x + c_j) (= one PB dendrite per neuron); per_output=False: `hidden` shared units
    mapped to all outputs (a rank-`hidden` bottleneck).
    Units start nonlinear (|w.x| ~ 2) with small non-zero output weights. In tests, whether such a unit
    escapes the plateau at the linear fit depended on the random start (1 of 3 starts stayed stuck, for
    both this init and a PB-style tiny init), so the probe is run from 3 starts (see probe())."""
    def __init__(self, d_in, d_out, hidden, per_output, W_lin, w_scale=2.0, v_scale=0.1):
        super().__init__()
        self.per_output = per_output
        self.lin = nn.Linear(d_in, d_out)
        with torch.no_grad():
            self.lin.weight.copy_(W_lin[:-1].T)
            self.lin.bias.copy_(W_lin[-1])
        n = d_out if per_output else hidden
        self.inp = nn.Linear(d_in, n)
        nn.init.normal_(self.inp.weight, std=w_scale / d_in ** 0.5)   # x standardized -> z std ~ w_scale
        nn.init.uniform_(self.inp.bias, -w_scale, w_scale)
        if per_output:
            self.v = nn.Parameter(torch.randn(d_out) * v_scale)
        else:
            self.out = nn.Linear(hidden, d_out, bias=False)
            nn.init.normal_(self.out.weight, std=v_scale / hidden ** 0.5)

    def forward(self, x):
        s = torch.sigmoid(self.inp(x))
        return self.lin(x) + (self.v * s if self.per_output else self.out(s))


def fit_joint_r2(net, X, Y, linear_test_r2, epochs=150, patience=25, lr=3e-3, bs=256):
    """Train linear part + units jointly, early-stop on val R^2. The baseline to beat on val is the
    linear fit; if no epoch beats it, report the linear test R^2 (units would be switched off)."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    with torch.no_grad():
        best = r2(net.lin(X["va"]), Y["va"])
    best_state, bad = None, 0
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(X["tr"]), device=X["tr"].device)
        for i in range(0, len(X["tr"]), bs):
            idx = perm[i:i + bs]
            loss = ((net(X["tr"][idx]) - Y["tr"][idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            s = r2(net(X["va"]), Y["va"])
        if s > best:
            best, best_state, bad = s, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is None:
        return linear_test_r2, best
    net.load_state_dict(best_state)
    with torch.no_grad():
        return r2(net(X["te"]), Y["te"]), best


def max_abs_corr(x, d):
    xs = (x - x.mean(0)) / x.std(0).clamp_min(1e-12)
    ds = (d - d.mean(0)) / d.std(0).clamp_min(1e-12)
    c = xs.T @ ds / (len(x) - 1)
    return float(c.abs().max()), float(c.abs().mean())


def probe(x, d, seq, device, sig_scales=(0.01, 0.1, 0.5), n_feat=1024, seed=0, cc=True, cc_only=False):
    """All probes for one (input, error) pair. Train/val/test split by MR id.
    cc: also run the covariance (cascade-correlation) probe on the same split."""
    u = torch.unique(seq)
    g = torch.Generator().manual_seed(seed)
    u = u[torch.randperm(len(u), generator=g)]
    n = len(u)
    te_ids, va_ids = set(u[: n // 4].tolist()), set(u[n // 4: n // 4 + n // 8].tolist())
    s = seq.tolist()
    te = torch.tensor([i in te_ids for i in s]); va = torch.tensor([i in va_ids for i in s])
    tr = ~(te | va)
    X = {k: x[m].to(device) for k, m in (("tr", tr), ("va", va), ("te", te))}
    Y = {k: d[m].to(device) for k, m in (("tr", tr), ("va", va), ("te", te))}
    X["tr"], X["te"] = standardize(X["tr"], X["te"])
    X["va"] = (x[va].to(device) - x[tr].to(device).mean(0)) / x[tr].to(device).std(0).clamp_min(1e-12)
    ytr_mu, ytr_sd = Y["tr"].mean(0), Y["tr"].std(0).clamp_min(1e-30)
    Y = {k: (v - ytr_mu) / ytr_sd for k, v in Y.items()}

    res = dict(n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()))
    if cc:
        res["cc"] = cc_probe(X, Y, device, seed=seed)
    if cc_only:
        return res
    res["max_abs_corr"], res["mean_abs_corr"] = max_abs_corr(X["tr"], Y["tr"])
    # permutation null: the same max over all (input, error) pairs after breaking the pairing
    nulls = []
    for k in range(5):
        pp = torch.randperm(len(Y["tr"]), generator=torch.Generator().manual_seed(100 + k)).to(device)
        nulls.append(max_abs_corr(X["tr"], Y["tr"][pp])[0])
    res["max_abs_corr_null_mean"], res["max_abs_corr_null_max"] = sum(nulls) / len(nulls), max(nulls)
    res["linear"], res["linear_lambda"] = ridge_best(X["tr"], Y["tr"], X["te"], Y["te"], X["va"], Y["va"])
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    for sc in sig_scales:
        W = (torch.randn(x.shape[1], n_feat, generator=gen) * sc).to(device)
        c = (torch.randn(n_feat, generator=gen) * sc).to(device)
        f = lambda Z: torch.cat([Z, torch.sigmoid(Z @ W + c)], 1)
        res[f"linear+sigmoid_s{sc}"], _ = ridge_best(f(X["tr"]), Y["tr"], f(X["te"]), Y["te"],
                                                     f(X["va"]), Y["va"])
    # capacity-matched nonlinear probe, starting from the ridge solution (fit on train only)
    W_lin = ridge_fit(X["tr"], Y["tr"], res["linear_lambda"])
    d_out = Y["tr"].shape[1]
    per_output = d_out <= 64                       # dA (r outputs): one unit per neuron; dY: 8 shared units
    # 3 random inits, pick by VALIDATION R^2 (whether a unit escapes the linear plateau depends on init)
    tries = []
    for k in range(3):
        torch.manual_seed(seed + 10 * k)
        tries.append(fit_joint_r2(DendriteLike(x.shape[1], d_out, 8, per_output, W_lin).to(device),
                                  X, Y, res["linear"]))
    res["dendrite_like"] = max(tries, key=lambda t: t[1])[0]
    res["mlp"] = mlp_r2(X["tr"], Y["tr"], X["va"], Y["va"], X["te"], Y["te"], device, seed=seed)
    perm = torch.randperm(len(Y["tr"]), generator=torch.Generator().manual_seed(seed + 2)).to(device)
    res["mlp_shuffled"] = mlp_r2(X["tr"], Y["tr"][perm], X["va"], Y["va"], X["te"], Y["te"], device,
                                 seed=seed)
    return res


def _corr_cols(s, e):
    """Per-column Pearson correlation between s[:, j] and e[:, j]."""
    s = s - s.mean(0); e = e - e.mean(0)
    return (s * e).sum(0) / (s.norm(dim=0) * e.norm(dim=0)).clamp_min(1e-12)


def _train_candidates(X, Y, kind, scale, steps, lr, seed):
    """One candidate unit per error column j, trained to maximise |corr(unit_j(x), e_j)| on the TRAIN
    split (the cascade-correlation objective PB's candidates use, normalised by std so its size is
    comparable across layers). Unit = sigmoid(w.x + b) (kind 'sigmoid') or w.x (kind 'linear').
    The step is chosen on VAL; returns (VAL |corr|, TEST |corr|) per column at that step."""
    g = torch.Generator().manual_seed(seed)
    d, k = X["tr"].shape[1], Y["tr"].shape[1]
    W = (torch.randn(d, k, generator=g) * scale).to(X["tr"].device).requires_grad_()
    b = torch.zeros(k, device=X["tr"].device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    unit = (lambda Z: torch.sigmoid(Z @ W + b)) if kind == "sigmoid" else (lambda Z: Z @ W + b)
    best_va, best = -1.0, None
    for t in range(steps + 1):
        if t % 10 == 0:
            with torch.no_grad():
                va_cols = _corr_cols(unit(X["va"]), Y["va"]).abs()
                if float(va_cols.mean()) > best_va:
                    best_va = float(va_cols.mean())
                    best = (va_cols.detach(), _corr_cols(unit(X["te"]), Y["te"]).abs().detach())
        if t == steps:
            break
        opt.zero_grad()
        loss = -_corr_cols(unit(X["tr"]), Y["tr"]).abs().sum()
        loss.backward()
        opt.step()
    return best


def _pool_runs(X, Y, kind, scale, steps, lr, seed, n_pool):
    """n_pool candidates per column from different random inits: [(val |corr|, test |corr|), ...]."""
    return [_train_candidates(X, Y, kind, scale, steps, lr, seed + 7 * k) for k in range(n_pool)]


def _pick(runs):
    """Candidate POOL, as in cascade-correlation: per column keep the candidate with the best VAL
    |corr| and return its TEST |corr|."""
    va = torch.stack([r[0] for r in runs]); te = torch.stack([r[1] for r in runs])
    return te.gather(0, va.argmax(0, keepdim=True))[0]


def cc_probe(X, Y, device, scales=(0.01, 0.1), steps=1000, lr=1e-2, max_cols=64, seed=0, n_null=3,
             n_pool=4):
    """PB-inspired normalised-correlation probe (related to, not identical to, PB's covariance
    objective; the licensed candidate algorithm is closed source): can a PB-style candidate (one unit per error neuron, trained on the
    cascade-correlation objective) find held-out correlation with that neuron's error?
    At a converged LoRA, the A/B gradient is ~0, i.e. the error is uncorrelated with every LINEAR
    function of the input on the training data (H1), so a linear unit should find ~ the null.
    Sigmoid units: whether one escapes the near-linear start depends on the init scale AND the data
    (tested: on one dataset scale 0.01 escapes and 0.1 stays stuck, on another the reverse; the stuck
    unit drifts its bias into saturation and overfits). So we report each scale (0.01 ~ PAI's default
    candidate scale) and 'sigmoid_best' = the pool over all scales and inits, picked on VAL per column.
    sigmoid_best >> null -> a PB-sized unit CAN find structure; a per-scale value ~ null next to it ->
    that init gets stuck. Null: identical procedure with the (input, error) pairing shuffled in every
    split. Uses at most `max_cols` error columns (the first ones, for the 2304-wide dY)."""
    Yc = {k: v[:, :max_cols] for k, v in Y.items()}
    perms = []
    for k in range(n_null):
        gperm = torch.Generator().manual_seed(1000 + k)
        perms.append({s_: v[torch.randperm(len(v), generator=gperm).to(v.device)] for s_, v in Yc.items()})
    summ = lambda te, nulls: dict(test_abs_corr_mean=float(te.mean()), test_abs_corr_max=float(te.max()),
                                  null_mean=sum(float(n.mean()) for n in nulls) / len(nulls),
                                  null_max=max(float(n.mean()) for n in nulls), n_cols=int(te.numel()))
    out = {}
    lin_sc = 1.0 / X["tr"].shape[1] ** 0.5
    out["linear"] = summ(_pick(_pool_runs(X, Yc, "linear", lin_sc, steps, lr, seed, n_pool)),
                         [_pick(_pool_runs(X, Yp, "linear", lin_sc, steps, lr, seed, n_pool)) for Yp in perms])
    all_runs, all_null = [], [[] for _ in perms]
    for sc in scales:
        runs = _pool_runs(X, Yc, "sigmoid", sc, steps, lr, seed, n_pool)
        nruns = [_pool_runs(X, Yp, "sigmoid", sc, steps, lr, seed, n_pool) for Yp in perms]
        out[f"sigmoid_s{sc}"] = summ(_pick(runs), [_pick(r) for r in nruns])
        all_runs += runs
        for i, r in enumerate(nruns):
            all_null[i] += r
    out["sigmoid_best"] = summ(_pick(all_runs), [_pick(r) for r in all_null])
    return out


# ---------------------------------------------------------------------------------------------
# E0
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def e0(model, loader, paths, device, n_batches=8):
    from dendrite_lora import DendriteLoRAConv1D
    mods = dict(model.named_modules())
    xs = {p: [] for p in paths}
    hooks = [mods[p].register_forward_hook(lambda m, i, o, p=p: xs[p].append(i[0].detach()))
             for p in paths]
    model.eval()
    for k, b in enumerate(loader):
        if k >= n_batches:
            break
        b = {kk: v.to(device) for kk, v in b.items()}
        model(**b)
        for p in paths:
            xs[p][-1] = xs[p][-1][b["attention_mask"].bool()]
    for h in hooks:
        h.remove()
    act = ACTS["sigmoid"][0]
    out = {}
    def stats(z, dend, lora, w_in, v):
        s = act(z)
        nonlin = ((s - (0.5 + z / 4)).pow(2).mean() / (s - 0.5).pow(2).mean().clamp_min(1e-30)).sqrt()
        dend_c = dend - dend.mean(0)                             # the constant part acts like a bias
        return dict(
            Ad_abs_mean=float(w_in.abs().mean()), Ad_std=float(w_in.std()),
            vA_abs_mean=float(v.abs().mean()), vA_abs_max=float(v.abs().max()),
            z_std=float(z.std()), z_abs_p99=float(z.abs().quantile(0.99)),
            frac_abs_z_below_1=float((z.abs() < 1).float().mean()),
            nonlinearity=float(nonlin),
            dendrite_rms_over_lora_rms=float(dend.pow(2).mean().sqrt() / lora.pow(2).mean().sqrt()),
            dendrite_varying_rms_over_lora_rms=float(dend_c.pow(2).mean().sqrt() / lora.pow(2).mean().sqrt()))

    for p in paths:
        m = mods[p]
        assert isinstance(m, DendriteLoRAConv1D) and (m.on_A or m.on_B)
        x = torch.cat(xs[p]).float()
        h = m.A(x)
        lora = h @ m.B.weight.T * m.scale                        # plain LoRA term
        out[p] = {}
        if m.on_A:                                               # dendrite input x (768), output to h
            z = x @ m.Ad.weight.T                                # (tokens, r)
            dend = (m.vA * act(z)) @ m.B.weight.T * m.scale      # dendrite term after B and scale
            out[p]["A"] = dict(stats(z, dend, lora, m.Ad.weight, m.vA), A_abs_mean=float(m.A.weight.abs().mean()))
            h = h + m.vA * act(z)
        if m.on_B:                                               # dendrite input h (r), output to y
            z = h @ m.Bd.weight.T                                # (tokens, out)
            dend = m.vB * act(z) * m.scale
            out[p]["B"] = dict(stats(z, dend, lora, m.Bd.weight, m.vB), B_abs_mean=float(m.B.weight.abs().mean()))
        # keep the flat layout for A-only models (what the report table reads)
        if set(out[p]) == {"A"}:
            out[p] = out[p]["A"]
    return out


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--pb_run", required=True)
    ap.add_argument("--ctrl_run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="0,5,11")
    ap.add_argument("--n_tokens", type=int, default=60000)
    ap.add_argument("--skip_full_output", action="store_true", help="skip the 2304-dim dY probes")
    ap.add_argument("--tol", type=float, default=1e-4, help="max |rebuilt - recorded| val loss")
    ap.add_argument("--adapter", choices=("final", "switch"), default="final",
                    help="E1 on the control's final adapter, or on the FIRST-PLATEAU adapter "
                         "(<run>_switch_adapter.pt) = the exact weights PB's candidates were trained against")
    ap.add_argument("--no_cc", action="store_true", help="skip the covariance (cascade-correlation) probe")
    ap.add_argument("--require_hash", action="store_true",
                    help="main study: fail unless both adapters' sha256 is recorded and matches")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from systems_bench import build
    from train import build_data
    pb_j = json.load(open(os.path.join(a.results, f"{a.pb_run}.json")))
    ct_j = json.load(open(os.path.join(a.results, f"{a.ctrl_run}.json")))
    from integrity import check_adapter
    integrity = {r: check_adapter(a.results, r, require_hash=a.require_hash) for r in (a.pb_run, a.ctrl_run)}
    pb_state = torch.load(os.path.join(a.results, f"{a.pb_run}_adapter.pt"), map_location="cpu")
    ct_state = torch.load(os.path.join(a.results, f"{a.ctrl_run}_adapter.pt"), map_location="cpu")
    cfg = SimpleNamespace(**ct_j["config"])
    _, train_loader, val_loader, _, _, _ = build_data(cfg, device)
    report = dict(pb_run=a.pb_run, ctrl_run=a.ctrl_run, device=str(device))

    # ---- E0 ----
    from data import eval_loss
    pb_m, dpaths = build(pb_j["config"], pb_state, device, "sigmoid")
    report["e0_check"] = dict(rebuilt_val=eval_loss(pb_m, val_loader, device),
                              recorded_val=pb_j["summary"]["final_val_loss"])
    if abs(report["e0_check"]["rebuilt_val"] - report["e0_check"]["recorded_val"]) > a.tol:
        raise SystemExit(f"E0 rebuild check FAILED: {report['e0_check']} (tol {a.tol})")
    report["integrity"] = integrity
    report["e0"] = e0(pb_m, val_loader, dpaths, device)
    del pb_m
    print("[E0] rebuild check", report["e0_check"])

    # ---- E1 ----
    if a.adapter == "switch":
        # PB's OWN file first: it is exactly what the candidates were trained against. The control's
        # copy is only a fallback (on a GPU the two may drift; run_matrix records the difference).
        from integrity import check_switch_adapter
        for run in (a.pb_run, a.ctrl_run):
            f = os.path.join(a.results, f"{run}_switch_adapter.pt")
            if os.path.exists(f):
                sw = check_switch_adapter(a.results, run, require_hash=a.require_hash)
                break
        else:
            raise SystemExit("--adapter switch: no <run>_switch_adapter.pt for either run")
        e1_state = {k.replace(".main_module", ""): v for k, v in sw["state"].items()}
        at_sw = pb_j["summary"].get("lora_at_switch") or {}
        if at_sw.get("round") != sw["round"] or "val_loss" not in at_sw:
            raise SystemExit(f"switch adapter round {sw['round']} vs PB lora_at_switch {at_sw}: mismatch")
        recorded, report["e1_source"] = at_sw["val_loss"], f"{run}_switch_adapter.pt (round {sw['round']})"
    else:
        e1_state, recorded = ct_state, ct_j["summary"]["final_val_loss"]
        report["e1_source"] = f"{a.ctrl_run}_adapter.pt (final)"
    ct_m, _ = build(ct_j["config"], e1_state, device, "sigmoid", dendrites=False)
    report["e1_check"] = dict(rebuilt_val=eval_loss(ct_m, val_loader, device), recorded_val=recorded)
    if abs(report["e1_check"]["rebuilt_val"] - report["e1_check"]["recorded_val"]) > a.tol:
        raise SystemExit(f"E1 rebuild check FAILED: {report['e1_check']} (tol {a.tol})")
    print("[E1] rebuild check", report["e1_check"])
    n_layers = len(ct_m.transformer.h)
    blocks = [b for b in (int(s) for s in a.blocks.split(",")) if b < n_layers]
    paths = [f"transformer.h.{b}.attn.c_attn" for b in blocks]
    data, seq = capture(ct_m, train_loader, paths, a.n_tokens, device)
    report["e1"] = {}
    for p in paths:
        d = data[p]
        cc = not a.no_cc
        # x -> dA : what a dendrite on A sees and the error it is asked to track (PB on A)
        report["e1"][p] = {f"x->dA (PB on A, {d['dA'].shape[1]} errors)": probe(d["x"], d["dA"], seq, device, cc=cc)}
        if not a.skip_full_output:
            # h = A x -> dY : what a dendrite on B sees (8 inputs) and B's output error (PB on B)
            report["e1"][p][f"h->dY (PB on B, {d['dY'].shape[1]} errors)"] = probe(d["h"], d["dY"], seq, device, cc=cc)
            # x -> dY : full layer input vs full output error (is structure hidden by the rank-8 bottleneck?)
            report["e1"][p][f"x->dY (reference, {d['dY'].shape[1]} errors)"] = probe(d["x"], d["dY"], seq, device, cc=False)
        print(p, json.dumps(report["e1"][p], indent=1))

    tag = f"{a.pb_run}" + ("_switch" if a.adapter == "switch" else "")
    json.dump(report, open(os.path.join(a.out, f"why_probe_{tag}.json"), "w"), indent=1)
    lines = [f"## E0: trained dendrites ({a.pb_run})", "",
             f"Rebuild check: val {report['e0_check']['rebuilt_val']:.4f} vs recorded "
             f"{report['e0_check']['recorded_val']:.4f}", "",
             "Dendrite on A: input x (768), weights Ad, output weights vA.  Dendrite on B: input h = A x (8), "
             "weights Bd, output weights vB (columns keep the A names).", "",
             "| layer | side | Ad/Bd |w| mean | A/B |w| mean | vA/vB |w| mean | z std | frac |z|<1 | nonlinearity | dendrite/LoRA rms | varying part / LoRA rms |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for p, r in report["e0"].items():
        sides = [(k, r[k]) for k in ("A", "B") if k in r] or [("A", r)]
        for side, v in sides:
            w = v.get("A_abs_mean", v.get("B_abs_mean"))
            lines.append(f"| {p.split('.')[2]} | {side} | {v['Ad_abs_mean']:.4f} | {w:.4f} | "
                         f"{v['vA_abs_mean']:.4f} | {v['z_std']:.3f} | {v['frac_abs_z_below_1']:.3f} | "
                         f"{v['nonlinearity']:.4f} | {v['dendrite_rms_over_lora_rms']:.4f} | "
                         f"{v['dendrite_varying_rms_over_lora_rms']:.5f} |")
    lines += ["", f"## E1: is the leftover error predictable from the layer input? ({report['e1_source']})", "",
              f"Rebuild check: val {report['e1_check']['rebuilt_val']:.4f} vs recorded "
              f"{report['e1_check']['recorded_val']:.4f}. Held-out R^2 (1 = perfect, 0 = no better than the mean).", ""]
    first = next(iter(next(iter(report["e1"].values())).values()))
    cols = [k for k in first if k not in ("n_train", "n_val", "n_test", "linear_lambda", "cc")]
    lines += ["| layer | target | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for p, tg in report["e1"].items():
        for t, r in tg.items():
            lines.append(f"| {p.split('.')[2]} | {t} | " + " | ".join(f"{r[c]:.4f}" for c in cols) + " |")
    lines += ["", "### PB-inspired normalised-correlation probe (not PB's exact algorithm): held-out |corr(unit_j, error_j)|, mean over "
              "error columns (max 64), vs the same with the pairing shuffled", "",
              "| layer | target | unit | test mean | null mean | test max | null max |", "|---|---|---|---|---|---|---|"]
    for p, tg in report["e1"].items():
        for t, r in tg.items():
            for u, c in (r.get("cc") or {}).items():
                lines.append(f"| {p.split('.')[2]} | {t} | {u} | {c['test_abs_corr_mean']:.4f} | {c['null_mean']:.4f} | "
                             f"{c['test_abs_corr_max']:.4f} | {c['null_max']:.4f} |")
    open(os.path.join(a.out, f"why_probe_{tag}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()