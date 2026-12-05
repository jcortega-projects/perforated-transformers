"""Plain-PyTorch re-implementation of a trained PB-on-LoRA model (no PAI library at inference).

PAI's forward for a wrapped layer with one dendrite (modules_perforatedai.py, PAINeuronModule):
    out = main(x) + v * act(dendrite(x))          v = dendrites_to_top[0][0, :], act = sigmoid by default
For PB on LoRA's A (dendrite on the r-dim bottleneck) the whole LoRA layer becomes
    y = W x + b + s * B( A x + vA * act(Ad x) )
and for PB on B
    y = W x + b + s * ( B h + vB * act(Bd h) ),   h = A x
Parts of PB-mode forward live in the closed-source perforatedbp package, so systems_bench.py
VERIFIES this re-implementation by reproducing the validation loss the PB run recorded.

Three ways to run the same math (the systems experiments):
  eager : A x and Ad x as two separate matmuls (what PAI does, minus its Python wrappers)
  fused : one matmul with [A; Ad] stacked (2r x d), then split  -> fewer, larger kernels
  fold  : act(z) ~ act(0) + act'(0) z  -> the dendrite becomes linear and is merged into W
          (sigmoid: 0.5 + z/4). Same speed as merged LoRA; quality cost is measured.
"""
import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D

from lora import LoRAConv1D

# act(z) and its first-order expansion around 0:  act(z) ~ c0 + c1 * z
ACTS = {
    "sigmoid": (torch.sigmoid, 0.5, 0.25),
    "tanh": (torch.tanh, 0.0, 1.0),
    "relu": (torch.relu, None, None),          # not differentiable at 0: no fold
    "identity": (lambda z: z, 0.0, 1.0),
}


class DendriteLoRAConv1D(LoRAConv1D):
    def __init__(self, base, rank, alpha, act="sigmoid", on_A=False, on_B=False):
        super().__init__(base, rank, alpha)
        in_dim, out_dim = base.weight.shape
        self.act_name = act
        self.on_A, self.on_B = on_A, on_B
        if on_A:
            self.Ad = nn.Linear(in_dim, rank, bias=False)
            self.vA = nn.Parameter(torch.zeros(rank))
        if on_B:
            self.Bd = nn.Linear(rank, out_dim, bias=False)
            self.vB = nn.Parameter(torch.zeros(out_dim))
        self.mode = "eager"
        self.AAd = None

    def set_mode(self, mode):
        """eager | fused. ('fold' replaces the module entirely, see fold())."""
        self.mode = mode
        if mode == "fused" and self.on_A:
            self.AAd = torch.cat([self.A.weight, self.Ad.weight], 0).detach()   # (2r, in)
        return self

    def forward(self, x):
        act = ACTS[self.act_name][0]
        if self.on_A:
            if self.mode == "fused":
                hz = x @ self.AAd.T                       # one GEMM instead of two
                h, z = hz.split(self.rank, dim=-1)
            else:
                h, z = self.A(x), self.Ad(x)
            h = h + self.vA * act(z)
        else:
            h = self.A(x)
        if self.on_B:
            d = self.B(h) + self.vB * act(self.Bd(h))
        else:
            d = self.B(h)
        return self.base(x) + d * self.scale

    @torch.no_grad()
    def fold(self, coeff_A=None, coeff_B=None) -> Conv1D:
        """Linearise act and merge everything into one Conv1D (zero extra inference cost).
        On A:  A x + vA*(c0 + c1 Ad x) = (A + c1 diag(vA) Ad) x + c0 vA
        On B:  B h + vB*(c0 + c1 Bd h) = (B + c1 diag(vB) Bd) h + c0 vB
        Default c0, c1 = first-order Taylor expansion at 0 (sigmoid: 0.5, 0.25). coeff_A / coeff_B =
        (c0, c1) per-neuron vectors fitted on real activations (distribution-aware linearisation)."""
        _, c0, c1 = ACTS[self.act_name]
        assert c0 is not None, f"cannot fold activation {self.act_name}"
        c0A, c1A = coeff_A if coeff_A is not None else (c0, c1)
        c0B, c1B = coeff_B if coeff_B is not None else (c0, c1)
        A, B = self.A.weight, self.B.weight                      # (r,in), (out,r)
        bias_r = torch.zeros(self.rank, device=A.device)
        bias_o = torch.zeros(B.shape[0], device=A.device)
        col = lambda c: c[:, None] if torch.is_tensor(c) else c
        if self.on_A:
            A = A + col(c1A) * self.vA[:, None] * self.Ad.weight
            bias_r = c0A * self.vA
        if self.on_B:
            B2 = B + col(c1B) * self.vB[:, None] * self.Bd.weight
            bias_o = c0B * self.vB
        else:
            B2 = B
        # y = W x + b + s*(B2 (A x + bias_r) + bias_o)   with plain (non-dendrite) B2 on the bias path
        in_dim, out_dim = self.base.weight.shape
        out = Conv1D(out_dim, in_dim).to(A.device)
        out.weight.copy_(self.base.weight + self.scale * (B2 @ A).T)
        out.bias.copy_(self.base.bias + self.scale * (B2 @ bias_r + bias_o))
        return out


def _get(state, prefix, name):
    """Adapter tensors are saved with PAI names ('...A.main_module.weight') or plain ('...A.weight')."""
    for key in (f"{prefix}.{name}.main_module.weight", f"{prefix}.{name}.weight"):
        if key in state:
            return state[key]
    raise KeyError(f"{prefix}.{name} weight not in adapter file")


@torch.no_grad()
def load_adapter(model, state, rank, alpha, act="sigmoid", dendrites=True):
    """Replace every LoRAConv1D in `model` with a (Dendrite)LoRAConv1D carrying the saved weights.
    Returns the list of layer paths that have dendrites."""
    with_dend = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, LoRAConv1D):
                continue
            path = f"{name}.{child_name}"
            dA = f"{path}.A.dendrites_to_top.0" in state or f"{path}.vA" in state   # PAI or nlora names
            dB = f"{path}.B.dendrites_to_top.0" in state or f"{path}.vB" in state
            for side in ("A", "B"):
                assert f"{path}.{side}.dendrites_to_top.1" not in state, "only 1 dendrite supported"
            use_A, use_B = dendrites and dA, dendrites and dB
            new = DendriteLoRAConv1D(child.base, rank, alpha, act, on_A=use_A, on_B=use_B)
            new.A.weight.copy_(_get(state, path, "A"))
            new.B.weight.copy_(_get(state, path, "B"))
            if use_A:
                if f"{path}.vA" in state:                          # nlora (DendriteLoRAConv1D) names
                    new.Ad.weight.copy_(state[f"{path}.Ad.weight"]); new.vA.copy_(state[f"{path}.vA"])
                else:
                    new.Ad.weight.copy_(state[f"{path}.A.dendrite_module.layers.0.weight"])
                    new.vA.copy_(state[f"{path}.A.dendrites_to_top.0"][0])
            if use_B:
                if f"{path}.vB" in state:
                    new.Bd.weight.copy_(state[f"{path}.Bd.weight"]); new.vB.copy_(state[f"{path}.vB"])
                else:
                    new.Bd.weight.copy_(state[f"{path}.B.dendrite_module.layers.0.weight"])
                    new.vB.copy_(state[f"{path}.B.dendrites_to_top.0"][0])
            if use_A or use_B:
                with_dend.append(path)
            setattr(module, child_name, new.to(child.base.weight.device))
    return with_dend


def set_mode(model, mode):
    for m in model.modules():
        if isinstance(m, DendriteLoRAConv1D):
            m.set_mode(mode)
    return model


@torch.no_grad()
def fit_fold_coeffs(model, batches, device):
    """Distribution-aware linearisation: for every dendrite neuron, the least-squares line
    act(z) ~ c0 + c1 z over the z values it actually sees on `batches` (use TRAINING batches, so the
    val/test numbers of the folded model are not fitted on). Returns {path: {"A": (c0, c1), "B": ...}}.
    Taylor-at-0 (sigmoid: 0.5, 0.25) is exact only for z ~ 0; this fit is the best line for the real z."""
    mods = {n: m for n, m in model.named_modules() if isinstance(m, DendriteLoRAConv1D) and (m.on_A or m.on_B)}
    zero = lambda k: torch.zeros(k, dtype=torch.float64, device=device)
    acc = {p: {s: dict(n=0, z=zero(m.rank if s == "A" else m.B.weight.shape[0]),
                       zz=zero(m.rank if s == "A" else m.B.weight.shape[0]),
                       a=zero(m.rank if s == "A" else m.B.weight.shape[0]),
                       za=zero(m.rank if s == "A" else m.B.weight.shape[0]))
               for s in (("A",) if m.on_A else ()) + (("B",) if m.on_B else ())}
           for p, m in mods.items()}

    def add(st, z, mask, act):
        z = z[mask].double()
        a = act(z)
        st["n"] += z.shape[0]; st["z"] += z.sum(0); st["zz"] += (z * z).sum(0)
        st["a"] += a.sum(0); st["za"] += (z * a).sum(0)

    cur = {}
    hooks = [m.register_forward_hook(lambda mod, i, o, p=p: cur.__setitem__(p, i[0])) for p, m in mods.items()]
    model.eval()
    for b in batches:
        b = {k: v.to(device) for k, v in b.items()}
        model(**b)
        mask = b["attention_mask"].bool()
        for p, m in mods.items():
            act = ACTS[m.act_name][0]
            x = cur[p].float()
            h = m.A(x)
            if m.on_A:
                zA = m.Ad(x)
                add(acc[p]["A"], zA, mask, act)
                h = h + m.vA * act(zA)
            if m.on_B:
                add(acc[p]["B"], m.Bd(h), mask, act)
    for h_ in hooks:
        h_.remove()
    out = {}
    for p, sides in acc.items():
        out[p] = {}
        for s, st in sides.items():
            n = st["n"]
            mz, ma = st["z"] / n, st["a"] / n
            var = (st["zz"] / n - mz ** 2).clamp_min(1e-30)
            c1 = (st["za"] / n - mz * ma) / var
            c0 = ma - c1 * mz
            out[p][s] = (c0.float(), c1.float())
    return out


@torch.no_grad()
def fold_all(model, only=None, coeffs=None):
    """Fold dendrite layers (all, or the paths in `only`) and merge plain LoRA layers into W.
    coeffs: {path: {"A": (c0, c1), "B": (c0, c1)}} from fit_fold_coeffs; default = Taylor at 0."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            path = f"{name}.{child_name}"
            if isinstance(child, DendriteLoRAConv1D) and (child.on_A or child.on_B):
                if only is None or path in only:
                    c = (coeffs or {}).get(path, {})
                    setattr(module, child_name, child.fold(coeff_A=c.get("A"), coeff_B=c.get("B")))
            elif isinstance(child, LoRAConv1D):
                setattr(module, child_name, child.merged())
    return model


@torch.no_grad()
def drop_dendrites(model, keep):
    """Dendrite pruning: keep dendrites only in the layer paths in `keep`. Pruned dendrites are
    deleted (not just switched off), so parameter counts and memory reflect the pruned model."""
    for name, m in list(model.named_modules()):
        if isinstance(m, DendriteLoRAConv1D) and name not in keep:
            m.on_A = m.on_B = False
            for attr in ("Ad", "vA", "Bd", "vB"):
                if hasattr(m, attr):
                    delattr(m, attr)
            m.AAd = None
    return model


def make_nonlinear(model, on_A=True, on_B=False, act="sigmoid"):
    """Control for the PB experiments: give every LoRA layer the SAME dendrite architecture as PB
    (A side: h = A x + vA * act(Ad x)), but train it with ordinary backprop from step 0.
    A and B keep their (fresh) LoRA init; Ad gets PyTorch's default Linear init; vA = 0, so the model
    starts as exactly the plain LoRA function - the same starting point as a PB dendrite.
    Returns the list of converted layer paths."""
    from lora import LoRAConv1D
    done = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRAConv1D) and not isinstance(child, DendriteLoRAConv1D):
                new = DendriteLoRAConv1D(child.base, child.rank, child.scale * child.rank, act, on_A, on_B)
                new = new.to(child.A.weight.device)
                with torch.no_grad():
                    new.A.weight.copy_(child.A.weight)
                    new.B.weight.copy_(child.B.weight)
                setattr(module, child_name, new)
                done.append(f"{name}.{child_name}")
    return done
