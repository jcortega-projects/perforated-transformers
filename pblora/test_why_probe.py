"""Sanity test for why_probe.probe: it must FIND structure when it exists and NOT find it when it
doesn't. Exits with code 1 if any check fails (so a smoke run fails loudly).
  python test_why_probe.py
Case 1: error = x0*x1 (nonlinear, zero linear correlation) -> linear ~0, mlp clearly > 0
Case 2: error = 0.5*x2 + noise (linear)                      -> linear clearly > 0
Case 3: error = pure noise                                   -> everything ~0, max|corr| ~ its null
Case 4: error = 2*sigmoid(4*x3) + noise  (linear fit leaves the saturation) -> dendrite_like beats linear
"""
import sys

import torch
from why_probe import probe

torch.manual_seed(0)
N, D = 6000, 32
x = torch.randn(N, D)
seq = torch.arange(N) // 20                      # 20 tokens per "MR" group
noise = torch.randn(N, 1)
cases = {
    "nonlinear x0*x1": (x[:, :1] * x[:, 1:2]) + 0.5 * noise,
    "linear 0.5*x2": 0.5 * x[:, 2:3] + noise,
    "pure noise": noise,
    "sigmoid-shaped": None,                      # built below with more data
}
# case 4 needs more data: with 31 distractor inputs the probes sit at the linear fit for a while first
N4 = 20000
x4 = torch.randn(N4, D)
data = {k: (x, v, seq) for k, v in cases.items() if k != "sigmoid-shaped"}
data["sigmoid-shaped"] = (x4, 2 * torch.sigmoid(4 * x4[:, 3:4]) + 0.1 * torch.randn(N4, 1), torch.arange(N4) // 20)
fails = []
for name, (xx, d, ss) in data.items():
    r = probe(xx, d, ss, "cpu", sig_scales=(0.01, 0.5), n_feat=256, cc=False)
    print(f"{name:16s} linear {r['linear']:+.3f}  +sig0.5 {r['linear+sigmoid_s0.5']:+.3f}  "
          f"dendrite_like {r['dendrite_like']:+.3f}  mlp {r['mlp']:+.3f}  shuffled {r['mlp_shuffled']:+.3f}  "
          f"max|corr| {r['max_abs_corr']:.3f} (null {r['max_abs_corr_null_mean']:.3f})")
    if name.startswith("nonlinear") and not (r["linear"] < 0.02 and r["mlp"] > 0.3):
        fails.append(name)
    if name.startswith("linear") and not r["linear"] > 0.15:
        fails.append(name)
    if name == "pure noise" and not (max(r["linear"], r["mlp"], r["dendrite_like"]) < 0.02
                                     and r["max_abs_corr"] < 1.5 * r["max_abs_corr_null_max"]):
        fails.append(name)
    if name == "sigmoid-shaped" and not r["dendrite_like"] > r["linear"] + 0.05:
        fails.append(name)
# ---- covariance (cascade-correlation) probe --------------------------------------------------
# A: error = sigmoid(4 x3) with its linear part removed -> a LINEAR unit finds ~ the null (this is what
#    a converged LoRA leaves: no linear correlation), a sigmoid unit finds clearly more.
# B: error = 0.5 x2 + noise -> the linear unit finds it.
# C: pure noise -> every unit ~ its null.
N5 = 20000
x5 = torch.randn(N5, D)
s5 = torch.sigmoid(4 * x5[:, 3])
slope = ((s5 - s5.mean()) * x5[:, 3]).sum() / (x5[:, 3] ** 2).sum()
cc_cases = {
    "cc: sigmoid minus its linear part": (s5 - s5.mean() - slope * x5[:, 3]) + 0.05 * torch.randn(N5),
    "cc: linear 0.5*x2": 0.5 * x5[:, 2] + torch.randn(N5),
    "cc: pure noise": torch.randn(N5, 8),
}
for name, e in cc_cases.items():
    r = probe(x5, e if e.dim() == 2 else e[:, None], torch.arange(N5) // 20, "cpu", cc_only=True)["cc"]
    print(name, {u: (round(c["test_abs_corr_mean"], 3), round(c["null_mean"], 3)) for u, c in r.items()})
    lin, sig = r["linear"], r["sigmoid_best"]
    if "sigmoid minus" in name and not (lin["test_abs_corr_mean"] < lin["null_max"] + 0.03
                                        and sig["test_abs_corr_mean"] > sig["null_max"] + 0.2):
        fails.append(name)
    if name == "cc: linear 0.5*x2" and not lin["test_abs_corr_mean"] > lin["null_max"] + 0.2:
        fails.append(name)
    if "noise" in name and not all(c["test_abs_corr_mean"] < c["null_max"] + 0.03 for c in r.values()):
        fails.append(name)
print("PASS" if not fails else f"FAIL: {fails}")
sys.exit(1 if fails else 0)
