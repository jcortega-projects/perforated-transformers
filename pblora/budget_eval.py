"""Equal-budget comparison from the per-round adapter-only checkpoints (train.py, <run>_ckpt/).

  python budget_eval.py --results <dir> --runs pbA_r8_conv_s0,ctrl_pbA_r8_conv_s0,lora_r10_conv_s0 \
                        --kind wall_s --fractions 0.25,0.5,0.75,1.0 --bleu --out <dir>

For each budget B (steps, optimizer-only seconds, or end-to-end wall seconds) and each run:
  1. candidates = that run's checkpoints with budget counter <= B (pre / post / end files all count:
     each was a real model available at that point)
  2. SELECT the candidate with the lowest VALIDATION loss (recorded during training). Test data is
     never used for selection.
  3. verify the selected file's sha256 against the manifest, rebuild it in plain PyTorch, and check the
     rebuilt val loss equals the recorded one (--tol); then measure TEST loss (and BLEU with --bleu).
Budgets: --budgets gives absolute values; otherwise --fractions of the SMALLEST total budget among the
runs (so every run has checkpoints up to every budget).
Writes budget_eval_<kind>.json and .md.
"""
import argparse
import json
import os
from types import SimpleNamespace

import torch

from integrity import file_sha16

KEY = dict(steps="cum_steps", train_s="cum_train_s", wall_s="cum_wall_s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--runs", required=True, help="comma list of run names (all must share the data config)")
    ap.add_argument("--kind", choices=list(KEY), default="steps")
    ap.add_argument("--budgets", default=None, help="comma list of absolute budgets")
    ap.add_argument("--fractions", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--bleu", action="store_true")
    ap.add_argument("--act", default="sigmoid", help="dendrite activation for the rebuild")
    ap.add_argument("--tol", type=float, default=1e-4, help="max |rebuilt - recorded| val loss")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or a.results
    os.makedirs(out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = KEY[a.kind]

    runs = a.runs.split(",")
    meta = {}
    for r in runs:
        j = json.load(open(os.path.join(a.results, f"{r}.json")))
        ck = (j["summary"].get("checkpoints") or {})
        if not ck:
            raise SystemExit(f"{r}: no per-round checkpoints (run trained with --no_ckpt or older train.py)")
        man = json.load(open(os.path.join(a.results, ck["dir"], ck["manifest"])))
        meta[r] = dict(cfg=j["config"], dir=os.path.join(a.results, ck["dir"]), ckpts=man["checkpoints"])
    totals = {r: max(c[key] for c in m["ckpts"]) for r, m in meta.items()}
    budgets = ([float(x) for x in a.budgets.split(",")] if a.budgets else
               [min(totals.values()) * float(f) for f in a.fractions.split(",")])

    from systems_bench import build
    from train import build_data
    from data import eval_loss, eval_bleu
    datacfg = {k: meta[runs[0]]["cfg"][k] for k in ("model", "n_train", "n_val", "n_test", "tiny", "seed", "bs")}
    for r in runs[1:]:                                        # same data for every run, or no comparison
        other = {k: meta[r]["cfg"][k] for k in ("model", "n_train", "n_val", "n_test", "tiny")}
        if any(other[k] != datacfg[k] for k in other):
            raise SystemExit(f"{r}: data config differs from {runs[0]}: {other}")
    tok, _, val_loader, test_loader, test, _ = build_data(SimpleNamespace(**datacfg), device)

    cache, rows = {}, []
    for B in budgets:
        for r in runs:
            cands = [c for c in meta[r]["ckpts"] if c[key] <= B + 1e-9]
            if not cands:
                rows.append(dict(budget=B, run=r, selected=None)); continue
            best = min(cands, key=lambda c: c["val_loss"])      # VALIDATION selection only
            k = (r, best["file"])
            if k not in cache:
                path = os.path.join(meta[r]["dir"], best["file"])
                if file_sha16(path) != best["sha256"]:
                    raise SystemExit(f"INTEGRITY FAILED: {r}/{best['file']} does not match the manifest sha256")
                state = torch.load(path, map_location="cpu")["state"]
                state = {n: v for n, v in state.items()}
                m, _ = build(meta[r]["cfg"], state, device, a.act)
                v = eval_loss(m, val_loader, device)
                if abs(v - best["val_loss"]) > a.tol:
                    raise SystemExit(f"REBUILD FAILED: {r}/{best['file']} val {v:.6f} vs recorded {best['val_loss']:.6f}")
                res = dict(val_rebuilt=v, test_loss=eval_loss(m, test_loader, device))
                if a.bleu and test:
                    m.config.use_cache = True
                    res["bleu"] = eval_bleu(m, tok, test, device)[0]
                cache[k] = res
                del m
            rows.append(dict(budget=B, run=r, selected=best["file"], selected_round=best["round"],
                             selected_budget=best[key], val_loss=best["val_loss"], **cache[k]))
            print(rows[-1])

    tag = f"budget_eval_{a.kind}"
    json.dump(dict(kind=a.kind, budgets=budgets, totals=totals, selection="min validation loss among "
                   "checkpoints within budget; test/BLEU measured only on the selected checkpoint",
                   rows=rows), open(os.path.join(out, f"{tag}.json"), "w"), indent=1)
    f = lambda x, s="{:.4f}": "–" if x is None else s.format(x)
    lines = [f"## Equal-budget comparison ({a.kind}); validation-selected checkpoints", "",
             f"Run totals ({a.kind}): " + ", ".join(f"{r} {t:.0f}" for r, t in totals.items()), "",
             "| budget | run | selected | val (selection) | test | BLEU |", "|---|---|---|---|---|---|"]
    for x in rows:
        lines.append(f"| {x['budget']:.0f} | {x['run']} | {x.get('selected') or '–'} | {f(x.get('val_loss'))} | "
                     f"{f(x.get('test_loss'))} | {f(x.get('bleu'), '{:.2f}')} |")
    open(os.path.join(out, f"{tag}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()