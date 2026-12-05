"""Aggregate the Tier 8 main study (A100) into per-seed tables and mean +- std across seeds.

  python aggregate.py --results a100_dec2/matrix_v2 --analyze a100_dec2/analyze --seeds 0 --out agg_s0

Reads ONLY finished result files (run JSONs, switch checks, budget_eval_*.json, systems_*.json) and
writes aggregate.md + aggregate.json into --out. It refuses to overwrite: use a new --out folder.
Every number comes from a result file; nothing is typed in by hand.

Tables
  1. Natural convergence: val / test / BLEU, rounds, stop reason, params, dendrite census, GPU.
  2. Paired differences (PB minus reference) per seed + mean +- std + how many seeds PB was better.
  3. Time accounting from the per-round logs: n-phase train, p-phase train (PB candidate training,
     LoRA frozen), validation, PAI bookkeeping, other; and wall time spent with LoRA frozen.
  4. Equal budget (steps, wall_s): validation-selected checkpoints, aligned by budget fraction.
  5. Inference (systems_bench): decode ms/token per variant and slowdown vs merged LoRA.
  6. Integrity: switch checks, GPU per group, first-plateau adapters identical across PB variants.
"""
import argparse
import glob
import hashlib
import json
import math
import os

GROUPS = {"pbA": ["pbA_r8", "ctrl_pbA_r8", "lora_r10", "nlora_A"],
          "gd": ["pbA_gd", "ctrl_pbA_gd"],
          "pbB": ["pbB_r8", "ctrl_pbB_r8", "lora_r15"]}
PAIRS = [("pbA_r8", "ctrl_pbA_r8"), ("pbA_r8", "lora_r10"), ("pbA_r8", "nlora_A"),
         ("pbA_gd", "ctrl_pbA_gd"), ("pbA_r8", "pbA_gd"),
         ("pbB_r8", "ctrl_pbB_r8"), ("pbB_r8", "lora_r15")]
PB_RUNS = ["pbA_r8", "pbA_gd", "pbB_r8"]
FRACTIONS = ["0.25", "0.5", "0.75", "1.0"]


def name(base, s):
    return f"{base}_conv_s{s}"


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else None
    return m, sd, len(xs)


def fmt(x, nd=4):
    return "–" if x is None else f"{x:.{nd}f}"


def ms(xs, nd=4):
    m, sd, n = stats(xs)
    if m is None:
        return "–"
    return f"{m:.{nd}f}" + ("" if sd is None else f" ± {sd:.{nd}f}") + f" (n={n})"


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def time_split(log):
    """Seconds per category from the per-round log. 'other' = wall - (train + val + report):
    restructuring, rollback, optimizer rebuilds, latency measurements inside the loop."""
    t = dict(train_n=0.0, train_p=0.0, val=0.0, report=0.0, rounds_p=0)
    for r in log:
        t["train_p" if r["phase"] == "p" else "train_n"] += r["train_s"]
        t["rounds_p"] += r["phase"] == "p"
        t["val"] += r["val_s"]
        t["report"] += r.get("report_s") or 0.0
    t["wall"] = log[-1]["cum_wall_s"]
    t["other"] = t["wall"] - t["train_n"] - t["train_p"] - t["val"] - t["report"]
    return t


def switch_values_identical(results, runs):
    """First-plateau adapters of the PB variants: parameter NAMES differ (PAI wraps A or B), so compare
    the tensors as a multiset (sorted by shape and content). Needs torch and the .pt files."""
    try:
        import torch
    except ImportError:
        return "torch not installed: not checked"
    tens = {}
    for r in runs:
        p = os.path.join(results, f"{r}_switch_adapter.pt")
        if not os.path.exists(p):
            return f"{r}_switch_adapter.pt not found: not checked"
        st = torch.load(p, map_location="cpu")["state"]
        tens[r] = sorted((tuple(v.shape), float(v.double().sum()), v) for v in st.values())
    ref_r, ref = runs[0], tens[runs[0]]
    out = {}
    for r in runs[1:]:
        if len(tens[r]) != len(ref) or any(a[0] != b[0] for a, b in zip(ref, tens[r])):
            out[r] = "different tensor count/shapes"
            continue
        out[r] = max(float((a[2] - b[2]).abs().max()) for a, b in zip(ref, tens[r]))
    return {f"{r} vs {ref_r}": v for r, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder with the run JSONs (matrix_v2)")
    ap.add_argument("--analyze", default=None, help="folder with budget_*/ and systems_basic_*/")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    for f in ("aggregate.md", "aggregate.json"):
        if os.path.exists(os.path.join(a.out, f)):
            raise SystemExit(f"{a.out}/{f} exists: use a new --out folder (finished outputs are never overwritten)")
    os.makedirs(a.out, exist_ok=True)

    runs, missing = {}, []
    for s in seeds:
        for g in GROUPS.values():
            for b in g:
                j = load(os.path.join(a.results, f"{name(b, s)}.json"))
                if j is None:
                    missing.append(name(b, s))
                else:
                    runs[(b, s)] = j
    out = {"seeds": seeds, "missing_runs": missing}
    L = ["# Tier 8 main study: aggregate", "",
         f"Seeds: {seeds}. Mean ± sample std over seeds (n shown). Missing runs: {missing or 'none'}.", ""]

    # ---- 1. natural convergence ---------------------------------------------------------------------
    nat = {}
    L += ["## 1. Natural convergence (each run's final model)", "",
          "| run | val | test | BLEU | rounds | LoRA rounds (n) | stop | params final | dendrites struct/active/useful |",
          "|---|---|---|---|---|---|---|---|---|"]
    for g in GROUPS.values():
        for b in g:
            rows = [runs[(b, s)] for s in seeds if (b, s) in runs]
            S = [r["summary"] for r in rows]
            nat[b] = dict(val=[x["final_val_loss"] for x in S], test=[x.get("test_loss") for x in S],
                          bleu=[x.get("bleu") for x in S], rounds=[x["rounds"] for x in S],
                          n_rounds=[x["normal_steps"] // r["config"]["steps_per_round"] for x, r in zip(S, rows)],
                          stop=[x["stopped_by"] for x in S], params=[x["final_trainable_params"] for x in S],
                          dend=[(x["dendrites"]["structural"], x["dendrites"]["active"], x["dendrites"]["useful"])
                                for x in S], gpu=[x["env"]["gpu"] for x in S])
            n = nat[b]
            L.append(f"| {b} | {ms(n['val'])} | {ms(n['test'])} | {ms(n['bleu'], 2)} | {n['rounds']} | "
                     f"{n['n_rounds']} | {sorted(set(n['stop']))} | {sorted(set(n['params']))} | {n['dend']} |")
    L += ["", "LoRA rounds (n) = rounds in which the LoRA weights were trained; PB's p-phase rounds train only "
          "the dendrite candidates (LoRA frozen). Matched controls copy PB's round count and resets but train "
          "LoRA in every round.", ""]
    out["natural"] = nat

    # ---- 2. paired differences ----------------------------------------------------------------------
    L += ["## 2. Paired differences at natural convergence (first minus second; loss: negative = first better, "
          "BLEU: positive = first better)", "",
          "| pair | metric | per seed | mean ± std | first better in |", "|---|---|---|---|---|"]
    pairs_out = {}
    for x, y in PAIRS:
        for met in ("test", "val", "bleu"):
            d = []
            for s in seeds:
                if (x, s) in runs and (y, s) in runs:
                    k = {"test": "test_loss", "val": "final_val_loss", "bleu": "bleu"}[met]
                    vx, vy = runs[(x, s)]["summary"].get(k), runs[(y, s)]["summary"].get(k)
                    d.append(None if vx is None or vy is None else vx - vy)
            better = sum(1 for v in d if v is not None and ((v > 0) if met == "bleu" else (v < 0)))
            nd = 2 if met == "bleu" else 4
            pairs_out[f"{x} - {y} {met}"] = d
            L.append(f"| {x} - {y} | {met} | {[fmt(v, nd) for v in d]} | {ms(d, nd)} | {better}/{len(d)} seeds |")
    out["pairs"] = pairs_out
    L.append("")

    # ---- 3. time accounting -------------------------------------------------------------------------
    L += ["## 3. Time accounting (seconds, from the per-round logs; compare only within a group: same container/GPU)", "",
          "| run | wall | train n | train p (LoRA frozen) | p rounds | val | PAI report | other | p share of wall |",
          "|---|---|---|---|---|---|---|---|---|"]
    tacc = {}
    for g in GROUPS.values():
        for b in g:
            ts = [time_split(runs[(b, s)]["log"]) for s in seeds if (b, s) in runs]
            tacc[b] = ts
            c = lambda k: ms([t[k] for t in ts], 0)
            share = [t["train_p"] / t["wall"] for t in ts]
            L.append(f"| {b} | {c('wall')} | {c('train_n')} | {c('train_p')} | {[t['rounds_p'] for t in ts]} | "
                     f"{c('val')} | {c('report')} | {c('other')} | {ms(share, 2)} |")
    out["time"] = tacc
    L.append("")

    # ---- 4. equal budget ----------------------------------------------------------------------------
    eqb = {}
    if a.analyze:
        L += ["## 4. Equal budget (validation-selected checkpoint within the budget; test/BLEU on it)", "",
              "Budgets are fractions of the smallest run total in the group, per seed (absolute values differ by seed).", ""]
        for kind in ("steps", "wall_s"):
            L += [f"### {kind}", "", "| group | fraction | run | val | test | BLEU | selected rounds |",
                  "|---|---|---|---|---|---|---|"]
            for g, members in GROUPS.items():
                per = {}                                   # (fraction, base) -> list of row dicts
                for s in seeds:
                    j = load(os.path.join(a.analyze, f"budget_{g}_s{s}", f"budget_eval_{kind}.json"))
                    if j is None:
                        continue
                    for row in j["rows"]:
                        fr = FRACTIONS[j["budgets"].index(row["budget"])] if len(j["budgets"]) == 4 else str(row["budget"])
                        base = row["run"].rsplit("_conv_s", 1)[0]
                        per.setdefault((fr, base), []).append(row)
                for fr in FRACTIONS:
                    for b in members:
                        rs = per.get((fr, b), [])
                        if not rs:
                            continue
                        L.append(f"| {g} | {fr} | {b} | {ms([r.get('val_loss') for r in rs])} | "
                                 f"{ms([r.get('test_loss') for r in rs])} | {ms([r.get('bleu') for r in rs], 2)} | "
                                 f"{[r.get('selected_round') for r in rs]} |")
                eqb[f"{kind}/{g}"] = {f"{k[0]}/{k[1]}": v for k, v in per.items()}
            L.append("")
    out["equal_budget"] = eqb

    # ---- 5. inference -------------------------------------------------------------------------------
    sysout = {}
    if a.analyze:
        L += ["## 5. Inference (systems_bench, decode ms/token excluding prefill; one container per seed)", ""]
        for pb in ("pbA_r8", "pbB_r8"):
            js = {s: load(os.path.join(a.analyze, f"systems_basic_s{s}", f"systems_{name(pb, s)}.json")) for s in seeds}
            js = {s: j for s, j in js.items() if j}
            if not js:
                continue
            variants = sorted({v for j in js.values() for v in j["variants"]})
            L += [f"### {pb} vs its control (devices: {sorted({j['device'] for j in js.values()})})", "",
                  "| variant | test | bs1 ms/tok | bs8 ms/tok | bs32 ms/tok | bs8 slowdown vs merged LoRA |",
                  "|---|---|---|---|---|---|"]
            for v in variants:
                cell = {}
                for bs in ("1", "8", "32"):
                    cell[bs] = [j["variants"][v]["decode_ms_per_token"][bs]["decode"] for j in js.values() if v in j["variants"]]
                base = [j["variants"].get("lora_merged", j["variants"].get("lora_unmerged"))["decode_ms_per_token"]["8"]["decode"]
                        for j in js.values() if v in j["variants"]]
                slow = [x / y for x, y in zip(cell["8"], base)]
                test = [j["variants"][v]["quality"]["test"] for j in js.values() if v in j["variants"]]
                L.append(f"| {v} | {ms(test)} | {ms(cell['1'], 2)} | {ms(cell['8'], 2)} | {ms(cell['32'], 2)} | {ms(slow, 2)} |")
            fails = {s: j.get("equivalence_failures") for s, j in js.items() if j.get("equivalence_failures")}
            abl = {s: (j["ablation"]["all_off"]["val"] - j["ablation"]["all_on"]["val"]) for s, j in js.items()}
            L += ["", f"Equivalence failures: {fails or 'none'}. "
                      f"Val change when ALL dendrites are removed (positive = dendrites help): "
                      f"{ {s: f'{v:+.5f}' for s, v in abl.items()} }", ""]
            sysout[pb] = {s: dict(variants=j["variants"], ablation=j["ablation"], device=j["device"],
                                  equivalence=j.get("equivalence_max_logit_diff")) for s, j in js.items()}
    out["systems"] = sysout

    # ---- 6. integrity -------------------------------------------------------------------------------
    L += ["## 6. Integrity", ""]
    integ = {}
    for s in seeds:
        sc = {p: load(os.path.join(a.results, f"switch_check_ctrl_{name(p, s)}.json")) for p in PB_RUNS}
        integ[f"switch_checks_s{s}"] = {p: (v or {}).get("status", "missing") for p, v in sc.items()}
        gpus = {g: sorted({runs[(b, s)]["summary"]["env"]["gpu"] for b in m if (b, s) in runs}) for g, m in GROUPS.items()}
        integ[f"gpu_s{s}"] = gpus
        mixed = [g for g, v in gpus.items() if len(v) > 1]
        integ[f"switch_values_s{s}"] = switch_values_identical(a.results, [name(p, s) for p in PB_RUNS])
        shas = {p: (runs[(p, s)]["summary"].get("switch_adapter") or {}).get("sha256") for p in PB_RUNS if (p, s) in runs}
        L += [f"- seed {s}: switch checks {integ[f'switch_checks_s{s}']}; GPU per group {gpus}"
              + (f" **MIXED GPU inside group {mixed}: do not compare time there**" if mixed else "")
              + f"; first-plateau sha {shas}; same values across PB variants (max |diff|): {integ[f'switch_values_s{s}']}"]
    out["integrity"] = integ
    L += ["", "Different sha256 with identical values is expected: PAI wraps A or B, so parameter names differ."]

    open(os.path.join(a.out, "aggregate.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    open(os.path.join(a.out, "aggregate.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()