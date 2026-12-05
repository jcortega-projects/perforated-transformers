"""Turn results/*.json into the tables for the report.   python analyze.py --results <dir>

Each PB config is compared with plain LoRA in four ways, PAIRED BY SEED (same seed = same batch
order), reporting mean +- std of (PB - LoRA) validation loss; negative = PB is better:
  same steps      : lora_r8 at the round PB stopped
  same LoRA steps : lora_r8 at the round where its update count equals PB's normal (non-dendrite) steps
  same params     : the rank-matched LoRA (r10 for A, r15 for B, r17 for AB)
  same restarts   : lora_r8 that, on plateau, reloads its best weights + fresh AdamW (PB without dendrites)
"""
import argparse
import glob
import json
import os
import re
import statistics as st

MATCHED = {  # ONLY truly parameter-matched pairs (within ~0.1% params)
    "pbA_r8": "lora_r10", "pbB_r8": "lora_r15", "pbAB_r8": "lora_r17",
    "pbA_lrx10": "lora_r10", "pbA_lrx30": "lora_r10", "pbA_r4": "lora_r5", "pbA_r4_lrx10": "lora_r5",
    "pbA_blk6-11": "lora_r9"}  # partial-block and attn+MLP runs have no matched rank: shown as n/a


def ms(xs, fmt="{:.4f}"):
    xs = [x for x in xs if x is not None]  # None = budget not observed (counted separately)
    if not xs:
        return "–"
    if len(xs) == 1:
        return fmt.format(xs[0])
    return f"{fmt.format(st.mean(xs))} ± {fmt.replace('+', '').format(st.stdev(xs))}"


def val_at(run, rnd):
    """Best validation loss within the first `rnd` rounds (both methods keep their best weights).
    None if the run never reached `rnd` rounds: that budget was not observed."""
    if len(run["log"]) < rnd:
        return None
    return min(x["val_loss"] for x in run["log"][:max(rnd, 1)])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--results", default="results")
    args = a.parse_args()
    runs = {os.path.basename(p)[:-5]: json.load(open(p))
            for p in glob.glob(os.path.join(args.results, "*.json"))}
    groups = {}
    for name, r in runs.items():
        m = re.match(r"(.*)_s(\d+)$", name)
        groups.setdefault(m.group(1), {})[int(m.group(2))] = r

    # Plain-LoRA baselines come from PB runs: up to PB's first switch the two are identical,
    # and train.py records val loss + BLEU of the reloaded best LoRA weights at that moment.
    def from_switch(pb):
        s, k = pb["summary"], pb["summary"]["lora_at_switch"]
        if not k:
            return None
        log = pb["log"][:k["round"]]
        spr = pb["config"]["steps_per_round"]
        return {"config": pb["config"], "log": log, "summary": dict(
            final_val_loss=k["val_loss"], bleu=k.get("bleu"), effective_params=s["lora_params"],
            normal_steps=k["round"] * spr, pb_steps=0, rounds=k["round"],
            train_s=sum(x["train_s"] for x in log), val_s=sum(x["val_s"] for x in log),
            report_s=0.0, peak_gib=None, latency_ms=None, latency_merged_ms=None)}
    for target, sources in [("lora_r8", ["pbA_r8", "pbB_r8"]), ("lora_r4", ["pbA_r4", "pbA_r4_lrx10"]),
                            ("lora_attnfc_r8", ["pbA_attnfc_onattn", "pbA_attnfc_onfc"])]:
        for src in sources:
            for seed, pb in groups.get(src, {}).items():
                if seed not in groups.get(target, {}) and from_switch(pb):
                    groups.setdefault(target, {})[seed] = from_switch(pb)

    out = ["## All configs (mean ± std over seeds)", "",
           "| config | seeds | val loss | BLEU | params | steps (LoRA/PB) | train+val s | "
           "PAI report s | peak GiB | latency ms (merged) |", "|" + "---|" * 10]
    for g in sorted(groups):
        rs = list(groups[g].values())
        S = [r["summary"] for r in rs]
        lat = ms([s["latency_ms"] for s in S], "{:.0f}")
        if S[0].get("latency_merged_ms") is not None:
            lat += f" ({ms([s['latency_merged_ms'] for s in S], '{:.0f}')})"
        out.append(
            f"| {g} | {len(rs)} | {ms([s['final_val_loss'] for s in S])} | "
            f"{ms([s['bleu'] for s in S], '{:.2f}')} | {S[0]['effective_params']:,} | "
            f"{S[0]['normal_steps']}/{S[0]['pb_steps']} | "
            f"{ms([s['train_s'] + s['val_s'] for s in S], '{:.0f}')} | "
            f"{ms([s['report_s'] for s in S], '{:.0f}')} | "
            f"{ms([s['peak_gib'] for s in S], '{:.2f}')} | {lat} |")

    out += ["", "## PB minus LoRA validation loss, paired by seed (negative = PB better)", "",
            "Restart columns use the same-rank restart control's log: its best val loss within PB's "
            "LoRA-step budget / PB's total-step budget (n/a if the control never trained that long). "
            "Steps are optimizer steps, NOT equal compute (see the time/latency columns above).", "",
            "| PB config | vs same-rank LoRA at its plateau | vs restart, same LoRA steps | "
            "vs restart, same total steps | vs restart (final) | vs param-matched LoRA |",
            "|" + "---|" * 6]

    def rank_of(g):
        return next(iter(groups[g].values()))["config"]["rank"]

    f = lambda xs: ms(xs, "{:+.4f}") + (f" (n/a {xs.count(None)})" if None in xs else "")
    for g in sorted(k for k in groups if k.startswith("pb")):
        cells = {k: [] for k in ["plateau", "upd", "total", "final", "params"]}
        r = rank_of(g)
        base_g = groups.get("lora_attnfc_r8" if g.startswith("pbA_attnfc") else f"lora_r{r}", {})
        restart = {} if g.startswith("pbA_attnfc") else groups.get(f"lora_r{r}_restart", {})
        matched = groups.get(MATCHED[g], {}) if g in MATCHED else {}
        for seed, pb in groups[g].items():
            v, R = pb["summary"]["final_val_loss"], pb["summary"]["rounds"]
            n_rounds = pb["summary"]["normal_steps"] // pb["config"]["steps_per_round"]
            if seed in base_g:
                cells["plateau"].append(v - base_g[seed]["summary"]["final_val_loss"])
            if seed in restart:
                for key, budget in [("upd", n_rounds), ("total", R)]:
                    ref = val_at(restart[seed], budget)
                    cells[key].append(None if ref is None else v - ref)
                cells["final"].append(v - restart[seed]["summary"]["final_val_loss"])
            if seed in matched:
                cells["params"].append(v - matched[seed]["summary"]["final_val_loss"])
        pm = f"{f(cells['params'])} ({MATCHED[g]})" if g in MATCHED else "n/a (no matched rank)"
        out.append(f"| {g} | {f(cells['plateau'])} | {f(cells['upd'])} | {f(cells['total'])} | "
                   f"{f(cells['final'])} | {pm} |")

    text = "\n".join(out)
    print(text)
    with open(os.path.join(args.results, "summary.md"), "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
