"""Tables for the corrected ("converged") protocol.   python analyze_conv.py --results <dir>

Finds every PB run in the folder and compares it with:
  ctrl_<pb run>    plain LoRA at the PB run's rank, SAME rounds and SAME restructure rounds
                   (best-weight rollback + fresh optimizer + fresh scheduler), no dendrite
  PARAM_MATCH      plain LoRA with ~the same trainable params, same budget and rollbacks
  lora_at_switch   plain LoRA at its real plateau (recorded inside the PB run before the switch)
plus the dendrite ablation (same trained model, dendrites switched off).
Step-matched is NOT compute-matched: wall-clock, memory and latency are reported separately.
"""
import argparse
import glob
import json
import os

PARAM_MATCH = {
    "pbA_r8_conv_s0": "lora_r10_conv_s0", "pbA_lrx10_conv_s0": "lora_r10_conv_s0",
    "pbB_r8_conv_s0": "lora_r15_conv_s0", "pbB_r8_conv_s1": "lora_r15_conv_s1",
    "pbB_mlp_conv_s0": "lora_mlp_r12_conv_s0", "pbB_r4_conv_s0": "lora_r8_vs_pbB_r4_conv_s0",
    "pbAB_r8_conv_s0": "lora_r17_conv_s0",
}
# runs whose param-matched LoRA used a different PB run's budget (rounds/rollbacks)
BUDGET_DIFFERS = {"pbA_lrx10_conv_s0"}


def fmt(x, f="{:.4f}"):
    return "–" if x is None else f.format(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    runs = {os.path.basename(p)[:-5]: json.load(open(p))
            for p in sorted(glob.glob(os.path.join(a.results, "*.json")))
            if not os.path.basename(p).startswith(("systems_", "profile"))}
    runs = {k: v for k, v in runs.items() if "summary" in v}

    out = ["## Converged protocol: all runs", "",
           "| run | val loss | test loss | BLEU | params | LoRA / dendrite steps | train+val+report s | "
           "peak GiB | latency ms (merged) | dendrite out-weight mean (vs LoRA weight) |",
           "|" + "---|" * 10]
    for n, r in runs.items():
        s = r["summary"]
        lat = fmt(s["latency_ms"], "{:.0f}") + (
            f" ({s['latency_merged_ms']:.0f})" if s.get("latency_merged_ms") else "")
        ds = s.get("dendrite_stats") or {}
        dcol = (f"{ds['out_abs_mean']:.4f} ({ds['wrapped_weight_abs_mean']:.4f})" if ds else "–")
        out.append(f"| {n} | {fmt(s['final_val_loss'])} | {fmt(s.get('test_loss'))} | "
                   f"{fmt(s['bleu'], '{:.2f}')} | {s['effective_params']:,} | "
                   f"{s['normal_steps']} / {s['pb_steps']} | "
                   f"{s['train_s'] + s['val_s'] + s['report_s']:.0f} | {fmt(s['peak_gib'], '{:.2f}')} | "
                   f"{lat} | {dcol} |")

    out += ["", "## PB vs controls (negative = PB better; ablation > 0 = dendrite helps)", "",
            "| PB run | plain LoRA at plateau (val / BLEU) | PB − step-matched ctrl (val / test / BLEU) | "
            "PB − param-matched LoRA (val / test / BLEU) | dendrite ablation Δ (val / test) |",
            "|" + "---|" * 5]

    def diff(s, other):
        if other is None:
            return "not run"
        o = other["summary"]
        d = lambda k, f: "–" if s.get(k) is None or o.get(k) is None else f.format(s[k] - o[k])
        return f"{d('final_val_loss', '{:+.4f}')} / {d('test_loss', '{:+.4f}')} / {d('bleu', '{:+.2f}')}"

    for n, r in runs.items():
        if r["config"].get("method") != "pb":
            continue
        s = r["summary"]
        sw = s.get("lora_at_switch") or {}
        pm = PARAM_MATCH.get(n)
        pm_cell = "n/a" if pm is None else diff(s, runs.get(pm)) + (
            f" ({pm}, budget differs)" if n in BUDGET_DIFFERS else f" ({pm})")
        ab = s.get("ablation") or {}
        abl = f"{ab['val_delta']:+.5f} / {ab['test_delta']:+.5f}" if ab else "no dendrite kept"
        out.append(f"| {n} | {fmt(sw.get('val_loss'))} / {fmt(sw.get('bleu'), '{:.2f}')} | "
                   f"{diff(s, runs.get('ctrl_' + n))} | {pm_cell} | {abl} |")
    text = "\n".join(out)
    print(text)
    with open(os.path.join(a.results, "summary_conv.md"), "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
