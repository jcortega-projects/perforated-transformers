"""Print one table of the E2b toy results (licensed PB vs GD dendrites vs backprop references).
Usage: python summarize_toy.py <folder with toy_pb_lora_*.json>  (searches subfolders too)"""
import glob
import json
import os
import sys

files = sorted(glob.glob(os.path.join(sys.argv[1], "**", "toy_pb_lora_*.json"), recursive=True))
cols = ["target", "kind", "seed", "linear", "plateau", "final", "done", "epochs",
        "ref_step0", "bp_pai_init", "bp_normal", "ablation"]
print(" | ".join(cols))
for f in files:
    r = json.load(open(f))
    bp = r.get("backprop_from_plateau") or {}
    sw = r.get("at_first_switch") or {}
    ab = r.get("ablation") or {}
    fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
    row = [r["target"], "PB" if r["pb_enabled"] else "GD", r.get("seed", 0),
           r["best_linear_val"], sw.get("val"), r["final_val"], r["completed"], r["epochs"],
           r["reference_backprop_dendrite_val"], bp.get("pai"), bp.get("normal"), ab.get("delta")]
    print(" | ".join(fmt(v) for v in row))
print("\nlinear = best linear fit | plateau = val at PB's first switch | final = PB/GD end val")
print("ref_step0 = LoRA+sigmoid trained by backprop from step 0 | bp_* = backprop from the plateau")
print("ablation = val increase when the dendrite output is zeroed. Lower val = better. All refs use the same epoch budget.")