"""Final gate for the toy job, run AFTER every toy variant has finished and saved its JSON (so one
failing expectation cannot stop the other results from being produced).

  python check_toy.py <toy output dir>

Exit codes:
  0  VERIFIED: at least one LICENSED-PB E2b run had a live dendrite and passed the gradient test,
     and none leaked.
  1  FAIL: a licensed-PB run passed gradient back through a live dendrite (the PB paper's
     "perforated" claim says it must not), or no E2b results at all.
  2  UNVERIFIED: no licensed-PB run had a live dendrite (e.g. only GD results, or PB never kept a
     dendrite), so PB's backward behaviour was not demonstrated either way.
GD-dendrite runs (--force_gd) are reported only: plain backprop dendrites are expected to pass gradient.
"""
import glob
import json
import os
import sys

d = sys.argv[1]
fails, rows, verified = [], [], []
for f in sorted(glob.glob(os.path.join(d, "toy_pb_lora_*.json"))):
    r = json.load(open(f))
    live = (r.get("perforation") or {}).get("live")
    verdict = live.get("verdict") if live else "UNTESTED (no live dendrite)"
    kind = "licensed PB" if r.get("pb_enabled") else "GD dendrites"
    rows.append(f"{os.path.basename(f)}: {kind}: {verdict}"
                + (f" (rel diff with output weights = 1: {live['rel_diff_dendrite_output_ones']:.3g})" if live else ""))
    if r.get("pb_enabled") and live:
        (verified if verdict.startswith("perforated") else fails).append(os.path.basename(f))
print("PERFORATION\n  " + "\n  ".join(rows))
if not rows:
    print("no E2b results found"); sys.exit(1)
if fails:
    print(f"FAIL: licensed PB passes gradient through the dendrite in {fails}")
    sys.exit(1)
if not verified:
    print("UNVERIFIED: no licensed-PB run with a live dendrite was tested, so perforation is not demonstrated")
    sys.exit(2)
print(f"VERIFIED: licensed PB is perforated in {verified}; no run leaked")
