"""Run the experiment list, one fresh Python process per run (the PAI tracker is global state,
so runs must not share a process). Finished runs are skipped, so after a Colab disconnect you
just call it again.

  python run_matrix.py --results /content/drive/MyDrive/pblora_results --tier 1
  python run_matrix.py --results ... --only pbA_r8_s0          # the timing-gate run
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [0, 1, 2]


def runs():
    R = []
    # ---- Tier 1: does PB beat plain LoRA at the same budget? (3 seeds) -------------------
    for s in SEEDS:
        R += [
            dict(tier=1, name=f"pbA_r8_s{s}", args=f"--method pb --pb_on A --seed {s}"),
            dict(tier=1, name=f"pbB_r8_s{s}", args=f"--method pb --pb_on B --seed {s}"),
            # lora_r8 is not run separately: each PB run records plain LoRA at its first switch
            # (identical up to that point), and analyze.py uses that as lora_r8.
            dict(tier=1, name=f"lora_r10_s{s}", args=f"--rank 10 --alpha 20 --seed {s}", match_pb=s),
            dict(tier=1, name=f"lora_r15_s{s}", args=f"--rank 15 --alpha 30 --seed {s}", match_pb=s),
            dict(tier=1, name=f"lora_r8_restart_s{s}", args=f"--rank 8 --restarts 3 --seed {s}",
                 match_pb=s),
        ]
    # ---- Tier 2: where does it help? (seed 0) ----------------------------------------------
    R += [
        dict(tier=2, name="pbAB_r8_s0", args="--method pb --pb_on AB --seed 0"),
        dict(tier=2, name="lora_r17_s0", args="--rank 17 --alpha 34 --seed 0", match_pb=0),
        dict(tier=2, name="pbA_blk0-3_s0", args="--method pb --pb_on A --pb_blocks 0-3 --seed 0"),
        dict(tier=2, name="pbA_blk4-7_s0", args="--method pb --pb_on A --pb_blocks 4-7 --seed 0"),
        dict(tier=2, name="pbA_blk8-11_s0", args="--method pb --pb_on A --pb_blocks 8-11 --seed 0"),
        # lora_attnfc_r8 = plain-LoRA result recorded inside pbA_attnfc_onattn (same LoRA, same seed)
        dict(tier=2, name="pbA_attnfc_onattn_s0", args="--method pb --pb_on A --seed 0 "
             "--sublayers attn.c_attn,mlp.c_fc --pb_sublayers attn.c_attn"),
        dict(tier=2, name="pbA_attnfc_onfc_s0", args="--method pb --pb_on A --seed 0 "
             "--sublayers attn.c_attn,mlp.c_fc --pb_sublayers mlp.c_fc"),
    ]
    # ---- Tier 4: can PB still win? (from the research report) ---------------------------------
    # 4a. Dendrite learning rate: output weights start at 0 and barely move at lr 2e-4.
    for s in SEEDS[:2]:
        for m in [10, 30]:
            R.append(dict(tier=4, name=f"pbA_lrx{m}_s{s}",
                          args=f"--method pb --pb_on A --dendrite_lr_mult {m} --seed {s}"))
    # 4b. Starved adapter: rank 4 + dendrite on A (184,368 params) vs rank 5 (184,320) and
    #     rank-4 restarts. lora_r4 itself comes free from pbA_r4's first switch.
    for s in SEEDS[:2]:
        R += [
            dict(tier=4, name=f"pbA_r4_s{s}", args=f"--method pb --pb_on A --rank 4 --alpha 8 --seed {s}"),
            dict(tier=4, name=f"pbA_r4_lrx10_s{s}", args=f"--method pb --pb_on A --rank 4 --alpha 8 "
                 f"--dendrite_lr_mult 10 --seed {s}"),
            dict(tier=4, name=f"lora_r5_s{s}", args=f"--rank 5 --alpha 10 --seed {s}", match_pb=s),
            dict(tier=4, name=f"lora_r4_restart_s{s}", args=f"--rank 4 --alpha 8 --restarts 3 --seed {s}",
                 match_pb=s),
        ]
    # 4c. Dendrites only in the upper half (331,824 params) vs rank 9 (331,776).
    for s in SEEDS[:2]:
        R += [
            dict(tier=4, name=f"pbA_blk6-11_s{s}", args=f"--method pb --pb_on A --pb_blocks 6-11 --seed {s}"),
            dict(tier=4, name=f"lora_r9_s{s}", args=f"--rank 9 --alpha 18 --seed {s}", match_pb=s),
        ]
    # ---- Tier 5: corrected "converged" protocol (seed 0). Use a NEW results folder. ------------
    # Every run: LR scheduler (x0.5 after 3 bad rounds, floor = lr/4), 1,000 val rows.
    # PB switches only after 10 non-improving rounds, i.e. >= 4 rounds at the LR floor.
    # Controls train exactly PB's number of rounds and copy PB's restructure rounds:
    # restore best weights + fresh AdamW (initial LR) + fresh scheduler -> step- and reset-matched.
    conv = "--sched --patience 10 --n_val 1000"
    R += [
        dict(tier=5, name="pbA_r8_conv_s0", args=f"--method pb --pb_on A {conv} --seed 0"),
        dict(tier=5, name="ctrl_pbA_r8_conv_s0", args=f"--rank 8 {conv} --seed 0",
             match="pbA_r8_conv_s0"),
        dict(tier=5, name="pbA_lrx10_conv_s0",
             args=f"--method pb --pb_on A --dendrite_lr_mult 10 {conv} --seed 0"),
        dict(tier=5, name="ctrl_pbA_lrx10_conv_s0", args=f"--rank 8 {conv} --seed 0",
             match="pbA_lrx10_conv_s0"),
        dict(tier=5, name="lora_r10_conv_s0", args=f"--rank 10 --alpha 20 {conv} --seed 0",
             match="pbA_r8_conv_s0"),
    ]
    # ---- Tier 6: more corrected-protocol experiments (same rules as Tier 5) ------------------
    # E1  PB on B: the dendrite sees the error at the QKV output directly (A only got it via B)
    # E2  PB on the MLP adapter's B (LoRA on attn + MLP up-projection)
    # E3  compression: rank 4 + PB on B (285,696 params) vs plain rank 8 (294,912)
    # E4  low data: 2,000 training examples
    # E5  seed 1 for E1
    # E6  PB on both A and B
    mlp = "--sublayers attn.c_attn,mlp.c_fc"
    low = "--n_train 2000"
    for s in (0, 1):
        R += [
            dict(tier=6, name=f"pbB_r8_conv_s{s}", args=f"--method pb --pb_on B {conv} --seed {s}"),
            dict(tier=6, name=f"ctrl_pbB_r8_conv_s{s}", args=f"--rank 8 {conv} --seed {s}",
                 match=f"pbB_r8_conv_s{s}"),
            dict(tier=6, name=f"lora_r15_conv_s{s}", args=f"--rank 15 --alpha 30 {conv} --seed {s}",
                 match=f"pbB_r8_conv_s{s}"),
        ]
    R += [
        dict(tier=6, name="pbB_mlp_conv_s0",
             args=f"--method pb --pb_on B {mlp} --pb_sublayers mlp.c_fc {conv} --seed 0"),
        dict(tier=6, name="ctrl_pbB_mlp_conv_s0", args=f"--rank 8 {mlp} {conv} --seed 0",
             match="pbB_mlp_conv_s0"),
        dict(tier=6, name="lora_mlp_r12_conv_s0", args=f"--rank 12 --alpha 24 {mlp} {conv} --seed 0",
             match="pbB_mlp_conv_s0"),
        dict(tier=6, name="pbB_r4_conv_s0", args=f"--method pb --pb_on B --rank 4 --alpha 8 {conv} --seed 0"),
        dict(tier=6, name="ctrl_pbB_r4_conv_s0", args=f"--rank 4 --alpha 8 {conv} --seed 0",
             match="pbB_r4_conv_s0"),
        dict(tier=6, name="lora_r8_vs_pbB_r4_conv_s0", args=f"--rank 8 {conv} --seed 0",
             match="pbB_r4_conv_s0"),
        dict(tier=6, name="pbB_r8_low_conv_s0", args=f"--method pb --pb_on B {low} {conv} --seed 0"),
        dict(tier=6, name="ctrl_pbB_r8_low_conv_s0", args=f"--rank 8 {low} {conv} --seed 0",
             match="pbB_r8_low_conv_s0"),
        dict(tier=6, name="pbAB_r8_conv_s0", args=f"--method pb --pb_on AB {conv} --seed 0"),
        dict(tier=6, name="ctrl_pbAB_r8_conv_s0", args=f"--rank 8 {conv} --seed 0",
             match="pbAB_r8_conv_s0"),
        dict(tier=6, name="lora_r17_conv_s0", args=f"--rank 17 --alpha 34 {conv} --seed 0",
             match="pbAB_r8_conv_s0"),
    ]
    # ---- Tier 7: is it the dendrite or the PB training rule? (audit 4) -----------------------
    # nlora: the SAME architecture as PB-on-A (A x + v*sigmoid(D x), same extra params) trained by
    #        plain backprop from step 0, with PB's round budget and reset points.
    # pbA_gd: PAI with Perforated Backpropagation forced OFF (open-source gradient-descent dendrites).
    R += [
        dict(tier=7, name="nlora_A_conv_s0", args=f"--method nlora --pb_on A {conv} --seed 0",
             match="pbA_r8_conv_s0"),
        dict(tier=7, name="pbA_gd_conv_s0", args=f"--method pb --pb_on A --force_gd {conv} --seed 0"),
        dict(tier=7, name="ctrl_pbA_gd_conv_s0", args=f"--rank 8 {conv} --seed 0",
             match="pbA_gd_conv_s0"),
    ]
    # ---- Tier 8: the controlled main study, ONE platform (Modal A100-80GB), 3 seeds ------------
    # Same corrected protocol as Tier 5. Every control copies its PB run's round count and reset
    # points (match=...). Runs of one group share a container (controls need their PB run first).
    #   pbA : PB on A  vs matched LoRA r8, LoRA r10 (parameter-matched), nonlinear LoRA (same layer
    #         as PB-on-A, trained by plain backprop from step 0)
    #   gd  : PAI with PB forced off (gradient-descent dendrites) vs its matched LoRA r8
    #   pbB : PB on B  vs matched LoRA r8, LoRA r15 (parameter-matched)
    # PB runs: safety cap 500 rounds (PAI decides the end). The pilot showed 200 is too low on the A100:
    # pbA_r8_conv_s0 integrated its dendrite at round 161 and was still improving at 200 (T4: done at 162).
    # Controls copy the PB run's ACTUAL round count, so they need no cap.
    cap = "--max_rounds 500"
    for s in SEEDS:
        R += [
            dict(tier=8, name=f"pbA_r8_conv_s{s}", args=f"--method pb --pb_on A {conv} {cap} --seed {s}"),
            dict(tier=8, name=f"ctrl_pbA_r8_conv_s{s}", args=f"--rank 8 {conv} --seed {s}",
                 match=f"pbA_r8_conv_s{s}"),
            dict(tier=8, name=f"lora_r10_conv_s{s}", args=f"--rank 10 --alpha 20 {conv} --seed {s}",
                 match=f"pbA_r8_conv_s{s}"),
            dict(tier=8, name=f"nlora_A_conv_s{s}", args=f"--method nlora --pb_on A {conv} --seed {s}",
                 match=f"pbA_r8_conv_s{s}"),
            dict(tier=8, name=f"pbA_gd_conv_s{s}", args=f"--method pb --pb_on A --force_gd {conv} {cap} --seed {s}"),
            dict(tier=8, name=f"ctrl_pbA_gd_conv_s{s}", args=f"--rank 8 {conv} --seed {s}",
                 match=f"pbA_gd_conv_s{s}"),
            dict(tier=8, name=f"pbB_r8_conv_s{s}", args=f"--method pb --pb_on B {conv} {cap} --seed {s}"),
            dict(tier=8, name=f"ctrl_pbB_r8_conv_s{s}", args=f"--rank 8 {conv} --seed {s}",
                 match=f"pbB_r8_conv_s{s}"),
            dict(tier=8, name=f"lora_r15_conv_s{s}", args=f"--rank 15 --alpha 30 {conv} --seed {s}",
                 match=f"pbB_r8_conv_s{s}"),
        ]
    # ---- Tier 3: optional knob (dendrite output weights start at 0 and learn slowly) ---------
    return R


def load(results, name):
    """A run counts as finished only if both its JSON and its adapter file exist."""
    path = os.path.join(results, f"{name}.json")
    if not (os.path.exists(path) and os.path.exists(os.path.join(results, f"{name}_adapter.pt"))):
        return None
    return json.load(open(path))


def expected_config(arg_str):
    """The exact config train.py would record for these arguments (parsed by train.py's own parser)."""
    sys.path.insert(0, HERE)
    import train
    old = sys.argv
    sys.argv = ["train.py"] + arg_str.split()
    try:
        return vars(train.parse())
    finally:
        sys.argv = old


def file_sha16(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def verify_done(results, name, done, arg_str, expect_gpu):
    """A finished run is reused only if it is exactly the requested run: same config (every train.py
    argument), integrity checks passed, adapter file unchanged (sha256 recorded at save time), and
    trained on the expected GPU. arg_str=None skips the config comparison. Returns a list of problems."""
    problems = []
    if arg_str is not None:
        exp = expected_config(f"--name {name} {arg_str} --out {results}")
        got = done.get("config", {})
        diffs = {k: (got.get(k), v) for k, v in exp.items() if k not in ("name", "out") and got.get(k) != v}
        if diffs:
            problems.append(f"config differs (recorded, expected): {diffs}")
    bad = (done["summary"].get("checks") or {}).get("failed")
    if bad:
        problems.append(f"integrity checks failed: {bad}")
    sha = done["summary"].get("adapter_sha256")
    if sha is None:
        problems.append("no adapter_sha256 recorded (made by an older train.py)")
    elif sha != file_sha16(os.path.join(results, f"{name}_adapter.pt")):
        problems.append("adapter file does not match its recorded sha256")
    if expect_gpu:
        gpu = (done["summary"].get("env") or {}).get("gpu") or ""
        missing = [t for t in expect_gpu.split(",") if t not in gpu]
        if missing:
            problems.append(f"trained on '{gpu}', expected a GPU name containing {expect_gpu.split(',')}")
    return problems


def compare_switch_adapters(results, pb_name, ctrl_name, tol=1e-5):
    """The matched control rolls back to the state PAI restores at its first switch, so the two
    first-plateau adapters must be identical (up to GPU non-determinism). Returns an error string
    or None. Skipped (None) when the shapes differ, e.g. a higher-rank LoRA control."""
    import torch
    pa = os.path.join(results, f"{pb_name}_switch_adapter.pt")
    pc = os.path.join(results, f"{ctrl_name}_switch_adapter.pt")
    if not (os.path.exists(pa) and os.path.exists(pc)):
        print(f"[switch-check] {ctrl_name}: no switch adapter pair (PB never switched?) - skipped")
        json.dump(dict(pb=pb_name, ctrl=ctrl_name, status="skipped_no_pair", error=None),
                  open(os.path.join(results, f"switch_check_{ctrl_name}.json"), "w"), indent=1)
        return None
    norm = lambda d: {k.replace(".main_module", ""): v for k, v in d.items()}
    out_f = os.path.join(results, f"switch_check_{ctrl_name}.json")

    def record(status, err=None, **kw):
        # persisted, so a failed control can never be reused later (verify_done reads it)
        json.dump(dict(pb=pb_name, ctrl=ctrl_name, status=status, error=err, **kw), open(out_f, "w"), indent=1)
        return err
    # both first-plateau files must be the ones train.py saved (sha256 recorded in each run's JSON)
    for run, path in ((pb_name, pa), (ctrl_name, pc)):
        rec = (json.load(open(os.path.join(results, f"{run}.json")))["summary"].get("switch_adapter") or {})
        if not rec.get("sha256"):
            return record("failed_hash", f"{run}: no switch_adapter sha256 recorded")
        if file_sha16(path) != rec["sha256"]:
            return record("failed_hash", f"{run}_switch_adapter.pt does not match its recorded sha256")
    a, b = torch.load(pa, map_location="cpu"), torch.load(pc, map_location="cpu")
    sa, sb = norm(a["state"]), norm(b["state"])
    if sorted(sa) != sorted(sb) or any(sa[k].shape != sb[k].shape for k in sa):
        print(f"[switch-check] {ctrl_name}: different adapter shapes - not a same-rank control, skipped")
        record("skipped_shapes")
        return None
    diff = max(float((sa[k] - sb[k]).abs().max()) for k in sa)
    scale = max(float(sa[k].abs().max()) for k in sa)
    pj = json.load(open(os.path.join(results, f"{pb_name}.json")))
    cj = json.load(open(os.path.join(results, f"{ctrl_name}.json")))
    pb_val = (pj["summary"].get("lora_at_switch") or {}).get("val_loss")
    ctrl_val = next((r.get("rollback_to_val") for r in cj["log"] if r.get("rollback")), None)
    rec = dict(pb_round=a["round"], ctrl_round=b["round"], max_abs_diff=diff, max_abs_weight=scale,
               pb_val_at_switch=pb_val, ctrl_rollback_val=ctrl_val, tol=tol)
    print(f"[switch-check] {ctrl_name} {rec}")
    if a["round"] != b["round"]:
        return record("failed_round", f"{ctrl_name}: first switch at round {b['round']} but {pb_name} "
                                      f"switched at {a['round']}", **rec)
    if diff > tol:
        # Exactness was verified on CPU (diff 0.0). On a GPU non-deterministic kernels can make two
        # identical runs drift slightly. Tiny weight drift with the SAME val loss at the switch is
        # reported (warning); a different val loss means the trajectories really diverged -> error,
        # and the control cannot be called "identical up to the switch".
        if pb_val is not None and ctrl_val is not None and abs(pb_val - ctrl_val) > 1e-4:
            return record("failed_diverged", f"{ctrl_name}: diverged from {pb_name} before the switch "
                          f"(val {ctrl_val:.6f} vs {pb_val:.6f}, max weight diff {diff:.3g})", **rec)
        print(f"WARNING [switch-check] {ctrl_name}: weights differ by {diff:.3g} (max |w| {scale:.3g}); "
              f"val at switch PB {pb_val} vs control rollback {ctrl_val} (same within 1e-4: drift)")
        return record("drift_warning", None, **rec)
    return record("ok", None, **rec)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--results", required=True, help="put this on Google Drive")
    a.add_argument("--scratch", default="/content/pai_scratch", help="local disk for PAI files")
    a.add_argument("--tier", type=int, default=1, help="run tiers <= this")
    a.add_argument("--only", default=None, help="comma list of run names")
    a.add_argument("--extra", default="", help="extra args for every run, e.g. '--n_train 2000'")
    a.add_argument("--expect_gpu", default=None,
                   help="comma list of strings the recorded GPU name must contain, e.g. 'A100,80GB'; "
                        "a finished run from other hardware is not reused (reported as a failure)")
    args = a.parse_args()
    os.makedirs(args.results, exist_ok=True)
    os.makedirs(args.scratch, exist_ok=True)

    todo = [r for r in runs() if r["tier"] <= args.tier]
    by_name = {r["name"]: r for r in runs()}
    if args.only:
        missing = [n for n in args.only.split(",") if n not in by_name]
        assert not missing, f"unknown run names: {missing}"
        todo = [by_name[n] for n in args.only.split(",")]
    # PB runs first: LoRA controls need their round count / reset points.
    if not args.only:
        todo.sort(key=lambda r: (r["tier"], "match_pb" in r or "match" in r, r["name"]))
    # with --only, runs execute in the order you list them

    failed = []
    for r in todo:
        extra = ""
        # Plain-LoRA runs stop by themselves when val loss plateaus (same rule PB uses to
        # switch). --reset_rounds is still available by hand, not used in the matrix.
        dep_name = r.get("match") or r.get("reset_like")
        if dep_name:
            src = load(args.results, dep_name)
            if src is None:
                print(f"skip {r['name']}: needs {dep_name} finished first")
                failed.append(f"{r['name']}: dependency {dep_name} missing")
                continue
            dep = by_name.get(dep_name, {})
            dep_args = None if ("match" in dep or "reset_like" in dep) else f"{dep.get('args', '')} {args.extra}"
            problems = verify_done(args.results, dep_name, src, dep_args, args.expect_gpu)
            if problems:
                print(f"skip {r['name']}: dependency {dep_name} not usable: {problems}")
                failed.append(f"{r['name']}: dependency {dep_name} not usable: {problems}")
                continue
            resets = [str(x["round"]) for x in src["log"] if x["reset"]]
            if "match" in r:
                extra += (f" --max_rounds {src['summary']['rounds']} --no_early_stop --rollback"
                          + (f" --reset_rounds {','.join(resets)}" if resets else ""))
            else:
                extra += f" --reset_rounds {','.join(resets)}" if resets else ""
        done = load(args.results, r["name"])
        if done:
            # never silently reuse a file just because its name matches: it must be THIS run
            problems = verify_done(args.results, r["name"], done, f"{r['args']} {args.extra}{extra}",
                                   args.expect_gpu)
            if not problems and "match" in r and r["name"].startswith("ctrl_"):
                err = compare_switch_adapters(args.results, r["match"], r["name"])   # re-checked + persisted
                if err:
                    problems.append(f"switch check failed: {err}")
            if problems:
                print(f"NOT REUSED {r['name']}: {problems}")
                failed.append(f"{r['name']}: finished file exists but {problems} "
                              f"(left untouched; move it away to re-run)")
            else:
                print(f"skip {r['name']} (done and verified: config, checks, adapter hash, GPU)")
            continue
        # matched settings come LAST so nothing in --extra can override the matched budget
        cmd = (f"{sys.executable} {os.path.join(HERE, 'train.py')} --name {r['name']} "
               f"{r['args']} {args.extra}{extra} --out {args.results}")
        print(f"\n=== {r['name']} ===\n{cmd}", flush=True)
        t = time.time()
        code = subprocess.call(cmd.split(), cwd=args.scratch)
        print(f"=== {r['name']} exit {code} in {(time.time() - t) / 60:.1f} min ===", flush=True)
        if code != 0:                       # 3 = finished but integrity checks failed
            failed.append(f"{r['name']}: exit code {code}")
        elif "match" in r and r["name"].startswith("ctrl_"):
            err = compare_switch_adapters(args.results, r["match"], r["name"])
            if err:
                failed.append(err)
    if failed:
        print("\nFAILED RUNS:\n" + "\n".join(failed), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()