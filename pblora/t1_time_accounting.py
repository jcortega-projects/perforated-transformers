"""T1: where does PB's training GPU time go?  (no GPU needed: reads the per-round lines of a run log)

  python t1_time_accounting.py <run_matrix log> [--pb pbA_r8_conv_s0 --ctrl ctrl_pbA_r8_conv_s0]

Every round line printed by train.py has train_s (the 100 optimizer steps), val_s (validation)
and report_s (PAI's add_validation_score call, which also does restructuring and saves).
For a PB run we split time into:
  deployed : training rounds in normal ("n") phase  -> these steps train the model we ship
  candidate: training rounds in dendrite ("p") phase -> LoRA frozen, only candidates learn
  overhead : validation + PAI report time
and compare with the step-matched control: when does the control first reach PB's final val loss?
Values in the log are rounded to 4 decimals (seconds and losses), which is enough here.
"""
import argparse
import ast
import re


def rounds(path):
    out, name = {}, None
    for ln in open(path):
        m = re.match(r"^=== (\S+) ===$", ln.strip())
        if m:
            name = m.group(1); out[name] = []; continue
        if name and ln.startswith("{'round'"):
            out[name].append(ast.literal_eval(ln))
    return out


def split(rows):
    t = dict(deployed=0.0, candidate=0.0, validation=0.0, pai_report=0.0)
    for r in rows:
        t["deployed" if r["phase"] == "n" else "candidate"] += r["train_s"]
        t["validation"] += r["val_s"]
        t["pai_report"] += r.get("report_s", 0.0)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--pb", default="pbA_r8_conv_s0")
    ap.add_argument("--ctrl", default="ctrl_pbA_r8_conv_s0")
    a = ap.parse_args()
    R = rounds(a.log)
    pb, ctrl = R[a.pb], R[a.ctrl]
    tp, tc = split(pb), split(ctrl)
    tot_p, tot_c = sum(tp.values()), sum(tc.values())

    print(f"## T1 time accounting ({a.log.split('/')[-1]})\n")
    print("| part | " + a.pb + " s | % | " + a.ctrl + " s | % |")
    print("|---|---|---|---|---|")
    for k in tp:
        print(f"| {k} | {tp[k]:.0f} | {100 * tp[k] / tot_p:.1f} | {tc[k]:.0f} | {100 * tc[k] / tot_c:.1f} |")
    print(f"| **total** | {tot_p:.0f} | 100 | {tot_c:.0f} | 100 |\n")

    # per-step cost by phase (median of 100-step rounds)
    med = lambda xs: sorted(xs)[len(xs) // 2]
    pn = [r["train_s"] for r in pb if r["phase"] == "n"]
    pp = [r["train_s"] for r in pb if r["phase"] == "p"]
    cn = [r["train_s"] for r in ctrl]
    print(f"Median s per 100-step round: control {med(cn):.2f} | PB normal {med(pn):.2f} "
          f"(+{100 * (med(pn) / med(cn) - 1):.1f}%) | PB candidate {med(pp):.2f} "
          f"(+{100 * (med(pp) / med(cn) - 1):.1f}%)")
    print(f"Rounds: PB {len(pb)} ({len(pn)} normal, {len(pp)} candidate) | control {len(ctrl)}\n")

    # when does the control reach PB's best val loss? (PB's reported final val = its best round)
    target = min(r["val_loss"] for r in pb if r["phase"] == "n")
    cum_train = cum_all = 0.0
    for r in ctrl:
        cum_train += r["train_s"]
        cum_all += r["train_s"] + r["val_s"] + r.get("report_s", 0.0)
        if r["val_loss"] <= target:
            print(f"Control first reaches PB's best val ({target:.4f}) at round {r['round']} "
                  f"(step {r['step']}): {100 * cum_train / (tp['deployed'] + tp['candidate']):.0f}% of "
                  f"PB's training time, {100 * cum_all / tot_p:.0f}% of PB's total logged time.")
            break
    else:
        print(f"Control never reaches PB's best val ({target:.4f}).")


if __name__ == "__main__":
    main()
