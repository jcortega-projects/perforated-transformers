"""Dump the PAI configuration a PB run actually uses, WITHOUT training (answers Juan's B4).

Why this exists: train.py runs PAI inside a scratch folder that is deleted at the end of every
run, so the config file PAI writes ("[PAI Config] Saved 108 variables -> ...config.json") is
gone for every finished run. This script rebuilds the exact same setup as a run's command line
(same LoRA, same pb_setup.setup_pb call), then saves
  1. vars(GPA.pc) after our setters (plain values only, no methods), and
  2. a copy of the config JSON that PAI itself writes,
with every key that looks like a credential removed.

Usage (Colab, GPU not needed, ~1 min; PAIEMAIL / PAITOKEN must be set as for a PB run):
  python dump_pai_config.py --name pbA_r8_conv_s0 --pb_on A --patience 10 \
      --out /content/drive/MyDrive/pblora_for_paper/systems
"""
import argparse, glob, json, os, shutil, tempfile

SECRET = ("email", "token", "licen", "password", "key", "secret")


def clean(d):
    out = {}
    for k, v in d.items():
        if callable(v) or any(s in k.lower() for s in SECRET):
            continue
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = repr(v)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", default="pbA_r8_conv_s0")
    a.add_argument("--rank", type=int, default=8)
    a.add_argument("--alpha", type=float, default=16)
    a.add_argument("--sublayers", default="attn.c_attn")
    a.add_argument("--pb_on", default="A")
    a.add_argument("--patience", type=int, default=10)
    a.add_argument("--corr_batches", type=int, default=50)
    a.add_argument("--dendrites", type=int, default=1)
    a.add_argument("--dendrite_lr_mult", type=float, default=None)
    a.add_argument("--model", default="openai-community/gpt2")
    a.add_argument("--out", required=True)
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from transformers import AutoModelForCausalLM
    from lora import apply_lora
    import pb_setup
    model = AutoModelForCausalLM.from_pretrained(args.model)
    paths = apply_lora(model, args.rank, args.alpha, args.sublayers.split(","), list(range(12)))
    targets = pb_setup.pb_target_ids(paths, args.pb_on, args.sublayers.split(","), list(range(12)))

    scratch = tempfile.mkdtemp()
    cwd = os.getcwd()
    os.chdir(scratch)                                       # PAI writes its files here
    try:
        pb_setup.setup_pb(model, targets, f"pai_{args.name}", "history", args.patience,
                          5, 5, 2, args.corr_batches, args.dendrite_lr_mult,
                          require_pb=True, max_dendrites=args.dendrites)
        from perforatedai import globals_perforatedai as GPA
        with open(os.path.join(args.out, f"pai_config_vars_{args.name}.json"), "w") as f:
            json.dump(clean(vars(GPA.pc)), f, indent=1, sort_keys=True)
        for p in glob.glob(os.path.join(scratch, "**", "*config*.json"), recursive=True):
            with open(p) as f:
                cfg = json.load(f)
            dst = os.path.join(args.out, f"pai_saved_config_{args.name}.json")
            with open(dst, "w") as f:
                json.dump(clean(cfg) if isinstance(cfg, dict) else cfg, f, indent=1, sort_keys=True)
            print("wrote", dst)
    finally:
        os.chdir(cwd)
        shutil.rmtree(scratch, ignore_errors=True)
    print("wrote", os.path.join(args.out, f"pai_config_vars_{args.name}.json"))


if __name__ == "__main__":
    main()
