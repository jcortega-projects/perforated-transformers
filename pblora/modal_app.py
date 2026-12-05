"""Run the PB + LoRA experiments on Modal: ONE platform (A100-80GB) for the main study.

Setup (once):
    pip install modal && modal setup
    modal secret create pai-credentials PAIEMAIL=<your PAI email> PAITOKEN=<your PAI token>
        (typed in YOUR terminal only; the values never go in any file)
    modal volume create pblora-results

Main study (run in this order, each with --detach):
    modal run --detach modal_app.py --what smoke     # unit tests + licensed-PB toy, ~15 min
    modal run --detach modal_app.py --what toy       # E2 + E2b (3 seeds) + perforation gate, ~1 h
    modal run --detach modal_app.py --what pilot     # group pbA seed 0 (4 GPT-2 runs): measures time per
                                                     # run -> prints GPU-hours for the full matrix
    modal run --detach modal_app.py --what matrix    # the rest of Tier 8, 9 groups in parallel
                                                     # (the pilot's group is skipped: already done)
    modal run --detach modal_app.py --what analyze   # probes + latency/memory on every seed, detailed
                                                     # systems bench on one model that kept dendrites
    modal run --detach modal_app.py --what profile   # T2-T3 training profile
    modal volume get pblora-results /a100 .          # download (into an existing, empty folder)

Exploratory study (T4-trained Tier 5 models, evaluated on this A100; reported separately, never
mixed with the main study): upload the 4 files to /t4, then --what t4_why / --what t4_systems.

Each function call gets its OWN GPU container, so a benchmark never shares a GPU with training.
Every job asks for an A100-80GB: decode latency depends on memory bandwidth, which differs between
the 40GB and 80GB cards, so mixing them would make timings incomparable. Each run's JSON records
the GPU it actually got (summary.env.gpu), so this can be checked.

env_check (runs before every job) fails loudly if CUDA is missing or perforatedbp is not installed.
It does NOT verify the licence: PAI checks PAIEMAIL / PAITOKEN the first time it builds a model, and
with wrong credentials it prints "Perforated AI Verification: FAILED" and exits, which fails the job.
"""
import os
import subprocess

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = "/root/pblora"                 # where the code lives inside the container
RES = "/results"                      # the Modal Volume
T4 = f"{RES}/t4"                      # uploaded Tier 5 results (exploratory study)
OUT = f"{RES}/a100"                   # everything produced on Modal goes here

# Licensed PB package: same version and same pip install as the Colab T4 runs (run_colab.ipynb).
PB_INSTALL = ["pip install perforatedbp==4.0.1"]
# Name of YOUR Modal Secret holding PAIEMAIL and PAITOKEN (created once, see Setup above).
PAI_SECRET = "pai-credentials"

# Pinned to the versions the code was tested with in the cloud workspace (Dec 2026).
PINS = ["torch==2.15.0", "transformers==5.24.1", "datasets==5.2.0", "sacrebleu==2.6.0", "peft==0.22.0",
        "perforatedai==4.0.2"]
image = modal.Image.debian_slim(python_version="3.12").pip_install(*PINS)
if PB_INSTALL:
    image = image.run_commands(*PB_INSTALL)
image = image.env({"HF_HOME": f"{RES}/hf_cache", "PYTHONUNBUFFERED": "1"}).add_local_dir(
    HERE, CODE, ignore=["__pycache__", "*.zip", "a100_results"])

app = modal.App("pblora", image=image)
vol = modal.Volume.from_name("pblora-results", create_if_missing=True)
GPU = dict(gpu="A100-80GB", volumes={RES: vol}, secrets=[modal.Secret.from_name(PAI_SECRET)],
           timeout=6 * 3600, memory=32768)
GPU_LONG = dict(GPU, timeout=12 * 3600)          # GPT-2 training jobs


def sh(cmd, cwd=CODE, log=None, commit_every=300):
    """Run a command and STREAM its output line by line (visible live in the Modal logs), also writing
    it to <OUT>/<log> as it arrives and committing the volume every `commit_every` s, so a long run
    can be followed (`modal volume get`) and nothing is lost if it dies."""
    import time
    print("$", cmd, flush=True)
    os.makedirs(OUT, exist_ok=True)
    f = open(f"{OUT}/{log}", "w") if log else None
    if f:
        f.write(f"$ {cmd}\n"); f.flush()
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    last = time.time()
    for line in p.stdout:
        print(line, end="", flush=True)
        if f:
            f.write(line); f.flush()
        if time.time() - last > commit_every:
            vol.commit(); last = time.time()
    p.wait()
    if f:
        f.close()
    vol.commit()
    if p.returncode != 0:
        raise RuntimeError(f"failed ({p.returncode}): {cmd}")


@app.function(**GPU)
def env_check():
    """Versions, GPU, and perforatedbp installed. Raises (job fails) if CUDA or perforatedbp is
    missing. NOT a licence check: PAI verifies the credentials when it first builds a model."""
    return sh("python -c \"import torch, transformers, perforatedai; "
              "from perforatedai import globals_perforatedai as G; "
              "assert torch.cuda.is_available(), 'CUDA not available'; "
              "assert G.pc.get_perforated_backpropagation(), 'PB is OFF (check perforatedbp + secret)'; "
              "print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); "
              "print('transformers', transformers.__version__, '| PB enabled')\" && nvidia-smi -L",
              log="env_check.txt")


def need(*paths):
    """Fail early with a clear message if uploaded result files are missing."""
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("missing on the volume (upload with `modal volume put`): " + ", ".join(missing))


T4_FILES = [f"{T4}/{r}{ext}" for r in ("pbA_r8_conv_s0", "ctrl_pbA_r8_conv_s0") for ext in (".json", "_adapter.pt")]


@app.function(**GPU)
def smoke():
    """Must pass before anything else. Each step exits non-zero (and this job fails) if its CHECK fails:
    LoRA unit tests, the probe can tell structure from noise, and licensed PB + our wiring finds a
    dendrite on the toy with a real pattern (and none on pure noise), with LoRA-side weights frozen
    during the dendrite phase."""
    sh("python test_lora.py", log="smoke_test_lora.txt")
    sh("python test_why_probe.py", log="smoke_test_why_probe.txt")
    for t in ("nonlinear", "noise"):
        sh(f"python toy_pb.py --target {t} --check --out {OUT}/smoke", log=f"smoke_toy_{t}.txt")


@app.function(**GPU)
def toy():
    """E2: does PB (licensed) find a dendrite when there IS something to find? And not when there isn't?
    E2b: the exact LoRA shape (frozen W0 + A, B; dendrite on A), with licensed PB and with PB forced off
    (GD dendrites); also the gradient-perforation test and backprop-from-plateau references.
    E2b --check asserts mechanics only; its outcome is the result."""
    for t in ("nonlinear", "noise"):
        sh(f"python toy_pb.py --target {t} --check --out {OUT}/toy", log=f"toy_{t}_log.txt")
        # E2b: 3 seeds each (one run cannot support a claim: the same backprop reference reached 0.042
        # on CPU and 0.079 on the A100). 400 epochs so PB can finish; references get PB's exact budget.
        for sd in (0, 1, 2):
            sh(f"python toy_pb.py --arch lora --target {t} --seed {sd} --max_epochs 400 --check "
               f"--out {OUT}/toy --scratch /tmp/pai_toy_lora_{t}_s{sd}", log=f"toy_lora_{t}_s{sd}_log.txt")
            sh(f"python toy_pb.py --arch lora --target {t} --seed {sd} --max_epochs 400 --force_gd --check "
               f"--out {OUT}/toy --scratch /tmp/pai_toy_lora_{t}_gd_s{sd}", log=f"toy_lora_{t}_gd_s{sd}_log.txt")
    # last, after every result is saved: licensed PB must not pass gradient through a live dendrite
    sh(f"python check_toy.py {OUT}/toy", log="toy_perforation_check.txt")


@app.function(**GPU)
def profile():
    """T2-T3: per-step training profile (LoRA vs PB phases), syncs, PAI report call, checkpoint cost."""
    sh(f"python profile_train.py --out {OUT}/profile --scratch /tmp/pai_profile", log="profile_log.txt")


# ---- Main study: Tier 8 of run_matrix.py (A100-80GB, seeds 0, 1, 2) ---------------------------
# matrix_v2: the first pilot (folder 'matrix') hit the old 200-round cap; it is kept there untouched
MATRIX = f"{OUT}/matrix_v2"
SEEDS = (0, 1, 2)
# a group = one PB run + the controls that copy its schedule -> must run in order, in one container
GROUPS = {
    "pbA": ["pbA_r8_conv_s{s}", "ctrl_pbA_r8_conv_s{s}", "lora_r10_conv_s{s}", "nlora_A_conv_s{s}"],
    "gd": ["pbA_gd_conv_s{s}", "ctrl_pbA_gd_conv_s{s}"],
    "pbB": ["pbB_r8_conv_s{s}", "ctrl_pbB_r8_conv_s{s}", "lora_r15_conv_s{s}"],
}


def run_times(names):
    """Per-run time pieces from the saved JSONs (for the pilot's cost estimate)."""
    import json
    out = {}
    for n in names:
        f = f"{MATRIX}/{n}.json"
        if os.path.exists(f):
            s = json.load(open(f))["summary"]
            out[n] = dict(train_s=s["train_s"], val_s=s["val_s"], report_s=s["report_s"],
                          rounds=s["rounds"], stopped_by=s["stopped_by"], final_val=s["final_val_loss"],
                          dendrites={k: v for k, v in (s.get("dendrites") or {}).items() if k != "per_module"},
                          gpu=(s.get("env") or {}).get("gpu"))
    return out


@app.function(**GPU_LONG)
def matrix_group(group: str, seed: int):
    """One PB run + its controls, in order, in ONE container. A finished run is reused only if its
    config, integrity checks, adapter hash and GPU (A100 80GB) all verify. Returns per-run times and
    the container's real elapsed time (model loading, data, evaluation, benchmarks included)."""
    import time
    t0 = time.time()
    names = [n.format(s=seed) for n in GROUPS[group]]
    try:
        sh(f"python run_matrix.py --results {MATRIX} --scratch /tmp/pai_{group}_s{seed} --tier 8 "
           f"--only {','.join(names)} --expect_gpu A100,80GB", log=f"matrix_{group}_s{seed}_log.txt")
    finally:
        vol.commit()
    return dict(runs=run_times(names), container_s=time.time() - t0)


def spawn_all(calls):
    """Wait for every spawned call; collect failures instead of stopping at the first one."""
    results, failed = {}, []
    for k, c in calls.items():
        try:
            results[k] = c.get()
        except Exception as e:
            failed.append(f"{k}: {e}")
    return results, failed


# ---- Analysis on the main-study models (same platform, same saved models) ----------------------
@app.function(**GPU)
def analyze_seed(seed: int):
    """Per seed, for PB-on-A AND PB-on-B (each with its OWN first-plateau and final checkpoints):
    E0 + E1 probes, and the basic systems bench (latency ladder + memory; no compile/BLEU) against the
    matched LoRA. Every seed is benchmarked because PB decides per seed how many dendrites to keep.
    Strict: adapter hashes and reference logits must exist and match."""
    s = seed
    pairs = ((f"pbA_r8_conv_s{s}", f"ctrl_pbA_r8_conv_s{s}"),       # PB on A + its matched control
             (f"pbB_r8_conv_s{s}", f"ctrl_pbB_r8_conv_s{s}"))       # PB on B: its OWN checkpoints
    for pb_run, ctrl in pairs:
        for adapter in ("final", "switch"):
            sh(f"python why_probe.py --results {MATRIX} --pb_run {pb_run} --ctrl_run {ctrl} "
               f"--adapter {adapter} --out {OUT}/analyze/why_s{s} --blocks 0,5,11 --n_tokens 60000 "
               f"--require_hash", log=f"analyze_why_{pb_run}_{adapter}_log.txt")
    for pb_run, ctrl in pairs:
        sh(f"python systems_bench.py --results {MATRIX} --pb_run {pb_run} --lora_run {ctrl} "
           f"--out {OUT}/analyze/systems_basic_s{s} --require_ref", log=f"analyze_systems_{pb_run}_log.txt")
    
        # equal-budget comparison per group: validation-selected per-round checkpoints, test/BLEU after
    for g, names in GROUPS.items():
        runs = ",".join(n.format(s=s) for n in names)
        for kind in ("steps", "wall_s"):
            sh(f"python budget_eval.py --results {MATRIX} --runs {runs} --kind {kind} --bleu "
               f"--out {OUT}/analyze/budget_{g}_s{s}", log=f"analyze_budget_{g}_{kind}_s{s}_log.txt")


@app.function(**GPU)
def analyze_detail():
    """Detailed systems bench (compile, BLEU of every variant) on ONE representative PB-on-A model:
    the lowest seed with at least one USEFUL dendrite module (ablation raises val loss by > 1e-4);
    if none has one, the lowest seed with an ACTIVE one. Records the choice, the rule and all counts."""
    import json
    counts = {}
    for s in SEEDS:
        f = f"{MATRIX}/pbA_r8_conv_s{s}.json"
        d = (json.load(open(f))["summary"].get("dendrites") or {}) if os.path.exists(f) else {}
        counts[s] = {k: d.get(k) for k in ("structural", "active", "useful")}
        print(f"pbA_r8_conv_s{s}: dendrite modules {counts[s]}")
    chosen, rule = None, None
    for key in ("useful", "active"):
        ok = [s for s in SEEDS if (counts[s].get(key) or 0) >= 1]
        if ok:
            chosen, rule = ok[0], f"lowest seed with >= 1 {key} dendrite module"
            break
    if chosen is None:
        raise RuntimeError(f"no PB-on-A seed has an active dendrite: nothing representative to profile {counts}")
    os.makedirs(f"{OUT}/analyze", exist_ok=True)
    json.dump(dict(representative_seed=chosen, rule=rule, counts=counts),
              open(f"{OUT}/analyze/detail_choice.json", "w"), indent=1)
    sh(f"python systems_bench.py --results {MATRIX} --pb_run pbA_r8_conv_s{chosen} "
       f"--lora_run ctrl_pbA_r8_conv_s{chosen} --out {OUT}/analyze/systems_detail --compile --bleu "
       f"--require_ref",
       log="analyze_systems_detail_log.txt")


# ---- Exploratory study: the T4-trained Tier 5 models, evaluated on this A100 ------------------
@app.function(**GPU)
def t4_why():
    """E0 + E1 on the T4-trained models (exploratory; the same saved models the T4 results describe)."""
    need(*T4_FILES)
    sh(f"python why_probe.py --results {T4} --pb_run pbA_r8_conv_s0 --ctrl_run ctrl_pbA_r8_conv_s0 "
       f"--out {OUT}/t4_why --blocks 0,5,11 --n_tokens 60000", log="t4_why_log.txt")


@app.function(**GPU)
def t4_systems():
    """Systems bench on the T4-trained models (exploratory)."""
    need(*T4_FILES)
    sh(f"python systems_bench.py --results {T4} --pb_run pbA_r8_conv_s0 --lora_run ctrl_pbA_r8_conv_s0 "
       f"--out {OUT}/t4_systems --compile --bleu", log="t4_systems_log.txt")


@app.local_entrypoint()
def main(what: str = "smoke", seeds: str = "0,1,2"):
    # --seeds limits `matrix` and `analyze` to some seeds, e.g. --seeds 0, so the study can be run one
    # complete seed at a time (if credit runs out, every finished seed is complete: all 9 configs)
    run_seeds = [int(x) for x in seeds.split(",")]
    env_check.remote()                                # raises if CUDA or perforatedbp is missing
    simple = {"smoke": smoke, "toy": toy, "profile": profile, "t4_why": t4_why, "t4_systems": t4_systems, "detail": analyze_detail}
    if what in simple:
        simple[what].remote()
    elif what == "pilot":
        res = matrix_group.remote("pbA", 0)
        for n, t in res["runs"].items():
            print(n, t)
        n_runs = sum(len(v) for v in GROUPS.values()) * len(SEEDS)
        n_pilot = max(len(res["runs"]), 1)
        loop_h = sum(t["train_s"] + t["val_s"] + t["report_s"] for t in res["runs"].values()) / 3600
        container_h = res["container_s"] / 3600 
        print(f"PILOT: {n_pilot} runs; container time {container_h:.2f} h (what Modal bills: includes model "
              f"loading, data, final evaluation, latency ladders); training-loop time {loop_h:.2f} h.")
        print(f"ESTIMATE for the full matrix ({n_runs} runs) = container time per run x {n_runs}: "
              f"~{container_h / n_pilot * n_runs:.1f} GPU-h. ROUGH: PB-on-B and GD runs may converge at "
              f"different speeds than this group. Multiply by your Modal A100-80GB price per hour.")
    elif what == "matrix":
        calls = {f"{g}_s{s}": matrix_group.spawn(g, s) for g in GROUPS for s in run_seeds}
        results, failed = spawn_all(calls)
        for k, v in results.items():
            print(k, f"container {v['container_s'] / 3600:.2f} h", v["runs"])
        print(f"TOTAL container time: {sum(v['container_s'] for v in results.values()) / 3600:.1f} GPU-h "
              f"(groups whose runs were all reused take only minutes)")
        if failed:
            raise SystemExit("FAILED groups:\n" + "\n".join(failed))
    elif what == "analyze":
        calls = {f"seed{s}": analyze_seed.spawn(s) for s in run_seeds}
        if run_seeds == list(SEEDS):                   # detailed profiling once, after all seeds exist
            calls["detail"] = analyze_detail.spawn()
        _, failed = spawn_all(calls)
        if failed:
            raise SystemExit("FAILED analysis jobs:\n" + "\n".join(failed))
    else:
        raise SystemExit(f"unknown --what {what}")
    print("done -> modal volume get pblora-results /a100 .")