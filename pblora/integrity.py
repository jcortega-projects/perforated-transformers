"""Integrity checks shared by the analysis scripts (systems_bench.py, why_probe.py).

check_adapter(results, run, require_hash)
    The adapter file must be the one train.py saved: its sha256 (first 16 hex chars) must equal
    summary.adapter_sha256 in <run>.json. Older runs have no recorded hash: allowed only if
    require_hash is False (exploratory T4 study), and reported as unchecked.
"""
import hashlib
import json
import os


def file_sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def check_adapter(results, run, require_hash=False):
    j = json.load(open(os.path.join(results, f"{run}.json")))
    rec = j["summary"].get("adapter_sha256")
    path = os.path.join(results, f"{run}_adapter.pt")
    if rec is None:
        if require_hash:
            raise SystemExit(f"INTEGRITY FAILED: {run}.json has no adapter_sha256 (older train.py) "
                             f"and this analysis requires it")
        print(f"[integrity] {run}: no recorded adapter hash (older run) -> not checked")
        return "unchecked"
    got = file_sha16(path)
    if got != rec:
        raise SystemExit(f"INTEGRITY FAILED: {run}_adapter.pt sha256 {got} != recorded {rec}")
    print(f"[integrity] {run}: adapter sha256 {got} matches the recorded value")
    return "ok"



def check_switch_adapter(results, run, require_hash=False):
    """The first-plateau checkpoint <run>_switch_adapter.pt must match summary.switch_adapter.sha256
    (and its round) recorded in <run>.json. Returns the loaded checkpoint dict."""
    import torch
    j = json.load(open(os.path.join(results, f"{run}.json")))
    rec = j["summary"].get("switch_adapter") or {}
    path = os.path.join(results, f"{run}_switch_adapter.pt")
    if not rec.get("sha256"):
        if require_hash:
            raise SystemExit(f"INTEGRITY FAILED: {run}.json records no switch_adapter sha256")
        print(f"[integrity] {run}_switch_adapter.pt: no recorded hash (older run) -> not checked")
    else:
        got = file_sha16(path)
        if got != rec["sha256"]:
            raise SystemExit(f"INTEGRITY FAILED: {run}_switch_adapter.pt sha256 {got} != recorded {rec['sha256']}")
        print(f"[integrity] {run}_switch_adapter.pt: sha256 {got} matches (round {rec.get('round')})")
    ck = torch.load(path, map_location="cpu")
    if rec.get("round") is not None and ck["round"] != rec["round"]:
        raise SystemExit(f"INTEGRITY FAILED: {run}_switch_adapter.pt round {ck['round']} != recorded {rec['round']}")
    return ck