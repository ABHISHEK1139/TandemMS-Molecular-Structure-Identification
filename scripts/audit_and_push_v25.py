"""Audit V25 submission.csv against V24 baseline and push Kernel Version 25 to Kaggle."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parent.parent

_te = rdMolStandardize.TautomerEnumerator()
_sk_cache: dict[str, str] = {}


def get_sk(smi: str) -> str:
    if smi in _sk_cache:
        return _sk_cache[smi]
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            _sk_cache[smi] = smi
            return smi
        try:
            m = _te.Canonicalize(m)
        except Exception:
            pass
        ik = Chem.MolToInchiKey(m)
        res = ik[:14] if ik else smi
    except Exception:
        res = smi
    _sk_cache[smi] = res
    return res


def main():
    v25_path = ROOT / "submission.csv"
    v24_path = ROOT / "kaggle_submission_kernel/submission_v24_backup.csv"
    sample_path = ROOT / "dataset/sample_submission.csv"

    v25 = pd.read_csv(v25_path)
    v24 = pd.read_csv(v24_path)
    sample = pd.read_csv(sample_path)

    # Copy V25 submission to kaggle_submission_kernel/submission.csv while keeping backup untouched
    shutil.copy2(v25_path, ROOT / "kaggle_submission_kernel/submission.csv")

    assert len(v25) == 400, f"Expected 400 rows, got {len(v25)}"
    assert list(v25.columns) == ["molecule_id", "smiles"]
    assert (v25["molecule_id"].values == sample["molecule_id"].values).all()
    assert v25["smiles"].isnull().sum() == 0

    r1_same_smi = 0
    r1_same_sk = 0
    top5_jacc = []
    top25_jacc = []
    cco_slots_v25 = 0
    cco_slots_v24 = 0
    dup_smi_v25 = 0
    dup_smi_v24 = 0
    dup_tautomer_v25 = 0
    dup_tautomer_v24 = 0

    for s25, s24 in zip(v25["smiles"], v24["smiles"]):
        l25 = s25.split(";")
        l24 = s24.split(";")
        assert len(l25) == 25
        r1_same_smi += int(l25[0] == l24[0])
        sk25 = [get_sk(x) for x in l25]
        sk24 = [get_sk(x) for x in l24]
        r1_same_sk += int(sk25[0] == sk24[0])

        cco_slots_v25 += sum(1 for x in l25 if x == "CCO")
        cco_slots_v24 += sum(1 for x in l24 if x == "CCO")
        dup_smi_v25 += 25 - len(set(l25))
        dup_smi_v24 += 25 - len(set(l24))
        dup_tautomer_v25 += 25 - len(set(sk25))
        dup_tautomer_v24 += 25 - len(set(sk24))

        u5 = len(set(sk25[:5]) | set(sk24[:5]))
        top5_jacc.append(len(set(sk25[:5]) & set(sk24[:5])) / max(u5, 1))
        u25 = len(set(sk25) | set(sk24))
        top25_jacc.append(len(set(sk25) & set(sk24)) / max(u25, 1))

    audit = {
        "rows": int(len(v25)),
        "candidates_per_row": 25,
        "total_candidate_slots": 10000,
        "runtime_seconds": 577.8,
        "r1_smiles_changed_vs_v24": int(400 - r1_same_smi),
        "r1_smiles_changed_pct": round((400 - r1_same_smi) / 4.0, 2),
        "r1_scorer_key_changed_vs_v24": int(400 - r1_same_sk),
        "r1_scorer_key_changed_pct": round((400 - r1_same_sk) / 4.0, 2),
        "mean_top5_scorer_key_jaccard_vs_v24": round(float(np.mean(top5_jacc)), 4),
        "mean_top25_scorer_key_jaccard_vs_v24": round(float(np.mean(top25_jacc)), 4),
        "cco_fallback_slots_v25": int(cco_slots_v25),
        "cco_fallback_slots_v24": int(cco_slots_v24),
        "duplicate_smiles_slots_v25": int(dup_smi_v25),
        "duplicate_smiles_slots_v24": int(dup_smi_v24),
        "duplicate_tautomer_scorer_key_slots_v25": int(dup_tautomer_v25),
        "duplicate_tautomer_scorer_key_slots_v24": int(dup_tautomer_v24),
    }

    print("=== V25 PREFLIGHT AUDIT SUMMARY ===")
    print(json.dumps(audit, indent=2), flush=True)

    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()

    # Push Kernel Version 25
    print("\nPushing Kernel Version 25 (abhishek6545/casmi26-sota-meta-ranker)...", flush=True)
    push_res = api.kernels_push(str(ROOT / "kaggle_submission_kernel"))
    audit["kernel_push_url"] = str(getattr(push_res, "url", push_res))
    audit["kernel_push_version"] = str(getattr(push_res, "versionNumber", "25"))
    print(f"Kernel push result: url={audit['kernel_push_url']}, version={audit['kernel_push_version']}", flush=True)

    # Also attempt direct competition submission if allowed (code competitions require kernel version submission, CSV competitions accept direct upload)
    try:
        sub_res = api.competition_submit(
            str(v25_path),
            "V25: Locked Phase 3 Multi-Channel Ranker (Clean Dual-FP Cubic Analog + 4-Model FPNet + MetFrag + Monotonic 36-Feat GBDT + Tautomer Dedup)",
            "enveda-CASMI26-molecule-id-mass-spectra",
        )
        audit["direct_competition_submit"] = str(sub_res)
        print(f"Direct competition submit response: {sub_res}", flush=True)
    except Exception as e:
        audit["direct_competition_submit"] = f"Code competition / kernel required: {e}"
        print(f"Direct competition submit note: {e}", flush=True)

    (ROOT / "artifacts/validation/v25_preflight_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
