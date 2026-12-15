"""Verify v165, v166 (with exact C2a fix1 + bootstrap CIs) and test v167 Conditional PCL+NP Pool Rescue."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

MAIN_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(MAIN_ROOT / "artifacts/ref_datasets/v4b/code"))
sys.path.insert(0, str(MAIN_ROOT / "artifacts/ref_datasets/dreamsfp_d2"))

import exp_v165_v166_tune as base_exp  # noqa: E402
from src.core.preprocessing_v3 import neutral_mass  # noqa: E402
from src.models.fpnet import ADDUCT_IX, prep_peaks  # noqa: E402
from casmi import chem as v4_chem  # noqa: E402
import spec2mol_runtime as dreams_rt  # noqa: E402
from model import SpectrumCandidateModel  # noqa: E402
from scripts.swarm_class3_train_contrastive import Class3DualContrastNet, collate_spectra  # noqa: E402
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger  # noqa: E402
from scripts.evaluate_iter17_swap import swap  # noqa: E402
from scripts.evaluate_mist_np_pair import paired  # noqa: E402

TE = rdMolStandardize.TautomerEnumerator()
TE.SetMaxTautomers(50)


def main():
    t0 = time.time()
    rows = pickle.loads(base_exp.CACHE_PATH.read_bytes())
    raw_rows = json.loads(base_exp.RAW_ROWS.read_bytes())["rows"]
    specs = {r["raw_key14"]: r["spectra"] for r in json.loads(base_exp.SPECS_JSON.read_bytes())["rows"] if r["included_in_primary_metrics"]}
    ov = json.loads((MAIN_ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_bytes())
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    # Compute exact C2a blind chosen dict matching v164
    four_orig = json.loads((MAIN_ROOT / "artifacts/iter17_local_20261214/scores.json").read_bytes())
    c2a_chosen = {}
    for t in TIERS:
        contenders = []
        for r in raw_rows:
            if r["tier"] != t or r["mid"] not in four_orig["mapping"]:
                continue
            mid = r["mid"]
            idx = four_orig["mapping"][mid]
            if not any(sp["adduct"] in COVERED for sp in specs[mid.rsplit("_", 1)[0]]):
                pick = challenger(four_orig["slates"][idx], r["ordered_official_keys"][:25], four_orig["scores"][idx])
                if pick is not None:
                    contenders.append((pick[0], pick[1], mid, pick[2]))
        contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
        for _, _, mid, ci in contenders[:15]:
            c2a_chosen[mid] = ci

    # Load PCL + NP non-pool external candidates
    pcl = pd.read_parquet(MAIN_ROOT / "artifacts/coverage/pubchemlite_curated.parquet")
    np_tab = pd.read_parquet(MAIN_ROOT / "artifacts/ref_datasets/dmitriigluzdov_np_table/natural_products.parquet")
    pcl_mass = pcl["exact_mass"].values.astype(np.float64)
    pcl_smi = pcl["canonical_smiles"].values.astype(str)
    np_ext = np_tab[(~np_tab["in_casmi_pool"]) & np_tab["mono_mass"].notna() & (np_tab["smiles"] != "")].copy()
    np_ext_mass = np_ext["mono_mass"].values.astype(np.float64)
    np_ext_smi = np_ext["smiles"].values.astype(str)
    np_ext_sk = dict(zip(np_ext["smiles"].astype(str), np_ext["scorer_key"].astype(str)))

    ext_by_qk = {}
    all_smis = {s for r in raw_rows for s in r["ordered_smiles"][:25]}
    for qk, sps in specs.items():
        m0 = neutral_mass(float(sps[0]["precursor_mz"]), str(sps[0]["adduct"]))
        m_pcl = (np.abs(pcl_mass - m0) / m0 * 1e6) <= 8.5
        m_np = (np.abs(np_ext_mass - m0) / m0 * 1e6) <= 8.5
        cands = list(dict.fromkeys(list(pcl_smi[m_pcl]) + list(np_ext_smi[m_np])))
        ext_by_qk[qk] = cands
        all_smis.update(cands)

    # Check how many external candidates exist per query and how many are unique
    print(f"Unique SMILES (top25 + ext): {len(all_smis)}, avg ext per qk: {np.mean([len(v) for v in ext_by_qk.values()]):.2f} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
