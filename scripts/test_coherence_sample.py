"""Test fragment coherence on key queries.
"""
import pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from src.core.preprocessing_v3 import neutral_mass
from src.models.fragment_coherence import compute_fragment_coherence, detect_spectral_halogens
from scripts.benchmark_gbdt_meta_ranker import _clean_numba, explain_score_adduct

cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
cand_iks = cands_df["inchikey14"].values
cand_mass = cands_df["exact_mass"].values.astype(np.float64)
cand_forms = cands_df["molecular_formula"].values
cand_k2i = {ik: i for i, ik in enumerate(cand_iks)}

with open(ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl", "rb") as f:
    frag_cache = pickle.load(f)

b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
diag_df = pd.read_parquet(ROOT / "artifacts/validation/diagnostics_198_unresolved_errors.parquet")

sample_qids = [6, 33, 2, 12, 13]
print("Running Fragment Coherence on sample queries...")

for qid in sample_qids:
    q_row = b_df[b_df["query_id"] == qid].iloc[0]
    d_row = diag_df[diag_df["query_id"] == qid]
    if len(d_row) == 0:
        continue
    d_row = d_row.iloc[0]
    
    true_ik = d_row["ik"]
    top1_ik = d_row["top1_ik"]
    true_idx = cand_k2i.get(true_ik, -1)
    top1_idx = cand_k2i.get(top1_ik, -1)
    
    p_mz = float(q_row["observed_precursor_mz"])
    adduct = str(q_row["observed_adduct"])
    mzs = np.asarray(q_row["observed_ms2_mzs"], dtype=np.float32)
    ints = np.asarray(q_row["observed_ms2_intensities"], dtype=np.float32)
    qm, qp = _clean_numba(mzs, ints, 0.005, 128)
    
    br_sc, cl_sc = detect_spectral_halogens(qm, qp)
    
    # Old MetFrag
    old_true = explain_score_adduct(frag_cache[true_idx], qm, qp, adduct)
    old_decoy = explain_score_adduct(frag_cache[top1_idx], qm, qp, adduct)
    
    # New Coherence
    new_true = compute_fragment_coherence(
        frag_cache[true_idx], cand_mass[true_idx], cand_forms[true_idx],
        qm, qp, p_mz, adduct, br_sc, cl_sc
    )
    new_decoy = compute_fragment_coherence(
        frag_cache[top1_idx], cand_mass[top1_idx], cand_forms[top1_idx],
        qm, qp, p_mz, adduct, br_sc, cl_sc
    )
    
    print(f"\nQuery {qid} [{d_row['cohort']}] - Category: {d_row['category']}")
    print(f"  True:  {true_ik} ({cand_forms[true_idx]})")
    print(f"  Decoy: {top1_ik} ({cand_forms[top1_idx]})")
    print(f"  Spectral halogens: Br={br_sc:.3f}, Cl={cl_sc:.3f}")
    print(f"  Old MetFrag: True={old_true:.4f}, Decoy={old_decoy:.4f} (Delta={old_decoy-old_true:+.4f})")
    print(f"  New Coherence: True={new_true:.4f}, Decoy={new_decoy:.4f} (Delta={new_decoy-new_true:+.4f})")
