"""Isolate exact degraded queries in Layer B and Layer C.
"""
import sys, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import FPNetEnsemble
from src.models.fragment_coherence import compute_fragment_coherence, detect_spectral_halogens
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba, entropy_sim_numba, search_shift_numba,
    explain_score_adduct, fragment_masses_single
)

cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
cand_iks = cands_df["inchikey14"].values
cand_mass = cands_df["exact_mass"].values.astype(np.float64)
cand_forms = cands_df["molecular_formula"].values
cand_sources = cands_df["source"].values
cand_k2i = {ik: i for i, ik in enumerate(cand_iks)}
cand_fps = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy")

tbl_ref = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
df_ref = tbl_ref.to_pandas()
mzc = tbl_ref.column("peaks_mz").combine_chunks()
itc = tbl_ref.column("peaks_intensity").combine_chunks()
ref_off = mzc.offsets.to_numpy().astype(np.int64)
ref_allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
ref_allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
ref_nms = df_ref["neutral_mass"].to_numpy(dtype=np.float64)
ref_iks = df_ref["inchikey14"].to_numpy(dtype=object)
ref_order = np.argsort(ref_nms)
sorted_ref_nms = ref_nms[ref_order]

with open(ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl", "rb") as f:
    frag_cache = pickle.load(f)

fpnet = FPNetEnsemble(
    [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
    device="cuda",
)

def _z(x):
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)

for layer_name, pth in [
    ("Layer B", ROOT / "artifacts/validation/layer_b_fresh_gnps_200.parquet"),
    ("Layer C", ROOT / "artifacts/validation/layer_c_frozen_holdout_100.parquet")
]:
    df = pd.read_parquet(pth)
    print(f"\nAnalyzing {layer_name} ({len(df)} queries)...")
    degraded = []
    
    for idx, row in df.iterrows():
        ik = str(row["inchikey14"])
        m0 = float(row["exact_mass"])
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 20.0)[0]
        if len(cands_idx) == 0: continue
        target_idx = cand_k2i.get(ik, -1)
        true_pos = int(np.where(cands_idx == target_idx)[0][0]) if target_idx in cands_idx else -1
        if true_pos < 0: continue
        
        pool_iks = cand_iks[cands_idx]
        pool_forms = cand_forms[cands_idx]
        pool_mass = cand_mass[cands_idx]
        
        ppm_errs = np.abs(cand_mass[cands_idx] - m0) / m0 * 1e6
        source_priors = np.where(cand_sources[cands_idx] == "TRAIN", 0.05,
                                np.where(cand_sources[cands_idx] == "COCONUT", 0.02, 0.0)).astype(np.float32)
        score_mass = -ppm_errs / 100.0 + source_priors
        
        qm, qp = _clean_numba(np.asarray(row["peaks_mz"], dtype=np.float32),
                              np.asarray(row["peaks_intensity"], dtype=np.float32), 0.002, 128)
        tol_dir = m0 * 20.0 / 1e6
        lo_dir = int(np.searchsorted(sorted_ref_nms, m0 - tol_dir, side="left"))
        hi_dir = int(np.searchsorted(sorted_ref_nms, m0 + tol_dir, side="right"))
        dir_cands = ref_order[lo_dir:hi_dir]
        direct_hits = {}
        if len(dir_cands) and len(qm):
            for r_idx in dir_cands:
                a = ref_off[r_idx]; b = ref_off[r_idx + 1]
                if b <= a: continue
                rm, rp = _clean_numba(ref_allmz[a:b], ref_allin[a:b], 0.002, 128)
                if len(rm) == 0: continue
                sim = entropy_sim_numba(qm, qp, rm, rp, tol=0.015)
                r_ik = ref_iks[r_idx]
                if sim > direct_hits.get(r_ik, 0.0): direct_hits[r_ik] = sim
                
        direct_sim = np.array([direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
        d_max = float(direct_sim.max()) if len(cands_idx) > 0 else 0.0
        d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)
        
        # FPNet
        z_logits = fpnet.predict_logits([row["peaks_mz"]], [row["peaks_intensity"]], float(row["precursor_mz"]), str(row["precursor_type"]), None, float(row.get("collision_energy", 25.0)), str(row.get("ion_mode", "positive")))
        pool_smis = cands_df["canonical_smiles"].values[cands_idx]
        pool_6930_fps = np.stack([cands_df["canonical_smiles"].values[c] for c in cands_idx]) # wait, fp
        # Just compute V20 score
        # Fragment scores
        br_sc, cl_sc = detect_spectral_halogens(qm, qp)
        old_frag_scores = np.zeros(len(cands_idx), dtype=np.float32)
        new_coh_scores = np.zeros(len(cands_idx), dtype=np.float32)
        for i_loc, c_idx in enumerate(cands_idx):
            fm = frag_cache.get(c_idx, np.zeros(0))
            old_frag_scores[i_loc] = explain_score_adduct(fm, qm, qp, str(row["precursor_type"]), tol=0.015)
            new_coh_scores[i_loc] = compute_fragment_coherence(
                fm, pool_mass[i_loc], str(pool_forms[i_loc]),
                qm, qp, float(row["precursor_mz"]), str(row["precursor_type"]), br_sc, cl_sc
            )
        z_old = _z(old_frag_scores)
        z_new = _z(new_coh_scores)
        
        # Shielded
        sc_A0 = score_mass + d_gated
        if d_max >= 0.85: sc_A0[int(np.argmax(direct_sim))] += 10.0
        sc_D0 = sc_A0 + 0.25 * z_old + 0.35 * z_new
        
        r_A0 = int(np.sum(sc_A0 > sc_A0[true_pos])) + 1
        r_D0 = int(np.sum(sc_D0 > sc_D0[true_pos])) + 1
        
        if r_D0 > r_A0:
            print(f"  Degraded: Spectrum {row['spectrum_id']} ({ik}): Rank {r_A0} -> Rank {r_D0} | d_max={d_max:.3f}, true_dir={direct_sim[true_pos]:.3f}, delta_z_coh={z_new[true_pos]-z_new.max():.2f}")
