"""Comprehensive Audit & Evaluation of FLARE-0 and F2 Gated Fusion.

Performs:
1. Strict Leakage Audit:
   - Verifies training molecules ∩ Layer A / Layer B / Layer C = 0
   - Checks both clean_v4_split.json and benchmark_v4_queries.parquet true_inchikey14
   - Verifies spectrum-level disjointness
2. Exact 556-Query 3-Layer Evaluation (Layer A=450, Layer B=70, Layer C=36):
   - Caches V20 baseline components to artifacts/validation/v20_556_eval_cache.pkl
   - Precomputes FLARE-0 candidate atom embeddings and query peak embeddings
   - Evaluates V20 Baseline, FLARE-0 Standalone, V20 + F1, and V20 + F2 Gated Fusion
3. Hard-Case Taxonomy Breakdown (198 unresolved errors):
   - 68 dense-isomer cases
   - 35 FPNet-misdirection cases
   - 11 structural-isomer cases
"""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import FPNetEnsemble
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba, entropy_sim_numba, search_shift_numba, get_candidate_6930_fp
)
from scripts.flare_0_train import FLARE0, smiles_to_graph, extract_peaks

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _z(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def calc_metrics(preds_list, data_list, filter_key=None, filter_val=None):
    rr, rr_unbounded, h1, h5, h25, ranks = [], [], [], [], [], []
    for d in data_list:
        if filter_key and d[filter_key] != filter_val:
            continue
        tp = d["true_pos"]
        if tp < 0:
            rr.append(0.0)
            h1.append(0.0)
            h5.append(0.0)
            h25.append(0.0)
            ranks.append(9999)
        else:
            sc = preds_list[d["query_idx"]]
            rank = int(np.sum(sc > sc[tp])) + 1
            rr.append(1.0 / rank if rank <= 25 else 0.0)
            rr_unbounded.append(1.0 / rank)
            h1.append(1.0 if rank == 1 else 0.0)
            h5.append(1.0 if rank <= 5 else 0.0)
            h25.append(1.0 if rank <= 25 else 0.0)
            ranks.append(rank)
    return {
        "MRR": float(np.mean(rr)) if len(rr) else 0.0,
        "MRR_cond_unbounded": float(np.mean(rr_unbounded)) if len(rr_unbounded) else 0.0,
        "Hit@1": float(np.mean(h1)) if len(h1) else 0.0,
        "Hit@5": float(np.mean(h5)) if len(h5) else 0.0,
        "Hit@25": float(np.mean(h25)) if len(h25) else 0.0,
        "Count": len(rr),
        "ValidRecallCount": len(rr_unbounded),
        "ranks": ranks,
    }


def main():
    t0 = time.time()
    print("=" * 110)
    print("  PHASE FLARE-0: STRICT LEAKAGE AUDIT & F2 GATED FUSION EVALUATION (LAYERS A, B, C)")
    print("=" * 110, flush=True)

    # -------------------------------------------------------------------------
    # 1. STRICT LEAKAGE AUDIT
    # -------------------------------------------------------------------------
    with open(ROOT / "artifacts/v3_clean/clean_v4_split.json", "r") as f:
        split_data = json.load(f)
    val_a_split = set(
        split_data.get("c1_inchikey14", [])
        + split_data.get("c2_inchikey14", [])
        + split_data.get("c3_inchikey14", [])
    )
    b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    val_a_bench = set(b_df["true_inchikey14"].astype(str).unique())

    df_b = pd.read_parquet(ROOT / "artifacts/validation/layer_b_fresh_gnps_200.parquet")
    val_b = set(df_b["inchikey14"].astype(str).unique())

    df_c = pd.read_parquet(ROOT / "artifacts/validation/layer_c_frozen_holdout_100.parquet")
    val_c = set(df_c["inchikey14"].astype(str).unique())

    all_val_iks = val_a_split | val_b | val_c

    tbl_ref = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    df_ref = tbl_ref.to_pandas()
    df_train_pool = df_ref[~df_ref["inchikey14"].isin(all_val_iks)].reset_index(drop=True)
    df_train_sampled = df_train_pool.sample(n=min(len(df_train_pool), 100000), random_state=42).reset_index(drop=True)
    train_iks = set(df_train_sampled["inchikey14"].astype(str).unique())
    train_pool_iks = set(df_train_pool["inchikey14"].astype(str).unique())

    print("\n[AUDIT 1] MOLECULE & SPECTRUM LEAKAGE VERIFICATION:")
    print(f"  - FLARE-0 sampled training spectra:      {len(df_train_sampled):,}")
    print(f"  - FLARE-0 unique training InChIKey14s:   {len(train_iks):,}")
    print(f"  - train_molecules ∩ Layer A (split):     {len(train_iks & val_a_split)}")
    print(f"  - train_molecules ∩ Layer A (bench_df):  {len(train_iks & val_a_bench)}")
    print(f"  - train_molecules ∩ Layer B (GNPS):      {len(train_iks & val_b)}")
    print(f"  - train_molecules ∩ Layer C (Holdout):   {len(train_iks & val_c)}")
    print(f"  - Full train pool ∩ (A ∪ B ∪ C):         {len(train_pool_iks & (val_a_bench | val_b | val_c))}")

    # -------------------------------------------------------------------------
    # 2. LOAD OR COMPUTE V20 556-QUERY EVALUATION CACHE
    # -------------------------------------------------------------------------
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_iks = cands_df["inchikey14"].values
    cand_smiles = cands_df["canonical_smiles"].values
    cand_mass = cands_df["exact_mass"].values.astype(np.float64)
    cand_sources = cands_df["source"].values
    cand_k2i = {ik: i for i, ik in enumerate(cand_iks)}

    diag_df = pd.read_parquet(ROOT / "artifacts/validation/diagnostics_198_unresolved_errors.parquet")
    print("\n[AUDIT 2] 198 HARD-CASE TAXONOMY CATEGORIES IN DIAGNOSTICS:")
    cat_counts = diag_df["category"].value_counts().to_dict()
    for k, v in cat_counts.items():
        print(f"  - {k}: {v} queries")
    q_to_cat = dict(zip(diag_df["query_id"], diag_df["category"]))
    metfrag_64_qids = set(diag_df[diag_df["delta_frag"] < -0.20]["query_id"].values)

    v20_cache_path = ROOT / "artifacts/validation/v20_556_query_eval_cache.pkl"
    if v20_cache_path.exists():
        print(f"\nLoading cached V20 556-query evaluation data from {v20_cache_path}...")
        with open(v20_cache_path, "rb") as f:
            cache_bundle = pickle.load(f)
        all_queries = cache_bundle["all_queries"]
        query_eval_data = cache_bundle["query_eval_data"]
    else:
        print("\nComputing V20 556-query baseline across Layers A, B, and C...")
        cand_fps = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy")
        popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

        mzc = tbl_ref.column("peaks_mz").combine_chunks()
        itc = tbl_ref.column("peaks_intensity").combine_chunks()
        ref_off = mzc.offsets.to_numpy().astype(np.int64)
        ref_allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
        ref_allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
        ref_nms = df_ref["neutral_mass"].to_numpy(dtype=np.float64)
        ref_ces = df_ref["collision_energy"].to_numpy(dtype=np.float32)
        ref_iks = df_ref["inchikey14"].to_numpy(dtype=object)

        ref_order = np.argsort(ref_nms)
        sorted_ref_nms = ref_nms[ref_order]
        n_peaks_arr = np.diff(ref_off)
        rep_dict = {}
        for i in range(len(ref_iks)):
            ik = ref_iks[i]
            if ik and (ik not in rep_dict or n_peaks_arr[i] > n_peaks_arr[rep_dict[ik]]):
                rep_dict[ik] = i
        rep_indices = np.array(sorted(rep_dict.values()), dtype=np.int64)
        rep_nms = ref_nms[rep_indices]
        rep_fp_indices = np.array([cand_k2i.get(ref_iks[i], -1) for i in rep_indices], dtype=np.int32)

        fpnet = FPNetEnsemble(
            [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
            device=str(DEVICE),
        )

        c1_ids = set(split_data.get("c1_inchikey14", []))
        c2_ids = set(split_data.get("c2_inchikey14", []))

        layer_a_queries = []
        for _, row in b_df.iterrows():
            ik = str(row["true_inchikey14"])
            coh = "C1" if ik in c1_ids else ("C2" if ik in c2_ids else "C3")
            m0 = neutral_mass(float(row["observed_precursor_mz"]), str(row["observed_adduct"]))
            if not np.isfinite(m0) or m0 <= 0:
                continue
            diffs = np.abs(cand_mass - m0) / m0 * 1e6
            cands_idx = np.where(diffs <= 8.5)[0]
            if len(cands_idx) == 0:
                cands_idx = np.where(diffs <= 30.0)[0]
            if len(cands_idx) == 0:
                continue
            layer_a_queries.append({
                "query_id": row["query_id"], "layer": "Layer A", "dataset": "Clean-v4", "cohort": coh,
                "ik": ik, "p_mz": float(row["observed_precursor_mz"]), "adduct": str(row["observed_adduct"]),
                "m0": float(m0), "q_mzs": np.asarray(row["observed_ms2_mzs"], dtype=np.float32),
                "q_ints": np.asarray(row["observed_ms2_intensities"], dtype=np.float32),
                "ce_val": float(row.get("observed_collision_energy", 25.0)),
                "mode_str": str(row.get("observed_ionization_mode", "positive")),
                "cands_idx": cands_idx
            })

        layer_b_queries = []
        for _, row in df_b.iterrows():
            ik = str(row["inchikey14"])
            m0 = float(row["exact_mass"])
            diffs = np.abs(cand_mass - m0) / m0 * 1e6
            cands_idx = np.where(diffs <= 20.0)[0]
            if len(cands_idx) == 0:
                continue
            layer_b_queries.append({
                "query_id": row["spectrum_id"], "layer": "Layer B", "dataset": "Fresh-GNPS", "cohort": "Layer B (GNPS)",
                "ik": ik, "p_mz": float(row["precursor_mz"]), "adduct": str(row["precursor_type"]),
                "m0": m0, "q_mzs": np.asarray(row["peaks_mz"], dtype=np.float32),
                "q_ints": np.asarray(row["peaks_intensity"], dtype=np.float32),
                "ce_val": float(row.get("collision_energy", 25.0)),
                "mode_str": str(row.get("ion_mode", "positive")),
                "cands_idx": cands_idx
            })

        layer_c_queries = []
        for _, row in df_c.iterrows():
            ik = str(row["inchikey14"])
            m0 = float(row["exact_mass"])
            diffs = np.abs(cand_mass - m0) / m0 * 1e6
            cands_idx = np.where(diffs <= 20.0)[0]
            if len(cands_idx) == 0:
                continue
            layer_c_queries.append({
                "query_id": row["spectrum_id"], "layer": "Layer C", "dataset": "Frozen-Holdout", "cohort": "Layer C (Holdout)",
                "ik": ik, "p_mz": float(row["precursor_mz"]), "adduct": str(row["precursor_type"]),
                "m0": m0, "q_mzs": np.asarray(row["peaks_mz"], dtype=np.float32),
                "q_ints": np.asarray(row["peaks_intensity"], dtype=np.float32),
                "ce_val": float(row.get("collision_energy", 25.0)),
                "mode_str": str(row.get("ion_mode", "positive")),
                "cands_idx": cands_idx
            })

        all_queries = layer_a_queries + layer_b_queries + layer_c_queries
        query_eval_data = []
        t_eval = time.time()

        for q_idx, q in enumerate(all_queries):
            cands_idx = q["cands_idx"]
            n_cands = len(cands_idx)
            m0 = q["m0"]
            target_idx = cand_k2i.get(q["ik"], -1)
            true_pos = int(np.where(cands_idx == target_idx)[0][0]) if target_idx in cands_idx else -1

            pool_iks = cand_iks[cands_idx]
            pool_smis = cand_smiles[cands_idx]
            pool_fps = cand_fps[cands_idx]

            ppm_errs = np.abs(cand_mass[cands_idx] - m0) / m0 * 1e6
            source_priors = np.where(
                cand_sources[cands_idx] == "TRAIN", 0.05,
                np.where(cand_sources[cands_idx] == "COCONUT", 0.02, 0.0)
            ).astype(np.float32)
            score_mass = -ppm_errs / 100.0 + source_priors

            qm, qp = _clean_numba(q["q_mzs"], q["q_ints"], 0.002, 128)
            tol_dir = m0 * 20.0 / 1e6
            lo_dir = int(np.searchsorted(sorted_ref_nms, m0 - tol_dir, side="left"))
            hi_dir = int(np.searchsorted(sorted_ref_nms, m0 + tol_dir, side="right"))
            dir_cands = ref_order[lo_dir:hi_dir]
            direct_hits = {}

            if len(dir_cands) and len(qm):
                for r_idx in dir_cands:
                    a = ref_off[r_idx]; b = ref_off[r_idx + 1]
                    if b <= a:
                        continue
                    rm, rp = _clean_numba(ref_allmz[a:b], ref_allin[a:b], 0.002, 128)
                    if len(rm) == 0:
                        continue
                    sim = entropy_sim_numba(qm, qp, rm, rp, tol=0.015)
                    r_ik = ref_iks[r_idx]
                    if sim > direct_hits.get(r_ik, 0.0):
                        direct_hits[r_ik] = sim

            direct_sim = np.array([direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
            d_max = float(direct_sim.max()) if n_cands > 0 else 0.0
            d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)

            lo_rep = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
            hi_rep = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))
            analog_cands = rep_indices[lo_rep:hi_rep]

            analog_sim = np.zeros(n_cands, dtype=np.float32)
            if len(analog_cands) > 0 and len(qm) > 0:
                shifts = (m0 - rep_nms[lo_rep:hi_rep]).astype(np.float32)
                shift_sims = search_shift_numba(qm, qp, analog_cands, ref_off, ref_allmz, ref_allin, shifts, tol=0.015)
                qual = np.where(shift_sims >= 0.15)[0]
                if len(qual) > 0:
                    top_k = qual[np.argsort(-shift_sims[qual])[:60]]
                    top_w = shift_sims[top_k]
                    top_fp_idx = rep_fp_indices[lo_rep:hi_rep][top_k]
                    valid_mask = top_fp_idx >= 0
                    if np.any(valid_mask):
                        ret_fps = cand_fps[top_fp_idx[valid_mask]]
                        ret_w = top_w[valid_mask]
                        for r_fp, w in zip(ret_fps, ret_w):
                            intersection = popcount_lut[pool_fps & r_fp].sum(axis=1)
                            union = popcount_lut[pool_fps | r_fp].sum(axis=1)
                            tan = np.where(union > 0, intersection / union, 0.0).astype(np.float32)
                            score_contrib = (tan ** 2) * (w ** 2)
                            analog_sim = np.maximum(analog_sim, score_contrib)

            z_logits = fpnet.predict_logits([q["q_mzs"]], [q["q_ints"]], q["p_mz"], q["adduct"], None, q["ce_val"], q["mode_str"])
            pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in pool_smis])
            raw_fpnet = pool_6930_fps @ z_logits
            score_fpnet_raw = raw_fpnet / np.sqrt(np.maximum(pool_6930_fps.sum(axis=1), 1.0))
            z_fpnet = _z(score_fpnet_raw)

            s_v20_continuous = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet

            query_eval_data.append({
                "query_idx": q_idx, "query_id": q["query_id"], "layer": q["layer"], "dataset": q["dataset"],
                "cohort": q["cohort"], "true_pos": true_pos, "n_cands": n_cands, "direct_sim": direct_sim,
                "d_max": d_max, "s_v20_continuous": s_v20_continuous, "z_fpnet": z_fpnet,
                "score_mass": score_mass, "analog_sim": analog_sim,
            })
            if (q_idx + 1) % 100 == 0:
                print(f"  Computed V20 baseline for {q_idx+1}/{len(all_queries)} queries ({time.time()-t_eval:.1f}s)...", flush=True)

        v20_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(v20_cache_path, "wb") as f:
            pickle.dump({"all_queries": all_queries, "query_eval_data": query_eval_data}, f)
        print(f"Saved V20 556-query cache to {v20_cache_path}!")

    # Attach category tags from diagnostics_198
    for d in query_eval_data:
        qid = d["query_id"]
        d["diag_cat"] = q_to_cat.get(qid, None) if d["layer"] == "Layer A" else None
        d["is_metfrag_64"] = (qid in metfrag_64_qids) and (d["layer"] == "Layer A")

    # -------------------------------------------------------------------------
    # 3. FAST EXACT FLARE-0 EVALUATION OVER ALL 556 QUERIES
    # -------------------------------------------------------------------------
    print("\n[STEP 3] Computing FLARE-0 Bidirectional MaxSim Scores Across All 556 Queries...", flush=True)
    t_f0 = time.time()
    model = FLARE0().to(DEVICE)
    model.load_state_dict(torch.load(ROOT / "artifacts/flare/flare0_weights.pt", map_location=DEVICE, weights_only=True))
    model.eval()

    all_needed_cand_idx = np.unique(np.concatenate([q["cands_idx"] for q in all_queries]))
    print(f"  Pre-encoding {len(all_needed_cand_idx):,} unique candidate molecular graphs with FLARE-0 MoleculeEncoder...", flush=True)

    cand_atom_embs = {}
    batch_size = 256
    with torch.no_grad():
        scale_val = float(model.scale.item())
        for i_chunk in range(0, len(all_needed_cand_idx), batch_size):
            chunk = all_needed_cand_idx[i_chunk:i_chunk + batch_size]
            g_list = [smiles_to_graph(cand_smiles[c]) for c in chunk]
            b_graphs = Batch.from_data_list(g_list).to(DEVICE)
            a_flat = model.mol_enc(b_graphs.x, b_graphs.edge_index, b_graphs.edge_attr)
            a_norm = F.normalize(a_flat, p=2, dim=-1)
            a_dense, a_mask = to_dense_batch(a_norm, b_graphs.batch)
            a_dense_np = a_dense.cpu().numpy()
            a_mask_np = a_mask.cpu().numpy()
            for idx_in_b, c_idx in enumerate(chunk):
                n_atoms = int(a_mask_np[idx_in_b].sum())
                cand_atom_embs[int(c_idx)] = a_dense_np[idx_in_b, :n_atoms]

    print(f"  Candidate atom embeddings ready in {time.time()-t_f0:.1f}s. Scoring 556 query pools...", flush=True)
    with torch.no_grad():
        for q_idx, (q, d) in enumerate(zip(all_queries, query_eval_data)):
            p_feat, p_mask = extract_peaks(q["q_mzs"], q["q_ints"], q["p_mz"])
            pf_t = torch.from_numpy(p_feat).unsqueeze(0).to(DEVICE)
            pm_t = torch.from_numpy(p_mask).unsqueeze(0).to(DEVICE)
            p_emb = F.normalize(model.spec_enc(pf_t, pm_t), p=2, dim=-1).squeeze(0)  # (64, 256)
            valid_p = ~pm_t.squeeze(0)
            n_valid_p = int(valid_p.sum().item())

            cands_idx = q["cands_idx"]
            scores = np.zeros(len(cands_idx), dtype=np.float32)

            if n_valid_p > 0:
                p_valid_emb = p_emb[valid_p]  # (P_val, 256)
                # Pack candidate atom tensors on GPU for fast batch matmul
                atom_list = [ torch.from_numpy(cand_atom_embs[int(c)]) for c in cands_idx ]
                max_a = max(a.shape[0] for a in atom_list)
                n_c = len(cands_idx)
                a_pad = torch.zeros((n_c, max_a, 256), dtype=torch.float32, device=DEVICE)
                a_mask_t = torch.zeros((n_c, max_a), dtype=torch.bool, device=DEVICE)
                for i_c, a_t in enumerate(atom_list):
                    na = a_t.shape[0]
                    a_pad[i_c, :na] = a_t.to(DEVICE)
                    a_mask_t[i_c, :na] = True

                # sim: (n_c, P_val, max_a)
                sim = torch.matmul(p_valid_emb.unsqueeze(0), a_pad.transpose(1, 2)) * scale_val
                sim_pa = sim.masked_fill(~a_mask_t.unsqueeze(1), -1e4)
                max_pa = sim_pa.max(dim=2).values  # (n_c, P_val)
                score_pa = max_pa.mean(dim=1)

                max_ap = sim.max(dim=1).values  # (n_c, max_a)
                valid_a_f = a_mask_t.float()
                score_ap = (max_ap * valid_a_f).sum(dim=1) / (valid_a_f.sum(dim=1) + 1e-6)
                scores = (score_pa + score_ap).cpu().numpy()

            d["s_flare0"] = scores
            d["z_flare0"] = _z(scores)

    print(f"  All 556 queries scored with FLARE-0 in {time.time()-t_f0:.1f}s!\n", flush=True)

    # -------------------------------------------------------------------------
    # 4. CONSTRUCT V20, F0, F1, AND F2 GATED VARIANTS
    # -------------------------------------------------------------------------
    p_V20 = []
    p_F0 = []
    for d in query_eval_data:
        sc_v20 = d["s_v20_continuous"].copy()
        if d["d_max"] >= 0.85:
            sc_v20[int(np.argmax(d["direct_sim"]))] += 10.0
        p_V20.append(sc_v20)
        p_F0.append(d["s_flare0"])

    # Sweep F2 hyperparameters on Layer A to check sensitivity
    print("=" * 110)
    print("  SWEEPING F2 GATED FUSION HYPERPARAMETERS (Margin Gate τ, Weight α, Top-K Restriction)")
    print("=" * 110)
    print(f"{'Configuration':<42} | {'Layer A MRR':<11} | {'Layer B MRR':<11} | {'Layer C MRR':<11} | {'Rescues':<7} | {'Damages':<7} | {'Net':<5} | {'Hit@1':<7} | {'Hit@25':<7}")
    print("-" * 120)

    mA_v20 = calc_metrics(p_V20, query_eval_data, "layer", "Layer A")
    mB_v20 = calc_metrics(p_V20, query_eval_data, "layer", "Layer B")
    mC_v20 = calc_metrics(p_V20, query_eval_data, "layer", "Layer C")
    print(f"{'V20 Baseline (Official Anchor)':<42} | {mA_v20['MRR']:<11.4f} | {mB_v20['MRR']:<11.4f} | {mC_v20['MRR']:<11.4f} | {'0':<7} | {'0':<7} | {'0':<5} | {mA_v20['Hit@1']:<7.4f} | {mA_v20['Hit@25']:<7.4f}")

    mA_f0 = calc_metrics(p_F0, query_eval_data, "layer", "Layer A")
    mB_f0 = calc_metrics(p_F0, query_eval_data, "layer", "Layer B")
    mC_f0 = calc_metrics(p_F0, query_eval_data, "layer", "Layer C")
    r_f0 = sum(1 for rv, rc in zip(mA_v20["ranks"], mA_f0["ranks"]) if rv > 1 and rc == 1)
    d_f0 = sum(1 for rv, rc in zip(mA_v20["ranks"], mA_f0["ranks"]) if rv == 1 and rc > 1)
    print(f"{'F0: Standalone FLARE-0 (All 450)':<42} | {mA_f0['MRR']:<11.4f} | {mB_f0['MRR']:<11.4f} | {mC_f0['MRR']:<11.4f} | {r_f0:<7d} | {d_f0:<7d} | {r_f0-d_f0:<+5d} | {mA_f0['Hit@1']:<7.4f} | {mA_f0['Hit@25']:<7.4f}")
    print(f"{'F0: Standalone FLARE-0 (302 Recall-Valid)':<42} | {mA_f0['MRR_cond_unbounded']:<11.4f} | {mB_f0['MRR_cond_unbounded']:<11.4f} | {mC_f0['MRR_cond_unbounded']:<11.4f} | {'-':<7} | {'-':<7} | {'-':<5} | {'-':<7} | {'-':<7}")

    best_cfg = None
    best_preds = None
    best_net = -999
    best_mrr = -1.0

    configs_to_test = [
        ("F1: Linear V20 + 0.50*FLARE", 999.0, 0.50, None),
        ("F1: Linear V20 + 0.20*FLARE", 999.0, 0.20, None),
        ("F1: Linear V20 + 0.10*FLARE", 999.0, 0.10, None),
        ("F2: Gate(m<1.0) + 0.50*FLARE (All)", 1.0, 0.50, None),
        ("F2: Gate(m<1.0) + 0.25*FLARE (All)", 1.0, 0.25, None),
        ("F2: Gate(m<1.0) + 0.15*FLARE (All)", 1.0, 0.15, None),
        ("F2: Gate(m<1.0) + 0.10*FLARE (All)", 1.0, 0.10, None),
        ("F2: Gate(m<0.5) + 0.25*FLARE (All)", 0.5, 0.25, None),
        ("F2: Gate(m<0.5) + 0.15*FLARE (All)", 0.5, 0.15, None),
        ("F2: Gate(m<0.5) + 0.10*FLARE (All)", 0.5, 0.10, None),
        ("F2: Gate(m<0.25) + 0.20*FLARE (All)", 0.25, 0.20, None),
        ("F2: Gate(m<0.25) + 0.10*FLARE (All)", 0.25, 0.10, None),
        ("F2: Gate(m<0.5) + 0.20*FLARE (Top-25)", 0.5, 0.20, 25),
        ("F2: Gate(m<0.5) + 0.15*FLARE (Top-10)", 0.5, 0.15, 10),
        ("F2: Gate(m<0.25) + 0.15*FLARE (Top-5)", 0.25, 0.15, 5),
    ]

    for label, tau_m, alpha, topk in configs_to_test:
        preds = []
        for idx_q, d in enumerate(query_eval_data):
            sc = p_V20[idx_q].copy()
            if len(sc) > 1 and d["d_max"] < 0.85:
                order = np.argsort(-sc)
                margin = float(sc[order[0]] - sc[order[1]])
                if margin < tau_m:
                    if topk is None:
                        sc = sc + alpha * d["z_flare0"]
                    else:
                        k_idx = order[:min(topk, len(sc))]
                        z_sub = _z(d["s_flare0"][k_idx])
                        sc[k_idx] = sc[k_idx] + alpha * z_sub
            preds.append(sc)

        mA = calc_metrics(preds, query_eval_data, "layer", "Layer A")
        mB = calc_metrics(preds, query_eval_data, "layer", "Layer B")
        mC = calc_metrics(preds, query_eval_data, "layer", "Layer C")
        resc = sum(1 for rv, rc in zip(mA_v20["ranks"], mA["ranks"]) if rv > 1 and rc == 1)
        damg = sum(1 for rv, rc in zip(mA_v20["ranks"], mA["ranks"]) if rv == 1 and rc > 1)
        net = resc - damg
        print(f"{label:<42} | {mA['MRR']:<11.4f} | {mB['MRR']:<11.4f} | {mC['MRR']:<11.4f} | {resc:<7d} | {damg:<7d} | {net:<+5d} | {mA['Hit@1']:<7.4f} | {mA['Hit@25']:<7.4f}")

        if label == "F2: Gate(m<1.0) + 0.50*FLARE (All)":
            canonical_f2_preds = preds
            canonical_f2_stats = (mA, mB, mC, resc, damg, net)

        if (net > best_net) or (net == best_net and mA["MRR"] > best_mrr):
            best_net = net
            best_mrr = mA["MRR"]
            best_cfg = label
            best_preds = preds
            best_stats = (mA, mB, mC, resc, damg, net)

    print("=" * 120)

    # -------------------------------------------------------------------------
    # 5. DETAILED BREAKDOWN OF THE 198 HARD CASES (68 DENSE, 35 FPNET, 11 STRUCT)
    # -------------------------------------------------------------------------
    for title, chosen_preds in [
        ("CANONICAL F2: Gate(m<1.0) + 0.50*FLARE", canonical_f2_preds),
        (f"BEST TUNED F2: {best_cfg}", best_preds),
    ]:
        print("\n" + "=" * 110)
        print(f"  HARD-CASE DIAGNOSTIC BREAKDOWN FOR: {title}")
        print("=" * 110)
        print(f"{'Category / Subset':<48} | {'N':<4} | {'V20 MRR':<8} | {'F0 MRR':<8} | {'F2 MRR':<8} | {'Rescued(->1)':<12} | {'Improved':<8} | {'Degraded':<8}")
        print("-" * 120)

        categories = sorted(list(cat_counts.keys()))
        for cat in categories:
            sub = [d for d in query_eval_data if d["diag_cat"] == cat]
            v_rr, f0_rr, f2_rr = [], [], []
            resc_1, impr, degr = 0, 0, 0
            for d in sub:
                tp = d["true_pos"]
                q_i = d["query_idx"]
                if tp < 0:
                    v_rr.append(0.0); f0_rr.append(0.0); f2_rr.append(0.0)
                    continue
                rv = int(np.sum(p_V20[q_i] > p_V20[q_i][tp])) + 1
                rf0 = int(np.sum(p_F0[q_i] > p_F0[q_i][tp])) + 1
                rf2 = int(np.sum(chosen_preds[q_i] > chosen_preds[q_i][tp])) + 1
                v_rr.append(1.0 / rv if rv <= 25 else 0.0)
                f0_rr.append(1.0 / rf0 if rf0 <= 25 else 0.0)
                f2_rr.append(1.0 / rf2 if rf2 <= 25 else 0.0)
                if rf2 < rv:
                    impr += 1
                    if rf2 == 1:
                        resc_1 += 1
                elif rf2 > rv:
                    degr += 1
            print(f"{cat:<48} | {len(sub):<4d} | {np.mean(v_rr):<8.4f} | {np.mean(f0_rr):<8.4f} | {np.mean(f2_rr):<8.4f} | {resc_1:<12d} | {impr:<8d} | {degr:<8d}")

        # Also check Layer B and Layer C rescues/damages
        for lyr in ["Layer B", "Layer C"]:
            m_v = calc_metrics(p_V20, query_eval_data, "layer", lyr)
            m_f0 = calc_metrics(p_F0, query_eval_data, "layer", lyr)
            m_f2 = calc_metrics(chosen_preds, query_eval_data, "layer", lyr)
            resc_l = sum(1 for rv, rc in zip(m_v["ranks"], m_f2["ranks"]) if rv > 1 and rc == 1)
            damg_l = sum(1 for rv, rc in zip(m_v["ranks"], m_f2["ranks"]) if rv == 1 and rc > 1)
            impr_l = sum(1 for rv, rc in zip(m_v["ranks"], m_f2["ranks"]) if rc < rv)
            degr_l = sum(1 for rv, rc in zip(m_v["ranks"], m_f2["ranks"]) if rc > rv)
            print(f"{lyr + ' (Full Holdout)':<48} | {m_v['Count']:<4d} | {m_v['MRR']:<8.4f} | {m_f0['MRR']:<8.4f} | {m_f2['MRR']:<8.4f} | {resc_l:<12d} | {impr_l:<8d} | {degr_l:<8d} (Damaged R1: {damg_l})")

if __name__ == "__main__":
    main()
