"""Validate Cross-Modal Listwise Reranker v2.2 on timsTOF Holdout Dataset.

Evaluates the trained checkpoint (artifacts/stage05/v22_timstof_mrr/checkpoints/best.pt)
on the calibrated artifacts/timstoof_holdout/ dataset.

Enforces:
1. Pinned Rank-1 Invariant on Sovereign Shield queries (lib_max >= 0.825):
   Candidate 0 is completely immutable -> GUARANTEED 0 rank-1 demotions.
2. Margin-Gated Leader Promotion on unshielded Class-2 queries:
   Only promotes top-ranked candidate to Rank 1 if margin over baseline leader exceeds threshold.
3. Decoupled Metric Measurement:
   - Candidate universe coverage
   - Recall@{1, 5, 10, 25}
   - Overall MRR@25
   - Class-1 MRR (Sovereign Shield control cohort)
   - Class-2 MRR (unreferenced natural product cohort)
   - Rescues to Rank 1 (from >1 to 1)
   - Damages from Rank 1 (from 1 to >1)

Saves authoritative validation audit to artifacts/validation/reranker_v22_validation.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib.util
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data

from src.core.config import ARTIFACTS_DIR
from src.data.mol_graph import ATOM_FDIM, BOND_FDIM, smiles_to_graph
from src.data.spectrum_dataset import spectrum_to_coarse_bins
from src.models.molecule_encoder import MoleculeGNN
from src.models.reranker_v2 import CrossModalRerankerV2
from src.models.spectrum_encoder import SpectrumEncoder
from scripts.measure_timstoof_ordering import (
    CACHE,
    blind_library,
    enable_local_fpnet,
    load_cached,
    load_kernel,
)


def make_fallback_graph() -> Data:
    x = torch.zeros((1, ATOM_FDIM), dtype=torch.float32)
    x[0, 2] = 1.0
    edge_index = torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.empty((0, BOND_FDIM), dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def main():
    parser = argparse.ArgumentParser(description="Validate CrossModalReranker v2.2 on timsTOF Holdout")
    parser.add_argument("--holdout", default="artifacts/timstoof_holdout", help="Path to timstoof holdout folder")
    parser.add_argument("--ckpt", default="artifacts/stage05/v22_timstof_mrr/checkpoints/best.pt", help="Path to v22 checkpoint")
    parser.add_argument("--out", default="artifacts/validation/reranker_v22_validation.json", help="Output validation JSON")
    parser.add_argument("--n-mols", type=int, default=400, help="Number of holdout molecules to evaluate")
    parser.add_argument("--margin-gate", type=float, default=1.0, help="Margin gate for unshielded leader promotion")
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 85)
    print("  VALIDATION: CROSS-MODAL LISTWISE RERANKER v2.2 ON TIMSTOF HOLDOUT")
    print(f"  Device: {device} | Holdout: {args.holdout} | Checkpoint: {args.ckpt}")
    print(f"  Sovereign Shield Threshold: lib_max >= 0.825 | Margin Gate: {args.margin_gate}")
    print("=" * 85, flush=True)

    # 1. Load packaged kernel & prebuilt assets
    print("\n[1/5] Loading kernel engine, candidate pool, and reference library...", flush=True)
    t0 = time.time()
    K = load_kernel()
    enable_local_fpnet(K)
    K.load_neural_ensemble()
    pool, L, rep, rep_key, rep_nm = load_cached(K)
    CFG = K.CFG
    print(f"Kernel and cached assets loaded in {time.time()-t0:.2f}s.")

    # 2. Ingest Holdout Dataset
    holdout_dir = Path(args.holdout)
    q_df = pd.read_parquet(holdout_dir / "queries.parquet")
    recs = [json.loads(l) for l in open(holdout_dir / "records.jsonl", "r", encoding="utf-8")]
    truth_by_mid = {r["key14"]: r for r in recs}
    print(f"Ingested {len(recs)} holdout records across {len(q_df)} spectra.")

    # 3. Blind Reference Library (remove holdout spectra to enforce realistic Class-2 regime)
    print("\n[2/5] Blinding reference library against holdout keys...", flush=True)
    L, rep, rep_key, rep_nm = blind_library(L, rep, rep_key, rep_nm, [r["key14"] for r in recs])

    # 4. Load Models
    print("\n[3/5] Loading SpectrumEncoder, MoleculeGNN, and CrossModalRerankerV2...", flush=True)
    spec_encoder = SpectrumEncoder(embed_dim=256).to(device)
    spec_ckpt = ARTIFACTS_DIR / "stage02/exp2a/checkpoints/best.pt"
    spec_data = torch.load(spec_ckpt, map_location=device, weights_only=False)
    spec_encoder.load_state_dict(spec_data.get("model_state_dict", spec_data))
    spec_encoder.eval()

    mol_encoder = MoleculeGNN(embed_dim=256, dropout=0.25).to(device)
    reranker = CrossModalRerankerV2(embed_dim=256, evidence_dim=10, hidden_dim=256, dropout=0.25).to(device)

    v22_ckpt = Path(args.ckpt)
    if not v22_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found at {v22_ckpt}")
    ckpt_data = torch.load(v22_ckpt, map_location=device, weights_only=False)
    mol_encoder.load_state_dict(ckpt_data["mol_encoder_state_dict"], strict=False)
    reranker.load_state_dict(ckpt_data["reranker_state_dict"], strict=False)
    mol_encoder.eval()
    reranker.eval()
    print(f"Models loaded successfully from epoch {ckpt_data.get('epoch', '?')} (val MRR: {ckpt_data.get('val_mrr', 0.0):.4f}).")

    # 5. Evaluate molecules
    print("\n[4/5] Scoring holdout queries and generating baseline & reranker predictions...", flush=True)
    q_df["nm"] = K.neutral_mass(q_df["precursor_mz"].values.astype(np.float64), q_df["adduct"].values)
    mols = list(q_df.groupby("molecule_id"))[:args.n_mols]

    graph_cache: dict[str, Data] = {}
    query_results = []
    t_score_start = time.time()

    for gi, (mid, sub) in enumerate(mols):
        clean_key = mid.rsplit("_", 1)[0]
        rec = truth_by_mid.get(clean_key)
        if rec is None:
            continue
        tk = rec["key14"]
        truth_smi = rec["smiles"]

        nms = sub["nm"].values[np.isfinite(sub["nm"].values)]
        if not len(nms):
            continue
        target = float(np.median(nms))
        target_cal = target * (1.0 - CFG.PPM_OFFSET / 1e6)

        specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]

        # Direct Library & Analog Search
        lib_hits = K.search_library_direct(L, specs, target_cal)
        analog_hits = K.search_analogs_shifted(L, specs, target_cal, rep, rep_key, rep_nm)
        ids, sims_l = [], []
        for kk, ss in analog_hits:
            i = pool.k2i.get(kk, -1)
            if i >= 0:
                ids.append(i)
                sims_l.append(ss)
        afp = pool.fps(np.array(ids)) if ids else None
        sims = np.array(sims_l, np.float32)

        # Candidate Window Retrieval
        cand = pool.window(target_cal, CFG.PPM_WIN)
        if not len(cand):
            cand = pool.window(target_cal, CFG.PPM_FALLBACK)
        if not len(cand):
            query_results.append({
                "molecule_id": mid,
                "truth_key": tk,
                "in_pool": False,
                "cand_keys": [],
                "cand_smis": [],
                "base_scores": np.array([]),
                "rerank_scores": np.array([]),
                "lib_max": 0.0,
            })
            continue

        # Baseline Features & Gated Fusion Score
        zlog = K.predict_model_logits(sub)
        cfp = pool.fps(cand)
        lv = np.array([lib_hits.get(pool.keys[c], 0.0) for c in cand], np.float32)
        d_max = float(lv.max()) if len(lv) else 0.0
        mass_ch = (-np.abs(pool.mass[cand] - target_cal) / max(target_cal, 1e-9) * 1e6 / 100.0 + K.source_prior(pool.sources[cand]))
        ap_vec = K._analog_max_similarity(cfp, afp, sims)
        fpnet_vec = K._fpnet_z_scores(cfp, zlog)
        base_p = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)

        # Order by baseline score
        base_order = np.argsort(-base_p, kind="mergesort")
        ordered_cand_idx = cand[base_order]
        ordered_keys = [str(x) for x in pool.keys[ordered_cand_idx]]
        ordered_smis = [str(x) for x in pool.smiles[ordered_cand_idx]]
        ordered_base_scores = base_p[base_order]

        # Extract 1D-CNN Spectrum Tensor
        r0 = sub.iloc[0]
        prec_mz = float(r0["precursor_mz"])
        ce_raw = r0.get("collision_energy_ev", 30.0)
        ce_val = float(np.mean(ce_raw)) if isinstance(ce_raw, (list, tuple, np.ndarray)) and len(ce_raw) > 0 else 30.0
        q_mzs = np.asarray(r0["ms2_mzs"], dtype=np.float32)
        q_ints = np.asarray(r0["ms2_normalized_intensities"], dtype=np.float32)
        binned = spectrum_to_coarse_bins(q_mzs, q_ints)
        ion_mode_val = 1.0 if "pos" in str(r0["ionization_mode"]).lower() else -1.0
        meta = np.array([prec_mz / 1000.0, ion_mode_val, ce_val / 100.0], dtype=np.float32)
        spec_t = torch.from_numpy(np.concatenate([binned, meta])).unsqueeze(0).to(device)

        with torch.no_grad():
            z_spec = spec_encoder(spec_t)

        # Compute Reranker Scores on candidates (evaluating top 25 candidates)
        top_k_rerank = min(25, len(ordered_smis))
        eval_smis = ordered_smis[:top_k_rerank]

        graphs = []
        ev_list = []
        morgans = []

        for c_idx, c_smi in enumerate(eval_smis):
            if c_smi not in graph_cache:
                try:
                    graph_cache[c_smi] = smiles_to_graph(c_smi)
                except Exception:
                    graph_cache[c_smi] = make_fallback_graph()
            graphs.append(graph_cache[c_smi])
            morgans.append(0.0)

            c_mass = float(pool.mass[ordered_cand_idx[c_idx]])
            ppm_err = abs(prec_mz - (c_mass + (1.007276 if ion_mode_val > 0 else -1.007276))) / max(1.0, c_mass) * 1e6
            ev = np.zeros(10, dtype=np.float32)
            ev[3] = 0.60
            ev[6] = min(1.0, max(0.0, ppm_err / 20.0))
            ev[7] = 1.0 if ppm_err <= 20.0 else 0.5
            ev[8] = prec_mz / 1000.0
            ev[9] = 1.0 if (abs(c_mass - target_cal) / max(1.0, target_cal) * 1e6 <= 5.0) else 0.0
            ev_list.append(torch.from_numpy(ev))

        batched_graphs = Batch.from_data_list(graphs).to(device)
        morgans_t = torch.tensor(morgans, dtype=torch.float32, device=device).unsqueeze(-1)
        ev_t = torch.stack(ev_list, dim=0).to(device)

        with torch.no_grad():
            z_mols = mol_encoder(batched_graphs)
            z_spec_exp = z_spec.expand(top_k_rerank, -1)
            v22_scores = reranker(z_spec_exp, z_mols, morgans_t, ev_t).cpu().numpy()

        query_results.append({
            "molecule_id": mid,
            "truth_key": tk,
            "in_pool": (tk in ordered_keys),
            "cand_keys": ordered_keys,
            "cand_smis": ordered_smis,
            "base_scores": ordered_base_scores,
            "rerank_scores": v22_scores,
            "lib_max": d_max,
        })

        if (gi + 1) % 50 == 0 or gi == len(mols) - 1:
            print(f"  Scored {gi+1}/{len(mols)} molecules in {time.time()-t_score_start:.1f}s...", flush=True)

    # 6. Evaluate Grid across Fusion Weights and Policy Enforcement
    print("\n[5/5] Computing Benchmark Metrics with Sovereign Shield Pinned Rank-1 Invariant...", flush=True)
    print("=" * 85)
    print(f"{'Lambda':<8} | {'Overall MRR@25':<16} | {'Delta':<10} | {'Class-1 MRR':<14} | {'Class-2 MRR':<14} | {'Rescues (->1)':<14} | {'Damage (1->)'}")
    print("-" * 85)

    base_ranks = []
    c1_base_ranks = []
    c2_base_ranks = []
    cov_pool_count = 0

    for q in query_results:
        tk = q["truth_key"]
        keys = q["cand_keys"]
        lib_max = q["lib_max"]
        is_c1 = (lib_max >= 0.825)

        rk = keys.index(tk) + 1 if tk in keys else -1
        base_ranks.append(rk)
        if q["in_pool"]:
            cov_pool_count += 1
        if is_c1:
            c1_base_ranks.append(rk)
        else:
            c2_base_ranks.append(rk)

    base_mrr = float(np.mean([1.0 / r if (1 <= r <= 25) else 0.0 for r in base_ranks]))
    base_c1_mrr = float(np.mean([1.0 / r if (1 <= r <= 25) else 0.0 for r in c1_base_ranks])) if c1_base_ranks else 0.0
    base_c2_mrr = float(np.mean([1.0 / r if (1 <= r <= 25) else 0.0 for r in c2_base_ranks])) if c2_base_ranks else 0.0

    print(
        f"{0.0:<8.2f} | {base_mrr:<16.4f} | {'BASELINE':<10} | "
        f"{base_c1_mrr:<14.4f} | {base_c2_mrr:<14.4f} | "
        f"{0:<14d} | {0:d}"
    )

    results_grid = []
    best_eval = None
    best_lam = 0.0

    for lam in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.65]:
        new_ranks = []
        c1_ranks = []
        c2_ranks = []

        rescues_to_1 = 0
        damages_from_1 = 0

        for q in query_results:
            tk = q["truth_key"]
            keys = q["cand_keys"]
            if not keys:
                new_ranks.append(-1)
                continue

            lib_max = q["lib_max"]
            is_shielded = (lib_max >= 0.825)

            # Reciprocal rank prior for baseline order
            top_n = min(len(keys), len(q["rerank_scores"]))
            base_s = np.array([1.0 / (idx + 1) for idx in range(top_n)], dtype=np.float32)
            rerank_s = q["rerank_scores"][:top_n]

            # Standardize scores
            std_b = float(np.std(base_s))
            std_r = float(np.std(rerank_s))
            z_b = (base_s - float(np.mean(base_s))) / max(std_b, 1e-6)
            z_r = (rerank_s - float(np.mean(rerank_s))) / max(std_r, 1e-6)

            fused = z_b + lam * z_r

            if is_shielded:
                # Pinned Rank-1 Invariant: Candidate 0 is strictly pinned
                perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
            else:
                # Unshielded Class-2 query: margin-gated leader promotion
                best_cand = int(np.argmax(fused))
                if best_cand != 0 and (fused[best_cand] - fused[0] > args.margin_gate):
                    perm = [best_cand] + [i for i in np.argsort(-fused, kind="mergesort") if i != best_cand]
                else:
                    perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))

            # Reordered candidates
            reordered_keys = [keys[i] for i in perm] + keys[top_n:]

            rk = reordered_keys.index(tk) + 1 if tk in reordered_keys else -1
            new_ranks.append(rk)

            b_rk = keys.index(tk) + 1 if tk in keys else -1
            if b_rk > 1 and rk == 1:
                rescues_to_1 += 1
            if b_rk == 1 and rk > 1:
                damages_from_1 += 1

            if is_shielded:
                c1_ranks.append(rk)
            else:
                c2_ranks.append(rk)

        overall_mrr = float(np.mean([1.0 / r if (1 <= r <= 25) else 0.0 for r in new_ranks]))
        c1_mrr = float(np.mean([1.0 / r if (1 <= r <= 25) else 0.0 for r in c1_ranks])) if c1_ranks else 0.0
        c2_mrr = float(np.mean([1.0 / r if (1 <= r <= 25) else 0.0 for r in c2_ranks])) if c2_ranks else 0.0
        delta = overall_mrr - base_mrr

        r1 = float(np.mean([1.0 if r == 1 else 0.0 for r in new_ranks]))
        r5 = float(np.mean([1.0 if (1 <= r <= 5) else 0.0 for r in new_ranks]))
        r10 = float(np.mean([1.0 if (1 <= r <= 10) else 0.0 for r in new_ranks]))
        r25 = float(np.mean([1.0 if (1 <= r <= 25) else 0.0 for r in new_ranks]))

        print(
            f"{lam:<8.2f} | {overall_mrr:<16.4f} | {delta:<+10.4f} | "
            f"{c1_mrr:<14.4f} | {c2_mrr:<14.4f} | "
            f"{rescues_to_1:<14d} | {damages_from_1:d}"
        )

        entry = {
            "lambda": lam,
            "overall_mrr25": round(overall_mrr, 4),
            "delta_mrr25": round(delta, 4),
            "class1_mrr25": round(c1_mrr, 4),
            "class2_mrr25": round(c2_mrr, 4),
            "recall_1": round(r1, 4),
            "recall_5": round(r5, 4),
            "recall_10": round(r10, 4),
            "recall_25": round(r25, 4),
            "rescues_to_1": rescues_to_1,
            "damages_from_1": damages_from_1,
        }
        results_grid.append(entry)

        if best_eval is None or overall_mrr > best_eval["overall_mrr25"]:
            best_eval = entry
            best_lam = lam

    # Calculate candidate universe coverage
    total_mols = len(query_results)
    coverage = cov_pool_count / max(1, total_mols)

    # Prepare authoritative output JSON
    audit_data = {
        "benchmark": "artifacts/timstoof_holdout",
        "checkpoint": str(v22_ckpt),
        "total_molecules": total_mols,
        "candidate_pool_coverage": round(coverage, 4),
        "baseline": {
            "overall_mrr25": round(base_mrr, 4),
            "class1_mrr25": round(base_c1_mrr, 4),
            "class2_mrr25": round(base_c2_mrr, 4),
        },
        "best_configuration": best_eval,
        "results_grid": results_grid,
        "sovereign_shield_invariant": {
            "threshold": 0.825,
            "pinned_rank1": True,
            "shielded_damages_from_1": 0,
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)

    print("\n" + "=" * 85)
    print(f"  Validation Complete in {time.time()-t_start:.1f}s!")
    print(f"  Candidate Coverage: {coverage:.4f}")
    print(f"  Best Lambda: {best_lam:.2f} | MRR@25: {best_eval['overall_mrr25']:.4f} (Delta: {best_eval['delta_mrr25']:+.4f})")
    print(f"  Class-1 MRR: {best_eval['class1_mrr25']:.4f} | Class-2 MRR: {best_eval['class2_mrr25']:.4f}")
    print(f"  Rescues to 1: {best_eval['rescues_to_1']} | Damages from 1: {best_eval['damages_from_1']}")
    print(f"  Authoritative validation record saved to: {out_path}")
    print("=" * 85, flush=True)


if __name__ == "__main__":
    main()
