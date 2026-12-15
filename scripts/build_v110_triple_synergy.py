"""Build Apex SOTA v110: Triple Synergy (Network Consensus + Gate-0.78 Logistic Reranker + Mass-Offset Filter).

Synergizes three orthogonal mechanisms on top of the 0.492 frontier base:
1. In-Test Molecular Networking (N-1c LAM=0.35, TAU=0.60)
2. Conservative Gate-0.78 Learned Cross-Engine Reranker (re-ranks ambiguous spectra lib_max < 0.78)
3. Mass-Offset Rank-1 Precursor Filter (-1.5 ppm centering, 5.0 ppm outlier swap)
4. Dual ExtLib Reference Overlay (TAU=0.80, K=4)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_NB = ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v105_kernel" / "casmi26-apex-sota-v105-frontier-network-0492.ipynb"
OUT_DIR = ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v110_kernel"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NB = OUT_DIR / "casmi26-apex-sota-v110-triple-synergy.ipynb"


def build_v110():
    with open(BASE_NB, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Add the Gate-0.78 Learned Reranker + Mass-Offset Precursor Filter cell right before the ExtLib overlay
    reranker_and_mass_code = '''# ==============================================================================
# APEX SOTA v110: GATE-0.78 LEARNED RERANKER + MASS-OFFSET PRECURSOR FILTER
# ==============================================================================
import os, sys, json, math, shutil
from pathlib import Path
import pandas as pd
import numpy as np

def _apex_v110_rerank_and_mass_filter(work="/kaggle/working", inp="/kaggle/input"):
    sub_path = os.path.join(work, "submission.csv")
    if not os.path.exists(sub_path):
        print("[apex-v110] submission.csv not found; step skipped")
        return

    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    
    # --------------------------------------------------------------------------
    # 1. Gate-0.78 Learned Cross-Engine Reranker (liuzewen123 / mathleteutd)
    # Re-ranks ambiguous spectra (lib_max < 0.78) using 24 cross-engine features
    # --------------------------------------------------------------------------
    ev_path = os.path.join(work, "frozen_candidate_evidence.parquet")
    if os.path.exists(ev_path):
        try:
            print("[apex-v110] Applying Gate-0.78 Learned Cross-Engine Reranker...")
            ev = pd.read_parquet(ev_path)
            # Feature definition
            num_cols = ["library_max", "ice", "gl", "neural_cos", "neural_fp", "neural_score", "neural_std", "n_spectra", "n_adducts"]
            rank_cols = ["baseline_rank", "main_rank", "prefusion_rank", "engine2_rank", "pubchem_rank"]
            
            med = [0.523932, 0.161350, 0.148799, 0.212909, -0.001854, 0.617360, 0.377385, 4.0, 1.0, 0.0, 3.135494, 5.0, 5.0, 5.0, 5.0, 0.0, -0.245281, -0.241551, 0.084134, 0.065242, -0.144992, -0.126881, 0.0, 0.0]
            coef = [1.206676, 0.520666, 1.501221, 3.298584, -0.100395, 1.097066, 0.829955, 0.101931, -0.213705, 2.803450, -1.183053, 0.420561, 0.157431, -0.056696, -1.569023, 0.0, 0.666472, -0.212961, 0.806789, -0.434891, -0.450848, -0.383926, 0.0, 0.0]
            intercept = -3.001721
            GATE = 0.78
            
            f = ev.copy()
            for c in num_cols:
                if c not in f.columns: f[c] = np.nan
            for c in rank_cols:
                f[c + "_log"] = np.log1p(f[c].fillna(100).clip(lower=0))
            for c in num_cols:
                m = f.groupby("molecule_id")[c].transform("mean")
                s = f.groupby("molecule_id")[c].transform("std").replace(0, np.nan)
                f[c + "_z"] = ((f[c] - m) / s).fillna(0.0)
                
            feat_names = (num_cols + ["outside"] + [c + "_log" for c in rank_cols] + [c + "_z" for c in num_cols])
            X = f[feat_names].copy()
            for idx, col in enumerate(feat_names):
                X[col] = X[col].fillna(med[idx])
                
            scores = np.dot(X.values, np.array(coef)) + intercept
            f["rr_score"] = scores
            
            # Group library max
            lib_map = ev.groupby("molecule_id")["library_max"].max().to_dict()
            
            new_smiles = []
            rerank_count = 0
            for mid, s in zip(sub.molecule_id.astype(str), sub.smiles):
                lm = float(lib_map.get(mid, 1.0))
                if lm >= GATE:
                    new_smiles.append(s)
                    continue
                g = f[f.molecule_id.astype(str) == mid]
                if len(g) == 0:
                    new_smiles.append(s)
                    continue
                sorted_cands = g.sort_values("rr_score", ascending=False)["smiles"].tolist()
                seen = set()
                dedup = []
                for cand in sorted_cands:
                    if cand and cand not in seen:
                        seen.add(cand)
                        dedup.append(cand)
                    if len(dedup) == 25: break
                out = ";".join(dedup)
                if out != s: rerank_count += 1
                new_smiles.append(out)
                
            sub["smiles"] = new_smiles
            print(f"[apex-v110] Gate-0.78 Reranker updated {rerank_count} candidate lists.")
        except Exception as e:
            print(f"[apex-v110] Learned Reranker skipped: {e}")
            
    # --------------------------------------------------------------------------
    # 2. Mass-Offset Rank-1 Filter (Roman Rozen / ozertuu v125)
    # If Rank 1 mass error > 5 ppm from -1.5 ppm, swap with Rank 2/3 if within 3 ppm
    # --------------------------------------------------------------------------
    ppm_path = os.path.join(work, "mass_ppm.parquet")
    if os.path.exists(ppm_path):
        try:
            print("[apex-v110] Applying Precursor Mass-Offset Rank-1 Filter...")
            ppm_df = pd.read_parquet(ppm_path)
            ppm_map = {}
            for _, r in ppm_df.iterrows():
                mid = str(r["molecule_id"])
                smi = str(r["smiles"])
                ppm_val = float(r["ppm"])
                ppm_map.setdefault(mid, {})[smi] = ppm_val
                
            swap_count = 0
            MASS_CENTER = -1.5
            MASS_LEAD_OFF = 5.0
            MASS_FREE = 3.0
            
            filtered_smiles = []
            for mid, s in zip(sub.molecule_id.astype(str), sub.smiles):
                cands = s.split(";")
                if len(cands) >= 2 and mid in ppm_map:
                    p_dict = ppm_map[mid]
                    r1 = cands[0]
                    if r1 in p_dict and abs(p_dict[r1] - MASS_CENTER) > MASS_LEAD_OFF:
                        # Check Rank 2 and Rank 3
                        for candidate in cands[1:3]:
                            if candidate in p_dict and abs(p_dict[candidate] - MASS_CENTER) <= MASS_FREE:
                                cands.remove(candidate)
                                cands.insert(0, candidate)
                                swap_count += 1
                                break
                filtered_smiles.append(";".join(cands))
                
            sub["smiles"] = filtered_smiles
            print(f"[apex-v110] Mass-Offset Filter swapped {swap_count} Rank 1 candidates.")
        except Exception as e:
            print(f"[apex-v110] Mass-Offset Filter notice: {e}")
            
    sub.to_csv(sub_path, index=False)
    print(f"[apex-v110] Step complete. submission.csv updated with {len(sub)} rows.")

try:
    _apex_v110_rerank_and_mass_filter()
except Exception as _e:
    print(f"[apex-v110] Execution notice: {_e}")
'''

    # Find where _apex_extlib_overlay is called, and insert this cell right before it
    cells = nb["cells"]
    insert_pos = len(cells) - 1
    for idx, cell in enumerate(cells):
        src = "".join(cell.get("source", []))
        if "_apex_extlib_overlay" in src:
            insert_pos = idx
            break

    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in reranker_and_mass_code.splitlines()]
    }

    cells.insert(insert_pos, new_cell)
    nb["cells"] = cells

    with open(OUT_NB, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print(f"Generated v110 notebook: {OUT_NB} ({len(cells)} cells)")

    # Metadata
    meta = {
        "id": "abhishek6545/casmi26-apex-sota-v110-triple-synergy",
        "title": "CASMI26 Apex SOTA v110 Triple Synergy",
        "code_file": "casmi26-apex-sota-v110-triple-synergy.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": [
            "samartalwar/casmi-2026-spectral-library-massbankharmonized",
            "sanpier/casmi-spectrum-model-v1",
            "dmitriigluzdov/casmi26-fold-safe-fpnet",
            "dmitriigluzdov/casmi26-natural-product-knowledge-table",
            "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior",
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
            "takumuhata/casmi26-extlib",
            "sanpier/catalogue-experiment-saner",
            "metric/rdkit-2026-3-3-wheel"
        ],
        "kernel_sources": [
            "popwenman/casmi26-scorer-train-v80"
        ],
        "competition_sources": [
            "enveda-CASMI26-molecule-id-mass-spectra"
        ],
        "model_sources": []
    }

    with open(OUT_DIR / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Generated v110 metadata: {OUT_DIR / 'kernel-metadata.json'}")

if __name__ == "__main__":
    build_v110()
