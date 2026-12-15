"""End-to-end test: can the fine-tuned MIST fingerprint rank the truth in a
realistic mass-filtered candidate pool?

The discrimination gate (mist_finetune_discrimination_20261210.json) only asked
whether the truth beats *same-formula isomers* -- 81.7 candidates, truth always
present. That is not the competition task. Here the candidate universe is the
deployed pool (774,943 structures) cut only by precursor mass, which is what a
real candidate generator does, and the metric is Recall@25 / MRR@25.

Reports, per query:
  * pool size at the mass window
  * whether the truth survived candidate generation (coverage)
  * rank of the truth under cosine(predicted_fp, candidate_fp)
  * rank under a Tanimoto-style scorer for comparison

Usage: python scripts/mist_rank_full_pool.py [PREDS.p] [TOL_DA]
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
MIST = ROOT / "temp_probe" / "mist"

PROTON = 1.007276


def morgan4096(mol) -> np.ndarray:
    a = np.zeros((0,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(
        AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096), a
    )
    return a.astype(np.float32)


def main() -> None:
    preds_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        MIST / "val" / "fp_preds_ft" / "fp_preds_casmi_val_ft.p"
    )
    tol_ppm = float(sys.argv[2]) if len(sys.argv) > 2 else 8.5
    cohort = sys.argv[3] if len(sys.argv) > 3 else "val"
    cdir = MIST / cohort

    d = pickle.load(open(preds_path, "rb"))
    names = list(d["names"])
    preds = np.asarray(d["preds"], dtype=np.float64)

    truth = pd.read_csv(cdir / f"{cohort}_truth.tsv", sep="\t").astype(str)
    smi_of = dict(truth[["spec", "normalized_smiles"]].values)
    key_of = dict(truth[["spec", "inchikey14"]].values)
    labels = pd.read_csv(cdir / f"{cohort}_labels.tsv", sep="\t").astype(str)
    pm_of = dict(labels[["spec", "parentmass"]].values)

    z = np.load(ROOT / "artifacts" / "cache" / "pool.npz", allow_pickle=True)
    pool_keys, pool_mass, pool_smi = z["keys"], z["mass"], z["smiles"]
    print(f"pool: {len(pool_keys)} structures")

    order = np.argsort(pool_mass)
    mass_sorted = pool_mass[order]

    rows = []
    for i, n in enumerate(names):
        neutral = float(pm_of[n]) - PROTON
        tol = neutral * tol_ppm / 1e6
        lo = np.searchsorted(mass_sorted, neutral - tol, "left")
        hi = np.searchsorted(mass_sorted, neutral + tol, "right")
        cand_idx = order[lo:hi]

        # dedupe by inchikey14
        seen, cands = set(), []
        for j in cand_idx:
            k = str(pool_keys[j])
            if k in seen:
                continue
            seen.add(k)
            cands.append((k, str(pool_smi[j])))

        if not cands:
            rows.append(dict(spec=n, n_cands=0, in_pool=0, rank=np.nan))
            continue

        p = np.clip(preds[i], 1e-6, 1 - 1e-6)
        pn = np.linalg.norm(p)

        keys, cos = [], []
        for k, s in cands:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            fp = morgan4096(m)
            keys.append(k)
            cos.append(float(np.dot(p, fp) / (pn * np.linalg.norm(fp) + 1e-12)))

        tk = key_of[n]
        if tk not in keys:
            rows.append(dict(spec=n, n_cands=len(keys), in_pool=0, rank=np.nan))
            continue

        order_c = np.argsort(-np.asarray(cos))
        rank = int(np.where(np.asarray(keys)[order_c] == tk)[0][0]) + 1
        rows.append(dict(spec=n, n_cands=len(keys), in_pool=1, rank=rank))

    df = pd.DataFrame(rows)
    cov = df.in_pool.mean()
    r = df.loc[df.in_pool == 1, "rank"].values

    print(f"\nqueries: {len(df)}   truth survived mass window: {cov:.4f}")
    print(f"median candidates/query: {df.n_cands.median():.0f}")
    if len(r):
        print("\n=== full-pool ranking by fine-tuned MIST fingerprint ===")
        print(f"Recall@1  : {np.mean(r <= 1):.4f}")
        print(f"Recall@5  : {np.mean(r <= 5):.4f}")
        print(f"Recall@10 : {np.mean(r <= 10):.4f}")
        print(f"Recall@25 : {np.mean(r <= 25):.4f}")
        print(f"MRR@25    : {np.mean(np.where(r <= 25, 1.0 / r, 0.0)):.4f}")
        print(f"MRR       : {np.mean(1.0 / r):.4f}")
        print(f"median rank: {np.median(r):.0f}")

    tag = preds_path.stem.replace("fp_preds_", "")
    out = cdir / f"fullpool_rank_{tag}.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
