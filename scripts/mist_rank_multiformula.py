"""Score the multi-formula design: the honest kernel path with no oracle formula.

Each candidate is scored with the fingerprint predicted under ITS OWN formula, so
the model never needs to know the true formula -- it only needs the formula to be
among the ones the pool offers in the mass window.

This is the number that decides whether the mechanism ships, because it is exactly
what a kernel can compute at test time.

Usage: python scripts/mist_rank_multiformula.py [COHORT]
"""
from __future__ import annotations

import json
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


def morgan4096(mol) -> np.ndarray:
    a = np.zeros((0,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(
        AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096), a
    )
    return a.astype(np.float32)


def main() -> None:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "weak"
    cdir = MIST / cohort
    multi = MIST / "multif"

    d = pickle.load(open(multi / "fp_preds_ft" / "fp_preds_casmi_multif_ft.p", "rb"))
    pred_of = {n: np.asarray(p, dtype=np.float64) for n, p in zip(d["names"], d["preds"])}

    windows = json.load(open(multi / "windows.json"))
    truth = pd.read_csv(cdir / f"{cohort}_truth.tsv", sep="\t").astype(str)
    key_of = dict(truth[["spec", "inchikey14"]].values)

    z = np.load(ROOT / "artifacts" / "cache" / "pool.npz", allow_pickle=True)
    smi_of_key = dict(zip([str(k) for k in z["keys"]], [str(s) for s in z["smiles"]]))

    rows = []
    for spec, by_form in windows.items():
        tk = key_of.get(spec)
        if tk is None:
            continue
        keys, scores = [], []
        for f, ks in by_form.items():
            p = pred_of.get(f"{spec}__{f}")
            if p is None:
                continue
            p = np.clip(p, 1e-6, 1 - 1e-6)
            pn = np.linalg.norm(p)
            for k in ks:
                s = smi_of_key.get(k)
                if s is None:
                    continue
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                fp = morgan4096(mol)
                keys.append(k)
                scores.append(float(np.dot(p, fp) / (pn * np.linalg.norm(fp) + 1e-12)))
        if not keys:
            rows.append(dict(spec=spec, n_cands=0, rank=np.nan, n_forms=len(by_form)))
            continue
        keys = np.asarray(keys)
        scores = np.asarray(scores)
        order = np.argsort(-scores)
        if tk not in set(keys.tolist()):
            rows.append(dict(spec=spec, n_cands=len(keys), rank=np.nan, n_forms=len(by_form)))
            continue
        rank = int(np.where(keys[order] == tk)[0][0]) + 1
        rows.append(dict(spec=spec, n_cands=len(keys), rank=rank, n_forms=len(by_form)))

    df = pd.DataFrame(rows)
    r = df.loc[df["rank"].notna(), "rank"].values
    print(f"queries: {len(df)}  scored: {len(r)}  "
          f"median cands: {df.n_cands.median():.0f}  mean formulas: {df.n_forms.mean():.2f}")
    print("\n=== multi-formula, no oracle formula ===")
    for k in (1, 5, 10, 25):
        print(f"Recall@{k:<3}: {np.mean(r <= k):.4f}")
    print(f"MRR@25    : {np.mean(np.where(r <= 25, 1.0 / r, 0.0)):.4f}")
    print(f"MRR       : {np.mean(1.0 / r):.4f}")
    print(f"median rank: {np.median(r):.0f}")

    out = cdir / "multiformula_rank.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
