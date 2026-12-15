"""Decisive test: can MIST's predicted fingerprint rank the true structure first
among same-formula isomers?

This is the discrimination question, not an ordering-tuning question, so a local
measurement here is expected to transfer. Decoys are real structures drawn from
the competition train file that share the query's molecular formula -- i.e. the
hardest and most realistic candidate set (the D3 condition in the project's
own doctrine).

Scores compared:
  bernoulli : sum_b [ b*log p + (1-b)*log(1-p) ]   (what MIST/GEMS use)
  cosine    : cosine between p and the candidate's binary fingerprint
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
VAL = ROOT / "temp_probe" / "mist" / "val"
EPS = 1e-6


def fp_of(mol):
    a = np.zeros((0,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(
        AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096), a
    )
    return a


def main() -> None:
    preds_path = Path(sys.argv[1]) if len(sys.argv) > 1 else VAL / "fp_preds" / "fp_preds_casmi_val.p"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else VAL / "fp_discrimination.csv"
    d = pickle.load(open(preds_path, "rb"))
    names, preds = d["names"], np.asarray(d["preds"], dtype=np.float64)
    truth = pd.read_csv(VAL / "val_truth.tsv", sep="\t").astype(str)
    smi = dict(truth[["spec", "normalized_smiles"]].values)
    form = dict(truth[["spec", "molecular_formula"]].values)

    # Build a decoy pool: distinct structures from train, indexed by formula.
    print("loading decoy pool ...")
    tr = pd.read_parquet(
        ROOT / "dataset" / "train.parquet",
        columns=["normalized_smiles", "inchikey14", "molecular_formula"],
    ).dropna()
    tr = tr.drop_duplicates(subset=["inchikey14"])
    wanted = set(form.values())
    tr = tr[tr.molecular_formula.isin(wanted)]
    print(f"pool structures with a queried formula: {len(tr)}")

    by_form: dict[str, list] = {}
    for smi_s, f in zip(tr.normalized_smiles.astype(str), tr.molecular_formula.astype(str)):
        m = Chem.MolFromSmiles(smi_s)
        if m is None:
            continue
        by_form.setdefault(f, []).append((smi_s, fp_of(m)))

    rows = []
    for i, n in enumerate(names):
        p = np.clip(preds[i], EPS, 1 - EPS)
        cands = by_form.get(form[n], [])
        if len(cands) < 2:
            continue
        t = fp_of(Chem.MolFromSmiles(smi[n]))
        # candidate set: truth + same-formula decoys (truth identity via SMILES match)
        scored = []
        for smi_s, fp in cands:
            bern = float(np.sum(fp * np.log(p) + (1 - fp) * np.log(1 - p)))
            cos = float(np.dot(p, fp) / (np.linalg.norm(p) * np.linalg.norm(fp) + 1e-12))
            scored.append((smi_s, bern, cos))
        if not any(s[0] == smi[n] for s in scored):
            scored.append((smi[n], float(np.sum(t * np.log(p) + (1 - t) * np.log(1 - p))),
                           float(np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-12))))
        for key, idx in (("bernoulli", 1), ("cosine", 2)):
            order = sorted(scored, key=lambda x: -x[idx])
            rank = next(j for j, s in enumerate(order) if s[0] == smi[n]) + 1
            rows.append(dict(spec=n, scorer=key, n_cands=len(scored), rank=rank))

    df = pd.DataFrame(rows)
    print(f"\nqueries evaluated: {df.spec.nunique()}, mean candidates/query: "
          f"{df.groupby('spec').n_cands.first().mean():.1f}")
    print("\n=== discrimination among same-formula isomers ===")
    out = []
    for scorer, g in df.groupby("scorer"):
        r = g["rank"].values
        out.append(dict(
            scorer=scorer,
            hit1=float(np.mean(r == 1)),
            hit3=float(np.mean(r <= 3)),
            hit10=float(np.mean(r <= 10)),
            mrr=float(np.mean(1.0 / r)),
            median_rank=float(np.median(r)),
        ))
    res = pd.DataFrame(out).round(4)
    print(res.to_string(index=False))
    res.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
