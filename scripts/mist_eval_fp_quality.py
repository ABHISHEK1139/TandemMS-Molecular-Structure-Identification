"""Score MIST's predicted fingerprints against ground truth on competition spectra.

Answers the gating question: is the fingerprint signal strong enough to rank
same-formula isomers? If predicted fingerprints barely correlate with the truth,
the reranker plan is dead and we should not spend a submission on it.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "temp_probe" / "mist" / "val"


def morgan4096(smiles: str, radius: int = 2):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=4096)
    arr = np.zeros((0,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def main() -> None:
    pred_path = VAL / "fp_preds" / "fp_preds_casmi_val.p"
    d = pickle.load(open(pred_path, "rb"))
    names, preds = d["names"], np.asarray(d["preds"])
    truth = pd.read_csv(VAL / "val_truth.tsv", sep="\t").astype(str)
    smi = dict(truth[["spec", "normalized_smiles"]].values)
    formula = dict(truth[["spec", "molecular_formula"]].values)

    rows, all_true, all_score = [], [], []
    for i, n in enumerate(names):
        t = morgan4096(smi[n])
        if t is None:
            continue
        p = preds[i]
        pb = (p >= 0.5).astype(np.int8)
        cos = float(np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-12))
        tan = float(DataStructs.TanimotoSimilarity(
            DataStructs.CreateFromBitString("".join(map(str, pb))),
            DataStructs.CreateFromBitString("".join(map(str, t))),
        ))
        rows.append(dict(spec=n, formula=formula[n], n_true_bits=int(t.sum()),
                         n_pred_bits=int(pb.sum()), cosine=cos, tanimoto=tan))
        all_true.append(t)
        all_score.append(p)

    df = pd.DataFrame(rows)
    y = np.concatenate(all_true)
    s = np.concatenate(all_score)
    auc = roc_auc_score(y, s) if len(np.unique(y)) > 1 else float("nan")

    print(f"n molecules scored: {len(df)}")
    print(f"bit-level AUC (predicted prob vs true bit): {auc:.4f}")
    print("\ncosine(pred_prob, true_fp):")
    print(df.cosine.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(4).to_string())
    print("\ntanimoto(binarized pred, true_fp):")
    print(df.tanimoto.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(4).to_string())
    print("\ntrue vs predicted bit counts (median):",
          int(df.n_true_bits.median()), int(df.n_pred_bits.median()))

    df.to_csv(VAL / "fp_quality.csv", index=False)
    print(f"\nwrote {VAL/'fp_quality.csv'}")


if __name__ == "__main__":
    main()
