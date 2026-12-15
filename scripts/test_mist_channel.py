"""Offline validation of kaggle_submission_kernel/mist_channel.py on the weak cohort.

Confirms the module reproduces the standalone result (MRR@25 0.4876) through the
exact code path the kernel will use, and exercises rerank_with_mist.

Usage: python scripts/test_mist_channel.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))

from mist_channel import compute_mist_scores, rerank_with_mist  # noqa: E402

MIST = ROOT / "temp_probe" / "mist"
PROTON = 1.007276
PPM = 8.5


def read_ms(p: Path):
    mz, it, on = [], [], False
    for line in p.read_text().splitlines():
        if line.startswith(">spec"):
            on = True
            continue
        if on and line.strip():
            a = line.split()
            if len(a) >= 2:
                mz.append(float(a[0]))
                it.append(float(a[1]))
    return np.asarray(mz, np.float32), np.asarray(it, np.float32)


def main() -> None:
    cohort = "weak"
    cdir = MIST / cohort
    labels = pd.read_csv(cdir / f"{cohort}_labels.tsv", sep="\t").astype(str)
    truth = pd.read_csv(cdir / f"{cohort}_truth.tsv", sep="\t").astype(str)
    key_of = dict(truth[["spec", "inchikey14"]].values)

    z = np.load(ROOT / "artifacts" / "cache" / "pool.npz", allow_pickle=True)
    keys, mass, smi = z["keys"], z["mass"], z["smiles"]
    order = np.argsort(mass)
    ms = mass[order]
    smi_by_key = {str(k): str(s) for k, s in zip(keys, smi)}

    specs, cand_lists, mids = [], [], []
    for r in labels.itertuples(index=False):
        neutral = float(r.parentmass) - PROTON
        tol = neutral * PPM / 1e6
        lo = np.searchsorted(ms, neutral - tol, "left")
        hi = np.searchsorted(ms, neutral + tol, "right")
        seen, cands = set(), []
        for j in order[lo:hi]:
            k = str(keys[j])
            if k in seen:
                continue
            seen.add(k)
            cands.append((k, smi_by_key[k]))
        mz, it = read_ms(cdir / "ms" / f"{r.spec}.ms")
        specs.append((r.spec, mz, it, neutral))
        cand_lists.append(cands)
        mids.append(r.spec)

    scores = compute_mist_scores(
        specs, cand_lists,
        dataset_dir=ROOT / "artifacts" / "kaggle_dataset_mist",
        work_dir=ROOT / "temp_probe" / "mist" / "channel_test",
    )

    ranks = []
    for mid in mids:
        tk = key_of[mid]
        sc = scores.get(mid, {})
        if not sc or tk not in sc:
            continue
        ordered = sorted(sc.items(), key=lambda kv: -kv[1])
        rank = [k for k, _ in ordered].index(tk) + 1
        ranks.append(rank)
    r = np.asarray(ranks)
    print(f"\nscored molecules: {len(r)}")
    print(f"R@1={np.mean(r<=1):.4f} R@5={np.mean(r<=5):.4f} "
          f"R@25={np.mean(r<=25):.4f} MRR@25={np.mean(np.where(r<=25,1/r,0)):.4f} "
          f"median={np.median(r):.0f}")

    # rerank exercise: pretend the deployed list is the MIST order reversed
    mid = mids[0]
    sc = scores[mid]
    ordered = [k for k, _ in sorted(sc.items(), key=lambda kv: -kv[1])]
    fake_deployed = [smi_by_key[k] for k in reversed(ordered[:25])]
    out = rerank_with_mist(fake_deployed, lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14],
                           sc, smi_by_key)
    print(f"rerank smoke: {len(out)} smiles, first==truth? "
          f"{Chem.MolToInchiKey(Chem.MolFromSmiles(out[0]))[:14] == key_of[mid]}")


if __name__ == "__main__":
    main()
