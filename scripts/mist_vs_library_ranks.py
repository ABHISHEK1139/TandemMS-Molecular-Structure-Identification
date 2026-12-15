"""Complementarity test: fine-tuned MIST fingerprint ranking vs library entropy
similarity, on one shared candidate universe.

The discrimination and full-pool gates each measured MIST alone. Neither answers
the question that decides whether this ships: does the fingerprint ranker find
molecules the library mechanism *misses*? If it only agrees with the library it
adds nothing to a 0.524 stack; if it rescues library failures it attacks the weak
group directly.

Both scorers run on the SAME candidate universe -- pool structures within the
deployed precursor window (8.5 ppm) of the query's neutral mass -- so the ranks
are directly comparable and no mechanism gets a larger pool.

Reported per query: library rank and MIST rank, plus rescue/damage
counts at the MRR@25 cut. Full-stack fusion is evaluated by the paired NP runner;
query-level truth ranks cannot be fused into a candidate ranking.

Usage: python scripts/mist_vs_library_ranks.py [PREDS.p]
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.benchmark_gbdt_meta_ranker import _clean_numba, entropy_sim_numba  # noqa: E402

RDLogger.DisableLog("rdApp.*")
MIST = ROOT / "temp_probe" / "mist"
PROTON = 1.007276
POOL_PPM = 8.5
DIRECT_PPM = 20.0
ENTROPY_TOL = 0.015


def morgan4096(mol) -> np.ndarray:
    a = np.zeros((0,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(
        AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096), a
    )
    return a.astype(np.float32)


def read_ms_peaks(p: Path):
    mz, it = [], []
    in_spec = False
    for line in p.read_text().splitlines():
        if line.startswith(">spec"):
            in_spec = True
            continue
        if not in_spec:
            continue
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        mz.append(float(parts[0]))
        it.append(float(parts[1]))
    return np.asarray(mz, np.float32), np.asarray(it, np.float32)


def load_library():
    t = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    df = t.to_pandas()
    mzc = t.column("peaks_mz").combine_chunks()
    itc = t.column("peaks_intensity").combine_chunks()
    off = mzc.offsets.to_numpy().astype(np.int64)
    return {
        "off": off,
        "mz": mzc.values.to_numpy(zero_copy_only=False).astype(np.float32),
        "it": itc.values.to_numpy(zero_copy_only=False).astype(np.float32),
        "nm": df["neutral_mass"].to_numpy(dtype=np.float64),
        "key14": df["inchikey14"].astype(str).to_numpy(),
    }


def main() -> None:
    preds_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        MIST / "val" / "fp_preds_ft" / "fp_preds_casmi_val_ft.p"
    )
    d = pickle.load(open(preds_path, "rb"))
    names = list(d["names"])
    preds = np.asarray(d["preds"], dtype=np.float64)

    truth = pd.read_csv(MIST / "val" / "val_truth.tsv", sep="\t").astype(str)
    key_of = dict(truth[["spec", "inchikey14"]].values)
    labels = pd.read_csv(MIST / "val" / "val_labels.tsv", sep="\t").astype(str)
    pm_of = dict(labels[["spec", "parentmass"]].values)

    z = np.load(ROOT / "artifacts" / "cache" / "pool.npz", allow_pickle=True)
    pool_keys, pool_mass, pool_smi = z["keys"], z["mass"], z["smiles"]
    order = np.argsort(pool_mass)
    mass_sorted = pool_mass[order]

    print("loading library ...")
    lib = load_library()
    lib_order = np.argsort(lib["nm"])
    lib_nm_sorted = lib["nm"][lib_order]

    rows = []
    for i, n in enumerate(names):
        neutral = float(pm_of[n]) - PROTON
        tol = neutral * POOL_PPM / 1e6
        lo = np.searchsorted(mass_sorted, neutral - tol, "left")
        hi = np.searchsorted(mass_sorted, neutral + tol, "right")

        seen, cands = set(), []
        for j in order[lo:hi]:
            k = str(pool_keys[j])
            if k in seen:
                continue
            seen.add(k)
            cands.append((k, str(pool_smi[j])))
        if not cands:
            rows.append(dict(spec=n, n_cands=0, lib_rank=np.nan, mist_rank=np.nan))
            continue

        # ---- library entropy similarity on the same universe ----
        qm, qp = read_ms_peaks(MIST / "val" / "ms" / f"{n}.ms")
        qm, qp = _clean_numba(qm, qp, 0.002, 128)
        ltol = neutral * DIRECT_PPM / 1e6
        llo = int(np.searchsorted(lib_nm_sorted, neutral - ltol, "left"))
        lhi = int(np.searchsorted(lib_nm_sorted, neutral + ltol, "right"))
        cand_keys = {k for k, _ in cands}
        best = {}
        for r in lib_order[llo:lhi]:
            r = int(r)
            a, b = int(lib["off"][r]), int(lib["off"][r + 1])
            if b <= a:
                continue
            k = lib["key14"][r]
            if k not in cand_keys:
                continue
            rm, rp = _clean_numba(lib["mz"][a:b], lib["it"][a:b], 0.002, 128)
            if len(rm) == 0:
                continue
            sim = entropy_sim_numba(qm, qp, rm, rp, tol=ENTROPY_TOL)
            if sim > best.get(k, 0.0):
                best[k] = float(sim)

        # ---- MIST fingerprint cosine on the same universe ----
        p = np.clip(preds[i], 1e-6, 1 - 1e-6)
        pn = np.linalg.norm(p)
        mkeys, mcos = [], []
        for k, s in cands:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            fp = morgan4096(mol)
            mkeys.append(k)
            mcos.append(float(np.dot(p, fp) / (pn * np.linalg.norm(fp) + 1e-12)))

        tk = key_of[n]
        lib_rank = mist_rank = np.nan
        if tk in best:
            libs = np.array([best.get(k, 0.0) for k in mkeys])
            lib_rank = int(np.where(np.array(mkeys)[np.argsort(-libs)] == tk)[0][0]) + 1
        if tk in mkeys:
            mist_rank = int(
                np.where(np.array(mkeys)[np.argsort(-np.asarray(mcos))] == tk)[0][0]
            ) + 1

        rows.append(dict(spec=n, n_cands=len(mkeys), lib_rank=lib_rank, mist_rank=mist_rank))

    df = pd.DataFrame(rows)
    print(f"\nqueries: {len(df)}  median candidates: {df.n_cands.median():.0f}")

    def mrr(s):
        v = df[s].values
        ok = ~np.isnan(v)
        return float(np.mean(np.where(v[ok] <= 25, 1.0 / v[ok], 0.0)))

    def rec(s, k):
        v = df[s].values
        ok = ~np.isnan(v)
        return float(np.mean(v[ok] <= k))

    print("\n=== on the shared 8.5 ppm candidate universe ===")
    for s in ("lib_rank", "mist_rank"):
        print(f"{s:10s} R@1={rec(s,1):.4f}  R@5={rec(s,5):.4f}  "
              f"R@10={rec(s,10):.4f}  R@25={rec(s,25):.4f}  MRR@25={mrr(s):.4f}")

    lr, mr = df.lib_rank.values, df.mist_rank.values
    lib_fail = np.nan_to_num(lr, nan=1e9) > 25
    mist_ok = np.nan_to_num(mr, nan=1e9) <= 25
    print("\n=== complementarity at the MRR@25 cut ===")
    print(f"library misses (rank>25 or absent): {int(lib_fail.sum())}/{len(df)}")
    print(f"  of those, MIST rescues into top25 : {int((lib_fail & mist_ok).sum())}")
    print(f"library hits, MIST misses          : {int((~lib_fail & ~mist_ok).sum())}")

    print("\nFusion is not computed from truth-only ranks. Use scripts/evaluate_mist_np_pair.py")
    print("with the frozen full candidate rankings and scores for a valid paired comparison.")

    out = MIST / "val" / "complementarity_ft.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
