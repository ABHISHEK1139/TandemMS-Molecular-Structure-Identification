"""Cache per-query evidence channels once, then sweep fusion weights locally.

Motivation
----------
Fusion weights were previously tuned on small or mismatched cohorts. This
script separates the expensive part (feature extraction) from the cheap part
(weight search) so MRR@25 can be optimized directly on labeled clean-v4
molecules using official InChIKey14 matching.

Channels cached per candidate:
  mass      : -ppm/100 + catalog source prior
  direct    : spectral entropy similarity to reference library
  analog    : mass-shifted analog propagation (Tanimoto^2 * sim^2)
  fpnet     : spectrum-to-fingerprint Bayes z-score
  frag      : in-silico bond-break explained intensity (z-scored)
  ms2deep   : learned spectral embedding similarity for strongest direct hits

Usage
-----
    python scripts/sweep_local_fusion_weights.py --extract --n 150
    python scripts/sweep_local_fusion_weights.py --sweep
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "kaggle_submission_kernel") not in sys.path:
    sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from kaggle_submission_kernel import submission_script as K
from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import FPNetEnsemble
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba,
    explain_score_adduct,
    fragment_masses_single,
    get_candidate_6930_fp,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE = ROOT / "artifacts/validation/fusion_sweep_cache.pkl"
RESULTS = ROOT / "artifacts/validation/fusion_sweep_results.json"
TOPK_MS2DEEP = 8


def zscore(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def load_assets():
    cands = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_mass = cands["exact_mass"].to_numpy(dtype=np.float64)
    cand_ik = cands["inchikey14"].to_numpy()
    cand_smiles = cands["canonical_smiles"].to_numpy()
    cand_sources = cands["source"].to_numpy()
    cand_k2i = {ik: i for i, ik in enumerate(cand_ik)}

    tbl = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    ref = tbl.to_pandas()
    mzc = tbl.column("peaks_mz").combine_chunks()
    itc = tbl.column("peaks_intensity").combine_chunks()
    ref_off = mzc.offsets.to_numpy().astype(np.int64)
    ref_mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_it = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_nm = ref["neutral_mass"].to_numpy(dtype=np.float64)
    ref_ik = ref["inchikey14"].to_numpy(dtype=object)
    ref_order = np.argsort(ref_nm)
    sorted_ref_nm = ref_nm[ref_order]

    n_peaks = np.diff(ref_off)
    rep: dict[str, int] = {}
    for i in range(len(ref_ik)):
        ik = ref_ik[i]
        if ik and (ik not in rep or n_peaks[i] > n_peaks[rep[ik]]):
            rep[ik] = i
    rep_idx = np.array(sorted(rep.values()), dtype=np.int64)
    rep_nm = ref_nm[rep_idx]
    rep_fp = np.array([cand_k2i.get(ref_ik[i], -1) for i in rep_idx], dtype=np.int32)

    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt",
         ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=DEVICE,
    )
    ms2deep = None
    ms2_path = ROOT / "artifacts/ms2deepscore/ms2deepscore_clean_library.pt"
    if ms2_path.exists():
        from src.models.ms2deepscore_engine import MS2DeepScoreEncoder
        ms2deep = MS2DeepScoreEncoder(ms2_path, device=DEVICE)

    return dict(
        cand_mass=cand_mass, cand_ik=cand_ik, cand_smiles=cand_smiles,
        cand_sources=cand_sources, cand_k2i=cand_k2i, ref_off=ref_off,
        ref_mz=ref_mz, ref_it=ref_it, ref_ik=ref_ik, ref_order=ref_order,
        sorted_ref_nm=sorted_ref_nm, rep_idx=rep_idx, rep_nm=rep_nm,
        rep_fp=rep_fp, fpnet=fpnet, ms2deep=ms2deep,
    )


def extract(n_queries: int) -> None:
    A = load_assets()
    print(f"[extract] ms2deep available: {A['ms2deep'] is not None}", flush=True)
    qs = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    rng = np.random.default_rng(12345)
    qs = qs.iloc[rng.permutation(len(qs))[:n_queries]].reset_index(drop=True)

    frag_cache: dict[int, np.ndarray] = {}
    fp_cache: dict[str, np.ndarray] = {}
    ms2_ref_cache: dict[int, np.ndarray] = {}
    records = []
    t0 = time.time()

    for qi, row in qs.iterrows():
        truth = str(row["true_inchikey14"])
        p_mz = float(row["observed_precursor_mz"])
        adduct = str(row["observed_adduct"])
        m0 = neutral_mass(p_mz, adduct)
        if not np.isfinite(m0) or m0 <= 0:
            continue
        ce = float(row.get("observed_collision_energy", 25.0) or 25.0)
        mode = str(row.get("observed_ionization_mode", "positive"))
        q_mzs = np.asarray(row["observed_ms2_mzs"], dtype=np.float32)
        q_ints = np.asarray(row["observed_ms2_intensities"], dtype=np.float32)
        qm, qp = _clean_numba(q_mzs, q_ints, 0.002, 128)

        diffs = np.abs(A["cand_mass"] - m0) / m0 * 1e6
        pool = np.where(diffs <= 8.5)[0]
        if len(pool) == 0:
            pool = np.where(diffs <= 30.0)[0]
        if len(pool) == 0:
            continue
        if A["cand_k2i"].get(truth, -1) not in pool:
            continue

        keys = [str(k) for k in A["cand_ik"][pool]]
        smis = [A["cand_smiles"][i] for i in pool]

        src = A["cand_sources"][pool]
        prior = np.where(src == "TRAIN", 0.05, np.where(src == "COCONUT", 0.02, 0.0))
        mass_ch = -diffs[pool] / 100.0 + prior

        tol = m0 * 20.0 / 1e6
        lo = int(np.searchsorted(A["sorted_ref_nm"], m0 - tol, side="left"))
        hi = int(np.searchsorted(A["sorted_ref_nm"], m0 + tol, side="right"))
        direct_idx_rows = A["ref_order"][lo:hi]
        hits: dict[str, float] = {}
        for r in direct_idx_rows:
            a, b = A["ref_off"][r], A["ref_off"][r + 1]
            if b <= a:
                continue
            rm, rp = _clean_numba(A["ref_mz"][a:b], A["ref_it"][a:b], 0.002, 128)
            if len(rm) == 0:
                continue
            s = K.entropy_sim(qm, qp, rm, rp, K.CFG.MZ_TOL)
            ik = A["ref_ik"][r]
            if s > hits.get(ik, 0.0):
                hits[ik] = s
        direct = np.array([hits.get(k, 0.0) for k in keys], dtype=np.float32)

        lr = int(np.searchsorted(A["rep_nm"], m0 - 200.0, side="left"))
        hr = int(np.searchsorted(A["rep_nm"], m0 + 200.0, side="right"))
        analog = np.zeros(len(pool), dtype=np.float32)
        analog_top = 0.0
        if hr > lr:
            shifts = (m0 - A["rep_nm"][lr:hr]).astype(np.float32)
            sims = K.search_shift(
                qm, qp, A["rep_idx"][lr:hr], A["ref_off"], A["ref_mz"], A["ref_it"],
                K.CFG.MZ_TOL, K.CFG.INT_FLOOR, K.CFG.MAX_PEAKS,
                K.CFG.INT_POWER, K.CFG.ENT_WEIGHT, shifts)
            qual = np.where(sims >= 0.15)[0]
            if len(qual):
                top = qual[np.argsort(-sims[qual])[: K.CFG.N_ANALOG]]
                analog_top = float(sims[top].max())
                aids, ws = [], []
                for t in top:
                    f = A["rep_fp"][lr:hr][t]
                    if f >= 0:
                        aids.append(int(f))
                        ws.append(float(sims[t]))
                if aids:
                    ab = np.stack([fp_cache.setdefault(
                        A["cand_smiles"][i],
                        get_candidate_6930_fp(A["cand_smiles"][i])) for i in aids]).astype(np.float32)
                    pb = np.stack([fp_cache.setdefault(
                        s, get_candidate_6930_fp(s)) for s in smis]).astype(np.float32)
                    inter = ab @ pb.T
                    union = ab.sum(1)[:, None] + pb.sum(1)[None, :] - inter
                    tan = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)
                    w = np.asarray(ws, dtype=np.float32)
                    analog = (tan * (w ** 2)[:, None]).max(0)

        z = A["fpnet"].predict_logits([q_mzs], [q_ints], p_mz, adduct, None, ce, mode)
        pb = np.stack([fp_cache.setdefault(s, get_candidate_6930_fp(s)) for s in smis]).astype(np.float32)
        raw = pb @ z
        fpnet = zscore(raw / np.sqrt(np.maximum(pb.sum(1), 1.0)))

        frag = np.zeros(len(pool), dtype=np.float32)
        for j, ci in enumerate(pool):
            if ci not in frag_cache:
                frag_cache[ci] = fragment_masses_single(A["cand_smiles"][ci])
            frag[j] = explain_score_adduct(frag_cache[ci], q_mzs, q_ints, adduct, tol=K.CFG.MZ_TOL)
        frag_z = zscore(frag)

        ms2 = np.zeros(len(pool), dtype=np.float32)
        dmax = float(direct.max()) if len(direct) else 0.0
        if A["ms2deep"] is not None and dmax >= 0.10:
            qemb = A["ms2deep"].embed_spectrum(q_mzs, q_ints)
            if qemb is not None and float(np.linalg.norm(qemb)) > 0:
                row_of: dict[str, int] = {}
                for ri in direct_idx_rows:
                    row_of.setdefault(str(A["ref_ik"][ri]), int(ri))
                for j in np.argsort(-direct)[:TOPK_MS2DEEP]:
                    ri = row_of.get(keys[int(j)])
                    if ri is None:
                        continue
                    if ri not in ms2_ref_cache:
                        a, b = A["ref_off"][ri], A["ref_off"][ri + 1]
                        if b <= a:
                            continue
                        ms2_ref_cache[ri] = A["ms2deep"].embed_spectrum(
                            A["ref_mz"][a:b], A["ref_it"][a:b])
                    v = ms2_ref_cache.get(ri)
                    if v is not None:
                        ms2[j] = max(ms2[j], float(np.dot(qemb, v)))

        records.append(dict(
            truth=truth, keys=keys, n_cands=len(pool),
            mass=mass_ch.astype(np.float32), direct=direct, dmax=dmax,
            analog=analog.astype(np.float32), analog_top=analog_top,
            fpnet=fpnet.astype(np.float32), frag=frag_z.astype(np.float32),
            ms2=ms2.astype(np.float32),
        ))

        if (qi + 1) % 10 == 0:
            print(f"  [extract] {qi+1}/{len(qs)} | {(time.time()-t0)/60:.1f}m", flush=True)

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(records)} cached queries to {CACHE}")


def _score(recs, wd, wa, wf, wg, wm, shield_tau, shield_ms2):
    rr, h1, h5, h25 = [], 0, 0, 0
    for r in recs:
        d = r["direct"]
        d_gated = np.where(d >= 0.10, 2.0 * d + np.where(d >= 0.70, 2.0, 0.0), 0.0)
        s = (r["mass"] + wd * d_gated + wa * r["analog"]
             + wf * r["fpnet"] + wg * r["frag"] + wm * r["ms2"])
        if r["dmax"] >= shield_tau and float(r["ms2"].max()) >= shield_ms2:
            s[int(np.argmax(d))] += 10.0
        order = np.argsort(-s, kind="mergesort")
        pos = 0
        for rank, idx in enumerate(order, 1):
            if r["keys"][int(idx)] == r["truth"]:
                pos = rank
                break
        rr.append(1.0 / pos if 1 <= pos <= 25 else 0.0)
        h1 += int(pos == 1)
        h5 += int(1 <= pos <= 5)
        h25 += int(1 <= pos <= 25)
    n = max(len(rr), 1)
    return float(np.mean(rr)), h1/n*100, h5/n*100, h25/n*100


def _mr_only(recs, idxs, w):
    """Mean MRR@25 over the given query indices for a weight vector."""
    rr = []
    for i in idxs:
        r = recs[i]
        s = _coords_one(r) @ w
        order = np.argsort(-s, kind="mergesort")
        pos = 0
        for rank, j in enumerate(order, 1):
            if r["keys"][int(j)] == r["truth"]:
                pos = rank
                break
        rr.append(1.0 / pos if 1 <= pos <= 25 else 0.0)
    return float(np.mean(rr)) if rr else 0.0


def _coords_one(r):
    d = r["direct"]
    d_gated = np.where(d >= 0.10, 2.0 * d + np.where(d >= 0.70, 2.0, 0.0), 0.0)
    return np.column_stack([
        np.ones(len(d)), r["mass"], d_gated, r["analog"], r["fpnet"], r["frag"], r["ms2"],
    ]).astype(np.float64)


def fit_weights(recs, train_idx, l2=1e-3, iters=400, lr=0.05):
    """Fit convex-style fusion weights by direct MRR@25 hill climbing.

    Weights are non-negative (evidence can only help) and fitted on train_idx
    only, then validated on held-out queries.
    """
    w = np.array([0.0, 1.0, 2.0, 1.5, 0.1, 0.0, 0.0], dtype=np.float64)
    best = _mr_only(recs, train_idx, w)
    # Wide grids so the optimum cannot be truncated at a boundary. Mass error is
    # O(0.01-0.1) per ppm, so it needs a much larger range than other channels.
    grids = [np.linspace(0, 2, 5), np.linspace(0, 40, 21), np.linspace(0, 12, 25),
             np.linspace(0, 8, 17), np.linspace(0, 2, 21), np.linspace(0, 3, 13),
             np.linspace(0, 4, 17)]
    for _ in range(iters):
        improved = False
        for k in range(7):
            cur = w[k]
            for cand in grids[k]:
                if abs(cand - cur) < 1e-9:
                    continue
                trial = w.copy()
                trial[k] = cand
                sc = _mr_only(recs, train_idx, trial)
                if sc > best + 1e-9:
                    best, w, improved = sc, trial, True
        if not improved:
            break
    return w, best


def sweep() -> None:
    with open(CACHE, "rb") as f:
        recs = pickle.load(f)
    n = len(recs)
    print(f"[sweep] loaded {n} cached queries", flush=True)
    base = _score(recs, 1.0, 1.5, 0.10, 0.0, 0.0, 99.0, 99.0)
    print(f"[sweep] production weights -> MRR {base[0]:.4f} "
          f"H1 {base[1]:.1f}% H5 {base[2]:.1f}% H25 {base[3]:.1f}%", flush=True)

    # 3-fold cross-validated weight fitting to avoid in-sample overfitting
    rng = np.random.default_rng(7)
    order = rng.permutation(n)
    folds = np.array_split(order, 3)
    fitted, val_scores = [], []
    for f in range(3):
        tr = np.concatenate([folds[g] for g in range(3) if g != f])
        va = folds[f]
        w, tr_mrr = fit_weights(recs, tr)
        va_mrr = _mr_only(recs, va, w)
        fitted.append(w)
        val_scores.append(va_mrr)
        print(f"[cv] fold {f}: train MRR {tr_mrr:.4f} | val MRR {va_mrr:.4f} | "
              f"w={np.round(w, 3).tolist()}", flush=True)
    cv_mrr = float(np.mean(val_scores))
    print(f"[cv] mean held-out MRR: {cv_mrr:.4f}", flush=True)

    w_full, full_mrr = fit_weights(recs, np.arange(n))
    names = ["bias", "mass", "direct", "analog", "fpnet", "frag", "ms2deep"]
    print("\n[Full-fit weights]")
    for nm, val in zip(names, w_full):
        print(f"  {nm:<8} {val:.3f}")

    def eval_w(w):
        rr, h1, h5, h25 = [], 0, 0, 0
        for r in recs:
            s = _coords_one(r) @ w
            o = np.argsort(-s, kind="mergesort")
            pos = 0
            for rank, j in enumerate(o, 1):
                if r["keys"][int(j)] == r["truth"]:
                    pos = rank
                    break
            rr.append(1.0 / pos if 1 <= pos <= 25 else 0.0)
            h1 += int(pos == 1); h5 += int(1 <= pos <= 5); h25 += int(1 <= pos <= 25)
        m = max(len(rr), 1)
        return float(np.mean(rr)), h1/m*100, h5/m*100, h25/m*100

    tuned = eval_w(w_full)
    print(f"\n[Result] production  MRR {base[0]:.4f} | tuned (in-sample) MRR {tuned[0]:.4f} "
          f"| tuned (cross-validated) MRR {cv_mrr:.4f}")
    print(f"[Result] tuned H1 {tuned[1]:.1f}% H5 {tuned[2]:.1f}% H25 {tuned[3]:.1f}%")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps({
        "n_queries": n,
        "production_baseline": {"mrr": base[0], "h1": base[1], "h5": base[2], "h25": base[3]},
        "cv_fold_val_mrr": val_scores,
        "cv_mean_val_mrr": cv_mrr,
        "full_fit_weights": {nm: float(v) for nm, v in zip(names, w_full)},
        "tuned_in_sample": {"mrr": tuned[0], "h1": tuned[1], "h5": tuned[2], "h25": tuned[3]},
    }, indent=2), encoding="utf-8")
    print(f"\nSaved sweep results to {RESULTS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--n", type=int, default=150)
    args = ap.parse_args()
    if args.extract:
        extract(args.n)
    if args.sweep:
        sweep()
