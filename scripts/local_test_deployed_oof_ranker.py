"""Local A/B test of the deployed OOF ranker against the V30-style baseline.

Purpose
-------
The Kaggle kernel now prefers the leakage-safe 33-feature OOF ranker, but the
previous production path used a runtime-trained 31-feature GBDT. This script
scores labeled clean-v4 queries through the *exact deployment code path* and
compares it against physical fixed fusion using the official scoring rule
(RDKit tautomer canonicalization -> InChIKey14 first block).

Usage
-----
    python scripts/local_test_deployed_oof_ranker.py --n 150
"""
from __future__ import annotations

import argparse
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
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def official_key14(smiles: str) -> str:
    """Competition-equivalent identity key: tautomer-canonical InChIKey14."""
    if not smiles:
        return ""
    key = K.official_key14(smiles)
    return key or smiles


def load_assets():
    cands = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_mass = cands["exact_mass"].to_numpy(dtype=np.float64)
    cand_ik = cands["inchikey14"].to_numpy()
    cand_smiles = cands["canonical_smiles"].to_numpy()
    cand_sources = cands["source"].to_numpy()
    cand_k2i = {ik: i for i, ik in enumerate(cand_ik)}
    cand_fps = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy")

    tbl = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    ref = tbl.to_pandas()
    mzc = tbl.column("peaks_mz").combine_chunks()
    itc = tbl.column("peaks_intensity").combine_chunks()
    ref_off = mzc.offsets.to_numpy().astype(np.int64)
    ref_mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_it = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_nm = ref["neutral_mass"].to_numpy(dtype=np.float64)
    ref_ce = ref["collision_energy"].to_numpy(dtype=np.float32)
    ref_ik = ref["inchikey14"].to_numpy(dtype=object)
    ref_order = np.argsort(ref_nm)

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
        [
            ROOT / "artifacts/fp_models/fp_single_aug.pt",
            ROOT / "artifacts/fp_models/fp_merged_m1.pt",
        ],
        device=DEVICE,
    )
    models = K.load_deployed_oof_rankers()
    if models is None:
        raise SystemExit("OOF ranker models unavailable; cannot run deployment A/B test.")

    return {
        "cands": cands,
        "cand_mass": cand_mass,
        "cand_ik": cand_ik,
        "cand_smiles": cand_smiles,
        "cand_sources": cand_sources,
        "cand_k2i": cand_k2i,
        "cand_fps": cand_fps,
        "ref_off": ref_off,
        "ref_mz": ref_mz,
        "ref_it": ref_it,
        "ref_nm": ref_nm,
        "ref_ce": ref_ce,
        "ref_ik": ref_ik,
        "ref_order": ref_order,
        "rep_idx": rep_idx,
        "rep_nm": rep_nm,
        "rep_fp": rep_fp,
        "fpnet": fpnet,
        "models": models,
    }


def rank_of(scores: np.ndarray, truth_key: str, keys: list[str]) -> int:
    """Rank of the first candidate whose official key matches the answer."""
    order = np.argsort(-scores, kind="mergesort")
    for pos, idx in enumerate(order, start=1):
        if official_key14(keys[idx]) == truth_key:
            return pos
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="Number of labeled queries to score")
    ap.add_argument("--ppm", type=float, default=8.5)
    args = ap.parse_args()

    print("=" * 88)
    print("  LOCAL A/B TEST: DEPLOYED 33-FEATURE OOF RANKER vs PHYSICAL FUSION")
    print("=" * 88, flush=True)

    t0 = time.time()
    A = load_assets()
    print(f"Assets loaded in {time.time()-t0:.1f}s "
          f"(candidates={len(A['cand_ik']):,}, reference spectra={len(A['ref_ik']):,}).", flush=True)

    queries = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    rng = np.random.default_rng(12345)
    idx = rng.permutation(len(queries))[: args.n]
    queries = queries.iloc[idx].reset_index(drop=True)

    results = {
        "oof_ranker": {"rr": [], "hit1": 0, "hit5": 0, "hit25": 0},
        "fixed_fusion": {"rr": [], "hit1": 0, "hit5": 0, "hit25": 0},
    }
    frag_cache: dict[int, np.ndarray] = {}
    n_recalled = 0
    t_start = time.time()

    for qi, row in queries.iterrows():
        truth_key = str(row["true_inchikey14"])
        p_mz = float(row["observed_precursor_mz"])
        adduct = str(row["observed_adduct"])
        m0 = neutral_mass(p_mz, adduct)
        if not np.isfinite(m0) or m0 <= 0:
            continue
        ce_val = float(row.get("observed_collision_energy", 25.0) or 25.0)
        mode_str = str(row.get("observed_ionization_mode", "positive"))
        q_mzs = np.asarray(row["observed_ms2_mzs"], dtype=np.float32)
        q_ints = np.asarray(row["observed_ms2_intensities"], dtype=np.float32)
        qm, qp = _clean_numba(q_mzs, q_ints, 0.002, 128)

        # Candidate retrieval (same window as production)
        diffs = np.abs(A["cand_mass"] - m0) / m0 * 1e6
        pool = np.where(diffs <= args.ppm)[0]
        if len(pool) == 0:
            pool = np.where(diffs <= 30.0)[0]
        if len(pool) == 0:
            continue

        truth_idx = A["cand_k2i"].get(truth_key, -1)
        if truth_idx not in pool:
            continue
        n_recalled += 1

        pool_keys = list(A["cand_ik"][pool])
        pool_smiles = [A["cand_smiles"][i] for i in pool]
        pool_fps = A["cand_fps"][pool]

        # --- Channel 1: direct library entropy match ---
        tol = m0 * 20.0 / 1e6
        lo = int(np.searchsorted(A["ref_nm"][A["ref_order"]], m0 - tol, side="left"))
        hi = int(np.searchsorted(A["ref_nm"][A["ref_order"]], m0 + tol, side="right"))
        direct_hits: dict[str, float] = {}
        for r_idx in A["ref_order"][lo:hi]:
            a, b = A["ref_off"][r_idx], A["ref_off"][r_idx + 1]
            if b <= a:
                continue
            rm, rp = _clean_numba(A["ref_mz"][a:b], A["ref_it"][a:b], 0.002, 128)
            if len(rm) == 0:
                continue
            s = K.entropy_sim(qm, qp, rm, rp, K.CFG.MZ_TOL)
            ik = A["ref_ik"][r_idx]
            if s > direct_hits.get(ik, 0.0):
                direct_hits[ik] = s
        lv = np.array([direct_hits.get(k, 0.0) for k in pool_keys], dtype=np.float32)

        # --- Channel 2: mass-shifted analog propagation ---
        lo_r = int(np.searchsorted(A["rep_nm"], m0 - 200.0, side="left"))
        hi_r = int(np.searchsorted(A["rep_nm"], m0 + 200.0, side="right"))
        analog_ids: list[int] = []
        analog_sims: list[float] = []
        analog_keys: list[str] = []
        if hi_r > lo_r:
            shifts = (m0 - A["rep_nm"][lo_r:hi_r]).astype(np.float32)
            sims = K.search_shift(
                qm, qp, A["rep_idx"][lo_r:hi_r], A["ref_off"], A["ref_mz"], A["ref_it"],
                K.CFG.MZ_TOL, K.CFG.INT_FLOOR, K.CFG.MAX_PEAKS,
                K.CFG.INT_POWER, K.CFG.ENT_WEIGHT, shifts,
            )
            qual = np.where(sims >= 0.15)[0]
            if len(qual):
                top = qual[np.argsort(-sims[qual])[: K.CFG.N_ANALOG]]
                for t in top:
                    fid = A["rep_fp"][lo_r:hi_r][t]
                    if fid >= 0:
                        analog_ids.append(int(fid))
                        analog_sims.append(float(sims[t]))
                        analog_keys.append(str(A["cand_ik"][fid]))
        # Use 6930-bit analog bits so Tanimoto is dimensionally consistent with
        # the OOF ranker's expected fingerprint space.
        analog_6930 = (
            np.stack([get_candidate_6930_fp(A["cand_smiles"][i]) for i in analog_ids]).astype(np.float32)
            if analog_ids
            else None
        )
        asim = np.array(analog_sims, dtype=np.float32)

        # --- Channel 3: in-silico fragmentation ---
        frag = np.zeros(len(pool), dtype=np.float32)
        for j, ci in enumerate(pool):
            if ci not in frag_cache:
                frag_cache[ci] = fragment_masses_single(A["cand_smiles"][ci])
            frag[j] = explain_score_adduct(
                frag_cache[ci], q_mzs, q_ints, adduct, tol=K.CFG.MZ_TOL
            )

        # --- Channel 4: FPNet ---
        z = A["fpnet"].predict_logits(
            [q_mzs], [q_ints], p_mz, adduct, None, ce_val, mode_str
        )
        pool_6930 = np.stack([get_candidate_6930_fp(s) for s in pool_smiles])
        pool_6930 = pool_6930.astype(np.float32)

        # --- System A: deployed OOF ranker ---
        X = K.assemble_oof_features(
            pool_6930, lv, analog_6930, asim, z, frag,
            A["cand_mass"][pool], m0, p_mz, ce_val,
            1.0 if mode_str.lower().startswith("pos") else -1.0,
            A["cand_sources"][pool],
        )
        p_oof = np.mean([mm.predict_proba(X)[:, 1] for mm in A["models"]], axis=0)

        # --- System B: V30-style physical fixed fusion ---
        w = np.clip(asim, 0, None) if len(asim) else np.zeros(0, np.float32)
        if analog_6930 is not None and len(w):
            inter = analog_6930 @ pool_6930.T
            cs_c = pool_6930.sum(1)
            cs_a = analog_6930.sum(1)
            union = cs_c[None, :] + cs_a[:, None] - inter
            tan = np.where(union > 0, inter / union, 0.0).astype(np.float32)
            analog_score = (tan * (w ** 2)[:, None]).max(0)
        else:
            analog_score = np.zeros(len(pool), dtype=np.float32)
        raw_fp = pool_6930 @ z
        z_fp = (raw_fp - raw_fp.mean()) / (raw_fp.std() if raw_fp.std() > 1e-9 else 1.0)
        d_gated = np.where(
            lv >= 0.10,
            2.0 * lv + np.where(lv >= 0.70, 2.0, 0.0),
            0.0,
        )
        p_fixed = (
            -diffs[pool] / 100.0
            + d_gated
            + 1.5 * analog_score
            + 0.10 * z_fp
        )

        for name, scores in (("oof_ranker", p_oof), ("fixed_fusion", p_fixed)):
            r = rank_of(scores, truth_key, pool_smiles)
            rr = 1.0 / r if 1 <= r <= 25 else 0.0
            results[name]["rr"].append(rr)
            results[name]["hit1"] += int(r == 1)
            results[name]["hit5"] += int(1 <= r <= 5)
            results[name]["hit25"] += int(1 <= r <= 25)

        if (qi + 1) % 10 == 0:
            el = time.time() - t_start
            print(f"  {qi+1:3d}/{len(queries)} | elapsed {el/60:.1f}m | "
                  f"OOF MRR {np.mean(results['oof_ranker']['rr']):.4f} | "
                  f"FIX MRR {np.mean(results['fixed_fusion']['rr']):.4f}", flush=True)

    print("\n" + "=" * 88)
    print("  LOCAL A/B RESULT (official InChIKey14 matching)")
    print("=" * 88)
    n = max(len(results["oof_ranker"]["rr"]), 1)
    print(f"{'System':<22} | {'MRR@25':<9} | {'Hit@1':<8} | {'Hit@5':<8} | {'Hit@25':<8}")
    print("-" * 88)
    for name in ("oof_ranker", "fixed_fusion"):
        d = results[name]
        mrr = float(np.mean(d["rr"])) if d["rr"] else 0.0
        print(f"{name:<22} | {mrr:<9.4f} | {d['hit1']/n*100:<7.1f}% | "
              f"{d['hit5']/n*100:<7.1f}% | {d['hit25']/n*100:<7.1f}%")
    print("-" * 88)
    print(f"Evaluated molecules with truth in pool: {n} / {n_recalled} recalled")

    delta = float(np.mean(results["oof_ranker"]["rr"])) - float(np.mean(results["fixed_fusion"]["rr"]))
    print(f"MRR delta (OOF - fixed fusion): {delta:+.4f}")

    out = ROOT / "artifacts/validation/local_oof_ranker_ab_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "n_evaluated": n,
                "oof_ranker": {
                    "mrr": float(np.mean(results["oof_ranker"]["rr"])),
                    "hit1": results["oof_ranker"]["hit1"] / n,
                    "hit5": results["oof_ranker"]["hit5"] / n,
                    "hit25": results["oof_ranker"]["hit25"] / n,
                },
                "fixed_fusion": {
                    "mrr": float(np.mean(results["fixed_fusion"]["rr"])),
                    "hit1": results["fixed_fusion"]["hit1"] / n,
                    "hit5": results["fixed_fusion"]["hit5"] / n,
                    "hit25": results["fixed_fusion"]["hit25"] / n,
                },
                "mrr_delta": delta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved A/B results to {out}")


if __name__ == "__main__":
    main()
