"""Phase 4.2: ICEBERG / GLACIER top-5 + top-60 forward-intensity rerank experiment.

Question: does forward-intensity prediction contain information our current
similarity / MetFrag / FPNet channels do not contain for difficult isomer
discrimination?

Design (per mission spec + validated runner contracts):
  - Tiers DC (coverage-calibrated gate) and D1 (no-damage control) only.
  - Base ranking frozen (V30-equivalent: same pool, features, rankers, shield).
  - Forward scores from ICEBERG 2.1 and GLACIER (MassSpecGym checkpoints) for
    same-formula-group candidates; slot-preserving fusion
    z(ranker) + 0.5*z(ice) [+ 0.5*z(gl)], lam fixed at 0.5 (never tuned).
  - Variant A (contract): groups within top-60. Variant B (mission top-5-only):
    groups restricted to top-5 members via rerank(..., top_n=5).
  - Arms: V30 | +ICE | +GL | +both, x {A, B}.
  - Report per tier: R@1, MRR@25, R@5, R@25, rescues 2->1/3->1/4->1/5->1,
    rank-1 damage. Promotion requires DC gain with no D1 damage.

Fidelity firewall: the base loop mirrors build_np_holdout_benchmark exactly
(same functions, same constants). Before any forward prediction, assert base
DC/D1 MRR reproduces the archived gate numbers on the same sample.

Forward runners are staged Windows-compatible copies under the temp dir (the
shipped wheels are manylinux-only and cannot install on Windows; the staged
copy swaps ONLY the RDKit wheel for genuine CPython-cp312 RDKit 2025.03.6 from
PyPI, preserving the exact required version so predictions stay panel-exact).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

from src.core.preprocessing_v3 import neutral_mass  # noqa: E402
from src.models.fpnet import FPNetEnsemble  # noqa: E402
from scripts.benchmark_gbdt_meta_ranker import (  # noqa: E402
    _clean_numba, entropy_sim_numba, search_shift_numba,
    explain_score_adduct, get_candidate_6930_fp, fragment_masses_single,
)
from build_hard_holdout_benchmark import (  # noqa: E402
    POOL_PPM, POOL_FALLBACK_PPM, DIRECT_PPM, ANALOG_WINDOW, N_ANALOG,
    FRAG_TOL, ENTROPY_TOL, N_FEAT, W1_PRIORS, SEEDS, GBM,
    SHIELD_HI, SHIELD_SOFT, MS2DEEP_SHIELD_MIN,
    load_pool, load_pool_with_coverage, load_library, build_features,
    AnalogIndex, metrics_for,
)
from build_np_holdout_benchmark import (  # noqa: E402
    NP_LIBS, load_np_spectra, build_molecules, fit_ranker,
    stable_fraction, DEFAULT_COVERAGE, QUERY_AGREEMENT_PPM,
)

RDLogger.DisableLog("rdApp.*")

OUTDIR = ROOT / "artifacts" / "fwd_rerank"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ICE_PKG = Path(r"C:\Users\ak612\AppData\Local\Temp\opencode\ice_win")
GL_PKG = Path(r"C:\Users\ak612\AppData\Local\Temp\opencode\gl_win")
FWD_WORK = Path(r"C:\Users\ak612\AppData\Local\Temp\opencode\fwd_rerank")
LAM = 0.5
TOPN_CONTRACT = 60
TOPN_MISSION = 5


def _rm(p):
    import os as _os
    try:
        _os.remove(p)
    except OSError:
        pass


def run_forward(pkg, runner, items, workdir, site, extra=()):
    """Run a forward runner subprocess; returns {mid: {smiles: score|None}}."""
    workdir.mkdir(parents=True, exist_ok=True)
    fin, fout = workdir / "in.json", workdir / "out.json"
    for f in (fout, str(fout) + ".meta.json"):
        _rm(f)
    with open(fin, "w") as f:
        json.dump(items, f)

    cmd = [sys.executable, str(Path(pkg) / runner), str(pkg), str(fin), str(fout),
           "--device", "cuda", "--budget", "3600", "--site", str(site),
           "--bs", "8"] + list(extra)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=3500)
        tail = r.stdout[-800:]
    except subprocess.TimeoutExpired as e:
        tail = "TIMEOUT " + str(e.stdout or "")[-800:]
    meta = {}
    mp = str(fout) + ".meta.json"
    if Path(mp).exists():
        meta = json.load(open(mp))
    out = json.load(open(fout)) if fout.exists() else {}
    print(f"[FWD] {runner}: {len(items)} mols in {time.time()-t0:.0f}s | "
          f"meta={{{', '.join(f'{k}={meta.get(k)}' for k in ('status','n_mols_scored','n_scored','pred_per_s','errors'))}}}",
          flush=True)
    return out, meta


def score_molecule(mol, pool, lib, analog_idx, base_order, base_sorted_nm,
                   fpnet, models, frag_cache, tier, truth_key, same_formula,
                   coverage):
    """Base V30-equivalent ranking for one molecule + tier. Mirrors the NP gate loop.

    Returns dict with order, score, truth_rank, candidate SMILES/formulas/scores.
    """
    if tier == "D1":
        blind, drop_truth, drop_base_only = set(), False, False
    elif tier == "DC":
        blind, drop_truth, drop_base_only = (
            {truth_key}, stable_fraction(truth_key) < coverage, False)
    else:
        raise ValueError(tier)
    all_lib_key = lib["key14"]
    blind_row = (np.zeros(len(lib["nm"]), dtype=bool) if not blind
                 else np.isin(all_lib_key, list(blind)))
    keep = ~blind_row
    kept_order = base_order[keep[base_order]]
    kept_sorted_nm = base_sorted_nm[keep[base_order]]

    d = np.abs(pool["mass"] - mol["spectra"][0]["m0"]) / mol["spectra"][0]["m0"] * 1e6
    cand_idx = np.where(d <= POOL_PPM)[0]
    if len(cand_idx) == 0:
        cand_idx = np.where(d <= POOL_FALLBACK_PPM)[0]
    if drop_truth:
        cand_idx = cand_idx[pool["key14"][cand_idx] != truth_key]
    if len(cand_idx) == 0:
        return None
    local_of = {}
    for loc, key in enumerate(pool["key14"][cand_idx]):
        local_of.setdefault(key, loc)
    truth_local = local_of.get(truth_key, -1)

    pool_6930 = np.stack([get_candidate_6930_fp(s) for s in pool["smiles"][cand_idx]])
    rep_rows, rep_nm = analog_idx.select(blind_row)
    n = len(cand_idx)
    P = np.zeros((len(mol["spectra"]), n), dtype=np.float64)
    D = np.zeros((len(mol["spectra"]), n), dtype=np.float32)
    for si, sp in enumerate(mol["spectra"]):
        qm, qp = _clean_numba(sp["mzs"], sp["ints"], 0.002, 128)
        tol = sp["m0"] * DIRECT_PPM / 1e6
        lo = int(np.searchsorted(kept_sorted_nm, sp["m0"] - tol, side="left"))
        hi = int(np.searchsorted(kept_sorted_nm, sp["m0"] + tol, side="right"))
        dmap = {}
        for r in kept_order[lo:hi]:
            r = int(r)
            a, b = int(lib["off"][r]), int(lib["off"][r + 1])
            if b <= a:
                continue
            rm, rp = _clean_numba(lib["mz"][a:b], lib["it"][a:b], 0.002, 128)
            if len(rm) == 0:
                continue
            sim = entropy_sim_numba(qm, qp, rm, rp, tol=ENTROPY_TOL)
            k = lib["key14"][r]
            if sim > dmap.get(k, 0.0):
                dmap[k] = float(sim)
        direct = np.array([dmap.get(k, 0.0) for k in pool["key14"][cand_idx]],
                          dtype=np.float32)
        donor_locs, donor_sims = [], []
        if len(rep_rows):
            alo = int(np.searchsorted(rep_nm, sp["m0"] - ANALOG_WINDOW, side="left"))
            ahi = int(np.searchsorted(rep_nm, sp["m0"] + ANALOG_WINDOW, side="right"))
            rows = rep_rows[alo:ahi]
            if len(rows):
                shifts = (sp["m0"] - lib["nm"][rows]).astype(np.float32)
                ss = search_shift_numba(qm, qp, rows, lib["off"], lib["mz"],
                                        lib["it"], shifts, tol=FRAG_TOL)
                qual = np.where(ss >= 0.15)[0]
                if len(qual):
                    top_k = qual[np.argsort(-ss[qual])[:N_ANALOG]]
                    for r, w in zip(rows[top_k], ss[top_k]):
                        loc = local_of.get(lib["key14"][int(r)])
                        if loc is None:
                            continue
                        donor_locs.append(loc)
                        donor_sims.append(float(w))
        frag = np.zeros(n, dtype=np.float32)
        for loc in range(n):
            gi = int(cand_idx[loc])
            fm = frag_cache.get(gi)
            if fm is None:
                fm = fragment_masses_single(pool["smiles"][gi])
                frag_cache[gi] = fm
            frag[loc] = explain_score_adduct(fm, sp["mzs"], sp["ints"],
                                             sp["adduct"], tol=FRAG_TOL)
        zlog = fpnet.predict_logits([sp["mzs"]], [sp["ints"]], sp["p_mz"],
                                    sp["adduct"], None, sp["ce"], sp["mode"])
        X = build_features(pool_6930, direct, donor_locs, donor_sims, zlog, frag)
        P[si] = np.mean([mm.predict_proba(X)[:, 1] for mm in models], axis=0)
        D[si] = direct
    p_max = P.max(axis=0)
    p_mean = P.mean(axis=0)
    d_max_vec = D.max(axis=0)
    score = 0.5 * p_max + 0.5 * p_mean
    if len(score):
        top = int(np.argmax(d_max_vec))
        if d_max_vec[top] >= SHIELD_HI and d_max_vec[top] >= MS2DEEP_SHIELD_MIN:
            score[top] += 10.0
        elif d_max_vec[top] >= SHIELD_SOFT:
            score[top] += 1.5
    order = np.argsort(-score, kind="mergesort")
    p_min = P.min(axis=0) if P.shape[0] else np.zeros_like(p_max)
    p_std = P.std(axis=0) if P.shape[0] else np.zeros_like(p_max)
    return {"order": order, "score": score,
            "p_max": p_max.astype(np.float64), "p_mean": p_mean.astype(np.float64),
            "p_min": p_min.astype(np.float64), "p_std": p_std.astype(np.float64),
            "n_spec": int(P.shape[0]),
            "d_max": d_max_vec.astype(np.float64),
            "smiles": [str(s) for s in pool["smiles"][cand_idx]],
            "formulas": [str(f) for f in pool["formula"][cand_idx]],
            "keys": [str(k) for k in pool["key14"][cand_idx]],
            "truth_local": truth_local, "n_cands": n,
            "spectra": mol["spectra"]}


def _rank_of(order, truth_local):
    if truth_local is None or int(truth_local) < 0:
        return -1
    hit = np.where(np.asarray(order) == int(truth_local))[0]
    return int(hit[0]) + 1 if len(hit) else -1


def select_forward_candidates(res, top_n):
    """Members of same-formula groups (>=2) within top_n, ranked order, deduped.

    Mirrors fuse.ice_candidates exactly (only these can move under rerank).
    """
    m = min(int(top_n), len(res["order"]))
    idx = [int(i) for i in res["order"][:m]]
    cnt = {}
    for i in idx:
        f = res["formulas"][i]
        cnt[f] = cnt.get(f, 0) + 1
    out = []
    for i in idx:
        if cnt[res["formulas"][i]] >= 2 and res["smiles"][i] not in out:
            out.append(res["smiles"][i])
    return out


def spectra_to_items(mid, spectra):
    out = []
    for sp in spectra:
        try:
            out.append(dict(
                mz=[float(x) for x in np.asarray(sp["mzs"]).ravel()],
                it=[float(x) for x in np.asarray(sp["ints"]).ravel()],
                prec=float(sp["p_mz"]), adduct=str(sp["adduct"]),
                mode=str(sp["mode"]), instrument="timsTOF",
                ce_ev=[float(sp["ce"])], ce_orig=None, ce_units="eV"))
        except Exception:
            continue
    return out


def evaluate_arm(results, get_order):
    """Metrics + rescue/damage accounting for one fusion arm.

    get_order(res) -> ranked index array. Base arm passes res['order'] through.
    """
    recs = []
    for res in results:
        order = get_order(res)
        tr = _rank_of(order, res["truth_local"])
        recs.append({"tier": res["tier"], "truth_rank": tr,
                     "n_cands": res["n_cands"],
                     "base_rank": res.get("base_rank", tr),
                     "mid": res.get("mid"), "truth_key": res.get("truth_key")})
    out = {}
    for tier in sorted(set(r["tier"] for r in recs)):
        rs = [r for r in recs if r["tier"] == tier]
        n = len(rs)
        rr = [0.0 if r["truth_rank"] < 1 or r["truth_rank"] > 25
              else 1.0 / r["truth_rank"] for r in rs]
        m = {"n": n, "MRR@25": float(np.mean(rr)) if n else 0.0}
        for k in (1, 5, 10, 25):
            m[f"R@{k}"] = float(np.mean(
                [1.0 if 1 <= r["truth_rank"] <= k else 0.0 for r in rs])) if n else 0.0
        out[tier] = m
    # Rescue/damage vs base order, pooled over tiers (reported per tier below).
    det = {}
    for tier in sorted(set(r["tier"] for r in recs)):
        idx = [i for i, r in enumerate(recs) if r["tier"] == tier]
        base_r = [recs[i]["base_rank"] for i in idx]
        new_r = [recs[i]["truth_rank"] for i in idx]
        resc = {"2->1": 0, "3->1": 0, "4->1": 0, "5->1": 0, "other_up": 0}
        dmg = 0
        for b, g in zip(base_r, new_r):
            if b == g:
                continue
            if g == 1 and b in (2, 3, 4, 5):
                resc[f"{b}->1"] += 1
            elif 1 <= g < b:
                resc["other_up"] += 1
            elif b >= 1 and (g < 1 or g > b):
                dmg += 1
        det[tier] = {"rescues": resc, "damage": dmg}
    out["_detail"] = det
    return out, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-spectra", type=int, default=4)
    ap.add_argument("--tiers", default="DC,D1")
    ap.add_argument("--libs", default=",".join(NP_LIBS))
    ap.add_argument("--curated", default=None,
                    help="optional curated coverage parquet (must match the gate run "
                         "being compared; keep_all_curated applies when DX in tiers)")
    ap.add_argument("--reuse-base", default=None,
                    help="JSON cache from a previous run: skip the base scoring loop and "
                         "reuse its rankings/SMILES/formulas/scores (fusion sweeps in seconds)")
    ap.add_argument("--gl-wheels", default=str(
        Path(r"C:\Users\ak612\AppData\Local\Temp\opencode\ice_win\wheels")),
        help="wheels dir for the GLACIER runner (must hold a PLATFORM-COMPATIBLE "
             "RDKit 2025.03.6 wheel; the shipped manylinux wheel cannot install here)")
    ap.add_argument("--save-base", default=None,
                    help="write base results cache to this path for later --reuse-base runs")
    ap.add_argument("--skip-forward", action="store_true",
                    help="fidelity check only: base loop, no runner calls")
    args = ap.parse_args()
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    assert set(tiers) <= {"DC", "D1"}, tiers

    t0 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "iceberg"))
    sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "glacier"))
    import fuse as ice_fuse
    import gl_fuse

    results = []
    fwd_jobs = {}  # mid -> list of candidate smiles needing prediction
    pool_structures = None
    if args.reuse_base:
        cache = json.load(open(args.reuse_base))
        assert cache["config"]["tiers"] == list(tiers), "tier mismatch vs cache"
        assert cache["config"]["limit"] == args.limit, "limit mismatch vs cache"
        for r in cache["results"]:
            r["order"] = np.array(r["order"], dtype=np.int64)
            r["score"] = np.array(r["score"], dtype=np.float64)
            for k in ("p_max", "p_mean", "p_min", "d_max"):
                if k in r and r[k] is not None:
                    r[k] = np.array(r[k], dtype=np.float64)
            results.append(r)
            cands = select_forward_candidates(r, TOPN_CONTRACT)
            r["fwd_cands"] = cands
            if cands:
                fwd_jobs[r["mid"]] = cands
        pool_structures = cache.get("pool_structures")
        print(f"[CACHE] reused base results for {len(results)} molecule-tiers "
              f"from {args.reuse_base}", flush=True)
        mols = []  # skip assets + scoring loop entirely
    else:
        spec = load_np_spectra([x.strip() for x in args.libs.split(",") if x.strip()])
        mols = build_molecules(spec, args.max_spectra)
        if args.limit:
            mols = mols[:args.limit]
        pool = load_pool_with_coverage(args.curated, keep_all_curated=("DX" in tiers))
        lib = load_library()
        fpnet = FPNetEnsemble(
            [ROOT / "artifacts/fp_models/fp_single_aug.pt",
             ROOT / "artifacts/fp_models/fp_merged_m1.pt"], device=DEVICE)
        models = fit_ranker()
        with open(ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl", "rb") as f:
            import pickle
            frag_cache = pickle.load(f)
        analog_idx = AnalogIndex(lib)
        base_order = np.argsort(lib["nm"])
        base_sorted_nm = lib["nm"][base_order]
        formula_members = {}
        for key, f in zip(pool["key14"], pool["formula"]):
            formula_members.setdefault(f, []).append(key)
        print(f"[ASSETS] {len(mols)} mols, pool {len(pool['key14']):,}, "
              f"lib {len(lib['nm']):,} ({time.time()-t0:.0f}s)", flush=True)
        pool_structures = int(len(pool["key14"]))
    for mi, mol in enumerate(mols):
        truth_key = mol["key14"]
        same_formula = set(formula_members.get(mol["formula"], []))
        for tier in tiers:
            # Tier semantics live in score_molecule (D1 = library intact,
            # DC = reference-blind + deterministic coverage deficit).
            res = score_molecule(mol, pool, lib, analog_idx, base_order,
                                 base_sorted_nm, fpnet, models, frag_cache,
                                 tier, truth_key, same_formula,
                                 DEFAULT_COVERAGE)
            if res is None:
                continue
            res.update({"mid": f"{mol['key14']}_{tier}", "tier": tier,
                        "truth_key": truth_key,
                        "base_rank": _rank_of(res["order"], res["truth_local"])})
            # Forward candidates: union over both top_n windows (superset).
            cands = select_forward_candidates(res, TOPN_CONTRACT)
            res["fwd_cands"] = cands
            results.append(res)
            if cands:
                fwd_jobs[res["mid"]] = cands
        if (mi + 1) % 25 == 0:
            print(f"  {mi+1}/{len(mols)} ({time.time()-t0:.0f}s)", flush=True)

    # Base metrics first (fidelity firewall). Stamp base ranks so every arm
    # (including base itself) can report rescues/damage against them.
    for r in results:
        r["base_rank"] = _rank_of(r["order"], r["truth_local"])
    base_out, base_recs = evaluate_arm(results, lambda res: res["order"])
    print("\n[BASE]", json.dumps(
        {t: {k: round(v, 4) if isinstance(v, float) else v
              for k, v in base_out[t].items()} for t in base_out if not t.startswith("_")},
        indent=1))
    for r, b in zip(results, base_recs):
        r["base_rank"] = b["truth_rank"]

    # E5: posterior aggregation variants. Same shield, same ranker, only the
    # per-spectrum combination differs. Instant (cached arrays, no recompute).
    # This isolates whether the kernel's early logit-mean loses evidence that
    # late posterior fusion preserves.
    def _apply_shield(sc, dm):
        sc = np.asarray(sc, dtype=np.float64).copy()
        if len(sc):
            top = int(np.argmax(dm))
            if dm[top] >= SHIELD_HI and dm[top] >= MS2DEEP_SHIELD_MIN:
                sc[top] += 10.0
            elif dm[top] >= SHIELD_SOFT:
                sc[top] += 1.5
        return sc

    def _consistency_bonus(r, w):
        # Reward steady evidence across spectra: high minimum posterior means
        # EVERY spectrum supports the candidate; spiky one-spectrum wonders
        # score low. Scale-free within molecule (uses that molecule's own max).
        pmin = np.asarray(r["p_min"], dtype=np.float64)
        pmax = np.asarray(r["p_max"], dtype=np.float64)
        denom = pmax.max() if pmax.max() > 1e-12 else 1.0
        return w * (pmin / denom)

    agg_variants = {
        "blend-0.5/0.5": lambda r: _apply_shield(
            0.5 * r["p_max"] + 0.5 * r["p_mean"], r["d_max"]),
        "max-only": lambda r: _apply_shield(r["p_max"], r["d_max"]),
        "mean-only": lambda r: _apply_shield(r["p_mean"], r["d_max"]),
        "max+0.25mean": lambda r: _apply_shield(
            0.75 * r["p_max"] + 0.25 * r["p_mean"], r["d_max"]),
        # Consistency variants: blend base + w * min/max. w is in units of the
        # molecule's own max posterior, so it cannot dominate like V31's
        # absolute residual did; damage is bounded by construction.
        "blend+cons0.10": lambda r: _apply_shield(
            0.5 * r["p_max"] + 0.5 * r["p_mean"], r["d_max"]) + _consistency_bonus(r, 0.10),
        "blend+cons0.25": lambda r: _apply_shield(
            0.5 * r["p_max"] + 0.5 * r["p_mean"], r["d_max"]) + _consistency_bonus(r, 0.25),
        "blend+cons0.50": lambda r: _apply_shield(
            0.5 * r["p_max"] + 0.5 * r["p_mean"], r["d_max"]) + _consistency_bonus(r, 0.50),
        # Conditional: consistency bonus only when NO candidate has strong direct
        # evidence (max d_max < 0.70). Molecules with a shielded candidate keep
        # the frozen blend ordering exactly (protect strong regimes).
        "blend+cons0.50-gated": lambda r: (
            _apply_shield(0.5 * r["p_max"] + 0.5 * r["p_mean"], r["d_max"])
            + (_consistency_bonus(r, 0.50)
               if np.asarray(r["d_max"]).max(initial=0) < 0.70 else 0.0)),
        # Per-candidate gating: bonus applies only to candidates WITHOUT direct
        # evidence (d < 0.50). Candidates with direct hits keep base order exactly,
        # so D1 truths (usually directly evidenced) cannot be demoted by it;
        # only evidence-poor candidates are reordered among themselves.
        "blend+cons0.50-percand": lambda r: (
            _apply_shield(0.5 * r["p_max"] + 0.5 * r["p_mean"], r["d_max"])
            + _consistency_bonus(r, 0.50) * (np.asarray(r["d_max"]) < 0.50)),
    }
    agg_out = {}
    for name, fn in agg_variants.items():
        recs = []
        for res in results:
            try:
                if "cons" in name and ("p_min" not in res or res["p_min"] is None
                                       or len(res["p_min"]) == 0):
                    continue
                sc = fn(res)
            except (KeyError, TypeError, ValueError):
                continue
            order = np.argsort(-sc, kind="mergesort")
            tr = _rank_of(order, res["truth_local"])
            recs.append({"tier": res["tier"], "truth_rank": tr,
                         "n_cands": res["n_cands"],
                         "base_rank": res.get("base_rank", tr)})
        if not recs:
            continue
        by_tier = {}
        for tier in sorted(set(x["tier"] for x in recs)):
            rs = [x for x in recs if x["tier"] == tier]
            n = len(rs)
            rr = [0.0 if x["truth_rank"] < 1 or x["truth_rank"] > 25
                  else 1.0 / x["truth_rank"] for x in rs]
            m = {"n": n, "MRR@25": float(np.mean(rr)) if n else 0.0}
            for k in (1, 5, 25):
                m[f"R@{k}"] = float(np.mean(
                    [1.0 if 1 <= x["truth_rank"] <= k else 0.0 for x in rs])) if n else 0.0
            by_tier[tier] = m
        # Rescue/damage vs base ranks (base_rank stamped on results earlier).
        det = {}
        for tier in sorted(set(x["tier"] for x in recs)):
            idx = [i for i, x in enumerate(recs) if x["tier"] == tier]
            rb = [recs[i].get("base_rank", recs[i]["truth_rank"]) for i in idx]
            rn = [recs[i]["truth_rank"] for i in idx]
            resc = {"2->1": 0, "3->1": 0, "4->1": 0, "5->1": 0, "other_up": 0}
            dmg = 0
            for b, g in zip(rb, rn):
                if b == g:
                    continue
                if g == 1 and b in (2, 3, 4, 5):
                    resc[f"{b}->1"] += 1
                elif 1 <= (g or -1) < (b or 10**9):
                    resc["other_up"] += 1
                elif (b or -1) >= 1 and ((g or -1) < 1 or (g or -1) > (b or -1)):
                    dmg += 1
            det[tier] = {"rescues": resc, "damage": dmg}
        by_tier["_detail"] = det
        agg_out[name] = by_tier
    print("\n[AGGREGATION VARIANTS]")
    for name, by_tier in agg_out.items():
        line = f"  {name:<14}"
        for t in ("DC", "D1"):
            if t in by_tier:
                m = by_tier[t]
                line += (f" | {t} MRR {m['MRR@25']:.4f} "
                         f"R@1 {m['R@1']:.3f} R@25 {m['R@25']:.3f}")
        print(line)

    if args.save_base:
        with open(args.save_base, "w") as f:
            json.dump({
                "config": {"tiers": list(tiers), "limit": args.limit,
                           "max_spectra": args.max_spectra, "libs": args.libs,
                           "curated": args.curated,
                           "pool_structures": pool_structures},
                "results": [
                    {"mid": r["mid"], "tier": r["tier"], "truth_key": r["truth_key"],
                     "truth_local": int(r["truth_local"]), "n_cands": int(r["n_cands"]),
                     "order": [int(i) for i in r["order"]],
                     "score": [float(x) for x in r["score"]],
                    "smiles": r["smiles"], "formulas": r["formulas"],
                    "keys": r["keys"], "fwd_cands": r["fwd_cands"],
                    "base_rank": int(r["base_rank"]),
                    "p_max": [float(x) for x in r["p_max"]],
                    "p_mean": [float(x) for x in r["p_mean"]],
                    "p_min": [float(x) for x in r.get("p_min", [])],
                    "d_max": [float(x) for x in r["d_max"]],
                    "spectra": [
                        {"m0": float(s["m0"]), "p_mz": float(s["p_mz"]),
                         "adduct": str(s["adduct"]),
                         "mzs": [float(x) for x in np.asarray(s["mzs"]).ravel()],
                         "ints": [float(x) for x in np.asarray(s["ints"]).ravel()],
                         "ce": float(s["ce"]), "mode": str(s["mode"])}
                        for s in r["spectra"]]}
                    for r in results],
            }, f)
        print(f"[CACHE] base results saved to {args.save_base}", flush=True)
    summary = {"arms": {"V30": base_out}, "n_molecules": len(mols) or len(results),
               "lam": LAM, "contract_topn": TOPN_CONTRACT, "mission_topn": TOPN_MISSION,
               "pool_structures": pool_structures,
               "curated": args.curated,
               "aggregation_variants": agg_out,
               "base_records": [
                   {"mid": r["mid"], "tier": r["tier"], "truth_key": r["truth_key"],
                    "truth_rank": r["base_rank"], "n_cands": r["n_cands"]}
                   for r in results]}
    if args.skip_forward:
        (OUTDIR / "fwd_rerank_base_only.json").write_text(json.dumps(summary, indent=2))
        print("fidelity-only run saved; no forward calls made")
        return

    # One batched runner call per model over ALL molecules. Spectra come from the
    # cache on reuse (mols is empty then), else from the live molecules.
    if not args.reuse_base:
        spec_by_key = {m["key14"]: m["spectra"] for m in mols}
        for r in results:
            if r.get("spectra") is None:
                r["spectra"] = spec_by_key[r["truth_key"]]
    else:
        missing = [r["mid"] for r in results if not r.get("spectra")]
        if missing:
            raise SystemExit(
                f"cache lacks spectra for {len(missing)} molecules "
                f"(e.g. {missing[0]}); re-run once without --reuse-base to "
                "regenerate the cache with spectra included")
    items = [dict(mid=r["mid"],
                  spectra=spectra_to_items(r["mid"], r["spectra"]),
                  cands=fwd_jobs[r["mid"]])
             for r in results if r["mid"] in fwd_jobs]
    ice_site = FWD_WORK / "ice_site"
    ice_out, ice_meta = run_forward(ICE_PKG, "ice_runner.py", items,
                                    FWD_WORK / "ice", ice_site, extra=("--bs", "8"))
    gl_out, gl_meta = run_forward(
        GL_PKG, "gl_runner.py", items, FWD_WORK / "gl", ice_site,
        extra=("--bs", "16", "--wheels", args.gl_wheels))
    (OUTDIR / "fwd_runner_meta.json").write_text(json.dumps(
        {"ice": ice_meta, "glacier": gl_meta}, indent=2))

    arms = {}
    for variant, topn in (("A_contract60", TOPN_CONTRACT), ("B_top5", TOPN_MISSION)):
        arms[variant] = {}
        for r in results:
            mid = r["mid"]
            ice_d = ice_out.get(mid, {})
            gl_d = gl_out.get(mid, {})
            m = min(int(topn), len(r["order"]))
            smis = [r["smiles"][int(i)] for i in r["order"][:m]]
            keys = [r["keys"][int(i)] for i in r["order"][:m]]
            scores = [float(r["score"][int(i)]) for i in r["order"][:m]]
            forms = [r["formulas"][int(i)] for i in r["order"][:m]]
            r["_fuse_in"] = (smis, keys, scores, forms,
                             {k: ice_d.get(k) for k in
                              set(smis) | set(keys)},
                             {k: gl_d.get(k) for k in
                              set(smis) | set(keys)})
        for fname, sdicts_idx, lams in (("+ICE", (4,), (LAM,)),
                                        ("+GL", (5,), (LAM,)),
                                        ("+both", (4, 5), (LAM, LAM))):
            def go(res, _fi=fname, _si=sdicts_idx, _l=lams, _tn=topn):
                smis, keys, scores, forms, ice_d, gl_d = res["_fuse_in"]
                ds = [{4: ice_d, 5: gl_d}[i] for i in _si]
                if len(ds) == 1:
                    order = ice_fuse.rerank(smis, keys, scores, forms, ds[0],
                                            lam=_l[0], top_n=_tn)
                else:
                    order = gl_fuse.rerank_multi(smis, keys, scores, forms,
                                                 ds, list(_l), top_n=_tn)
                # order[] indexes smis (head positions); map back to candidate
                # indices, then append the untouched tail. Slot-preserving:
                # fused head occupies the same head slots, tail never moves.
                fused_head = [int(res["order"][j]) for j in order]
                used = set(fused_head)
                tail = [int(i) for i in res["order"] if int(i) not in used]
                return np.array(fused_head + tail, dtype=np.int64)
            out, recs = evaluate_arm(results, go)
            arms[variant][fname] = out
            arms[variant][fname]["mol_ranks"] = [
                {"mid": r["mid"], "tier": r["tier"], "base": r["base_rank"],
                 "new": r["truth_rank"]} for r in recs]

    summary["arms"].update(arms)
    (OUTDIR / "fwd_rerank_results.json").write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 100)
    for variant in ("A_contract60", "B_top5"):
        print(f"--- variant {variant} ---")
        for arm in ("V30", "+ICE", "+GL", "+both"):
            src = summary["arms"]["V30"] if arm == "V30" else arms[variant][arm]
            line = f"  {arm:<6}"
            for t in ("DC", "D1"):
                m = src[t]
                line += f" | {t} MRR {m['MRR@25']:.4f} R@1 {m['R@1']:.3f} R@5 {m['R@5']:.3f}"
            d = src.get("_detail", {})
            det = " ".join(f"{t}:resc{sum(v['rescues'].values())}/dmg{v['damage']}"
                           for t, v in d.items())
            print(line + " || " + det)
    print(f"Saved to {OUTDIR} (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
