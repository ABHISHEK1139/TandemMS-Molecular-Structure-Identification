"""Natural-product holdout benchmark: the distribution-matched evaluation set.

Two independent mismatches were found in the previous benchmark, which together
explain why it scored 0.649 while the competition scores 0.314.

    Mismatch 1 - coverage.  Every one of its 450 queries had its truth present
    in the candidate pool BY CONSTRUCTION, because queries were drawn from pool
    structures. The competition draws test molecules from natural samples, and
    Class 3 molecules are by definition absent from PubChem, so a large share of
    test truths are unreachable. An unconditional pipeline can never see this.

    Mismatch 2 - chemistry.  234 of the 450 queries (52%) came from
    `enveda-180`, the synthetic drug-like screening library, and NONE came from
    a natural-product library. The competition is natural products from plants,
    mammals and microbes: larger, more oxygenated, more stereocentres, far
    sparser in databases, and much harder to retrieve and order.

This benchmark fixes both. Queries come from the only natural-product sources in
the training data:

    enveda-np-examples   250 structures, 1,184 spectra  (organizers describe
                         this as the closest library to the test set)
    masaryk               363 structures,   652 spectra

Combined: 613 structures, 1,836 spectra, median 2 spectra per molecule, median
precursor m/z 353, 79% positive / 21% negative. The test set has median 3
spectra per molecule, median precursor m/z 348, and 81% / 19%. These populations
match on every axis that is measurable.

Unlike the previous benchmark, scoring is per MOLECULE with spectra aggregated,
because the competition scores per molecule and supplies several spectra each.

Four tiers, each removing more evidence:

    D1  reference-visible   library intact. Guards the strong Class-1 system.
    D2  reference-blind     all reference spectra of the truth removed.
    D3  formula-blind       D2 plus all reference spectra of every structure
                            sharing the truth's formula. No isomer has spectral
                            evidence.
    D4  structure-blind     D3 plus the truth removed from the candidate pool.
                            Nothing can find this by retrieval; it measures the
                            de-novo coverage ceiling and is expected to be near
                            zero, which is the point: it quantifies how much of
                            the competition is unreachable by any retrieval method.
    DC  coverage-calibrated D2, plus the truth removed from the candidate pool
                            for a fixed random fraction of molecules. This is the
                            tier whose absolute level is comparable to the
                            competition, because it reproduces the coverage deficit
                            that separates the benchmark from the leaderboard.

Why DC exists. With D2 at ~0.70 and Kaggle at 0.314, the implied fraction of
test molecules whose true structure is absent from the candidate pool is about
1 - 0.314/0.70 = 0.55. That single number, not ordering quality, is the largest
term in the competition score. DC simulates it directly by removing the truth
from the pool for a deterministic 55% of molecules (--coverage), so the tier
lands near 0.31 and any measured delta becomes comparable to a real submission.

D1 is deliberately degenerate for these molecules: their own spectra are in the
retrieval library, so D1 partly measures matching a spectrum to itself. D2 and DC
are the informative tiers.

Outputs under artifacts/np_holdout/.
"""
from __future__ import annotations

import argparse
import json
import pickle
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
sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))
sys.path.insert(0, str(ROOT / "scripts"))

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
    load_pool, load_pool_with_coverage, load_library, analog_representatives, molecular_formula, metrics_for,
    build_features, AnalogIndex, window_sizes, competition_window_sizes, match_query_difficulty,
)

RDLogger.DisableLog("rdApp.*")

OUTDIR = ROOT / "artifacts/np_holdout"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Population for the difficulty-matched gate. Excludes the two large synthetic
# screening libraries (enveda-180, drug_plus) and pluskal_ms2, which is MSnLib
# commercial-compound data, because the competition is natural products. The
# remaining libraries are natural-product-relevant (GNPS, MoNA, MassBank, msdial,
# RIKEN, spectraverse, Masaryk, enveda-np-examples) and, critically, supply 13,134
# structures at or above the competition's median mass-window crowding of 99
# candidates, which the 613-molecule pure-NP population cannot reach.
NP_LIBS = ["masaryk", "enveda-np-examples", "gnps", "spectraverse", "riken",
           "massbank", "mona", "msdial"]
TIERS = ("D1", "D2", "D3", "D4", "DC", "DX")
RECALL_KS = (1, 5, 10, 25, 100, 500)

# Fraction of molecules whose truth is removed from the candidate pool in the
# coverage-calibrated tier. 0.55 is inferred from 1 - 0.314/0.70, i.e. the share
# of competition molecules whose structure appears to be absent from the pool.
DEFAULT_COVERAGE = 0.55

# Sources that existed before the coverage expansion. Tier DX removes the truth
# from these but lets a curated expansion source supply it.
BASE_SOURCES = ("COCONUT", "TRAIN", "CHEBI_LIPIDMAPS")

SPEC_COLS = ["inchikey14", "ingest_lib", "normalized_smiles", "molecular_formula",
             "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct",
             "ionization_mode", "collision_energy_ev"]


def load_np_spectra(libs=None):
    if libs is None:
        libs = NP_LIBS
    return pq.read_table(ROOT / "dataset/train.parquet", columns=SPEC_COLS,
                         filters=[("ingest_lib", "in", libs)]).to_pandas()


# A gate query must be self-consistent: at least one of its spectra must agree
# with its labeled structure within the retrieval fallback window. Training
# libraries contain mislabeled spectra (e.g. GNPS [M+Na]+ precursor whose neutral
# mass is 54,000 ppm from its labeled structure); such queries can never retrieve
# their truth at any tier, so they contribute pure noise rather than signal about
# ranking or rescue quality. The competition test set is curated with known
# ground truth, so self-consistent queries are the faithful population.
QUERY_AGREEMENT_PPM = 30.0


def build_molecules(spec: pd.DataFrame, max_spectra: int,
                    require_agreement_ppm: float = QUERY_AGREEMENT_PPM):
    """Group spectra by structure, exactly as the competition groups by molecule.

    Spectra are ranked by mass agreement with the labeled structure (not by raw
    precursor m/z), so the kept spectra are the ones capable of retrieving the
    truth. Molecules with no spectrum within `require_agreement_ppm` are dropped
    as mislabeled; the count is reported by the caller via the returned list
    (compare against the input group count).
    """
    mols = []
    for key, grp in spec.groupby("inchikey14", sort=True):
        smiles = str(grp["normalized_smiles"].iloc[0])
        try:
            exact = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles))
        except Exception:
            continue
        if not np.isfinite(exact) or exact <= 0:
            continue
        scored = []
        for _, r in grp.iterrows():
            m0 = neutral_mass(float(r["precursor_mz"]), str(r["adduct"]))
            if m0 is None or not np.isfinite(m0) or m0 <= 0:
                continue
            ppm = abs(m0 - exact) / exact * 1e6
            scored.append((ppm, float(m0), r))
        if not scored:
            continue
        best_ppm = min(s[0] for s in scored)
        if best_ppm > require_agreement_ppm:
            continue
        scored.sort(key=lambda t: t[0])
        spectra = []
        for ppm, m0, r in scored[:max_spectra]:
            ce = r["collision_energy_ev"]
            try:
                ce = float(np.mean(np.atleast_1d(ce)))
            except Exception:
                ce = 25.0
            spectra.append({
                "m0": float(m0),
                "p_mz": float(r["precursor_mz"]),
                "adduct": str(r["adduct"]),
                "mzs": np.asarray(r["ms2_mzs"], dtype=np.float32),
                "ints": np.asarray(r["ms2_normalized_intensities"], dtype=np.float32),
                "ce": ce,
                "mode": str(r["ionization_mode"]),
            })
        if not spectra:
            continue
        mols.append({
            "key14": str(key),
            "smiles": smiles,
            "formula": str(r["molecular_formula"]) if r["molecular_formula"] else molecular_formula(smiles),
            "lib": str(grp["ingest_lib"].iloc[0]),
            "spectra": spectra,
            "query_ppm": float(best_ppm),
        })
    return mols


def stable_fraction(key: str) -> float:
    """Deterministic per-molecule value in [0,1), independent of run and order.

    Ties a molecule's pool-drop decision to its identity, so the coverage-calibrated
    tier is reproducible and the same molecules are dropped on every rerun.
    """
    import hashlib
    h = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def fit_ranker():
    z = np.load(ROOT / "artifacts/ranker_public/rank_train.npz")
    X, y, m = z["X"][:, :N_FEAT], z["Y"], z["M"]
    models = []
    for w1 in W1_PRIORS:
        W = np.where(m == 0, w1, 1.0 - w1)
        for sd in SEEDS:
            p = dict(GBM)
            p["random_state"] = sd
            models.append(HistGradientBoostingClassifier(**p).fit(X, y, sample_weight=W))
    return models


# V34 gated-rescue grid. T = base top-1 posterior below which the base ranking
# counts as uncertain; INSERT = 1-indexed rank the rescued candidate takes.
# Primary (pre-committed, not tuned): T=0.5, INSERT=5. The rest is reported for
# robustness only.
RESCUE_T_GRID = (0.3, 0.5, 0.7)
RESCUE_INSERT_GRID = (3, 5, 10)
# Margin grid: 0.0 = tail FPNet must strictly beat base top-1 FPNet (conservative,
# fires almost never because the base top-1 is usually already the FPNet winner);
# NEG = no margin requirement, fire on base uncertainty alone (tests whether the
# rank-5 insertion asymmetry alone carries the rescue).
RESCUE_MARGIN_GRID = (0.0, -1.0)
RESCUE_PRIMARY_TAG = "T0.5_I5_M0.0"


def _rescue_tag(t_thr, ins, margin):
    m = "MNEG" if margin < 0 else f"M{margin}"
    return f"T{t_thr}_I{ins}_{m}"


def apply_rescue_gate(score, order, fp_mol, is_tail, base_keys, cand_keys,
                      d_top, top_pos, truth_local, t_thr, insert_rank,
                      margin=0.0):
    """One gated tail rescue. Returns (fired, gated_truth_rank, detail).

    Moves the single best tail FPNet-Bayes candidate to `insert_rank` (1-indexed)
    iff the gate fires; otherwise the ranking is untouched. Moving rather than
    copying keeps the list a permutation, so damage is bounded to one-position
    shifts of the candidates between the insert point and the tail candidate's
    old position. Never touches ranks above `insert_rank`.
    """
    detail = {"reason": "no-tail-candidate"}
    tail_pos = np.flatnonzero(is_tail)
    if len(tail_pos) == 0:
        return False, _rank_of(order, truth_local), detail
    # Genuinely new structures only: skip tail rows duplicating a base key.
    novel = [int(p) for p in tail_pos if str(cand_keys[int(p)]) not in base_keys]
    if not novel:
        detail = {"reason": "tail-duplicates-base-only"}
        return False, _rank_of(order, truth_local), detail
    if d_top >= SHIELD_SOFT:
        detail = {"reason": "direct-shield-active"}
        return False, _rank_of(order, truth_local), detail
    base_top1 = float(score[int(top_pos)])
    if base_top1 >= t_thr:
        detail = {"reason": "base-confident", "base_top1": base_top1}
        return False, _rank_of(order, truth_local), detail
    t_best = int(novel[int(np.argmax(fp_mol[novel]))])
    if margin >= 0 and not (fp_mol[t_best] > fp_mol[int(top_pos)] + margin):
        detail = {"reason": "tail-fpnet-not-stronger"}
        return False, _rank_of(order, truth_local), detail
    # Never demote: if the tail candidate already ranks at or above the insert
    # point, there is nothing to rescue.
    base_pos_of_best = int(np.where(order == t_best)[0][0]) + 1
    if base_pos_of_best <= insert_rank:
        detail = {"reason": "already-above-insert"}
        return False, _rank_of(order, truth_local), detail
    gated = [int(i) for i in order if int(i) != t_best]
    at = max(0, min(insert_rank - 1, len(gated)))
    gated.insert(at, t_best)
    gated = np.array(gated, dtype=np.int64)
    detail = {"reason": "fired", "tail_pos": t_best,
              "base_rank": base_pos_of_best, "insert_rank": insert_rank,
              "base_top1": base_top1,
              "fp_margin": float(fp_mol[t_best] - fp_mol[int(top_pos)])}
    return True, _rank_of(gated, truth_local), detail


def _rank_of(order, truth_local):
    if truth_local is None or int(truth_local) < 0:
        return -1
    hit = np.where(np.asarray(order) == int(truth_local))[0]
    return int(hit[0]) + 1 if len(hit) else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200, help="molecules to evaluate")
    ap.add_argument("--max-spectra", type=int, default=4)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--coverage", type=float, default=DEFAULT_COVERAGE,
                    help="fraction of molecules whose truth is dropped from the pool in tier DC")
    ap.add_argument("--curated", default=None,
                    help="optional curated coverage parquet merged into the candidate pool")
    ap.add_argument("--tiers", default=",".join(TIERS),
                    help="comma-separated subset of tiers to evaluate")
    ap.add_argument("--match-difficulty", action="store_true",
                    help="subsample molecules so the mass-window crowding matches the "
                         "competition test set (median 99 candidates vs 39 unmatched)")
    ap.add_argument("--libs", default=",".join(NP_LIBS),
                    help="comma-separated source libraries to draw the population from")
    ap.add_argument("--rescue", action="store_true",
                    help="evaluate the V34 gated tail-rescue rule alongside the frozen base "
                         "ranking: single best tail candidate by absolute FPNet Bayes, inserted "
                         "only when no direct shield fired and base top-1 posterior is weak")
    args = ap.parse_args()
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    for t in tiers:
        if t not in TIERS:
            raise SystemExit(f"unknown tier {t!r}; choose from {TIERS}")

    t0 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    libs = [x.strip() for x in args.libs.split(",") if x.strip()]
    spec = load_np_spectra(libs)
    mols = build_molecules(spec, args.max_spectra)
    if args.limit:
        mols = mols[:args.limit]

    if args.match_difficulty:
        tgt = competition_window_sizes()
        # Window size uses the first spectrum's neutral mass, the same anchor the
        # retrieval rule uses.
        masses = [m["spectra"][0]["m0"] for m in mols]
        base_pool = load_pool()
        sizes = window_sizes(base_pool, masses)
        tgt_sizes = window_sizes(base_pool, tgt)
        mols, sel_sizes = match_query_difficulty(
            base_pool, mols, sizes, tgt_sizes, seed=0)
        print(f"[DIFFICULTY] candidates per 8.5 ppm window -- "
              f"competition median {np.median(tgt_sizes):.0f} (mean {tgt_sizes.mean():.0f}); "
              f"holdout before matching {np.median(sizes):.0f}; "
              f"after matching {np.median(sel_sizes):.0f} (mean {sel_sizes.mean():.0f}); "
              f"n={len(mols)}", flush=True)
        if args.offset:
            mols = mols[args.offset:args.offset + (args.limit or len(mols))]

    ns = sum(len(m["spectra"]) for m in mols)
    qp = np.array([m["query_ppm"] for m in mols])
    print(f"[POPULATION] {len(mols)} natural-product molecules, {ns} spectra "
          f"(max {args.max_spectra}/molecule), query agreement median "
          f"{np.median(qp):.2f} ppm / max {qp.max():.2f} ppm "
          f"(molecules with no spectrum within {QUERY_AGREEMENT_PPM:.0f} ppm dropped) "
          f"({time.time()-t0:.0f}s)", flush=True)

    pool = load_pool_with_coverage(args.curated, keep_all_curated=("DX" in tiers))
    lib = load_library()
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt",
         ROOT / "artifacts/fp_models/fp_merged_m1.pt"], device=DEVICE)
    models = fit_ranker()
    with open(ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl", "rb") as f:
        frag_cache = pickle.load(f)
    print(f"[ASSETS] pool {len(pool['key14']):,}; library {len(lib['nm']):,}; "
          f"{len(models)} rankers ({time.time()-t0:.0f}s)", flush=True)

    formula_members = {}
    for key, f in zip(pool["key14"], pool["formula"]):
        formula_members.setdefault(f, []).append(key)

    all_lib_key = lib["key14"]
    analog_idx = AnalogIndex(lib)
    base_order = np.argsort(lib["nm"])
    base_sorted_nm = lib["nm"][base_order]
    print(f"[ASSETS] analog representative index for {len(analog_idx.keys):,} structures "
          f"({time.time()-t0:.0f}s)", flush=True)

    records = []
    ev = {k: [] for k in ("p_max", "p_mean", "direct_max", "analog_max", "fpnet_max",
                          "support", "direct_any")}
    offsets = [0]

    for mi, mol in enumerate(mols):
        truth_key = mol["key14"]
        same_formula = set(formula_members.get(mol["formula"], []))
        truth_global = pool["k2i"].get(truth_key, -1)

        for tier in tiers:
            drop_truth = False
            drop_from_base_only = False
            if tier == "D1":
                blind = set()
            elif tier == "D2":
                blind = {truth_key}
            elif tier == "D3":
                blind = same_formula
            elif tier == "D4":
                blind = same_formula
                drop_truth = True
            elif tier == "DC":
                # Reference-blind plus a deterministic coverage deficit.
                blind = {truth_key}
                drop_truth = stable_fraction(truth_key) < args.coverage
            elif tier == "DX":
                # Reference-blind, and the truth is removed from every BASE source
                # (COCONUT, TRAIN, ChEBI/LIPID MAPS) while a curated coverage source
                # stays free to supply it. This is the Class-2 situation an expansion
                # is meant to fix: the molecule is absent from the curated
                # chemical-space databases yet present in PubChem. D4 and DC drop
                # the truth by key14 across the whole pool, which would also delete
                # any expansion entry and therefore cannot measure its benefit.
                blind = {truth_key}
                drop_from_base_only = True
            else:
                raise ValueError(f"unknown tier {tier}")

            blind_row = (np.zeros(len(lib["nm"]), dtype=bool) if not blind
                         else np.isin(all_lib_key, list(blind)))
            keep = ~blind_row
            kept_rows = np.flatnonzero(keep)
            kept_order = base_order[keep[base_order]]
            kept_sorted_nm = base_sorted_nm[keep[base_order]]

            d = np.abs(pool["mass"] - mol["spectra"][0]["m0"]) / mol["spectra"][0]["m0"] * 1e6
            cand_idx = np.where(d <= POOL_PPM)[0]
            if len(cand_idx) == 0:
                cand_idx = np.where(d <= POOL_FALLBACK_PPM)[0]
            if drop_truth:
                cand_idx = cand_idx[pool["key14"][cand_idx] != truth_key]
            if drop_from_base_only:
                same_key = pool["key14"][cand_idx] == truth_key
                is_base = np.isin(pool["source"][cand_idx], BASE_SOURCES)
                cand_idx = cand_idx[~(same_key & is_base)]
            if len(cand_idx) == 0:
                continue
            local_of = {}
            for loc, key in enumerate(pool["key14"][cand_idx]):
                local_of.setdefault(key, loc)
            truth_local = local_of.get(truth_key, -1)

            pool_6930 = np.stack([get_candidate_6930_fp(s) for s in pool["smiles"][cand_idx]])
            rep_rows, rep_nm = analog_idx.select(blind_row)

            P = np.zeros((len(mol["spectra"]), len(cand_idx)), dtype=np.float64)
            D = np.zeros((len(mol["spectra"]), len(cand_idx)), dtype=np.float32)
            A = np.zeros((len(mol["spectra"]), len(cand_idx)), dtype=np.float32)
            F = np.zeros((len(mol["spectra"]), len(cand_idx)), dtype=np.float32)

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

                analog = np.zeros(len(cand_idx), dtype=np.float32)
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
                                if float(w) > analog[loc]:
                                    analog[loc] = float(w)

                frag = np.zeros(len(cand_idx), dtype=np.float32)
                for loc in range(len(cand_idx)):
                    gi = int(cand_idx[loc])
                    fm = frag_cache.get(gi)
                    if fm is None:
                        fm = fragment_masses_single(pool["smiles"][gi])
                        frag_cache[gi] = fm
                    frag[loc] = explain_score_adduct(fm, sp["mzs"], sp["ints"],
                                                     sp["adduct"], tol=FRAG_TOL)

                zlog = fpnet.predict_logits([sp["mzs"]], [sp["ints"]], sp["p_mz"],
                                            sp["adduct"], None, sp["ce"], sp["mode"])
                raw_fp = pool_6930 @ zlog
                X = build_features(pool_6930, direct, donor_locs, donor_sims, zlog, frag)
                P[si] = np.mean([mm.predict_proba(X)[:, 1] for mm in models], axis=0)
                D[si] = direct
                A[si] = analog
                F[si] = raw_fp

            # Molecule-level aggregation across spectra.
            p_max = P.max(axis=0)
            p_mean = P.mean(axis=0)
            d_max_vec = D.max(axis=0)
            support = (D >= 0.10).sum(axis=0).astype(np.float32)

            score = 0.5 * p_max + 0.5 * p_mean
            if len(score):
                top = int(np.argmax(d_max_vec))
                if d_max_vec[top] >= SHIELD_HI and d_max_vec[top] >= MS2DEEP_SHIELD_MIN:
                    score[top] += 10.0
                elif d_max_vec[top] >= SHIELD_SOFT:
                    score[top] += 1.5

            order = np.argsort(-score, kind="mergesort")
            truth_rank = -1
            if truth_local >= 0:
                truth_rank = int(np.where(order == truth_local)[0][0]) + 1

            # V34 gated tail rescue (validation only; kernel unchanged until this passes).
            # The base ranking above is frozen. A SINGLE tail candidate may be moved up,
            # and only when all of the following hold:
            #   1. its key14 is absent from every remaining base-source candidate
            #      (genuinely new structure, never a duplicate of something ranked);
            #   2. no direct shield fired (d_max < 0.70), i.e. no strong direct evidence
            #      that must be protected;
            #   3. base top-1 posterior is weak (< T), i.e. the base ranking itself is
            #      uncertain;
            #   4. its absolute FPNet Bayes score strictly beats the base top-1's.
            # FPNet Bayes (raw f.z dot product) is absolute per candidate, unlike the
            # pool-normalized ranker posterior, so comparing it across the base/tail
            # boundary does not inherit the V33 renormalization failure.
            rescue_rank = truth_rank
            rescue_fired = False
            rescue_info = {}
            if args.rescue and len(score):
                fp_mol = F.max(axis=0).astype(np.float64)
                src_here = pool["source"][cand_idx].astype(str)
                is_tail = ~np.isin(src_here, BASE_SOURCES)
                base_keys = set(pool["key14"][cand_idx][~is_tail].tolist())
                d_top = float(d_max_vec.max()) if len(d_max_vec) else 0.0
                top_pos = int(order[0])
                for t_thr in RESCUE_T_GRID:
                    for ins in RESCUE_INSERT_GRID:
                        for margin in RESCUE_MARGIN_GRID:
                            tag = _rescue_tag(t_thr, ins, margin)
                            fired, gated_rank, detail = apply_rescue_gate(
                                score, order, fp_mol, is_tail, base_keys,
                                pool["key14"][cand_idx], d_top, top_pos,
                                truth_local, t_thr, ins, margin)
                            rescue_info[tag] = {"fired": fired, "gated_rank": gated_rank,
                                                "detail": detail}
                primary = rescue_info[RESCUE_PRIMARY_TAG]
                rescue_fired = primary["fired"]
                rescue_rank = primary["gated_rank"]

            records.append({
                "tier": tier, "key14": truth_key, "lib": mol["lib"],
                "formula": mol["formula"], "n_spectra": len(mol["spectra"]),
                "n_cands": int(len(cand_idx)),
                "same_formula_pool": len(same_formula),
                "truth_in_pool": bool(truth_local >= 0),
                "truth_dropped": bool(drop_truth),
                "truth_dropped_from_base_only": bool(drop_from_base_only),
                "truth_rank": truth_rank,
                "truth_direct": float(d_max_vec[truth_local]) if truth_local >= 0 else 0.0,
                "truth_analog": float(A[:, truth_local].max()) if truth_local >= 0 else 0.0,
                "truth_fpnet": float(F[:, truth_local].max()) if truth_local >= 0 else 0.0,
                "truth_support": int(support[truth_local]) if truth_local >= 0 else 0,
                "lib_rows_removed": int(len(lib["nm"]) - len(kept_rows)),
                "query_ppm": float(mol.get("query_ppm", -1.0)),
                "rescue_rank": rescue_rank,
                "rescue_fired": bool(rescue_fired),
                "rescue_detail": (rescue_info.get(RESCUE_PRIMARY_TAG, {}).get("detail", {})
                                  if args.rescue else {}),
                "rescue_grid": ({k: {"fired": v["fired"], "gated_rank": v["gated_rank"]}
                                 for k, v in rescue_info.items()} if args.rescue else {}),
            })
            ev["p_max"].append(p_max.astype(np.float32))
            ev["p_mean"].append(p_mean.astype(np.float32))
            ev["direct_max"].append(d_max_vec.astype(np.float32))
            ev["analog_max"].append(A.max(axis=0).astype(np.float32))
            ev["fpnet_max"].append(F.max(axis=0).astype(np.float32))
            ev["support"].append(support.astype(np.float32))
            ev["direct_any"].append((D >= 0.10).any(axis=0).astype(np.float32))
            offsets.append(offsets[-1] + len(cand_idx))

        if (mi + 1) % 10 == 0:
            print(f"  {mi+1}/{len(mols)} molecules ({time.time()-t0:.0f}s)", flush=True)

    summary = {
        "population": "enveda-np-examples + masaryk natural-product structures",
        "n_molecules": len(mols),
        "n_spectra": ns,
        "max_spectra_per_molecule": args.max_spectra,
        "coverage_calibration": {
            "target_kaggle_mrr": 0.314,
            "coverage_deficit": args.coverage,
            "inferred_from": "1 - 0.314/0.70 where 0.70 is the reference-blind conditional MRR",
        },
        "competition_reference": {
            "molecules": 400, "spectra": 1213, "median_spectra_per_molecule": 3,
            "median_precursor_mz": 348, "positive_fraction": 0.81,
        },
        "tiers": {t: metrics_for(records, tier=t) for t in tiers},
        "pool_coverage_by_tier": {
            t: float(np.mean([r["truth_in_pool"] for r in records if r["tier"] == t]))
            for t in tiers
        },
        "kaggle_reference": 0.314,
        "curated_coverage_source": args.curated,
        "pool_structures": int(len(pool["key14"])),
    }
    if args.rescue:
        summary["rescue_primary"] = RESCUE_PRIMARY_TAG
        summary["rescue_by_tier"] = {}
        for t in tiers:
            rs = [r for r in records if r["tier"] == t]
            n = len(rs)
            fired = sum(1 for r in rs if r["rescue_fired"])
            rescues = {"2->1": 0, "3->1": 0, "4->1": 0, "5->1": 0, "other_up": 0}
            damage = 0
            for r in rs:
                b, g = r["truth_rank"], r["rescue_rank"]
                if b == g:
                    continue
                if b is not None and b >= 1 and (g == -1 or g is None or g > b):
                    if b == 1:
                        damage += 1
                    # rank worsened but was not rank 1: still damage, counted below
                    else:
                        damage += 1
                elif g == 1 and b is not None and b in (2, 3, 4, 5):
                    rescues[f"{b}->1"] += 1
                elif g is not None and g >= 1 and (b is None or b < 0 or g < b):
                    rescues["other_up"] += 1
            gated_mrr = float(np.mean([
                0.0 if (r["rescue_rank"] is None or r["rescue_rank"] < 1 or r["rescue_rank"] > 25)
                else 1.0 / r["rescue_rank"] for r in rs])) if n else 0.0
            base_mrr = summary["tiers"][t]["MRR@25"]
            summary["rescue_by_tier"][t] = {
                "n": n, "fired": fired, "fire_rate": fired / n if n else 0.0,
                "base_MRR@25": base_mrr, "gated_MRR@25": gated_mrr,
                "delta": gated_mrr - base_mrr,
                "rescues": rescues, "damage": damage,
            }
        # Sensitivity grid (reported, not optimized): mean gated MRR per combo.
        grid = {}
        for tag in [_rescue_tag(t, i, m) for t in RESCUE_T_GRID
                    for i in RESCUE_INSERT_GRID for m in RESCUE_MARGIN_GRID]:
            per_tier = {}
            for t in tiers:
                rs = [r for r in records if r["tier"] == t]
                vals = []
                for r in rs:
                    g = r["rescue_grid"].get(tag, {}).get("gated_rank", r["truth_rank"])
                    vals.append(0.0 if (g is None or g < 1 or g > 25) else 1.0 / g)
                per_tier[t] = float(np.mean(vals)) if vals else 0.0
            grid[tag] = per_tier
        summary["rescue_sensitivity_grid"] = grid
    (OUTDIR / "np_holdout_metrics.json").write_text(json.dumps(summary, indent=2))
    with open(OUTDIR / "np_holdout_records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(
        OUTDIR / "np_holdout_evidence.npz",
        offsets=np.array(offsets, dtype=np.int64),
        tier=np.array([r["tier"] for r in records], dtype=object),
        **{k: np.concatenate(v) for k, v in ev.items()}
    )

    print("\n" + "=" * 112)
    print(f"{'tier':<5}| {'n':>4} | {'MRR@25':>7} | {'R@1':>6} {'R@5':>6} {'R@10':>6} {'R@25':>6} {'R@100':>6} {'R@500':>7} | {'inpool':>7} {'dir@.7':>7} {'an@.15':>7}")
    print("-" * 112)
    for t in tiers:
        m = summary["tiers"][t]
        print(f"{t:<5}| {m['n']:>4} | {m['MRR@25']:>7.4f} | {m['Recall@1']:>6.3f} {m['Recall@5']:>6.3f} "
              f"{m['Recall@10']:>6.3f} {m['Recall@25']:>6.3f} {m['Recall@100']:>6.3f} {m['Recall@500']:>7.3f} | "
              f"{summary['pool_coverage_by_tier'][t]:>7.3f} {m['direct_hit@0.70']:>7.3f} {m['analog_hit@0.15']:>7.3f}")
    print(f"\nKaggle reference: 0.314")
    print(f"Saved to {OUTDIR}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
