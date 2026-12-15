"""Distribution-matched holdout benchmark for CASMI 2026.

Why this exists
---------------
Three consecutive changes that the previous benchmark approved as improvements
regressed the competition badly:

    change                                    local     Kaggle
    union candidate retrieval                 better    0.231
    posterior residuals (FPNet + MS2Deep)     +0.029    0.262
    GBDT hyperparameter retune                +0.006    0.255

The cause is a distribution mismatch: the old Layer A scored 0.648 while the
competition scores 0.314, because 73% of its queries have the true structure
inside the direct library window. It answers "is the library channel working?"
rather than "can we identify a molecule we have never seen?"

This benchmark fixes the distribution instead of the model. Three tiers, built
by REMOVING evidence from the retrieval library for the query molecule:

    D1  reference-visible    library intact. Guards the strong Class-1 system.
    D2  reference-blind      every reference spectrum of the query molecule is
                             deleted, but the structure stays in the candidate
                             pool. The Class-2 problem: reachable by mass, analog,
                             fingerprint and fragment evidence, never by direct
                             spectral match.
    D3  formula-blind        D2, plus every reference spectrum of EVERY structure
                             sharing the query's molecular formula is deleted.
                             No isomer in the pool has spectral evidence, leaving
                             only analog, fragment and learned structure channels.
                             Approximates the Class-3 difficulty.

Truth matching uses InChIKey14. The official scorer canonicalises tautomers and
keeps the first InChIKey block, which is skeleton-derived, so all tautomers of a
molecule share it; matching on InChIKey14 is equivalent in practice.

Outputs under artifacts/hard_holdout/:
    holdout_metrics.json    headline table per tier, per tier x cohort
    holdout_records.jsonl   one record per query per tier with rank diagnostics
    holdout_evidence.npz    cached evidence so ranking rules can be re-scored
                            without repeating feature extraction
"""
from __future__ import annotations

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

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

from src.core.preprocessing_v3 import neutral_mass  # noqa: E402
from src.models.fpnet import FPNetEnsemble  # noqa: E402
from scripts.benchmark_gbdt_meta_ranker import (  # noqa: E402
    _clean_numba, entropy_sim_numba, search_shift_numba,
    explain_score_adduct, get_candidate_6930_fp, fragment_masses_single,
)
from src.legacy.submission_v31 import assemble_features  # noqa: E402

RDLogger.DisableLog("rdApp.*")

OUTDIR = ROOT / "artifacts/hard_holdout"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Retrieval geometry. 8.5 ppm with a 30 ppm fallback is what the deployed kernel
# uses and what the public ranker was trained under; changing it invalidates the
# ranker, so it is held fixed across every tier.
POOL_PPM = 8.5
POOL_FALLBACK_PPM = 30.0
DIRECT_PPM = 20.0
ANALOG_WINDOW = 200.0
N_ANALOG = 60
FRAG_TOL = 0.015
ENTROPY_TOL = 0.015

N_FEAT = 31
# V30 ranker configuration: the best scoring path at Kaggle 0.314.
W1_PRIORS = (0.35, 0.45, 0.55)
SEEDS = (0, 1, 2, 3)
GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03,
           min_samples_leaf=80, l2_regularization=1.0)

SHIELD_HI = 0.85
SHIELD_SOFT = 0.70
MS2DEEP_SHIELD_MIN = 0.75

TIERS = ("D1", "D2", "D3")
RECALL_KS = (1, 5, 10, 25, 100, 500)

_TE = rdMolStandardize.TautomerEnumerator()


def official_key14(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ""
    try:
        return Chem.MolToInchiKey(_TE.Canonicalize(m))[:14]
    except Exception:
        return ""


def molecular_formula(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ""
    try:
        return rdMolDescriptors.CalcMolFormula(m)
    except Exception:
        return ""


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


def load_pool():
    df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    keys = df["inchikey14"].astype(str).to_numpy()
    return {
        "key14": keys,
        "smiles": df["canonical_smiles"].astype(str).to_numpy(),
        "mass": df["exact_mass"].to_numpy(dtype=np.float64),
        "formula": df["molecular_formula"].astype(str).to_numpy(),
        "fps": np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy"),
        "k2i": {k: i for i, k in enumerate(keys)},
    }


def load_pool_with_coverage(curated_path=None, keep_all_curated=False):
    """Candidate pool, optionally extended with a curated coverage source.

    The coverage-calibrated holdout showed the score is bounded by pool coverage
    rather than by ordering, so enlarging the candidate universe is the only lever
    with headroom. By default the curated extension is deduplicated against the
    existing pool, preferring the incumbent entry.

    keep_all_curated retains curated rows even when their key is already present
    from another source. That is required by the DX tier, which removes the truth
    from the base sources but must leave the coverage source free to supply it;
    without this flag the deduplication deletes precisely the entry under test.
    """
    df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    n_base = len(df)
    if curated_path and Path(curated_path).exists():
        add = pd.read_parquet(curated_path)
        if not keep_all_curated:
            add = add[~add["inchikey14"].astype(str).isin(set(df["inchikey14"].astype(str)))]
        df = pd.concat([df, add[add.columns.intersection(df.columns)]], ignore_index=True)
        print(f"[POOL] base {n_base:,} + curated {len(add):,} rows = {len(df):,}"
              f"{' (duplicates kept for DX)' if keep_all_curated else ''}", flush=True)
    keys = df["inchikey14"].astype(str).to_numpy()
    return {
        "key14": keys,
        "smiles": df["canonical_smiles"].astype(str).to_numpy(),
        "mass": df["exact_mass"].to_numpy(dtype=np.float64),
        "source": df["source"].astype(str).to_numpy(),
        "formula": df["molecular_formula"].astype(str).to_numpy(),
        "fps": np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy"),
        "k2i": {k: i for i, k in enumerate(keys)},
    }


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
        "pm": df["precursor_mz"].to_numpy(dtype=np.float64),
        "key14": df["inchikey14"].astype(str).to_numpy(),
        "n_peaks": np.diff(off),
    }


def analog_representatives(lib, keep_rows):
    """Richest remaining spectrum per structure inside a filtered library."""
    df = pd.DataFrame({
        "row": keep_rows,
        "key": lib["key14"][keep_rows],
        "np": lib["n_peaks"][keep_rows],
    })
    idx = (df.sort_values("np", ascending=False, kind="mergesort")
             .drop_duplicates("key", keep="first")["row"].to_numpy())
    return np.sort(idx.astype(np.int64))


class AnalogIndex:
    """Precomputed top-K richest spectra per structure, masked per tier.

    Rebuilding the representative set by sorting all ~1.37M library rows for every
    (molecule, tier) pair dominated the runtime of the first version of this
    benchmark. The top-K rows per structure are computed once; a tier then only
    picks the first non-blinded entry per structure, which is O(n_keys * K).
    """

    K = 4

    def __init__(self, lib):
        self.lib = lib
        df = pd.DataFrame({
            "key": lib["key14"],
            "row": np.arange(len(lib["key14"]), dtype=np.int64),
            "np": lib["n_peaks"],
        })
        # Sort by structure first so each structure's slots are contiguous, then
        # by richness descending so slot 0 is always the best available spectrum.
        df = df.sort_values(["key", "np"], ascending=[True, False], kind="mergesort")
        grouped = df.groupby("key", sort=True).head(self.K)
        keys = grouped["key"].to_numpy()
        rows = grouped["row"].to_numpy().astype(np.int64)

        self.keys, counts = np.unique(keys, return_counts=True)
        n = len(self.keys)
        self.rows = np.full((n, self.K), -1, dtype=np.int64)
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        slot = np.arange(len(keys)) - np.repeat(starts, counts)
        self.rows[np.repeat(np.arange(n), counts), slot] = rows
        safe = self.rows.clip(min=0)
        self.masses = lib["nm"][safe]
        self.masses[self.rows < 0] = np.nan

    def select(self, blind_row_mask):
        """Representative rows and masses with blinded entries skipped."""
        ok = np.where(self.rows >= 0, ~blind_row_mask[self.rows.clip(min=0)], False)
        has = ok.any(axis=1)
        if not np.any(has):
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        idx = np.flatnonzero(has)
        first = np.argmax(ok, axis=1)[idx]
        rows = self.rows[idx, first]
        masses = self.masses[idx, first]
        order = np.argsort(masses, kind="mergesort")
        return rows[order], masses[order]


def direct_scores(qm, qp, lib, keep, sorted_nm, order, m0):
    """Best entropy similarity per candidate structure inside the mass window."""
    tol = m0 * DIRECT_PPM / 1e6
    lo = int(np.searchsorted(sorted_nm, m0 - tol, side="left"))
    hi = int(np.searchsorted(sorted_nm, m0 + tol, side="right"))
    best = {}
    if hi <= lo:
        return best
    for r in order[lo:hi]:
        r = int(r)
        if not keep[r]:
            continue
        a, b = int(lib["off"][r]), int(lib["off"][r + 1])
        if b <= a:
            continue
        rm, rp = _clean_numba(lib["mz"][a:b], lib["it"][a:b], 0.002, 128)
        if len(rm) == 0:
            continue
        sim = entropy_sim_numba(qm, qp, rm, rp, tol=ENTROPY_TOL)
        k = lib["key14"][r]
        if sim > best.get(k, 0.0):
            best[k] = float(sim)
    return best


def window_sizes(pool, masses, ppm=POOL_PPM, fallback=POOL_FALLBACK_PPM):
    """Candidates per mass window for each query, under the deployed retrieval rule.

    This is the axis that decides how hard a query is: every candidate in the
    window is a competitor for rank 1. Measured medians are 99 for the competition
    test set, 60 for the old Layer A holdout and 39 for the natural-product
    population, so an unmatched holdout under-penalises any change that adds
    candidates and mis-ranks every pool-composition change.
    """
    pm = np.sort(pool["mass"])
    out = np.zeros(len(masses), dtype=np.int64)
    for i, m in enumerate(masses):
        lo = np.searchsorted(pm, m * (1 - ppm / 1e6), side="left")
        hi = np.searchsorted(pm, m * (1 + ppm / 1e6), side="right")
        if hi == lo:
            lo = np.searchsorted(pm, m * (1 - fallback / 1e6), side="left")
            hi = np.searchsorted(pm, m * (1 + fallback / 1e6), side="right")
        out[i] = hi - lo
    return out


def competition_window_sizes():
    """Window sizes for the real 400 competition test molecules."""
    test = pd.read_parquet(ROOT / "dataset/test.parquet",
                           columns=["molecule_id", "precursor_mz", "adduct"])
    first = test.groupby("molecule_id").first().reset_index()
    masses = []
    for _, r in first.iterrows():
        m = neutral_mass(float(r["precursor_mz"]), str(r["adduct"]))
        if m is not None and np.isfinite(m) and m > 0:
            masses.append(m)
    return np.array(masses, dtype=np.float64)


def match_query_difficulty(pool, items, size_by_item, target_sizes, seed=0, cap=None):
    """Subsample items so their window-size distribution matches the target.

    ``size_by_item[i]`` must be the candidate COUNT in item i's mass window (the
    output of :func:`window_sizes`), not the item's neutral mass.

    Exact quantile rank-matching: walk the target sizes in increasing order and,
    for each, take the nearest still-unused item by log window size. This is
    deterministic and, unlike bin quota allocation, cannot overshoot when the
    holdout is sparse at the crowded end.
    """
    sizes = np.asarray(size_by_item, dtype=np.float64)[:len(items)]
    tgt = np.sort(np.asarray(target_sizes, dtype=np.float64))
    if cap:
        tgt = tgt[:cap]
    tgt = tgt[:len(items)]  # cannot select more items than exist

    log_t = np.log1p(tgt.astype(np.float64))
    log_s = np.log1p(sizes)

    order = np.argsort(log_s, kind="mergesort")
    pool_log = log_s[order]
    used = np.zeros(len(items), dtype=bool)

    chosen = []
    for lt in log_t:
        # nearest unused by log distance
        pos = np.searchsorted(pool_log, lt)
        best, best_d = -1, np.inf
        for p in (pos - 1, pos, pos + 1):
            if 0 <= p < len(order):
                i = int(order[p])
                if used[i]:
                    continue
                d = abs(log_s[i] - lt)
                if d < best_d:
                    best, best_d = i, d
        if best < 0:  # nearest already used; scan outward for the closest free one
            for i in np.argsort(np.abs(log_s - lt), kind="mergesort"):
                if not used[i]:
                    best = int(i)
                    break
        if best < 0:
            break
        used[best] = True
        chosen.append(best)

    chosen = sorted(chosen)
    return [items[i] for i in chosen], sizes[chosen]


def build_features(pool_6930, direct, donor_locs, donor_sims, zlog, frag):
    """Assemble the deployed 31-feature row.

    The ranker was trained with the analog block populated, so the analog donor
    fingerprints and their per-donor weights must be supplied together. Passing
    analog_fp=None silently zeroes eight of the 31 features (analog_score,
    analog_top_sim, analog_rank, analog_diff, has_analog and three cross terms),
    which shifts the input away from the training distribution and makes the
    benchmark unfaithful.

    donor_locs: pool-local indices of the analog donor structures
    donor_sims: mass-shifted spectral similarity for each donor, same order
    """
    if donor_locs is not None and len(donor_locs):
        analog_fp = pool_6930[np.asarray(donor_locs, dtype=np.int64)]
        analog_sim = np.asarray(donor_sims, dtype=np.float32)
    else:
        analog_fp, analog_sim = None, None
    return assemble_features(pool_6930, direct, analog_fp, analog_sim, zlog, frag)[:, :N_FEAT]


def metrics_for(records, tier=None, cohort=None):
    rs = [r for r in records
          if (tier is None or r["tier"] == tier)
          and (cohort is None or r["cohort"] == cohort)]
    n = len(rs)
    if n == 0:
        return {"n": 0}
    out = {"n": n}
    rr = []
    for r in rs:
        tr = r["truth_rank"]
        rr.append(0.0 if tr < 0 or tr > 25 else 1.0 / tr)
    out["MRR@25"] = float(np.mean(rr))
    for k in RECALL_KS:
        out[f"Recall@{k}"] = float(np.mean([
            1.0 if (r["truth_rank"] >= 1 and r["truth_rank"] <= k) else 0.0 for r in rs]))
    out["truth_in_pool"] = float(np.mean([1.0 if r["n_cands"] else 0.0 for r in rs]))
    out["mean_pool"] = float(np.mean([r["n_cands"] for r in rs]))
    out["direct_hit@0.10"] = float(np.mean([1.0 if r["truth_direct"] >= 0.10 else 0.0 for r in rs]))
    out["direct_hit@0.70"] = float(np.mean([1.0 if r["truth_direct"] >= 0.70 else 0.0 for r in rs]))
    out["analog_hit@0.15"] = float(np.mean([1.0 if r["truth_analog"] >= 0.15 else 0.0 for r in rs]))
    ranks = [r["truth_rank"] for r in rs]
    buck = {"1": 0, "2-5": 0, "6-25": 0, "26-100": 0, "101-500": 0, ">500": 0, "absent": 0}
    for t in ranks:
        if t < 1:
            buck["absent"] += 1
        elif t == 1:
            buck["1"] += 1
        elif t <= 5:
            buck["2-5"] += 1
        elif t <= 25:
            buck["6-25"] += 1
        elif t <= 100:
            buck["26-100"] += 1
        elif t <= 500:
            buck["101-500"] += 1
        else:
            buck[">500"] += 1
    out["rank_buckets"] = {k: v / n for k, v in buck.items()}
    return out


def main():
    t0 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    pool = load_pool()
    lib = load_library()
    print(f"[ASSETS] pool {len(pool['key14']):,} structures; library {len(lib['nm']):,} spectra "
          f"({time.time()-t0:.0f}s)", flush=True)

    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt",
         ROOT / "artifacts/fp_models/fp_merged_m1.pt"], device=DEVICE)
    models = fit_ranker()
    print(f"[RANKER] {len(models)} V30 bagged rankers fitted ({time.time()-t0:.0f}s)", flush=True)

    with open(ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl", "rb") as f:
        frag_cache = pickle.load(f)

    bench = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    split = json.loads((ROOT / "artifacts/v3_clean/clean_v4_split.json").read_text())
    cohort_of = {}
    for coh in ("c1", "c2", "c3"):
        for k in split.get(f"{coh}_inchikey14", []):
            cohort_of[str(k)] = coh.upper()

    queries = []
    for _, row in bench.iterrows():
        truth_key = str(row["true_inchikey14"])
        truth_smi = str(row["true_smiles"])
        m0 = neutral_mass(float(row["observed_precursor_mz"]), str(row["observed_adduct"]))
        if m0 is None or not np.isfinite(m0) or m0 <= 0 or truth_key not in pool["k2i"]:
            continue
        gi = pool["k2i"][truth_key]
        queries.append({
            "query_id": str(row["query_id"]),
            "truth_key14": truth_key,
            "truth_smiles": truth_smi,
            "truth_formula": molecular_formula(truth_smi) or str(pool["formula"][gi]),
            "cohort": cohort_of.get(truth_key, "?"),
            "m0": float(m0),
            "p_mz": float(row["observed_precursor_mz"]),
            "adduct": str(row["observed_adduct"]),
            "mzs": np.asarray(row["observed_ms2_mzs"], dtype=np.float32),
            "ints": np.asarray(row["observed_ms2_intensities"], dtype=np.float32),
            "ce": float(row.get("observed_collision_energy", 25.0)),
            "mode": str(row.get("observed_ionization_mode", "positive")),
        })
    print(f"[QUERIES] {len(queries)} usable validation molecules", flush=True)

    formula_members = {}
    for key, f in zip(pool["key14"], pool["formula"]):
        formula_members.setdefault(f, []).append(key)
    print(f"[FORMULA] {len(formula_members):,} pool formulas, mean "
          f"{np.mean([len(v) for v in formula_members.values()]):.1f} structures each", flush=True)

    all_lib_key = lib["key14"]
    analog_idx = AnalogIndex(lib)
    print(f"[ANALOG] representative index built for {len(analog_idx.keys):,} structures "
          f"(top-{AnalogIndex.K}) ({time.time()-t0:.0f}s)", flush=True)
    base_order = np.argsort(lib["nm"])
    base_sorted_nm = lib["nm"][base_order]

    records = []
    ev_direct, ev_analog, ev_fpnet = [], [], []
    ev_tier, ev_query, ev_rank, ev_nc = [], [], [], []
    offsets = [0]

    for qi, q in enumerate(queries):
        truth_key = q["truth_key14"]
        same_formula = set(formula_members.get(q["truth_formula"], []))

        qm, qp = _clean_numba(q["mzs"], q["ints"], 0.002, 128)
        z_logits = fpnet.predict_logits([q["mzs"]], [q["ints"]], q["p_mz"],
                                        q["adduct"], None, q["ce"], q["mode"])

        d = np.abs(pool["mass"] - q["m0"]) / q["m0"] * 1e6
        cand_idx = np.where(d <= POOL_PPM)[0]
        if len(cand_idx) == 0:
            cand_idx = np.where(d <= POOL_FALLBACK_PPM)[0]
        if len(cand_idx) == 0:
            continue
        tpos = int(np.searchsorted(cand_idx, pool["k2i"][truth_key]))
        truth_local = tpos if (tpos < len(cand_idx)
                               and cand_idx[tpos] == pool["k2i"][truth_key]) else -1

        pool_6930 = np.stack([get_candidate_6930_fp(s) for s in pool["smiles"][cand_idx]])
        pool_keys = pool["key14"][cand_idx]
        raw_fpnet = pool_6930 @ z_logits

        frag = np.zeros(len(cand_idx), dtype=np.float32)
        for loc in range(len(cand_idx)):
            gi = int(cand_idx[loc])
            fm = frag_cache.get(gi)
            if fm is None:
                fm = fragment_masses_single(pool["smiles"][gi])
                frag_cache[gi] = fm
            frag[loc] = explain_score_adduct(fm, q["mzs"], q["ints"], q["adduct"], tol=FRAG_TOL)

        for tier in TIERS:
            if tier == "D1":
                blind = set()
            elif tier == "D2":
                blind = {truth_key}
            else:
                blind = same_formula

            blind_row = np.zeros(len(lib["nm"]), dtype=bool) if not blind else np.isin(all_lib_key, list(blind))
            keep = ~blind_row
            kept_rows = np.flatnonzero(keep)
            kept_order = base_order[keep[base_order]]
            kept_sorted_nm = base_sorted_nm[keep[base_order]]

            dmap = direct_scores(qm, qp, lib, keep, kept_sorted_nm, kept_order, q["m0"])
            direct = np.array([dmap.get(k, 0.0) for k in pool_keys], dtype=np.float32)

            rep_rows, rep_nm = analog_idx.select(blind_row)
            analog = np.zeros(len(cand_idx), dtype=np.float32)
            donor_locs, donor_sims = [], []
            if len(rep_rows):
                lo = int(np.searchsorted(rep_nm, q["m0"] - ANALOG_WINDOW, side="left"))
                hi = int(np.searchsorted(rep_nm, q["m0"] + ANALOG_WINDOW, side="right"))
                rows = rep_rows[lo:hi]
                if len(rows):
                    shifts = (q["m0"] - lib["nm"][rows]).astype(np.float32)
                    ss = search_shift_numba(qm, qp, rows, lib["off"], lib["mz"], lib["it"],
                                            shifts, tol=FRAG_TOL)
                    qual = np.where(ss >= 0.15)[0]
                    if len(qual):
                        top_k = qual[np.argsort(-ss[qual])[:N_ANALOG]]
                        local_of = {}
                        for loc, key in enumerate(pool_keys):
                            local_of.setdefault(key, loc)
                        for r, w in zip(rows[top_k], ss[top_k]):
                            loc = local_of.get(lib["key14"][int(r)])
                            if loc is None:
                                continue
                            donor_locs.append(loc)
                            donor_sims.append(float(w))
                            if float(w) > analog[loc]:
                                analog[loc] = float(w)

            X = build_features(pool_6930, direct, donor_locs, donor_sims, z_logits, frag)
            p = np.mean([mm.predict_proba(X)[:, 1] for mm in models], axis=0)

            score = p.astype(np.float64).copy()
            if len(score):
                top = int(np.argmax(direct))
                if direct[top] >= SHIELD_HI and direct[top] >= MS2DEEP_SHIELD_MIN:
                    score[top] += 10.0
                elif direct[top] >= SHIELD_SOFT:
                    score[top] += 1.5

            order = np.argsort(-score, kind="mergesort")
            truth_rank = -1
            if truth_local >= 0:
                truth_rank = int(np.where(order == truth_local)[0][0]) + 1

            records.append({
                "tier": tier, "query_id": q["query_id"], "cohort": q["cohort"],
                "truth_key14": truth_key, "adduct": q["adduct"],
                "formula": q["truth_formula"], "n_cands": int(len(cand_idx)),
                "truth_rank": truth_rank,
                "truth_direct": float(direct[truth_local]) if truth_local >= 0 else 0.0,
                "truth_analog": float(analog[truth_local]) if truth_local >= 0 else 0.0,
                "truth_fpnet": float(raw_fpnet[truth_local]) if truth_local >= 0 else 0.0,
                "same_formula_pool_size": len(same_formula),
                "lib_rows_removed": int(len(lib["nm"]) - len(kept_rows)),
            })
            ev_direct.append(direct.astype(np.float32))
            ev_analog.append(analog.astype(np.float32))
            ev_fpnet.append(raw_fpnet.astype(np.float32))
            ev_tier.append(tier)
            ev_query.append(q["query_id"])
            ev_rank.append(truth_rank)
            ev_nc.append(len(cand_idx))
            offsets.append(offsets[-1] + len(cand_idx))

        if (qi + 1) % 25 == 0:
            print(f"  {qi+1}/{len(queries)} molecules ({time.time()-t0:.0f}s)", flush=True)

    summary = {
        "purpose": "distribution-matched holdout; library evidence removed per tier",
        "n_queries": len(queries),
        "tiers": {t: metrics_for(records, tier=t) for t in TIERS},
        "tier_x_cohort": {
            t: {c: metrics_for(records, tier=t, cohort=c) for c in ("C1", "C2", "C3")}
            for t in TIERS
        },
        "old_layer_a_reference": {
            "MRR@25": 0.6477, "note": "previous 25-feature and deployed reproductions; Kaggle is 0.314"
        },
    }
    (OUTDIR / "holdout_metrics.json").write_text(json.dumps(summary, indent=2))
    with open(OUTDIR / "holdout_records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(
        OUTDIR / "holdout_evidence.npz",
        direct=np.concatenate(ev_direct), analog=np.concatenate(ev_analog),
        fpnet=np.concatenate(ev_fpnet), offsets=np.array(offsets, dtype=np.int64),
        tier=np.array(ev_tier, dtype=object), query=np.array(ev_query, dtype=object),
        true_rank=np.array(ev_rank, dtype=np.int32), n_cands=np.array(ev_nc, dtype=np.int32),
    )

    print("\n" + "=" * 108)
    print(f"{'tier':<6}| {'n':>4} | {'MRR@25':>7} | {'R@1':>6} {'R@5':>6} {'R@10':>6} {'R@25':>6} {'R@100':>6} {'R@500':>7} | {'dir@.7':>7} {'an@.15':>7}")
    print("-" * 108)
    for t in TIERS:
        m = summary["tiers"][t]
        print(f"{t:<6}| {m['n']:>4} | {m['MRR@25']:>7.4f} | {m['Recall@1']:>6.3f} {m['Recall@5']:>6.3f} "
              f"{m['Recall@10']:>6.3f} {m['Recall@25']:>6.3f} {m['Recall@100']:>6.3f} {m['Recall@500']:>7.3f} | "
              f"{m['direct_hit@0.70']:>7.3f} {m['analog_hit@0.15']:>7.3f}")
    print(f"\nSaved to {OUTDIR}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
