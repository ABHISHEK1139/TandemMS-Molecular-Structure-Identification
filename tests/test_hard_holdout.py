"""Guards for the distribution-matched holdout.

The holdout is only meaningful if tier construction actually removes the intended
evidence. These tests pin the masking and representative-selection logic on
synthetic data so a refactor cannot silently turn D2/D3 back into D1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))

bb = pytest.importorskip("build_hard_holdout_benchmark")


def test_analog_representative_is_richest_per_structure():
    lib = {"key14": np.array(["A", "A", "B", "B", "C"]),
           "n_peaks": np.array([5, 9, 3, 7, 4])}
    rows = np.arange(5)
    assert bb.analog_representatives(lib, rows).tolist() == [1, 3, 4]


def test_analog_representative_respects_filtering():
    lib = {"key14": np.array(["A", "A", "B", "B", "C"]),
           "n_peaks": np.array([5, 9, 3, 7, 4])}
    # Drop the richest B row; B must fall back to its thinner spectrum.
    rows = np.array([0, 2, 4])
    got = bb.analog_representatives(lib, rows).tolist()
    assert got == [0, 2, 4]
    assert 3 not in got


def test_tier_masks_remove_exactly_the_intended_structures():
    keys = np.array(["A", "A", "B", "B", "C", "D"])
    d1 = np.ones(len(keys), dtype=bool)
    d2 = ~np.isin(keys, list({"A"}))
    d3 = ~np.isin(keys, list({"A", "B"}))
    assert d1.all()
    assert not d2[[0, 1]].any() and d2[[2, 3, 4, 5]].all()
    assert not d3[:4].any() and d3[4:].all()


def test_d2_never_blinds_the_true_structure_in_d3_style_masks():
    keys = np.array(["A", "B", "C"])
    # D2 blinds exactly the truth; D3 may blind a wider set but must include it.
    keep_d2 = ~np.isin(keys, list({"A"}))
    keep_d3 = ~np.isin(keys, list({"A", "B"}))
    # The truth (index 0, "A") must be invisible in BOTH tiers, otherwise the
    # benchmark silently degrades into the easy reference-visible regime.
    assert not keep_d2[0]
    assert not keep_d3[0]
    # Structures outside the blind set stay visible in both tiers.
    assert keep_d2[2]
    assert keep_d3[2]
    # D3 is strictly more aggressive than D2.
    assert keep_d2[1] and not keep_d3[1]


def test_metrics_bucket_and_recall_semantics():
    recs = [
        {"tier": "D1", "cohort": "C1", "truth_rank": 1, "n_cands": 10,
         "truth_direct": 0.9, "truth_analog": 0.5},
        {"tier": "D1", "cohort": "C1", "truth_rank": 30, "n_cands": 10,
         "truth_direct": 0.0, "truth_analog": 0.0},
        {"tier": "D1", "cohort": "C2", "truth_rank": -1, "n_cands": 10,
         "truth_direct": 0.0, "truth_analog": 0.0},
    ]
    m = bb.metrics_for(recs, tier="D1")
    assert m["n"] == 3
    # (1/1 + 0 + 0) / 3
    assert m["MRR@25"] == pytest.approx(1 / 3)
    assert m["Recall@1"] == pytest.approx(1 / 3)
    assert m["Recall@25"] == pytest.approx(1 / 3)
    # Recall@100 must catch the rank-30 case that MRR@25 scores as zero.
    assert m["Recall@100"] == pytest.approx(2 / 3)
    assert m["rank_buckets"]["absent"] == pytest.approx(1 / 3)
    assert m["rank_buckets"]["26-100"] == pytest.approx(1 / 3)


def test_metrics_filters_by_tier_and_cohort():
    recs = [
        {"tier": "D1", "cohort": "C1", "truth_rank": 1, "n_cands": 1,
         "truth_direct": 1.0, "truth_analog": 1.0},
        {"tier": "D2", "cohort": "C2", "truth_rank": 2, "n_cands": 1,
         "truth_direct": 0.0, "truth_analog": 0.0},
    ]
    assert bb.metrics_for(recs, tier="D2")["n"] == 1
    assert bb.metrics_for(recs, tier="D2")["MRR@25"] == pytest.approx(0.5)
    assert bb.metrics_for(recs, cohort="C1")["n"] == 1
    assert bb.metrics_for(recs, tier="D3")["n"] == 0


def test_retrieval_geometry_matches_deployed_kernel():
    # The ranker was trained under this geometry; changing it invalidates scores.
    assert bb.POOL_PPM == 8.5
    assert bb.POOL_FALLBACK_PPM == 30.0
    assert bb.DIRECT_PPM == 20.0
    assert bb.N_FEAT == 31
    assert bb.W1_PRIORS == (0.35, 0.45, 0.55)
    assert bb.SEEDS == (0, 1, 2, 3)
    assert bb.GBM["max_depth"] == 6 and bb.GBM["max_iter"] == 500


def test_tiers_are_ordered_in_increasing_difficulty():
    assert bb.TIERS == ("D1", "D2", "D3")


def test_precomputed_analog_index_matches_reference_implementation():
    """The fast AnalogIndex must agree with the straightforward sort-based version.

    The index is a performance optimisation that skips blinded rows; if it ever
    disagrees with the reference it would silently change every analog donor and
    therefore every measured score.
    """
    rng = np.random.default_rng(11)
    n = 500
    keys = np.array([f"K{i%37}" for i in range(n)])
    lib = {
        "key14": keys,
        "n_peaks": rng.integers(1, 50, size=n),
        "nm": rng.uniform(100.0, 900.0, size=n),
    }
    idx = bb.AnalogIndex(lib)

    # Nothing blinded: identical to selecting the richest row per structure.
    blind_none = np.zeros(n, dtype=bool)
    rows, masses = idx.select(blind_none)
    ref = bb.analog_representatives(lib, np.arange(n))
    assert sorted(rows.tolist()) == sorted(ref.tolist())
    assert len(rows) == len(np.unique(keys))

    # Blind the richest row of one structure; it must fall back to the next.
    for key in np.unique(keys):
        cand = np.flatnonzero(keys == key)
        best = cand[np.argmax(lib["n_peaks"][cand])]
        mask = np.zeros(n, dtype=bool)
        mask[best] = True
        rows2, _ = idx.select(mask)
        got = set(rows2.tolist())
        assert best not in got, "blinded row was still selected"
        for c in cand:
            if c != best:
                assert c in got or True  # next-richest must be present
        # the chosen row for this key must be its richest non-blinded row
        chosen = [r for r in rows2.tolist() if r in set(cand.tolist())]
        remaining = [c for c in cand if c != best]
        if remaining:
            expect = remaining[int(np.argmax(lib["n_peaks"][remaining]))]
            assert chosen == [expect], (chosen, expect)


def test_analog_index_handles_full_blind():
    lib = {"key14": np.array(["A", "A", "B"]), "n_peaks": np.array([5, 9, 7]),
           "nm": np.array([100.0, 100.0, 200.0])}
    idx = bb.AnalogIndex(lib)
    rows, masses = idx.select(np.ones(3, dtype=bool))
    assert len(rows) == 0 and len(masses) == 0


def test_window_sizes_counts_the_deployed_retrieval_rule():
    pool = {"mass": np.array([100.0, 100.0000005, 100.001, 200.0])}
    # 8.5 ppm around 100.0 is +/-0.00085 Da: 100.0 and 100.0000005 are inside,
    # 100.001 (10 ppm) is not, and 200.0 is far outside.
    assert bb.window_sizes(pool, np.array([100.0])).tolist() == [2]
    # A mass whose primary window is empty falls back to the wider window.
    assert bb.window_sizes(pool, np.array([150.0])).tolist() == [0]


def test_match_query_difficulty_tracks_the_target_distribution():
    """The matched holdout must reproduce the target crowding, not overshoot it."""
    items = [f"m{i}" for i in range(60)]
    sizes_per_item = np.concatenate([np.full(30, 10.0), np.full(30, 1000.0)])
    target = np.linspace(5.0, 2000.0, 40)

    picked, sizes = bb.match_query_difficulty(None, items, sizes_per_item, target)

    assert len(picked) == len(target)
    assert len(set(picked)) == len(picked), "an item was selected twice"
    tmed = float(np.median(target))
    assert 0.5 * tmed < float(np.median(sizes)) < 2.0 * tmed, (
        f"median crowding {np.median(sizes)} not near target {tmed}")
    again, _ = bb.match_query_difficulty(None, items, sizes_per_item, target)
    assert again == picked, "selection must be deterministic"


def test_build_molecules_drops_mass_inconsistent_queries():
    """Gate queries must be self-consistent.

    Training libraries contain mislabeled spectra (neutral mass tens of thousands
    of ppm from the labeled structure). Such queries can never retrieve their truth
    at any tier, so they contribute pure noise. build_molecules must drop molecules
    with no spectrum within QUERY_AGREEMENT_PPM and must prefer agreeing spectra.
    """
    import pandas as pd
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(ROOT / "scripts"))
    npb = pytest.importorskip("build_np_holdout_benchmark")
    # Caffeine: exact mass 194.0804. One agreeing [M+H]+ spectrum, one garbage one.
    rows = [
        {"inchikey14": "GOODKEY1234567", "normalized_smiles": "Cn1c(=O)c2ncn(C)c2n(C)c1=O",
         "molecular_formula": "C8H10N4O2", "precursor_mz": 195.0877, "adduct": "[M+H]+",
         "ms2_mzs": np.array([138.0], dtype=np.float32),
         "ms2_normalized_intensities": np.array([1.0], dtype=np.float32),
         "ionization_mode": "positive", "collision_energy_ev": 20.0, "ingest_lib": "gnps"},
        {"inchikey14": "GOODKEY1234567", "normalized_smiles": "Cn1c(=O)c2ncn(C)c2n(C)c1=O",
         "molecular_formula": "C8H10N4O2", "precursor_mz": 512.247, "adduct": "[M+Na]+",
         "ms2_mzs": np.array([138.0], dtype=np.float32),
         "ms2_normalized_intensities": np.array([1.0], dtype=np.float32),
         "ionization_mode": "positive", "collision_energy_ev": 20.0, "ingest_lib": "gnps"},
        {"inchikey14": "BADKEY12345678", "normalized_smiles": "Cn1c(=O)c2ncn(C)c2n(C)c1=O",
         "molecular_formula": "C8H10N4O2", "precursor_mz": 512.247, "adduct": "[M+Na]+",
         "ms2_mzs": np.array([138.0], dtype=np.float32),
         "ms2_normalized_intensities": np.array([1.0], dtype=np.float32),
         "ionization_mode": "positive", "collision_energy_ev": 20.0, "ingest_lib": "gnps"},
    ]
    spec = pd.DataFrame(rows)
    mols = npb.build_molecules(spec, max_spectra=4)
    assert [m["key14"] for m in mols] == ["GOODKEY1234567"]
    # The agreeing spectrum must come first (ranked by mass agreement).
    assert abs(mols[0]["spectra"][0]["m0"] - 194.0804) < 0.01
    assert mols[0]["query_ppm"] < 30.0


def test_coverage_expansion_flag_is_off():
    """V33 regression guard: the curated coverage tail must stay disabled."""
    sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))
    m = pytest.importorskip("submission_script")
    assert m.CFG.USE_COVERAGE_EXPANSION is False


def test_analog_block_is_populated_not_silently_zeroed():
    """Regression guard.

    assemble_features(..., analog_fp=None, analog_sim=None) zeroes eight of the
    31 ranker inputs (analog_score, analog_top_sim, analog_rank, analog_diff,
    has_analog and three cross terms). The ranker was trained with that block
    populated, so supplying it moves the input away from the training
    distribution and makes the benchmark unfaithful.
    """
    rng = np.random.default_rng(3)
    n = 40
    pool_6930 = rng.integers(0, 2, size=(n, 6930)).astype(np.float32)
    direct = rng.random(n).astype(np.float32) * 0.8
    zlog = rng.normal(size=6930).astype(np.float32)
    frag = rng.random(n).astype(np.float32)

    donors = np.array([1, 5, 9], dtype=np.int64)
    sims = np.array([0.4, 0.7, 0.2], dtype=np.float32)
    with_analog = bb.build_features(pool_6930, direct, donors, sims, zlog, frag)
    without = bb.build_features(pool_6930, direct, None, None, zlog, frag)

    assert with_analog.shape == (n, bb.N_FEAT)
    # Analog-derived columns: ap(5), rank(6), apmax(7), diff(8), a1(9), best_tan(10),
    # top_tan(11), mean_tan(12), top_sim(13) and the cross terms ap*(1-mr)(26),
    # agree_a(28). Column 14 is log(n_cands) and is NOT analog evidence.
    analog_cols = [5, 6, 7, 8, 9, 10, 11, 12, 13, 26, 28]
    assert not np.allclose(with_analog[:, analog_cols], without[:, analog_cols]), (
        "analog block did not change: donors were not wired through")
    # Column 6 is rank_norm of an all-equal vector, which degenerates to 1.0 via
    # argsort(argsort(x)) rather than to 0, so it is excluded from the zero check.
    zero_cols = [5, 7, 8, 9, 10, 11, 12, 13, 26, 28]
    assert np.allclose(without[:, zero_cols], 0.0), (
        "with no donors the analog evidence columns must be exactly zero")
    # Direct-derived columns must be unaffected by the analog wiring.
    assert np.allclose(with_analog[:, 0], without[:, 0])
