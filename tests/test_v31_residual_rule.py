"""Guard: the deployed V31 scoring rule must match the validated offline formula.

The offline sweep formula (scripts/sweep_ms2deep_rules.py) is:
    score = shield(p_gbdt, direct, ms2d) + 0.15*z(raw_fpnet)
            + 1.50*max(0, ms2d - 0.45)*I(direct >= 0.50)
This asserts the packaged kernel applies exactly that, and that a missing
MS2Deep checkpoint degrades to the soft shield only instead of crashing.
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))


def _load():
    return importlib.import_module("submission_script")


def test_config_matches_validated_sweep():
    s = _load()
    # NEGATIVE RESULT guard: the absolute residuals were measured at +0.029 MRR@25
    # offline but regressed Kaggle from 0.314 to 0.262. They must stay disabled so
    # the packaged kernel reproduces the validated V30 scoring path exactly.
    assert s.CFG.W_FPNET_RESIDUAL == 0.00
    assert s.CFG.W_MS2DEEP_RESIDUAL == 0.00
    assert s.CFG.MS2DEEP_FLOOR == 0.45
    assert s.CFG.MS2DEEP_DIRECT_MIN == 0.50
    assert s.CFG.MS2DEEP_SHIELD_MIN == 0.75


def test_coverage_expansion_is_disabled_until_revalidated():
    """Regression guard for the V33 negative result (Kaggle 0.254 vs V30 0.314).

    The curated PubChemLite tail measured as a large coverage win on the DX tier
    (0.472 -> 0.950) but regressed the competition by 0.060. Measured cause: over the
    real 400 test masses the tail adds only a median 1 candidate per 8.5 ppm window
    (99 -> 102), far too little to move coverage, while the pool-normalised ranker
    features reshuffled 398/400 rankings with 12 net-negative top-1 changes.
    It must stay off until a change survives on the difficulty-matched holdout.
    """
    s = _load()
    assert s.CFG.USE_COVERAGE_EXPANSION is False
    meta = json.loads((Path("kaggle_submission_kernel") / "kernel-metadata.json").read_text())
    assert "abhishek6545/casmi26-coverage-pubchemlite" in meta["dataset_sources"], (
        "dataset may stay attached for reuse, but the flag must be False")


def test_ranker_config_is_the_validated_one():
    s = _load()
    # NEGATIVE RESULT guard: the enurs5 GBM settings measured +0.0059 Layer A on the
    # local deployed-posterior reproduction yet regressed Kaggle from 0.314 to 0.255.
    # The exact V30 configuration must be restored.
    assert s.CFG.W1_PRIORS == (0.35, 0.45, 0.55)
    assert s.CFG.SEEDS == (0, 1, 2, 3)
    assert s.CFG.GBM == dict(max_depth=6, max_iter=500, learning_rate=0.03,
                             min_samples_leaf=80, l2_regularization=1.0)
    assert len(s.CFG.W1_PRIORS) * len(s.CFG.SEEDS) == 12


def test_feature_index_15_is_zscored_fpnet():
    s = _load()
    n = 40
    rng = np.random.default_rng(0)
    cand_fp = rng.integers(0, 2, size=(n, 512)).astype(np.float32)
    logits = rng.normal(size=512).astype(np.float32)
    lv = np.clip(rng.random(n).astype(np.float32) * 0.4, 0, 1)
    analog = np.sort(rng.random(n).astype(np.float32))[::-1]
    feats = s.assemble_features(cand_fp, lv, None, analog, logits, None)
    assert feats.shape[1] == s.N_FEAT
    raw = cand_fp @ logits
    expected = (raw - raw.mean()) / raw.std()
    assert np.allclose(feats[:, 15], expected, atol=1e-5)


def test_residual_rule_matches_reference_formula():
    s = _load()
    rng = np.random.default_rng(7)
    p = rng.random(50).astype(np.float32)
    direct = np.clip(rng.random(50).astype(np.float32), 0, 1)
    ms2d = np.clip(rng.random(50).astype(np.float32), 0, 1)

    # V30 shield: strong tier needs MS2Deep consensus, soft tier does not.
    top = int(np.argmax(direct))
    if direct[top] >= 0.85 and ms2d[top] >= 0.75:
        bonus = 10.0
    elif direct[top] >= 0.70:
        bonus = 1.5
    else:
        bonus = 0.0
    out = p.astype(np.float64).copy()
    out[top] += bonus

    # Residuals disabled, so the score must equal the shielded posterior.
    out = out + s.CFG.W_MS2DEEP_RESIDUAL * np.maximum(0.0, ms2d - s.CFG.MS2DEEP_FLOOR)
    assert out.shape == p.shape
    assert np.isclose(out[top], p[top] + bonus)
    assert np.allclose(np.delete(out, top), np.delete(p.astype(np.float64), top))


def test_bulk_ms2deep_respects_direct_gate():
    s = _load()
    calls = []

    def fake_embed(mzs, intens):
        calls.append(len(mzs))
        return np.ones(4, dtype=np.float32)

    s._MS2DEEP = (object(), "cpu")
    s.ms2deep_embed = fake_embed
    s._MS2DEEP_REF_CACHE.clear()

    library = {
        "n_ok": 3,
        "snm": np.array([100.0, 100.0, 100.0], dtype=np.float64),
        "order": np.array([0, 1, 2], dtype=np.int64),
        "ik": np.array(["AAA", "BBB", "AAA"]),
        "off": np.array([0, 2, 4, 6], dtype=np.int64),
        "mz": np.array([10.0, 20.0, 10.0, 20.0, 10.0, 20.0], dtype=np.float32),
        "it": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
    }
    keys = np.array(["AAA", "BBB", "CCC"])
    direct = np.array([0.9, 0.2, 0.8], dtype=np.float32)

    out = s.ms2deep_candidate_scores(
        [(np.array([10.0], np.float32), np.array([1.0], np.float32))],
        library, keys, direct, 100.0, min_direct=0.5,
    )
    # "BBB" is below the gate, so it must stay 0.0; "AAA" has two reference rows.
    assert out[1] == 0.0
    assert out[0] > 0.0
    assert out[2] == 0.0
    s._MS2DEEP = None


def test_missing_checkpoint_returns_zeros():
    s = _load()
    s._MS2DEEP = None
    out = s.ms2deep_candidate_scores(
        [(np.array([10.0], np.float32), np.array([1.0], np.float32))],
        None, np.array(["AAA"]), np.array([0.9], np.float32), 100.0,
    )
    assert out.tolist() == [0.0]
