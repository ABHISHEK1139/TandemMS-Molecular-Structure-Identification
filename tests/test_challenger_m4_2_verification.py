"""Empirical verification script for Challenger 2 (M4).

Verifies:
1. Public Leaderboard Sensitivity Formula (124 molecules, 400 molecules, Savko gap).
2. AST Syntax and Invariant Verification on Kernel Builders (v72-v75, dual-margin clamp).
3. Offline Runtime Estimation (400 molecules in 2.5 hours, per-candidate budget).
"""

import ast
import json
import math
from pathlib import Path
import pytest


def test_public_leaderboard_sensitivity_124_molecules():
    """Prove that with 124 public molecules, moving 1 candidate from Rank 2 to Rank 1

    produces exactly Delta MRR = +0.00403.
    """
    n_pub = 124
    rr_rank2 = 1.0 / 2.0  # 0.500
    rr_rank1 = 1.0 / 1.0  # 1.000
    delta_rr = rr_rank1 - rr_rank2  # +0.500

    delta_mrr = delta_rr / n_pub
    # Exact fraction: 0.5 / 124 = 1 / 248 = 0.004032258064516129
    assert delta_mrr == pytest.approx(1.0 / 248.0, rel=1e-9)
    assert round(delta_mrr, 5) == 0.00403

    # Demoting Rank 1 to Rank 2
    delta_mrr_demote = (rr_rank2 - rr_rank1) / n_pub
    assert delta_mrr_demote == pytest.approx(-1.0 / 248.0, rel=1e-9)
    assert round(delta_mrr_demote, 5) == -0.00403

    # Entering Top 10 requires Delta MRR = 0.486 - 0.478 = 0.008
    # 2 promotions of 2 -> 1:
    delta_2_promotions = 2 * delta_mrr
    assert round(delta_2_promotions, 3) == 0.008


def test_400_molecule_savko_point_gap_and_decomposition():
    """Verify point gap to Savko (0.521) from baseline (0.478) across 400 molecules

    and analyze the 29-molecule decomposition: 14 * (2->1) + 15 * (3->1).
    """
    n_total = 400
    mrr_base = 0.478
    mrr_savko = 0.521

    points_base = n_total * mrr_base  # 191.20
    points_savko = n_total * mrr_savko  # 208.40
    delta_points = points_savko - points_base  # 17.20

    assert points_base == pytest.approx(191.20, rel=1e-9)
    assert points_savko == pytest.approx(208.40, rel=1e-9)
    assert delta_points == pytest.approx(17.20, rel=1e-9)

    # Decomposition into 14 promotions (2 -> 1) and 15 promotions (3 -> 1):
    gain_2_to_1 = 1.0 - 0.5  # 0.500
    gain_3_to_1 = 1.0 - (1.0 / 3.0)  # 2/3 = 0.666666...

    n_prom_2 = 14
    n_prom_3 = 15
    assert n_prom_2 + n_prom_3 == 29

    exact_gain_2 = n_prom_2 * gain_2_to_1  # 7.000
    exact_gain_3 = n_prom_3 * gain_3_to_1  # 10.000
    total_exact_gain = exact_gain_2 + exact_gain_3  # 17.000

    assert exact_gain_2 == pytest.approx(7.0, rel=1e-9)
    assert exact_gain_3 == pytest.approx(10.0, rel=1e-9)
    assert total_exact_gain == pytest.approx(17.0, rel=1e-9)

    # Note the discrepancy between 17.20 and 17.00:
    residual = delta_points - total_exact_gain  # 0.20
    assert residual == pytest.approx(0.20, rel=1e-9)

    # Check resulting MRR with 17.00 exact points added:
    new_mrr = (points_base + total_exact_gain) / n_total  # 208.20 / 400 = 0.5205
    assert new_mrr == pytest.approx(0.5205, rel=1e-9)
    # Note: 0.5205 in 3-decimal float formatting is '0.520', which is 0.001 short of 0.521.
    assert f"{new_mrr:.3f}" == "0.520"
    # To reach formatted '0.521', 17.20 points (e.g. 208.40 total points) is strictly required:
    assert f"{points_savko / n_total:.3f}" == "0.521"


def test_offline_runtime_estimation():
    """Verify offline runtime estimation:

    400 test molecules in 2.5 hours allows exactly 22.5s per molecule,
    and exactly 1.875s per candidate for top 12 (reported as ~1.8s).
    """
    total_hours = 2.5
    total_seconds = total_hours * 3600.0  # 9000 seconds
    n_molecules = 400

    per_molecule_sec = total_seconds / n_molecules
    assert per_molecule_sec == pytest.approx(22.5, rel=1e-9)

    top_candidates = 12
    per_candidate_sec = per_molecule_sec / top_candidates
    # Exact mathematical value is 1.875 seconds:
    assert per_candidate_sec == pytest.approx(1.875, rel=1e-9)
    # In the report, this is rounded down/truncated as ~1.8s:
    assert math.floor(per_candidate_sec * 10) / 10 == 1.8
    assert round(per_candidate_sec, 1) == 1.9

    # Compare against Kaggle hard limit of 9.0 hours:
    kaggle_limit_seconds = 9.0 * 3600.0  # 32400 seconds
    assert total_seconds / kaggle_limit_seconds == pytest.approx(0.27777777, rel=1e-5)


def test_dual_margin_clamping_presence():
    """Audit dual-margin clamping in codebase builders and notebooks.

    Identifies where margin >= 0.095 and oldmargin >= 0.028 is present vs absent.
    """
    root = Path(__file__).resolve().parents[1]

    # 1. Base notebook (v68 foundation used by v72-v75)
    base_nb_path = root / "kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel" / "casmi26-v68-neural-ensemble-sovereign.ipynb"
    assert base_nb_path.is_file()
    nb = json.loads(base_nb_path.read_text(encoding="utf-8"))
    c10 = "".join(nb["cells"][10]["source"])
    assert "margin<.095" in c10
    assert "oldmargin<.028" in c10

    # 2. scripts/build_v72_v75_frontier_arms.py documents and checks this invariant
    arms_py = root / "scripts" / "build_v72_v75_frontier_arms.py"
    assert arms_py.is_file()
    arms_txt = arms_py.read_text(encoding="utf-8")
    assert "margin >= 0.095, oldmargin >= 0.028" in arms_txt
    assert 'assert "max_breaks=3" in c10 and "margin<.095" in c10' in arms_txt

    # 3. Audit scripts/build_sota_submission_kernel.py
    sota_py = root / "scripts" / "build_sota_submission_kernel.py"
    assert sota_py.is_file()
    sota_txt = sota_py.read_text(encoding="utf-8")
    # Verify whether oldmargin is in build_sota_submission_kernel.py:
    has_oldmargin = "oldmargin" in sota_txt
    has_0095 = "0.095" in sota_txt
    # Empirical finding: build_sota_submission_kernel.py is the V30/V32/V35 legacy meta-ranker,
    # NOT the v44-v75 notebook lineage, so it does not contain dual-margin clamping!
    assert not has_oldmargin, "build_sota_submission_kernel.py unexpectedly has oldmargin"
    assert not has_0095, "build_sota_submission_kernel.py unexpectedly has 0.095"
