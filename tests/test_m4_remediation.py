"""Regression test for M4 Remediation in docs/FRONTIER_RESEARCH_AND_MECHANISM_BLUEPRINTS_REPORT.md."""

from pathlib import Path


def test_frontier_report_mathematical_decomposition_remediation():
    """Verify Section 1.2 mathematical decomposition reaches formatted 0.521 MRR."""
    doc_path = Path(__file__).resolve().parents[1] / "docs" / "FRONTIER_RESEARCH_AND_MECHANISM_BLUEPRINTS_REPORT.md"
    assert doc_path.is_file(), f"Document not found at {doc_path}"
    content = doc_path.read_text(encoding="utf-8")

    # Math decomposition assertions
    assert "13 molecules from Rank 2" in content
    assert "16 molecules from Rank 3" in content
    assert "+17.167" in content
    assert "0.5209" in content
    assert "0.521" in content

    # Check exact mathematical formula
    # 13 * 0.500 = 6.500 pts; 16 * (2/3) = 10.667 pts -> 17.167 pts
    gain_13_rank2 = 13 * 0.500
    gain_16_rank3 = 16 * (2.0 / 3.0)
    total_gain = gain_13_rank2 + gain_16_rank3
    new_mrr = (191.20 + total_gain) / 400.0
    assert f"{new_mrr:.3f}" == "0.521"


def test_frontier_report_kernel_builder_pointer_clarification():
    """Verify Section 6 and Section 9.2 clarify the active notebook lineage vs legacy builder."""
    doc_path = Path(__file__).resolve().parents[1] / "docs" / "FRONTIER_RESEARCH_AND_MECHANISM_BLUEPRINTS_REPORT.md"
    content = doc_path.read_text(encoding="utf-8")

    # Active lineage pointer assertions
    assert "kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb" in content
    assert "scripts/build_v72_v75_frontier_arms.py" in content
    assert "legacy standalone kernel builder" in content
    assert "margin >= 0.095, oldmargin >= 0.028" in content
    assert "lib_max >= 0.90" in content
