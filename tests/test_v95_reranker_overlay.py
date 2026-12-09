"""Behavioral and dry-run integration tests for Apex SOTA v95 Reranker v2.2 overlay."""
from __future__ import annotations

import ast
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v95_kernel import build_v95, get_reranker_v22_overlay_cell_source

BUNDLE_PATH = ROOT / "artifacts" / "datasets" / "casmi26-reranker-v22" / "reranker_v22_bundle.pt"


def test_v95_build_and_metadata():
    dst_nb, meta_path = build_v95()
    assert dst_nb.is_file()
    assert meta_path.is_file()

    nb = json.loads(dst_nb.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["id"] == "abhishek6545/casmi26-apex-sota-v95-reranker-v22"
    assert "abhishek6545/casmi26-reranker-v22" in meta["dataset_sources"]
    assert meta["enable_internet"] is False
    assert meta["enable_gpu"] is True

    # Ensure every code cell parses cleanly
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell["source"]))


def test_v95_overlay_end_to_end_dry_run_and_shield_invariants(tmp_path):
    assert BUNDLE_PATH.is_file(), f"Missing bundle: {BUNDLE_PATH}"

    work = tmp_path / "working"
    inp = tmp_path / "input"
    work.mkdir()
    ds_dir = inp / "casmi26-reranker-v22"
    comp_dir = inp / "enveda-casmi26"
    ds_dir.mkdir(parents=True)
    comp_dir.mkdir(parents=True)

    shutil.copy(BUNDLE_PATH, ds_dir / "reranker_v22_bundle.pt")

    # Synthetic timsTOF test queries (positive + negative mode)
    te = pd.DataFrame([
        {
            "molecule_id": "M_SHIELD_LIB",
            "precursor_mz": 181.0495,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "collision_energy_ev": 20.0,
            "ms2_mzs": np.array([121.028, 138.031, 163.039], dtype=np.float32),
            "ms2_normalized_intensities": np.array([0.8, 1.0, 0.5], dtype=np.float32),
        },
        {
            "molecule_id": "M_SHIELD_EXTLIB",
            "precursor_mz": 153.0546,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "collision_energy_ev": 30.0,
            "ms2_mzs": np.array([93.033, 125.023, 151.039], dtype=np.float32),
            "ms2_normalized_intensities": np.array([0.7, 1.0, 0.4], dtype=np.float32),
        },
        {
            "molecule_id": "M_CLASS2_NEG",
            "precursor_mz": 193.0870,
            "adduct": "[M-H]-",
            "ionization_mode": "negative",
            "collision_energy_ev": 20.0,
            "ms2_mzs": np.array([134.037, 149.060, 178.063], dtype=np.float32),
            "ms2_normalized_intensities": np.array([0.6, 1.0, 0.9], dtype=np.float32),
        },
        {
            "molecule_id": "M_CLASS2_NEG",
            "precursor_mz": 193.0870,
            "adduct": "[M-H]-",
            "ionization_mode": "negative",
            "collision_energy_ev": 40.0,
            "ms2_mzs": np.array([121.028, 149.060], dtype=np.float32),
            "ms2_normalized_intensities": np.array([0.5, 1.0], dtype=np.float32),
        },
    ])
    te.to_parquet(comp_dir / "test.parquet", index=False)

    # Candidate lists + tautomer duplicate test
    cands_1 = "CC(=O)Oc1ccccc1C(=O)O;O=C(O)c1ccccc1OC(C)=O;COc1ccc(C(=O)O)cc1;Cc1cccc(OC(C)=O)c1"
    cands_2 = "COc1cc(C=O)ccc1O;Oc1ccc(C=O)cc1OC;CC(=O)c1ccc(O)c(OC)c1"
    cands_3 = "Cn1cnc2c1c(=O)n(C)c(=O)n2C;COc1cc(C=CC(=O)O)ccc1O;CCc1ccc(O)cc1OC;Cc1cc(O)ccc1C(=O)O"

    sub_df = pd.DataFrame([
        {"molecule_id": "M_SHIELD_LIB", "smiles": cands_1},
        {"molecule_id": "M_SHIELD_EXTLIB", "smiles": cands_2},
        {"molecule_id": "M_CLASS2_NEG", "smiles": cands_3},
    ])
    sub_df.to_csv(work / "submission.csv", index=False)

    # Simulate ExtLib having promoted M_SHIELD_EXTLIB at Rank 1
    pre_ext_df = sub_df.copy()
    pre_ext_df.loc[pre_ext_df["molecule_id"] == "M_SHIELD_EXTLIB", "smiles"] = "CC(=O)c1ccc(O)c(OC)c1;COc1cc(C=O)ccc1O"
    pre_ext_df.to_csv(work / "submission_pre_apex_extlib.csv", index=False)

    # Evidence parquet shielding M_SHIELD_LIB
    pd.DataFrame([
        {"molecule_id": "M_SHIELD_LIB", "library_max": 0.91},
        {"molecule_id": "M_CLASS2_NEG", "library_max": 0.42},
    ]).to_parquet(work / "frozen_candidate_evidence.parquet", index=False)

    # Execute generated overlay code with synthetic paths (strip auto-call at bottom)
    src = get_reranker_v22_overlay_cell_source()
    ns: dict = {}
    exec(compile(src.split("try:\n    _reranker_v22_overlay()")[0], "<v95_overlay>", "exec"), ns)
    ns["_reranker_v22_overlay"](work=str(work), inp=str(inp))

    out_sub = pd.read_csv(work / "submission.csv", dtype=str, keep_default_na=False)
    assert len(out_sub) == 3
    out_map = dict(zip(out_sub["molecule_id"], out_sub["smiles"]))

    # Both shielded molecules must keep exact Rank 1
    assert out_map["M_SHIELD_LIB"].split(";")[0] == "CC(=O)Oc1ccccc1C(=O)O"
    assert out_map["M_SHIELD_EXTLIB"].split(";")[0] == "COc1cc(C=O)ccc1O"
    assert all(1 <= len(s.split(";")) <= 25 for s in out_sub["smiles"])

    audit = json.loads((work / "reranker_v22_audit.json").read_text(encoding="utf-8"))
    assert audit["molecules"] == 3
    assert audit["reranked_queries"] == 3
    assert audit["shield_locked"] == 2


def test_v96_build_and_rrf3_telemetry_ordering():
    from scripts.build_v96_kernel import build_v96

    dst_nb, meta_path = build_v96()
    assert dst_nb.is_file()
    assert meta_path.is_file()

    nb = json.loads(dst_nb.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["id"] == "abhishek6545/casmi26-apex-sota-v96-rrf3-rerank"
    assert "abhishek6545/casmi26-reranker-v22" in meta["dataset_sources"]

    # Overlay cell must precede FINAL EXECUTION REPORT & TELEMETRY
    srcs = ["".join(c.get("source", [])) for c in nb["cells"]]
    ov_idx = next(i for i, s in enumerate(srcs) if "_reranker_v22_overlay(" in s)
    tel_idx = next(i for i, s in enumerate(srcs) if "FINAL EXECUTION REPORT & TELEMETRY" in s)
    assert ov_idx < tel_idx
    assert "PRIOR_MODE = 'rrf3'" in srcs[ov_idx]
    assert "LAMBDA = 0.75" in srcs[ov_idx]
    assert "MARGIN_GATE = 1.0" in srcs[ov_idx]

