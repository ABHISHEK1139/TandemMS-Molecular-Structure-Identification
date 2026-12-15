"""Verification & CUDA runtime parity tests for CASMI 2026 v163 kernel."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_iter17_kernel import DEFAULT_SOURCE, SOURCES, check_cells, digest  # noqa: E402
from scripts.build_v163_kernel import DEFAULT_OUTPUT, D2_DATASET, KERNEL, build  # noqa: E402


def _ensure_built():
    if not (DEFAULT_OUTPUT / "kernel-metadata.json").is_file():
        build()
    meta = json.loads((DEFAULT_OUTPUT / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((DEFAULT_OUTPUT / meta["code_file"]).read_text(encoding="utf-8"))
    return nb, meta


def test_v163_metadata_and_upstream_integrity():
    nb, meta = _ensure_built()
    assert meta["id"] == KERNEL
    assert meta["enable_internet"] is False
    assert meta["enable_gpu"] is True
    assert D2_DATASET in meta["dataset_sources"]

    # Upstream code cells 0..37 and 40 (last check cell) must stay byte-identical to pinned cosmorin release
    src_meta = json.loads((DEFAULT_SOURCE / "kernel-metadata.json").read_bytes())
    src_nb = json.loads((DEFAULT_SOURCE / src_meta["code_file"]).read_bytes())
    orig_hashes, _, _ = check_cells(src_nb["cells"])

    v163_code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(v163_code) == 41
    for idx, src in enumerate(v163_code):
        ast.parse(src, filename=f"v163:code_cell_{idx}")
        if idx not in (38, 39):
            assert digest(src.encode()) == orig_hashes[idx], f"Upstream code cell {idx} drifted!"


def test_v163_cell40_c2a_performs_true_inplace_swap():
    nb, _ = _ensure_built()
    c40 = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][38]
    assert "[chal, lead] +" not in c40
    assert "_sw[0], _sw[_ci] = chal, lead" in c40

    # Simulate exact `_c2_swap` contract on rank-4 challenger: intermediate ranks 2 & 3 must NOT shift!
    lead = "CCC"
    mid2 = "CCO"
    mid3 = "CCN"
    chal = "CCCl"
    tail = "CCBr"
    L = [lead, mid2, mid3, chal, tail]
    _ci = L.index(chal)
    _sw = list(L)
    _sw[0], _sw[_ci] = chal, lead
    assert _sw == [chal, mid2, mid3, lead, tail]


def test_v163_cell41_hyperparams_d2_and_keep1_guard():
    nb, _ = _ensure_built()
    c41 = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][39]
    assert "NEON17_ALPHA_JN = 0.65" in c41
    assert "NEON17_W_D2 = 0.15" in c41
    assert "NEON17_W_LOG = 0.45" in c41
    assert 'assert _st_aud.get("d2_ok") is True' in c41
    assert "order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind=\"stable\")])" in c41
    assert 'assert reordered[0] == top25[0], "KEEP1 SMILES violation!"' in c41


def test_v163_cell41_live_cuda_parity_on_four_np_slates():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for live 13-arch + DreamsFP D2 end-to-end check")

    tail_models = ROOT / "artifacts/iter17_tail_20261214/models"
    d2_dir = ROOT / "artifacts/ref_datasets/dreamsfp_d2"
    bits_p = ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy"
    code_p = ROOT / "artifacts/ref_datasets/v4b/code"
    if not (tail_models.is_dir() and (d2_dir / "dreamsfp_d2.pt").is_file() and bits_p.is_file()):
        pytest.skip("Local model assets missing")

    from scripts.score_iter17_np import ASSETS, inputs, spec_record

    nb, _ = _ensure_built()
    c41 = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][39]
    src = c41[c41.index("import importlib.util") : c41.index("def _run_neon17_cell39")]
    # Make local checkpoints load safely with weights_only=True where possible; keep dreams_model compat
    ns = {"__name__": "v163_parity_test"}
    exec(compile(src, "<v163_cell41>", "exec"), ns)
    fn = ns["run_neon17_e160_12arch_fdb_fusion"]

    rows, spectra = inputs()
    four_scores = json.loads((ASSETS / "scores.json").read_text(encoding="utf-8"))
    # Select 4 real eligible DC slates and stage mini assets directory containing both 8 models + dreamsfp_d2
    picked, specs_rows = [], []
    four_cache = {k: {} for k in ("v10", "v9", "cp", "v11")}
    shields = {}
    for r in rows:
        mid = r["mid"]
        if mid not in four_scores["mapping"] or r["d_max"] >= 0.80 or len(r["ordered_smiles"]) < 5:
            continue
        top = r["ordered_smiles"][:25]
        qk = mid.rsplit("_", 1)[0]
        idx = four_scores["mapping"][mid]
        picked.append(dict(molecule_id=mid, smiles=";".join(top)))
        shields[mid] = r["d_max"]
        for sp in spectra[qk]:
            recs = vars(spec_record(sp))
            specs_rows.append(dict(molecule_id=mid, **recs))
        for j, k in enumerate(("v10", "v9", "cp", "v11")):
            four_cache[k][mid] = {s: v[j] for s, v in zip(top, four_scores["scores"][idx]) if v[j] is not None}
        if len(picked) >= 4:
            break
    assert len(picked) == 4

    with tempfile.TemporaryDirectory(prefix="v163_test_") as td:
        tdp = Path(td)
        sub_p = tdp / "submission.csv"
        test_p = tdp / "test.parquet"
        assets_p = tdp / "inputs"
        assets_p.mkdir()
        # Symlink / junction or copy pointer files into fake assets root so _find_one finds both models and D2
        for src_item in list(tail_models.iterdir()) + [d2_dir / "dreamsfp_d2.pt", d2_dir / "dreams_model.py"]:
            dst_item = assets_p / src_item.name
            try:
                dst_item.symlink_to(src_item)
            except OSError:
                import shutil
                if src_item.is_dir():
                    shutil.copytree(src_item, dst_item)
                else:
                    shutil.copy2(src_item, dst_item)

        pd.DataFrame(picked).to_csv(sub_p, index=False)
        pd.DataFrame(specs_rows).to_parquet(test_p, index=False)
        audit = fn(
            work_dir=tdp,
            sub_path=sub_p,
            jn4_cache=four_cache,
            test_parquet=test_p,
            assets_root=assets_p,
            alpha_jn=0.65,
            w_d2=0.15,
            w_log=0.45,
            rrf_alpha=0.25,
            lib_shield_tau=0.80,
            device="cuda",
            lib_shield_override=shields,
            models_dir_override=assets_p,
            fp_bits_override=bits_p,
            v2_pool_override=tdp,
            casmi_code_override=code_p,
        )
        assert audit["status"] == "written", audit
        assert audit["all_eight_self_ok"] is True, audit
        assert audit["d2_ok"] is True, audit
        assert audit["d2_scored"] == 4, audit
        assert audit["n_jn4_full4"] == 4, audit
        assert audit["fp_stats"]["rdkit_fail"] == 0, audit
        assert audit["graph_fail"] == 0, audit
        assert audit["r1_moved"] == 0, audit

        out_df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        for row_in, row_out in zip(picked, out_df.itertuples(index=False)):
            b = row_in["smiles"].split(";")
            a = row_out.smiles.split(";")
            assert b[0] == a[0] and sorted(b) == sorted(a)
