"""Packaging and policy checks for the v165 + strict rescue artifact."""
from __future__ import annotations

import ast
import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from tests.test_v165_v167_kernels import (
    ASSETS_ROOT,
    BUNDLE_165,
    BUNDLE_167,
    _link_or_copy,
    _pick_four_np_slates_with_ce,
)

from scripts.build_v165_strict_rescue_kernel import (
    C3_DATASET,
    D2_DATASET,
    META_DATASET,
    PCL_DATASET,
    SPEC2MOL_DATASET,
    SOURCE_DIR,
    build,
)


def test_v168_strict_rescue_notebook_is_reproducible_and_sealed(tmp_path):
    output = tmp_path / "v168"
    build(source=SOURCE_DIR, output=output)
    meta = json.loads((output / "kernel-metadata.json").read_bytes())
    raw = (output / meta["code_file"]).read_bytes()
    notebook = json.loads(raw)
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]

    assert meta["id"] == "abhishek6545/casmi26-v168-sett79-strict-rescue"
    assert meta["enable_gpu"] is True and meta["enable_internet"] is False
    assert {D2_DATASET, META_DATASET, C3_DATASET, SPEC2MOL_DATASET, PCL_DATASET} <= set(meta["dataset_sources"])
    assert len(raw) < 1_045_000
    assert len(code) == 41
    for i, cell in enumerate(code):
        ast.parse(cell, filename=f"v168:code_cell_{i}")

    cell41 = code[39]
    assert cell41.count("strict_only=True") == 1
    assert cell41.count("max_add=1") == 1
    assert cell41.count('must_contain="casmi26-meta-ranker-v165"') == 2
    assert "_reordered_by_mid[mid] = reordered" in cell41
    assert "assert _st_aud.get(\"ext_rescue_ok\") is True" in cell41


def test_v168_strict_rescue_live_cuda_parity_on_four_np_slates(tmp_path):
    """Exercise the generated cell, including the v165/v167 asset split."""
    torch = pytest.importorskip("torch")
    from rdkit import rdBase

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if rdBase.rdkitVersion != "2026.03.3":
        pytest.skip(f"Requires RDKit 2026.03.3, found {rdBase.rdkitVersion}")

    tail_models = ASSETS_ROOT / "artifacts/iter17_tail_20261214/models"
    d2_dir = ASSETS_ROOT / "artifacts/ref_datasets/dreamsfp_d2"
    bits_p = ASSETS_ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy"
    code_p = ASSETS_ROOT / "artifacts/ref_datasets/v4b/code"
    s2m_ckpt = ASSETS_ROOT / "artifacts/spec2mol_np/best.pt"
    s2m_py = ASSETS_ROOT / "src/models/spec2mol_np.py"
    pcl_p = ASSETS_ROOT / "artifacts/coverage/pubchemlite_curated.parquet"
    np_p = ASSETS_ROOT / "artifacts/ref_datasets/dmitriigluzdov_np_table/natural_products.parquet"
    if not all(p.exists() for p in (tail_models, d2_dir / "dreamsfp_d2.pt", bits_p, code_p,
                                    s2m_ckpt, s2m_py, pcl_p, np_p)):
        pytest.skip("Local v168 model assets missing")

    output = tmp_path / 'kernel'
    build(source=SOURCE_DIR, output=output)
    meta = json.loads((output / "kernel-metadata.json").read_bytes())
    notebook = json.loads((output / meta["code_file"]).read_bytes())
    c41 = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"][39]
    src = c41[c41.index("import importlib.util") : c41.index("def _run_neon17_cell39")]
    ns = {"__name__": "v168_parity_test"}
    exec(compile(src, "<v168_cell41>", "exec"), ns)
    fn = ns["run_neon17_e160_12arch_fdb_fusion"]

    picked, specs_rows, four_cache, shields = _pick_four_np_slates_with_ce()
    locked_mid = picked[0]["molecule_id"]
    with tempfile.TemporaryDirectory(prefix="v168_test_", dir=tmp_path) as td:
        tdp = Path(td)
        sub_p, test_p, assets_p = tdp / "submission.csv", tdp / "test.parquet", tdp / "inputs"
        assets_p.mkdir()
        for src_item in (
            [d2_dir / "dreamsfp_d2.pt", d2_dir / "dreams_model.py", s2m_py, pcl_p, np_p]
        ):
            if src_item.name != "__pycache__":
                _link_or_copy(src_item, assets_p / src_item.name)
        for slug, bundle in ((C3_DATASET, BUNDLE_167), (META_DATASET, BUNDLE_165)):
            mount = assets_p / slug.split('/')[-1]
            mount.mkdir()
            for item in bundle.iterdir():
                if item.is_file():
                    _link_or_copy(item, mount / item.name)
        _link_or_copy(s2m_ckpt, assets_p / "spec2mol_np_best.pt")
        (tdp / "c2a_real_audit.json").write_text(
            json.dumps({"written": 1, "fallback_unchanged": False, "fired": [{"mid": locked_mid}]}),
            encoding="utf-8",
        )
        pd.DataFrame(picked).to_csv(sub_p, index=False)
        pd.DataFrame(specs_rows).to_parquet(test_p, index=False)
        audit = fn(
            work_dir=tdp, sub_path=sub_p, jn4_cache=four_cache, test_parquet=test_p,
            assets_root=assets_p, alpha_jn=0.65, w_d2=0.15, w_log=0.45, rrf_alpha=0.25,
            lib_shield_tau=0.80, meta_r1_margin=0.35, device="cuda",
            lib_shield_override=shields, models_dir_override=tail_models,
            fp_bits_override=bits_p, v2_pool_override=tdp, casmi_code_override=code_p,
        )
        assert audit["status"] == "written", audit
        assert audit["all_eight_self_ok"] is True, audit
        assert audit["d2_ok"] is True and audit["meta_ranker_ok"] is True, audit
        assert audit["s2m_ok"] is True and audit["c3_ok"] is True, audit
        assert audit["ext_rescue_ok"] is True, audit
        assert audit['ranker_version'].startswith('v165_')
        out_df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        for row_in, row_out in zip(picked, out_df.itertuples(index=False), strict=True):
            assert row_in['molecule_id'] == row_out.molecule_id
            before, after = row_in["smiles"].split(";"), row_out.smiles.split(";")
            added = set(after) - set(before)
            assert len(added) <= 1 and len(set(after)) == len(after) == min(25, len(before) + len(added))
            if row_in["molecule_id"] == locked_mid:
                assert before[0] == after[0], "C2a-locked Rank-1 was moved!"
