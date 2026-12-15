"""Packaging and CPU-mode parity checks for the v164, v165, and v168_strict CPU ports."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from scripts.build_cpu_ports_v164_v165_v168 import (
    CPU_PATCH_CELLS,
    CPU_REF_DIR,
    REF_0532,
    TARGETS,
    build_one,
    load_code_cells,
)

ROOT = Path(__file__).resolve().parents[1]


def test_cpu_ports_metadata_size_and_cell_parity(tmp_path):
    cpu_meta = json.loads((CPU_REF_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    _, cpu_cells = load_code_cells(CPU_REF_DIR / cpu_meta["code_file"])
    _, ref_cells = load_code_cells(REF_0532)

    for target in TARGETS:
        spec = dict(target, out_dir=tmp_path / target["name"])
        info = build_one(spec, cpu_cells, ref_cells)
        assert info["bytes"] <= 1_048_576
        meta = json.loads((spec["out_dir"] / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["enable_gpu"] is False
        assert meta["enable_internet"] is False
        assert meta["is_private"] is True
        _, code = load_code_cells(spec["out_dir"] / meta["code_file"])
        assert len(code) == 41
        for i, cell in enumerate(code):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"{target['name']}:cell_{i}")
            if i in CPU_PATCH_CELLS:
                assert src == "".join(cpu_cells[i]["source"])
            elif i not in (38, 39):
                assert src.strip() == "".join(ref_cells[i]["source"]).strip()


def _run_simple_cpu_port(port: str, bundle_name: str, notebook_name: str):
    """Run the non-rescue CPU ports on the same four measured-energy slates."""
    import tempfile

    import pandas as pd
    from tests.test_v165_v167_kernels import _link_or_copy, _pick_four_np_slates_with_ce

    tail_models = ROOT / "artifacts/iter17_tail_20261214/models"
    d2_dir = ROOT / "artifacts/ref_datasets/dreamsfp_d2"
    bits_p = ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy"
    code_p = ROOT / "artifacts/ref_datasets/v4b/code"
    bundle = ROOT / "artifacts" / bundle_name
    notebook = ROOT / "artifacts" / port / notebook_name
    if not (tail_models.is_dir() and (d2_dir / "dreamsfp_d2.pt").is_file()
            and bits_p.is_file() and code_p.is_dir() and bundle.is_dir() and notebook.is_file()):
        pytest.skip(f"Local {port} assets missing")

    _, code = load_code_cells(notebook)
    cell41 = "".join(code[39]["source"])
    source = cell41[cell41.index("import importlib.util") : cell41.index("def _run_neon17_cell39")]
    ns = {"__name__": f"{port}_cpu_parity_test"}
    exec(compile(source, f"<{port}_cpu_cell41>", "exec"), ns)
    fn = ns["run_neon17_e160_12arch_fdb_fusion"]
    picked, specs_rows, four_cache, shields = _pick_four_np_slates_with_ce()
    locked_mid = picked[0]["molecule_id"]

    with tempfile.TemporaryDirectory(prefix=f"{port}_cpu_") as td:
        tdp = Path(td)
        assets = tdp / "inputs"
        assets.mkdir()
        for src_item in list(tail_models.iterdir()) + [d2_dir / "dreamsfp_d2.pt", d2_dir / "dreams_model.py"]:
            if src_item.name != "__pycache__":
                _link_or_copy(src_item, assets / src_item.name)
        for src_item in bundle.iterdir():
            if src_item.is_file() and src_item.name != "dataset-metadata.json":
                _link_or_copy(src_item, assets / src_item.name)
        (tdp / "c2a_real_audit.json").write_text(
            json.dumps({"written": 1, "fallback_unchanged": False, "fired": [{"mid": locked_mid}]}),
            encoding="utf-8",
        )
        sub_path, test_path = tdp / "submission.csv", tdp / "test.parquet"
        pd.DataFrame(picked).to_csv(sub_path, index=False)
        pd.DataFrame(specs_rows).to_parquet(test_path, index=False)
        audit = fn(
            work_dir=tdp,
            sub_path=sub_path,
            jn4_cache=four_cache,
            test_parquet=test_path,
            assets_root=assets,
            alpha_jn=0.65,
            w_d2=0.15,
            w_log=0.45,
            rrf_alpha=0.25,
            lib_shield_tau=0.80,
            meta_r1_margin=0.35,
            device="cpu",
            lib_shield_override=shields,
            models_dir_override=assets,
            fp_bits_override=bits_p,
            v2_pool_override=tdp,
            casmi_code_override=code_p,
        )
        assert audit["status"] == "written", audit
        assert audit["device"] == "cpu", audit
        assert audit["all_eight_self_ok"] is True, audit
        assert audit["d2_ok"] is True and audit["d2_scored"] == 4, audit
        assert audit["meta_ranker_ok"] is True, audit
        assert audit["c2a_fired_shielded"] == 1, audit
        assert audit["fp_stats"]["rdkit_fail"] == 0 and audit["graph_fail"] == 0, audit
        output = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        for before, after in zip(picked, output.itertuples(index=False), strict=True):
            assert sorted(before["smiles"].split(";")) == sorted(after.smiles.split(";"))
            if before["molecule_id"] == locked_mid:
                assert before["smiles"].split(";")[0] == after.smiles.split(";")[0]


def test_v165_cpu_live_execution_on_four_np_slates():
    _run_simple_cpu_port(
        "kaggle_v165_cpu_kernel",
        "swarm_v165_bundle",
        "casmi26-v165-sett79-d2e1-cpu.ipynb",
    )


def test_v164_cpu_live_execution_on_four_np_slates():
    _run_simple_cpu_port(
        "kaggle_v164_cpu_kernel",
        "swarm_v164_bundle",
        "casmi26-v164-iter17-swap-d2-ens52-cpu.ipynb",
    )


def test_v168_strict_cpu_live_execution_on_four_np_slates():
    torch = pytest.importorskip("torch")
    from rdkit import rdBase
    if rdBase.rdkitVersion != "2026.03.3":
        pytest.skip(f"Requires RDKit 2026.03.3, found {rdBase.rdkitVersion}")

    import shutil
    import tempfile
    import pandas as pd
    from tests.test_v165_v167_kernels import _link_or_copy, _pick_four_np_slates_with_ce

    tail_models = ROOT / "artifacts/iter17_tail_20261214/models"
    d2_dir = ROOT / "artifacts/ref_datasets/dreamsfp_d2"
    bits_p = ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy"
    code_p = ROOT / "artifacts/ref_datasets/v4b/code"
    s2m_ckpt = ROOT / "artifacts/spec2mol_np/best.pt"
    s2m_py = ROOT / "src/models/spec2mol_np.py"
    pcl_p = ROOT / "artifacts/coverage/pubchemlite_curated.parquet"
    np_p = ROOT / "artifacts/ref_datasets/dmitriigluzdov_np_table/natural_products.parquet"
    b165 = ROOT / "artifacts/swarm_v165_bundle"
    b167 = ROOT / "artifacts/swarm_v167_bundle"
    nb_p = ROOT / "artifacts/kaggle_v168_strict_cpu_kernel/casmi26-v168-sett79-strict-cpu.ipynb"
    if not (tail_models.is_dir() and (d2_dir / "dreamsfp_d2.pt").is_file() and s2m_ckpt.is_file() and nb_p.is_file()):
        pytest.skip("Local v168_strict_cpu assets missing")

    _, code = load_code_cells(nb_p)
    c41 = "".join(code[39]["source"])
    src = c41[c41.index("import importlib.util") : c41.index("def _run_neon17_cell39")]
    ns = {"__name__": "v168_cpu_parity_test"}
    exec(compile(src, "<v168_cpu_cell41>", "exec"), ns)
    fn = ns["run_neon17_e160_12arch_fdb_fusion"]

    picked, specs_rows, four_cache, shields = _pick_four_np_slates_with_ce()
    locked_mid = picked[0]["molecule_id"]

    with tempfile.TemporaryDirectory(prefix="v168_cpu_") as td:
        tdp = Path(td)
        sub_p = tdp / "submission.csv"
        test_p = tdp / "test.parquet"
        assets_p = tdp / "inputs"
        (assets_p / "casmi26-meta-ranker-v165").mkdir(parents=True)
        (assets_p / "casmi26-meta-ranker-v167").mkdir(parents=True)

        for p in b165.iterdir():
            if p.is_file() and p.name != "dataset-metadata.json":
                _link_or_copy(p, assets_p / "casmi26-meta-ranker-v165" / p.name)
        for p in b167.iterdir():
            if p.is_file() and p.name != "dataset-metadata.json":
                _link_or_copy(p, assets_p / "casmi26-meta-ranker-v167" / p.name)
        for src_item in list(tail_models.iterdir()) + [d2_dir / "dreamsfp_d2.pt", d2_dir / "dreams_model.py", s2m_py, pcl_p, np_p]:
            if src_item.name != "__pycache__":
                _link_or_copy(src_item, assets_p / src_item.name)
        _link_or_copy(s2m_ckpt, assets_p / "spec2mol_np_best.pt")

        (tdp / "c2a_real_audit.json").write_text(
            json.dumps({"written": 1, "fallback_unchanged": False, "fired": [{"mid": locked_mid}]}),
            encoding="utf-8",
        )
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
            meta_r1_margin=0.35,
            device="cpu",
            lib_shield_override=shields,
            models_dir_override=assets_p,
            fp_bits_override=bits_p,
            v2_pool_override=tdp,
            casmi_code_override=code_p,
        )
        assert audit["status"] == "written", audit
        assert audit["device"] == "cpu", audit
        assert audit["all_eight_self_ok"] is True, audit
        assert audit["d2_ok"] is True, audit
        assert audit["s2m_ok"] is True, audit
        assert audit["c3_ok"] is True, audit
        assert audit["ext_rescue_ok"] is True, audit
        assert audit["meta_ranker_ok"] is True, audit
        assert audit["c2a_fired_shielded"] == 1, audit
        out_df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        for row_in, row_out in zip(picked, out_df.itertuples(index=False)):
            if row_in["molecule_id"] == locked_mid:
                assert row_in["smiles"].split(";")[0] == row_out.smiles.split(";")[0]

