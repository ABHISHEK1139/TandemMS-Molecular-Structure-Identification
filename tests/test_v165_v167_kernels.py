"""Verification & live CUDA runtime parity tests for CASMI 2026 v165, v166, v167 kernels."""
from __future__ import annotations

import ast
import importlib.util
import json
import pickle
import shutil
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = Path(r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry")
ASSETS_ROOT = ROOT if (ROOT / "artifacts" / "swarm_v165_bundle").is_dir() else MAIN_ROOT

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ASSETS_ROOT) not in sys.path:
    sys.path.append(str(ASSETS_ROOT))

from scripts.build_iter17_kernel import check_cells, digest  # noqa: E402
from scripts.build_v163_kernel import D2_DATASET  # noqa: E402
from scripts.build_v165_kernel import (  # noqa: E402
    DEFAULT_OUTPUT as OUT_165,
    KERNEL as KERNEL_165,
    META_DATASET as META_165,
    build as build_165,
)
from scripts.build_v166_kernel import (  # noqa: E402
    DEFAULT_OUTPUT as OUT_166,
    FIORA_DATASET,
    KERNEL as KERNEL_166,
    META_DATASET as META_166,
    SPEC2MOL_DATASET,
    build as build_166,
)
from scripts.build_v167_kernel import (  # noqa: E402
    DEFAULT_OUTPUT as OUT_167,
    KERNEL as KERNEL_167,
    META_DATASET as META_167,
    PCL_DATASET,
    build as build_167,
)
from scripts.build_v167_strict_kernel import build as build_167_strict  # noqa: E402

SOURCE_DIR = ASSETS_ROOT / "artifacts" / "ref_kernels" / "casmi_20261214" / "3"
BUNDLE_165 = ASSETS_ROOT / "artifacts" / "swarm_v165_bundle"
BUNDLE_166 = ASSETS_ROOT / "artifacts" / "swarm_v166_bundle"
BUNDLE_167 = ASSETS_ROOT / "artifacts" / "swarm_v167_bundle"


def _ensure_built(out_dir: Path, build_fn):
    build_fn(source=SOURCE_DIR, output=out_dir)
    meta = json.loads((out_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    raw = (out_dir / meta["code_file"]).read_bytes()
    nb = json.loads(raw)
    return nb, meta, raw


def _link_or_copy(src_item: Path, dst_item: Path):
    try:
        dst_item.symlink_to(src_item)
    except OSError:
        if src_item.is_dir():
            shutil.copytree(src_item, dst_item)
        else:
            shutil.copy2(src_item, dst_item)


def test_v165_metadata_bundle_and_upstream_integrity():
    nb, meta, raw = _ensure_built(OUT_165, build_165)
    assert meta["id"] == KERNEL_165
    assert meta["enable_internet"] is False
    assert meta["enable_gpu"] is True
    assert D2_DATASET in meta["dataset_sources"]
    assert META_165 in meta["dataset_sources"]
    assert len(raw) < 1_045_000, f"Notebook {len(raw)} bytes exceeds Kaggle 1 MiB limit!"

    src_meta = json.loads((SOURCE_DIR / "kernel-metadata.json").read_bytes())
    src_nb = json.loads((SOURCE_DIR / src_meta["code_file"]).read_bytes())
    orig_hashes, _, _ = check_cells(src_nb["cells"])

    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 41
    for idx, src in enumerate(code_cells):
        ast.parse(src, filename=f"v165:code_cell_{idx}")
        if idx not in (38, 39):
            assert digest(src.encode()) == orig_hashes[idx], f"Upstream code cell {idx} drifted!"

    c40, c41 = code_cells[38], code_cells[39]
    assert "_sw[0], _sw[_ci] = chal, lead" in c40
    assert "NEON17_META_R1_MARGIN = 0.35" in c41
    assert "meta_ranker_infer_v2.py" in c41
    assert "compute_d2_e1_from_logits" in c41
    assert "build_features_v2" in c41

    assert BUNDLE_165.is_dir()
    bad_files = [p.name for p in BUNDLE_165.rglob("*") if p.suffix in (".pkl", ".pickle", ".joblib")]
    assert not bad_files, f"Forbidden pickle files: {bad_files}"
    np.load(BUNDLE_165 / "meta_arrays.npz", allow_pickle=False)
    payload = json.loads(zlib.decompress((BUNDLE_165 / "meta_models.json.zlib").read_bytes()).decode("utf-8"))
    assert payload["n_feat"] == 79
    assert len(payload["folds"]) == 5


def test_v165_cell41_live_cuda_parity_on_four_np_slates():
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
    if not (tail_models.is_dir() and (d2_dir / "dreamsfp_d2.pt").is_file() and bits_p.is_file()):
        pytest.skip("Local model assets missing")

    nb, _, _ = _ensure_built(OUT_165, build_165)
    c41 = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][39]
    src = c41[c41.index("import importlib.util") : c41.index("def _run_neon17_cell39")]
    ns = {"__name__": "v165_parity_test"}
    exec(compile(src, "<v165_cell41>", "exec"), ns)
    fn = ns["run_neon17_e160_12arch_fdb_fusion"]

    rows = json.loads((ASSETS_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"]
    specs_raw = json.loads((ASSETS_ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_bytes())["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs_raw if r["included_in_primary_metrics"]}
    from scripts.score_iter17_np import spec_record
    four_scores = json.loads((ASSETS_ROOT / "artifacts/iter17_local_20261214/scores.json").read_text(encoding="utf-8"))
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
            specs_rows.append(dict(molecule_id=mid, **vars(spec_record(sp))))
        for j, k in enumerate(("v10", "v9", "cp", "v11")):
            four_cache[k][mid] = {s: v[j] for s, v in zip(top, four_scores["scores"][idx]) if v[j] is not None}
        if len(picked) >= 4:
            break
    assert len(picked) == 4
    locked_mid = picked[0]["molecule_id"]

    with tempfile.TemporaryDirectory(prefix="v165_test_") as td:
        tdp = Path(td)
        sub_p = tdp / "submission.csv"
        test_p = tdp / "test.parquet"
        assets_p = tdp / "inputs"
        assets_p.mkdir()

        bundle_files = [
            BUNDLE_165 / "meta_models.json.zlib",
            BUNDLE_165 / "meta_arrays.npz",
            BUNDLE_165 / "meta_ranker_infer_v2.py",
        ]
        for src_item in list(tail_models.iterdir()) + [d2_dir / "dreamsfp_d2.pt", d2_dir / "dreams_model.py"] + bundle_files:
            if src_item.name == "__pycache__":
                continue
            dst_item = assets_p / src_item.name
            try:
                dst_item.symlink_to(src_item)
            except OSError:
                if src_item.is_dir():
                    shutil.copytree(src_item, dst_item)
                else:
                    shutil.copy2(src_item, dst_item)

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
        assert audit["meta_ranker_ok"] is True, audit
        assert audit["c2a_fired_shielded"] == 1, audit
        assert audit["fp_stats"]["rdkit_fail"] == 0, audit
        assert audit["graph_fail"] == 0, audit

        out_df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        for row_in, row_out in zip(picked, out_df.itertuples(index=False)):
            b = row_in["smiles"].split(";")
            a = row_out.smiles.split(";")
            assert sorted(b) == sorted(a)
            if row_in["molecule_id"] == locked_mid:
                assert b[0] == a[0], "C2a-locked Rank-1 was moved!"


def _check_bundle_and_nb(nb, meta, raw, expected_id, expected_datasets, expected_margin, bundle_dir, expected_nfeat, need_c3=False):
    assert meta["id"] == expected_id
    assert meta["enable_internet"] is False
    assert meta["enable_gpu"] is True
    for ds in expected_datasets:
        assert ds in meta["dataset_sources"], f"Missing dataset {ds}"
    assert len(raw) < 1_045_000, f"Notebook {len(raw)} bytes exceeds Kaggle 1 MiB limit!"

    src_meta = json.loads((SOURCE_DIR / "kernel-metadata.json").read_bytes())
    src_nb = json.loads((SOURCE_DIR / src_meta["code_file"]).read_bytes())
    orig_hashes, _, _ = check_cells(src_nb["cells"])

    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 41
    for idx, src in enumerate(code_cells):
        ast.parse(src, filename=f"{expected_id}:code_cell_{idx}")
        if idx not in (38, 39):
            assert digest(src.encode()) == orig_hashes[idx], f"Upstream code cell {idx} drifted!"

    c40, c41 = code_cells[38], code_cells[39]
    assert "_sw[0], _sw[_ci] = chal, lead" in c40
    assert f"NEON17_META_R1_MARGIN = {expected_margin}" in c41
    assert "kaggle_mm_helpers.py" in c41

    assert bundle_dir.is_dir()
    bad_files = [p.name for p in bundle_dir.rglob("*") if p.suffix in (".pkl", ".pickle", ".joblib")]
    assert not bad_files, f"Forbidden pickle files: {bad_files}"
    np.load(bundle_dir / "meta_arrays.npz", allow_pickle=False)
    payload = json.loads(zlib.decompress((bundle_dir / "meta_models.json.zlib").read_bytes()).decode("utf-8"))
    assert payload["n_feat"] == expected_nfeat
    assert len(payload["folds"]) == 5
    if need_c3:
        assert (bundle_dir / "class3_dual_contrast_net.pt").is_file()
        assert (bundle_dir / "fp_bits_6930.npy").is_file()


def test_v166_metadata_bundle_and_upstream_integrity():
    nb, meta, raw = _ensure_built(OUT_166, build_166)
    _check_bundle_and_nb(
        nb, meta, raw, KERNEL_166,
        (D2_DATASET, META_166, SPEC2MOL_DATASET, FIORA_DATASET),
        0.30, BUNDLE_166, 90, need_c3=True,
    )
    c41 = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][39]
    assert "score_spec2mol_np" in c41
    assert "score_class3_dual_contrast" in c41
    assert "score_fiora_os_v1" in c41
    assert "include_s2m_c3=True, include_fiora=True" in c41


def test_v167_metadata_bundle_and_upstream_integrity():
    nb, meta, raw = _ensure_built(OUT_167, build_167)
    _check_bundle_and_nb(
        nb, meta, raw, KERNEL_167,
        (D2_DATASET, META_167, SPEC2MOL_DATASET, PCL_DATASET),
        0.35, BUNDLE_167, 87, need_c3=True,
    )
    c41 = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][39]
    assert "score_spec2mol_np" in c41
    assert "score_class3_dual_contrast" in c41
    assert "conditional_pool_rescue_v167" in c41
    assert "include_s2m_c3=True, include_fiora=False" in c41


def _pick_four_np_slates_with_ce():
    rows = json.loads((ASSETS_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"]
    specs_raw = json.loads((ASSETS_ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_bytes())["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs_raw if r["included_in_primary_metrics"]}
    ps_meta_p = ASSETS_ROOT / "artifacts/scratch/np_gate_per_spec_meta.json"
    ps_meta = json.loads(ps_meta_p.read_bytes())["by_raw_key14"] if ps_meta_p.is_file() else {}
    from scripts.score_iter17_np import spec_record
    four_scores = json.loads((ASSETS_ROOT / "artifacts/iter17_local_20261214/scores.json").read_text(encoding="utf-8"))
    picked, specs_rows = [], []
    four_cache = {k: {} for k in ("v10", "v9", "cp", "v11")}
    shields = {}
    for r in rows:
        mid = r["mid"]
        if mid not in four_scores["mapping"] or r["d_max"] >= 0.80 or len(r["ordered_smiles"]) < 5:
            continue
        qk = mid.rsplit("_", 1)[0]
        sps = spectra[qk]
        ce_list = [s.get("collision_energy_ev") for s in (ps_meta.get(qk, {}).get("spectra") or [])]
        has_fiora_spec = any(
            sp.get("adduct") in {"[M+H]+", "[M-H]-", "[M]+", "[M]-"}
            and (len(ce_list) > si and ce_list[si] and 1.0 < float(np.mean(ce_list[si])) <= 100.0)
            for si, sp in enumerate(sps)
        )
        if not picked and not has_fiora_spec:
            continue
        top = r["ordered_smiles"][:25]
        idx = four_scores["mapping"][mid]
        picked.append(dict(molecule_id=mid, smiles=";".join(top)))
        shields[mid] = r["d_max"]
        for si, sp in enumerate(sps):
            rec = vars(spec_record(sp))
            if rec.get("collision_energy_ev") is None and len(ce_list) > si and ce_list[si] is not None:
                rec["collision_energy_ev"] = ce_list[si]
            specs_rows.append(dict(molecule_id=mid, **rec))
        for j, k in enumerate(("v10", "v9", "cp", "v11")):
            four_cache[k][mid] = {s: v[j] for s, v in zip(top, four_scores["scores"][idx]) if v[j] is not None}
        if len(picked) >= 4:
            break
    assert len(picked) == 4
    return picked, specs_rows, four_cache, shields


def test_v166_cell41_live_cuda_parity_on_four_np_slates():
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
    fiora_dir = ASSETS_ROOT / "artifacts/ref_datasets/fiora_os_v1"
    if not (tail_models.is_dir() and (d2_dir / "dreamsfp_d2.pt").is_file() and s2m_ckpt.is_file() and fiora_dir.is_dir()):
        pytest.skip("Local v166 model assets missing")

    nb, _, _ = _ensure_built(OUT_166, build_166)
    c41 = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][39]
    src = c41[c41.index("import importlib.util") : c41.index("def _run_neon17_cell39")]
    ns = {"__name__": "v166_parity_test"}
    exec(compile(src, "<v166_cell41>", "exec"), ns)
    fn = ns["run_neon17_e160_12arch_fdb_fusion"]

    picked, specs_rows, four_cache, shields = _pick_four_np_slates_with_ce()
    locked_mid = picked[0]["molecule_id"]

    with tempfile.TemporaryDirectory(prefix="v166_test_") as td:
        tdp = Path(td)
        sub_p = tdp / "submission.csv"
        test_p = tdp / "test.parquet"
        assets_p = tdp / "inputs"
        assets_p.mkdir()

        for src_item in (
            list(tail_models.iterdir())
            + [d2_dir / "dreamsfp_d2.pt", d2_dir / "dreams_model.py", s2m_py]
            + [p for p in BUNDLE_166.iterdir() if p.is_file() and p.name != "dataset-metadata.json"]
        ):
            if src_item.name == "__pycache__":
                continue
            _link_or_copy(src_item, assets_p / src_item.name)
        _link_or_copy(s2m_ckpt, assets_p / "spec2mol_np_best.pt")
        _link_or_copy(fiora_dir, assets_p / "casmi26-fiora-os-v1")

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
            meta_r1_margin=0.30,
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
        assert audit["s2m_ok"] is True, audit
        assert audit["c3_ok"] is True, audit
        assert audit["fiora_ok"] is True, audit
        assert audit["fiora_info"]["scored_mols"] >= 1, audit
        assert audit["meta_ranker_ok"] is True, audit
        assert audit["c2a_fired_shielded"] == 1, audit

        out_df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        for row_in, row_out in zip(picked, out_df.itertuples(index=False)):
            b = row_in["smiles"].split(";")
            a = row_out.smiles.split(";")
            assert sorted(b) == sorted(a)
            if row_in["molecule_id"] == locked_mid:
                assert b[0] == a[0], "C2a-locked Rank-1 was moved!"


def test_v167_cell41_live_cuda_parity_on_four_np_slates():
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
    if not (tail_models.is_dir() and (d2_dir / "dreamsfp_d2.pt").is_file() and s2m_ckpt.is_file() and pcl_p.is_file() and np_p.is_file()):
        pytest.skip("Local v167 model assets missing")

    nb, _, _ = _ensure_built(OUT_167, build_167)
    c41 = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][39]
    src = c41[c41.index("import importlib.util") : c41.index("def _run_neon17_cell39")]
    ns = {"__name__": "v167_parity_test"}
    exec(compile(src, "<v167_cell41>", "exec"), ns)
    fn = ns["run_neon17_e160_12arch_fdb_fusion"]

    picked, specs_rows, four_cache, shields = _pick_four_np_slates_with_ce()
    locked_mid = picked[0]["molecule_id"]

    with tempfile.TemporaryDirectory(prefix="v167_test_") as td:
        tdp = Path(td)
        sub_p = tdp / "submission.csv"
        test_p = tdp / "test.parquet"
        assets_p = tdp / "inputs"
        assets_p.mkdir()

        for src_item in (
            list(tail_models.iterdir())
            + [d2_dir / "dreamsfp_d2.pt", d2_dir / "dreams_model.py", s2m_py, pcl_p, np_p]
            + [p for p in BUNDLE_167.iterdir() if p.is_file() and p.name != "dataset-metadata.json"]
        ):
            if src_item.name == "__pycache__":
                continue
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
        assert audit["s2m_ok"] is True, audit
        assert audit["c3_ok"] is True, audit
        assert audit["ext_rescue_ok"] is True, audit
        assert audit["meta_ranker_ok"] is True, audit
        assert audit["c2a_fired_shielded"] == 1, audit

        out_df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        for row_in, row_out in zip(picked, out_df.itertuples(index=False)):
            b = row_in["smiles"].split(";")
            a = row_out.smiles.split(";")
            assert 1 <= len(a) <= 25
            if row_in["molecule_id"] == locked_mid:
                assert b[0] == a[0], "C2a-locked Rank-1 was moved under v167!"


def test_v167_dx_external_pool_rescue_real_truths():
    """Verify conditional_pool_rescue_v167 rescues true structures absent from base top25 into Rank 2 while protecting Rank 1."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")

    d2_dir = ASSETS_ROOT / "artifacts/ref_datasets/dreamsfp_d2"
    bits_p = ASSETS_ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy"
    code_p = ASSETS_ROOT / "artifacts/ref_datasets/v4b/code"
    s2m_ckpt = ASSETS_ROOT / "artifacts/spec2mol_np/best.pt"
    s2m_py = ASSETS_ROOT / "src/models/spec2mol_np.py"
    pcl_p = ASSETS_ROOT / "artifacts/coverage/pubchemlite_curated.parquet"
    np_p = ASSETS_ROOT / "artifacts/ref_datasets/dmitriigluzdov_np_table/natural_products.parquet"
    if not ((d2_dir / "dreamsfp_d2.pt").is_file() and s2m_ckpt.is_file() and pcl_p.is_file() and np_p.is_file()):
        pytest.skip("Local v167 rescue assets missing")

    if str(code_p) not in sys.path:
        sys.path.insert(0, str(code_p))
    if str(d2_dir) not in sys.path:
        sys.path.insert(0, str(d2_dir))

    from src.inference import kaggle_mm_helpers as mmh
    import dreams_model as dm
    from casmi import chem as chem_mod, fpnet6 as fpnet6_mod
    from scripts.score_iter17_np import spec_record

    rows = json.loads((ASSETS_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"]
    specs_raw = json.loads((ASSETS_ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_bytes())["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs_raw if r["included_in_primary_metrics"]}
    pcl = pd.read_parquet(pcl_p)
    np_tab = pd.read_parquet(np_p)
    ext_keys = set(pcl["inchikey14"].astype(str)) | set(np_tab[~np_tab["in_casmi_pool"]]["scorer_key"].astype(str))

    dx_rows = []
    for r in rows:
        if r["tier"] == "D2" and r["d_max"] < 0.80 and r["truth_official_key14"] in ext_keys and len(r["ordered_smiles"]) >= 5:
            dx_rows.append(r)
        if len(dx_rows) >= 6:
            break
    assert len(dx_rows) == 6

    bits10 = np.load(bits_p)
    device = "cuda"
    active_mids = [r["mid"] for r in dx_rows]
    spec_recs, all_cands_by_mid, reordered_by_mid, fp_by_mol, lib_max_by_mid, truth_by_mid = [], {}, {}, {}, {}, {}
    for r in dx_rows:
        mid = r["mid"]
        truth = r["truth_official_key14"]
        truth_by_mid[mid] = truth
        base_no_truth = [s for s, k in zip(r["ordered_smiles"][:25], r["ordered_official_keys"][:25]) if k != truth]
        all_cands_by_mid[mid] = base_no_truth
        reordered_by_mid[mid] = list(base_no_truth)
        lib_max_by_mid[mid] = float(r["d_max"])
        K = len(base_no_truth)
        F = np.zeros((K, len(bits10)), dtype=np.float32)
        ok = np.zeros(K, dtype=bool)
        for j, s in enumerate(base_no_truth):
            rf = chem_mod.raw_fingerprint(s)
            if rf is not None:
                F[j] = rf[bits10].astype(np.float32)
                ok[j] = True
        fp_by_mol[mid] = (F, ok)
        for sp in spectra[mid.rsplit("_", 1)[0]]:
            spec_recs.append(dict(molecule_id=mid, **vars(spec_record(sp))))

    spec_df = pd.DataFrame(spec_recs)
    from casmi.spectra import merge_spectra
    from scripts.build_v165_kernel import ranker_spectra
    s_items, s_spans, m_items, m_spans, _ = ranker_spectra(active_mids, spec_df, chem_mod, fpnet6_mod, merge_spectra)

    ck_d2 = torch.load(d2_dir / "dreamsfp_d2.pt", map_location="cpu", weights_only=False)
    d2_net = dm.dreams_fp_from_ckpt(ck_d2, device=device)
    with torch.inference_mode():
        d2_sz = np.concatenate([d2_net(*fpnet6_mod.collate(s_items[st:st + 64], device))[0].float().cpu().numpy() for st in range(0, len(s_items), 64)], 0)
        d2_mz = d2_net(*fpnet6_mod.collate(m_items, device))[0].float().cpu().numpy()
    del d2_net
    d2_tan_raw, d2_cos_raw, d2_query_logits = {}, {}, {}
    for mi, mid in enumerate(active_mids):
        a, b = s_spans[mi]
        ma, mb = m_spans[mi]
        z64 = (0.5 * (d2_sz[a:b].mean(0) + d2_mz[ma:mb].mean(0))).astype(np.float64)
        d2_query_logits[mid] = z64
        F, val = fp_by_mol[mid]
        F64 = F.astype(np.float64)
        fsum = F64.sum(1)
        p = 1.0 / (1.0 + np.exp(-np.clip(z64, -20.0, 20.0)))
        p2 = float((p * p).sum())
        fdot = F64 @ p
        d2_tan_raw[mid] = np.where(val, fdot / np.maximum(1e-9, fsum + p2 - fdot), np.nan)
        d2_cos_raw[mid] = np.where(val, (F64 @ z64) / np.sqrt(np.maximum(1.0, fsum)), np.nan)

    with tempfile.TemporaryDirectory(prefix="v167_dx_") as td:
        tdp = Path(td)
        shutil.copy2(s2m_ckpt, tdp / "spec2mol_np_best.pt")
        shutil.copy2(s2m_py, tdp / "spec2mol_np.py")
        shutil.copy2(pcl_p, tdp / "pubchemlite_curated.parquet")
        shutil.copy2(np_p, tdp / "natural_products.parquet")
        s2m_fp, s2m_ct, s2m_ctx, _ = mmh.score_spec2mol_np(tdp, active_mids, s_items, s_spans, m_items, m_spans, fp_by_mol, reordered_by_mid, len(bits10), fpnet6_mod, device, keep_model=True)
        c3_cos, c3_fp, c3_ctx, _ = mmh.score_class3_dual_contrast(BUNDLE_167, active_mids, spec_df, s_items, s_spans, reordered_by_mid, fpnet6_mod, device, keep_model=True)
        rescued, ext_info = mmh.conditional_pool_rescue_v167(
            tdp, active_mids, spec_df, reordered_by_mid, all_cands_by_mid, lib_max_by_mid,
            d2_tan_raw, d2_cos_raw, d2_query_logits,
            s2m_fp, s2m_ct, s2m_ctx, c3_cos, c3_fp, c3_ctx,
            bits10, chem_mod, device,
        )
        assert ext_info["ok"] is True, ext_info
        assert ext_info["rescued_mols"] >= 4, ext_info
        hits = 0
        for mid in active_mids:
            assert rescued[mid][0] == reordered_by_mid[mid][0], f"Rank-1 moved on {mid}"
            assert len(rescued[mid]) <= 25
            rkeys = [mmh._canonical_key14(s) for s in rescued[mid]]
            if truth_by_mid[mid] in rkeys:
                hits += 1
        assert hits >= 4, f"Expected >= 4/6 DX truth rescues, got {hits}"


def test_offline_class3_preprocessing_and_official_identity():
    import base64
    import lzma
    from scripts.build_v165_kernel import embedded_helpers
    from src.models.fpnet import prep_peaks
    from scripts.experiment_mist_np_gate import official_key

    mz = np.r_[np.linspace(51, 99, 113), np.arange(110, 1100, 10), 1101.75]
    intensity = np.linspace(1, .1, len(mz))
    intensity[-1] = 2
    expected = prep_peaks(mz, intensity, 1100, max_peaks=96)
    for version in (166, 167):
        tree = ast.parse(embedded_helpers(version).split('base64.b85decode(')[1].split('))\n')[0], mode='eval')
        helper = lzma.decompress(base64.b85decode(ast.literal_eval(tree)))
        ns = {'__name__': 'offline_helper'}
        exec(compile(helper, 'kaggle_mm_helpers.py', 'exec'), ns)
        got = ns['_prep_c3'](mz, intensity, 1100, max_peaks=96)
        for a, b in zip(got, expected):
            np.testing.assert_array_equal(a, b)
        for smi in ['O=c1cccc[nH]1', 'Oc1ccccn1', 'CC(=O)CC(=O)C', 'C[C@H](O)C(=O)O']:
            assert ns['_canonical_key14'](smi) == official_key(smi)


def test_external_leader_requires_unanimity_and_respects_lock():
    from src.inference.kaggle_mm_helpers import _insert_candidates
    base = [f'b{i}' for i in range(25)]
    ext = ['first', 'second']
    signals = np.tile(np.r_[1., np.zeros(24), 4., 2.], (3, 1))
    promoted, count, moved = _insert_candidates(base, ext, signals, unlock=True)
    assert moved and count == 2 and promoted == ['first', 'b0', 'second'] + base[1:23]
    locked, _, moved = _insert_candidates(base, ext, signals, unlock=True, locked=True)
    assert not moved and locked == ['b0', 'first', 'second'] + base[1:23]
    signals[2, 0] = 5
    disputed, _, moved = _insert_candidates(base, ext, signals, unlock=True)
    assert not moved and disputed[0] == 'b0'


def test_strict_external_policy_is_one_candidate_and_preserves_protected_leader():
    """The strict rescue arm admits only a unanimous, large-margin candidate."""
    from src.inference.kaggle_mm_helpers import _insert_candidates

    base = [f'b{i}' for i in range(25)]
    ext = ['first', 'second']
    signals = np.zeros((3, 27), dtype=float)
    signals[:, 25] = 2.0
    signals[:, 26] = 1.5

    promoted, count, moved = _insert_candidates(base, ext, signals, strict_only=True)
    assert moved and count == 1
    assert promoted == ['first'] + base[:24]

    locked, count, moved = _insert_candidates(base, ext, signals, strict_only=True, locked=True)
    assert not moved and count == 1
    assert locked == ['b0', 'first'] + base[1:24]

    disputed_signals = signals.copy()
    disputed_signals[2, 25] = -1.0
    rejected, count, moved = _insert_candidates(base, ext, disputed_signals, strict_only=True)
    assert not moved and count == 0 and rejected == base

    # Beating the runner-up is insufficient if a stronger base candidate is close.
    narrow = signals.copy()
    narrow[:, 4] = 1.99
    assert _insert_candidates(base, ext, narrow, strict_only=True) == (base, 0, False)


def test_generated_v167_strict_notebook_executes_strict_rescue_policy(tmp_path):
    """The separate strict artifact must call the generated helper in strict mode."""
    import base64
    import lzma

    from scripts.build_v165_kernel import embedded_helpers

    output = tmp_path / "v167_strict"
    build_167_strict(source=SOURCE_DIR, output=output)
    meta = json.loads((output / "kernel-metadata.json").read_bytes())
    raw = (output / meta["code_file"]).read_bytes()
    assert meta["id"] == "abhishek6545/casmi26-v167-class3-pool-rescue-strict"
    assert len(raw) < 1_045_000
    notebook = json.loads(raw)
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code) == 41
    rescue_calls = [line for line in code[39].splitlines() if "strict_only=True" in line]
    assert len(rescue_calls) == 1
    assert "locked_mids=_c2a_fired_mids,\n                strict_only=True," in code[39]
    ast.parse(code[39])

    helper_expr = embedded_helpers(167).split("base64.b85decode(", 1)[1].split("))\n", 1)[0]
    tree = ast.parse(helper_expr, mode="eval")
    helper = lzma.decompress(base64.b85decode(ast.literal_eval(tree)))
    runtime = {"__name__": "generated_v167_strict_helper"}
    exec(compile(helper, "generated_v167_strict_helper.py", "exec"), runtime)
    insert = runtime["_insert_candidates"]
    base = [f"b{i}" for i in range(25)]
    external = ["winner", "runner_up"]
    signals = np.zeros((3, 27), dtype=float)
    signals[:, 25], signals[:, 26] = 2.0, 1.5

    promoted, count, moved = insert(base, external, signals, strict_only=True)
    assert moved and count == 1 and promoted[:3] == ["winner", "b0", "b1"]
    locked, count, moved = insert(base, external, signals, strict_only=True, locked=True)
    assert not moved and count == 1 and locked[:3] == ["b0", "winner", "b1"]
    disagreement = signals.copy()
    disagreement[2, 25] = -1.0
    assert insert(base, external, disagreement, strict_only=True) == (base, 0, False)
