"""Verification & CUDA runtime parity tests for CASMI 2026 v164 kernel (ens52 Rank-1 Unlocker)."""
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
ASSETS_ROOT = ROOT if (ROOT / "artifacts" / "swarm_v164_bundle").is_dir() else MAIN_ROOT

sys.path.insert(0, str(ROOT))
if str(ASSETS_ROOT) not in sys.path:
    sys.path.append(str(ASSETS_ROOT))

from scripts.build_iter17_kernel import check_cells, digest  # noqa: E402
from scripts.build_v163_kernel import D2_DATASET  # noqa: E402
from scripts.build_v164_kernel import DEFAULT_OUTPUT, KERNEL, META_DATASET, build  # noqa: E402

SOURCE_DIR = ASSETS_ROOT / "artifacts" / "ref_kernels" / "casmi_20261214" / "3"
BUNDLE_DIR = ASSETS_ROOT / "artifacts" / "swarm_v164_bundle"


def _ensure_built():
    if not (DEFAULT_OUTPUT / "kernel-metadata.json").is_file():
        build(source=SOURCE_DIR, output=DEFAULT_OUTPUT)
    meta = json.loads((DEFAULT_OUTPUT / "kernel-metadata.json").read_text(encoding="utf-8"))
    raw = (DEFAULT_OUTPUT / meta["code_file"]).read_bytes()
    nb = json.loads(raw)
    return nb, meta, raw


def test_v164_metadata_bundle_and_upstream_integrity():
    nb, meta, raw = _ensure_built()
    assert meta["id"] == KERNEL
    assert meta["enable_internet"] is False
    assert meta["enable_gpu"] is True
    assert D2_DATASET in meta["dataset_sources"]
    assert META_DATASET in meta["dataset_sources"]
    assert len(raw) < 1_045_000, f"Notebook {len(raw)} bytes too close to 1 MiB Kaggle limit!"

    # Upstream code cells 0..37 and 40 must remain byte-identical to pinned 0.532 release
    src_meta = json.loads((SOURCE_DIR / "kernel-metadata.json").read_bytes())
    src_nb = json.loads((SOURCE_DIR / src_meta["code_file"]).read_bytes())
    orig_hashes, _, _ = check_cells(src_nb["cells"])

    v164_code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(v164_code) == 41
    for idx, src in enumerate(v164_code):
        ast.parse(src, filename=f"v164:code_cell_{idx}")
        if idx not in (38, 39):
            assert digest(src.encode()) == orig_hashes[idx], f"Upstream code cell {idx} drifted!"

    # Zero-pickle bundle invariants
    assert BUNDLE_DIR.is_dir(), f"Missing bundle directory {BUNDLE_DIR}"
    bad_files = [p.name for p in BUNDLE_DIR.rglob("*") if p.suffix in (".pkl", ".pickle", ".joblib")]
    assert not bad_files, f"Forbidden pickle/joblib files in bundle: {bad_files}"

    total_bytes = sum(p.stat().st_size for p in BUNDLE_DIR.iterdir() if p.is_file() and p.name != "__pycache__")
    assert total_bytes < 2_500_000, f"Bundle {total_bytes} bytes exceeds 2.5 MB limit"

    npz = np.load(BUNDLE_DIR / "ens52_linear_mlp.npz", allow_pickle=False)
    assert "f0_lr_w" in npz and "f4_mlp_W0" in npz

    payload = json.loads(zlib.decompress((BUNDLE_DIR / "ens52_models.json.zlib").read_bytes()).decode("utf-8"))
    assert len(payload["folds"]) == 5
    assert len(payload["feature_names"]) == 52
    assert float(payload["r1_margin"]) == pytest.approx(0.35)


def test_v164_cell40_and_cell41_patches():
    nb, _, _ = _ensure_built()
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    c40, c41 = code_cells[38], code_cells[39]

    assert "[chal, lead] +" not in c40
    assert "_sw[0], _sw[_ci] = chal, lead" in c40

    assert "NEON17_ALPHA_JN = 0.65" in c41
    assert "NEON17_W_D2 = 0.15" in c41
    assert "NEON17_W_LOG = 0.45" in c41
    assert "NEON17_META_R1_MARGIN = 0.35" in c41
    assert "ens52_models.json.zlib" in c41
    assert "c2a_real_audit.json" in c41
    assert 'assert _st_aud.get("d2_ok") is True' in c41
    assert 'assert _st_aud.get("meta_ranker_ok") is True' in c41
    assert 'assert _st_aud.get("r1_moved", -1) >= 0' in c41


def test_v164_live_ens52_parity_and_shields():
    spec = importlib.util.spec_from_file_location("meta_ranker_infer_test", BUNDLE_DIR / "meta_ranker_infer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ranker = mod.Ens52MetaRanker(BUNDLE_DIR)

    cache_p = ASSETS_ROOT / "artifacts/scratch/swarm_meta_ranker_cache.pkl"
    rows_p = ASSETS_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json"
    if not (cache_p.is_file() and rows_p.is_file()):
        pytest.skip("NP gate cache missing")

    rows = pickle.loads(cache_p.read_bytes())
    boc = json.loads(rows_p.read_bytes())["rows"]

    active = [(ri, r) for ri, r in enumerate(rows) if len(r["keys25"]) >= 3 and r["d_max"] < 0.80][:15]
    shielded = [(ri, r) for ri, r in enumerate(rows) if len(r["keys25"]) >= 3 and r["d_max"] >= 0.80][:5]
    short = [(ri, r) for ri, r in enumerate(rows) if len(r["keys25"]) == 2 and r["d_max"] < 0.80][:3]
    assert len(active) == 15 and len(shielded) == 5 and len(short) >= 1

    for ri, r in active:
        top25 = boc[ri]["ordered_smiles"][:25]
        X = mod.build_ens52_features(top25, r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"])
        assert X.shape == (len(top25), 52)
        sc = ranker.score_molecule(X)
        ord_free = ranker.rerank_top25(top25, X, lib_max=r["d_max"], c2a_locked_r1=False, r1_margin=0.35)
        adj = sc.copy()
        adj[0] += 0.35
        assert ord_free == sorted(range(len(top25)), key=lambda i: -adj[i])

        ord_lock = ranker.rerank_top25(top25, X, lib_max=r["d_max"], c2a_locked_r1=True, r1_margin=0.35)
        assert ord_lock[0] == 0 and ord_lock[1:] == sorted(range(1, len(top25)), key=lambda i: -sc[i])

    for ri, r in shielded:
        top25 = boc[ri]["ordered_smiles"][:25]
        X = mod.build_ens52_features(top25, r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"])
        assert ranker.rerank_top25(top25, X, lib_max=r["d_max"], c2a_locked_r1=False) == list(range(len(top25)))

    for ri, r in short:
        top2 = boc[ri]["ordered_smiles"][:25]
        X = mod.build_ens52_features(top2, r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"])
        assert ranker.rerank_top25(top2, X, lib_max=r["d_max"], c2a_locked_r1=False) == [0, 1]


def test_v164_cell41_live_cuda_parity_on_four_np_slates():
    torch = pytest.importorskip("torch")
    from rdkit import rdBase

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for live 13-arch + DreamsFP D2 + ens52 check")
    if rdBase.rdkitVersion != "2026.03.3":
        pytest.skip(f"Requires RDKit 2026.03.3, found {rdBase.rdkitVersion}")

    tail_models = ASSETS_ROOT / "artifacts/iter17_tail_20261214/models"
    d2_dir = ASSETS_ROOT / "artifacts/ref_datasets/dreamsfp_d2"
    bits_p = ASSETS_ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy"
    code_p = ASSETS_ROOT / "artifacts/ref_datasets/v4b/code"
    if not (tail_models.is_dir() and (d2_dir / "dreamsfp_d2.pt").is_file() and bits_p.is_file()):
        pytest.skip("Local model assets missing")

    nb, _, _ = _ensure_built()
    c41 = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][39]
    src = c41[c41.index("import importlib.util") : c41.index("def _run_neon17_cell39")]
    ns = {"__name__": "v164_parity_test"}
    exec(compile(src, "<v164_cell41>", "exec"), ns)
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

    with tempfile.TemporaryDirectory(prefix="v164_test_") as td:
        tdp = Path(td)
        sub_p = tdp / "submission.csv"
        test_p = tdp / "test.parquet"
        assets_p = tdp / "inputs"
        assets_p.mkdir()

        bundle_files = [
            BUNDLE_DIR / "ens52_models.json.zlib",
            BUNDLE_DIR / "ens52_linear_mlp.npz",
            BUNDLE_DIR / "meta_ranker_infer.py",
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

        # Simulate Cell 40 C2a audit locking Rank-1 of picked[0]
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
        assert audit["d2_scored"] == 4, audit
        assert audit["meta_ranker_ok"] is True, audit
        assert audit["c2a_fired_shielded"] == 1, audit
        assert audit["n_jn4_full4"] == 4, audit
        assert audit["fp_stats"]["rdkit_fail"] == 0, audit
        assert audit["graph_fail"] == 0, audit
        assert audit["r1_moved"] >= 0, audit

        out_df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        for row_in, row_out in zip(picked, out_df.itertuples(index=False)):
            b = row_in["smiles"].split(";")
            a = row_out.smiles.split(";")
            assert sorted(b) == sorted(a)
            if row_in["molecule_id"] == locked_mid:
                assert b[0] == a[0], "C2a-locked Rank-1 was unexpectedly moved!"
