"""Unit & parity test for scripts/build_v164_kernel.py and artifacts/swarm_v164_bundle/."""
from __future__ import annotations

import ast
import importlib.util
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = Path(r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry")
sys.path.insert(0, str(MAIN_ROOT))

_bld_spec = importlib.util.spec_from_file_location("build_v164_kernel", WORKTREE_ROOT / "scripts" / "build_v164_kernel.py")
_bld = importlib.util.module_from_spec(_bld_spec)
_bld_spec.loader.exec_module(_bld)


def main():
    # 1. Build v164 kernel into MAIN_ROOT/artifacts/kaggle_v164_kernel
    out_dir = MAIN_ROOT / "artifacts" / "kernels/final_submissions/kaggle_v164_kernel"
    _bld.build(output=out_dir)

    meta = json.loads((out_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert _bld.D2_DATASET in meta["dataset_sources"]
    assert _bld.META_DATASET in meta["dataset_sources"]
    assert meta["enable_gpu"] is True and meta["enable_internet"] is False

    nb_path = out_dir / meta["code_file"]
    raw = nb_path.read_bytes()
    assert len(raw) < 1_045_000, f"Notebook {len(raw)} bytes too large!"
    nb = json.loads(raw)
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 41

    s40 = "".join(code_cells[38]["source"])
    s41 = "".join(code_cells[39]["source"])
    ast.parse(s40)
    ast.parse(s41)

    # Verify v163 in-place C2a swap & v164 meta-ranker hooks are present
    assert "_sw[0], _sw[_ci] = chal, lead" in s40
    assert "NEON17_W_D2 = 0.15" in s41
    assert "NEON17_META_R1_MARGIN = 0.35" in s41
    assert "ens52_models.json.zlib" in s41
    assert "c2a_real_audit.json" in s41
    assert 'assert _st_aud.get("meta_ranker_ok") is True' in s41

    # 2. Functional parity test on Ens52MetaRanker + c2a_real_audit.json simulation on 20 cached NP rows
    bundle_dir = MAIN_ROOT / "artifacts" / "swarm_v164_bundle"
    spec_inf = importlib.util.spec_from_file_location("meta_ranker_infer", bundle_dir / "meta_ranker_infer.py")
    mod_inf = importlib.util.module_from_spec(spec_inf)
    spec_inf.loader.exec_module(mod_inf)
    ranker = mod_inf.Ens52MetaRanker(bundle_dir)

    rows = pickle.loads((MAIN_ROOT / "artifacts/scratch/swarm_meta_ranker_cache.pkl").read_bytes())
    boc = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"]
    active = [(ri, r) for ri, r in enumerate(rows) if len(r["keys25"]) >= 3 and r["d_max"] < 0.80][:20]
    shielded = [(ri, r) for ri, r in enumerate(rows) if len(r["keys25"]) >= 3 and r["d_max"] >= 0.80][:5]

    for ri, r in active:
        top25 = boc[ri]["ordered_smiles"][:25]
        X = mod_inf.build_ens52_features(top25, r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"])
        assert X.shape == (len(top25), 52)
        ord_free = ranker.rerank_top25(top25, X, lib_max=r["d_max"], c2a_locked_r1=False, r1_margin=0.35)
        ord_lock = ranker.rerank_top25(top25, X, lib_max=r["d_max"], c2a_locked_r1=True, r1_margin=0.35)
        assert sorted(ord_free) == list(range(len(top25)))
        assert sorted(ord_lock) == list(range(len(top25))) and ord_lock[0] == 0

    for ri, r in shielded:
        top25 = boc[ri]["ordered_smiles"][:25]
        X = mod_inf.build_ens52_features(top25, r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"])
        ord_sh = ranker.rerank_top25(top25, X, lib_max=r["d_max"], c2a_locked_r1=False, r1_margin=0.35)
        assert ord_sh == list(range(len(top25)))

    print(
        f"PASS: build_v164_kernel.py verified ({len(raw)/1024:.1f} KB, 41 code cells, "
        f"{len(meta['dataset_sources'])} datasets, 20 active + 5 shielded parity checks)."
    )


if __name__ == "__main__":
    main()
