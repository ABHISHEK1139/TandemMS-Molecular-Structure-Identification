"""Build CASMI 2026 v164 kernel: v163 + offline zero-pickle ens52_no_dmax_meta Rank-1 Unlocker.

Extends v163 (0.532 Iter17 base + Cell 40 in-place C2a swap + Cell 41 DreamsFP D2 w_d2=0.15)
by loading the certified 1.927 MB zero-pickle `ens52_no_dmax_meta` bundle (`abhishek6545/casmi26-meta-ranker-v164`)
inside Cell 41 (`d_max < 0.80 & K >= 3`), preserving C2a blind Rank-1 swaps (`c2a_real_audit.json`),
and safely unlocking Rank 1 + reranking Ranks 1..25 with `r1_margin = 0.35`.

Does NOT push to Kaggle; emits `artifacts/kaggle_v164_kernel/` for local/verifier testing.
"""
from __future__ import annotations

import ast
import copy
import json
import sys
from pathlib import Path

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = Path(r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry")
sys.path.insert(0, str(MAIN_ROOT))

from scripts.build_iter17_kernel import DEFAULT_SOURCE, SOURCES, check_cells  # noqa: E402
from scripts.build_v163_kernel import (  # noqa: E402
    D2_DATASET,
    patch_cell40_direct_swap,
    patch_cell41_d2_cal,
)

SOURCE_DIR = MAIN_ROOT / "artifacts/ref_kernels/casmi_20261214/3"
DEFAULT_OUTPUT = MAIN_ROOT / "artifacts/kaggle_v164_kernel"
KERNEL = "abhishek6545/casmi26-v164-iter17-swap-d2-ens52"
TITLE = "CASMI26 v164 Iter17 Swap D2 Ens52"
META_DATASET = "abhishek6545/casmi26-meta-ranker-v164"

D2_RAW_TAN_COS_PATCH = '''                d2_tan_raw[_mid] = _tan
                d2_cos_raw[_mid] = _cos
                d2_scores[_mid] = n5._zscore(0.5 * n5._zscore(_tan, _val) + 0.5 * n5._zscore(_cos, _val), _val)'''

META_LOADER_BLOCK = '''    # --- v164: Load zero-pickle ens52_no_dmax_meta Rank-1 Unlocker ---
    _mr_mod = None
    _mr_ranker = None
    _c2a_fired_mids = set()
    _c2a_audit_p = work_dir / "c2a_real_audit.json"
    if _c2a_audit_p.is_file():
        try:
            _c2a_aud = json.loads(_c2a_audit_p.read_text(encoding="utf-8"))
            if (not _c2a_aud.get("fallback_unchanged")) and int(_c2a_aud.get("written", 0)) > 0:
                _c2a_fired_mids = {str(_e["mid"]) for _e in (_c2a_aud.get("fired") or []) if _e.get("mid")}
        except Exception as _ce:
            print(f"[v164_meta] WARN: failed reading c2a_real_audit.json ({_ce})", flush=True)
    audit["c2a_fired_shielded"] = len(_c2a_fired_mids)
    _mr_zlib = n5._find_one(assets_root, "ens52_models.json.zlib")
    _mr_infer = n5._find_one(assets_root, "meta_ranker_infer.py")
    if _mr_zlib is not None and _mr_infer is not None and Path(_mr_zlib).is_file() and Path(_mr_infer).is_file():
        try:
            _tmr = time.time()
            _mr_dir = Path(_mr_zlib).parent
            _mr_spec = importlib.util.spec_from_file_location("meta_ranker_infer_v164", str(_mr_infer))
            _mr_mod = importlib.util.module_from_spec(_mr_spec)
            _mr_spec.loader.exec_module(_mr_mod)
            _mr_ranker = _mr_mod.Ens52MetaRanker(_mr_dir)
            audit["meta_ranker_ok"] = True
            audit["meta_ranker_seconds"] = round(time.time() - _tmr, 2)
            audit["meta_r1_margin"] = float(meta_r1_margin)
            audit["keep1"] = False
            print(f"[v164_meta] Loaded Ens52MetaRanker ({_mr_ranker.n_folds} folds) in {audit['meta_ranker_seconds']:.2f}s", flush=True)
        except Exception as _me:
            _mr_mod = None
            _mr_ranker = None
            audit["meta_ranker_ok"] = False
            audit["meta_ranker_error"] = f"{type(_me).__name__}: {_me}"
            print(f"[v164_meta] WARN: meta-ranker load failed ({_me}), falling back to v163 KEEP1", flush=True)
    else:
        audit["meta_ranker_ok"] = False
'''

META_PER_MOL_BLOCK = '''        if _mr_ranker is not None and _mr_mod is not None:
            _cos8_mat = np.zeros((K, 8), dtype=np.float64)
            for _cj, _cnm in enumerate(_mr_mod.EIGHT_NAMES):
                if _cnm in model_scores and mid in model_scores[_cnm]:
                    _cos8_mat[:, _cj] = np.asarray(model_scores[_cnm][mid], dtype=np.float64)
            _jn4_raw = np.full((K, 4), np.nan, dtype=np.float64)
            for _jj, (_jk, _) in enumerate(jn4_weights):
                _mdict = (jn4_src.get(_jk) or {}).get(mid)
                if _mdict:
                    for _ci, _sm in enumerate(top25):
                        _v = _mdict.get(_sm)
                        if _v is not None:
                            try:
                                _fv = float(_v)
                                if math.isfinite(_fv):
                                    _jn4_raw[_ci, _jj] = _fv
                            except (TypeError, ValueError):
                                pass
            _d2t = d2_tan_raw.get(mid, np.full(K, np.nan, dtype=np.float64))
            _d2c = d2_cos_raw.get(mid, np.full(K, np.nan, dtype=np.float64))
            _X_meta = _mr_mod.build_ens52_features(top25, _cos8_mat, _jn4_raw, _d2t, _d2c)
            _c2a_lock = (mid in _c2a_fired_mids)
            order = np.asarray(
                _mr_ranker.rerank_top25(
                    top25, _X_meta,
                    lib_max=float(lib_max_map.get(mid, 0.0)),
                    c2a_locked_r1=_c2a_lock,
                    r1_margin=float(meta_r1_margin),
                    lib_shield_tau=float(lib_shield_tau),
                ),
                dtype=np.int64,
            )
        else:
            ix = np.arange(K, dtype=np.float64)
            sc = -np.log1p(ix) + w_log * sig
            # STRICT KEEP1 = True fallback if meta-ranker unavailable
            order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])
            assert int(order[0]) == 0, "KEEP1 violation!"

        reordered = [top25[i] for i in order]
        if _mr_ranker is None:
            assert reordered[0] == top25[0], "KEEP1 SMILES violation!"'''


def patch_cell41_v164(source: str, alpha_jn: float = 0.65, w_d2: float = 0.15, w_log: float = 0.45, meta_r1_margin: float = 0.35) -> str:
    # First apply v163 patch (D2 + calibrated hyperparameters)
    source = patch_cell41_d2_cal(source, alpha_jn=alpha_jn, w_d2=w_d2, w_log=w_log)

    # 1. Add NEON17_META_R1_MARGIN hyperparameter & parameter plumbing
    for old, new in [
        (f"NEON17_W_D2 = {w_d2}", f"NEON17_W_D2 = {w_d2}\nNEON17_META_R1_MARGIN = {meta_r1_margin}"),
        (f"    w_d2: float = {w_d2},", f"    w_d2: float = {w_d2},\n    meta_r1_margin: float = {meta_r1_margin},"),
        (
            "        w_d2=w_d2,\n        w_log=w_log,",
            "        w_d2=w_d2,\n        w_log=w_log,\n        meta_r1_margin=meta_r1_margin,",
        ),
        (
            "        w_d2=NEON17_W_D2,\n        w_log=NEON17_W_LOG,",
            "        w_d2=NEON17_W_D2,\n        w_log=NEON17_W_LOG,\n        meta_r1_margin=NEON17_META_R1_MARGIN,",
        ),
        (
            "                    w_d2=NEON17_W_D2,\n                    w_log=NEON17_W_LOG,",
            "                    w_d2=NEON17_W_D2,\n                    w_log=NEON17_W_LOG,\n                    meta_r1_margin=NEON17_META_R1_MARGIN,",
        ),
    ]:
        cnt = source.count(old)
        assert cnt == 1, f"Expected unique anchor {old!r}, found {cnt}"
        source = source.replace(old, new, 1)

    # 2. Save raw d2_tan and d2_cos alongside d2_scores
    old_d2_init = "    d2_scores: Dict[str, np.ndarray] = {}"
    new_d2_init = "    d2_scores: Dict[str, np.ndarray] = {}\n    d2_tan_raw: Dict[str, np.ndarray] = {}\n    d2_cos_raw: Dict[str, np.ndarray] = {}"
    assert source.count(old_d2_init) == 1
    source = source.replace(old_d2_init, new_d2_init, 1)

    old_d2_assign = '                d2_scores[_mid] = n5._zscore(0.5 * n5._zscore(_tan, _val) + 0.5 * n5._zscore(_cos, _val), _val)'
    assert source.count(old_d2_assign) == 1
    source = source.replace(old_d2_assign, D2_RAW_TAN_COS_PATCH, 1)

    # 3. Insert meta-ranker loader right after D2 block (before audit["models_used"] = used_weights)
    m_anchor = '    audit["models_used"] = used_weights'
    assert source.count(m_anchor) == 1
    source = source.replace(m_anchor, META_LOADER_BLOCK + "\n" + m_anchor, 1)

    # 4. Replace KEEP1 ordering block with meta-ranker + fallback
    old_ord_block = (
        "        ix = np.arange(K, dtype=np.float64)\n"
        "        sc = -np.log1p(ix) + w_log * sig\n"
        "        # STRICT KEEP1 = True (NEVER moves Rank 1!)\n"
        '        order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])\n'
        '        assert int(order[0]) == 0, "KEEP1 violation!"\n\n'
        "        reordered = [top25[i] for i in order]\n"
        '        assert reordered[0] == top25[0], "KEEP1 SMILES violation!"'
    )
    assert source.count(old_ord_block) == 1, "Expected KEEP1 ordering block missing"
    source = source.replace(old_ord_block, META_PER_MOL_BLOCK, 1)

    # 5. Guard global post-loop KEEP1 assertion & commit self-test assertion
    old_post_assert = '        assert a.split(";")[0] == b.split(";")[0], "Rank-1 changed under KEEP1!"'
    new_post_assert = '        if _mr_ranker is None:\n            assert a.split(";")[0] == b.split(";")[0], "Rank-1 changed under KEEP1!"'
    assert source.count(old_post_assert) == 1
    source = source.replace(old_post_assert, new_post_assert, 1)

    old_st_chk = '                assert _st_aud.get("r1_moved", -1) == 0, f"KEEP1 violation: {_st_aud}"'
    new_st_chk = (
        '                assert _st_aud.get("meta_ranker_ok") is True, f"Meta-ranker failed self-test: {_st_aud}"\n'
        '                assert _st_aud.get("r1_moved", -1) >= 0, f"Invalid r1_moved: {_st_aud}"'
    )
    assert source.count(old_st_chk) == 1
    source = source.replace(old_st_chk, new_st_chk, 1)

    old_st_keys = '"d2_ok", "d2_seconds", "d2_scored", "reranked", "top5_changed", "r1_moved", "seconds"'
    new_st_keys = '"d2_ok", "d2_seconds", "d2_scored", "meta_ranker_ok", "meta_ranker_seconds", "meta_r1_margin", "c2a_fired_shielded", "reranked", "top5_changed", "r1_moved", "seconds"'
    assert source.count(old_st_keys) == 1
    source = source.replace(old_st_keys, new_st_keys, 1)

    compile(source, "<v164_cell41>", "exec")
    return source


def build(source=SOURCE_DIR, output=DEFAULT_OUTPUT, alpha_jn: float = 0.65, w_d2: float = 0.15, w_log: float = 0.45, meta_r1_margin: float = 0.35):
    source, output = Path(source), Path(output)
    metadata = json.loads((source / "kernel-metadata.json").read_bytes())
    nb = json.loads((source / metadata["code_file"]).read_bytes())
    cells = copy.deepcopy(nb["cells"])
    check_cells(cells)

    code_indices = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    assert len(code_indices) == 41
    c40_idx = code_indices[38]
    c41_idx = code_indices[39]
    assert "def _c2_swap(" in "".join(cells[c40_idx]["source"])
    assert "def run_neon17_e160_12arch_fdb_fusion(" in "".join(cells[c41_idx]["source"])

    s40_new = patch_cell40_direct_swap("".join(cells[c40_idx]["source"]))
    s41_new = patch_cell41_v164("".join(cells[c41_idx]["source"]), alpha_jn=alpha_jn, w_d2=w_d2, w_log=w_log, meta_r1_margin=meta_r1_margin)
    cells[c40_idx]["source"] = [l + "\n" for l in s40_new.splitlines()]
    cells[c41_idx]["source"] = [l + "\n" for l in s41_new.splitlines()]

    for ci in code_indices:
        if ci not in (c40_idx, c41_idx):
            assert ast.parse("".join(cells[ci]["source"]))

    header = (
        f"# {TITLE}\n\n"
        f"Extends `v163` (`cosmorin` Iter17 + true in-place C2a swap + DreamsFP D2 `w_d2={w_d2}`) with:\n"
        f"- **Zero-pickle 5-fold `ens52_no_dmax_meta` Rank-1 Unlocker** (`r1_margin={meta_r1_margin}`, `d_max < 0.80 & K >= 3`, preserving C2a blind swaps).\n"
    )
    nb["cells"] = [{"cell_type": "markdown", "id": "v164_intro", "metadata": {}, "source": [l + "\n" for l in header.splitlines()]}] + cells
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    output.mkdir(parents=True, exist_ok=True)
    nb_filename = f"{KERNEL.split('/')[1]}.ipynb"
    raw = json.dumps(nb, indent=1, ensure_ascii=False).encode("utf-8")
    assert len(raw) < 1_045_000, f"Notebook {len(raw)} bytes too close to Kaggle 1 MiB limit!"
    (output / nb_filename).write_bytes(raw)

    datasets = list(metadata["dataset_sources"])
    for ds in (D2_DATASET, META_DATASET):
        if ds not in datasets:
            datasets.append(ds)

    out_meta = {k: metadata[k] for k in SOURCES if k != "dataset_sources"}
    out_meta["dataset_sources"] = datasets
    out_meta.update(
        id=KERNEL,
        title=TITLE,
        code_file=nb_filename,
        language="python",
        kernel_type="notebook",
        is_private=True,
        enable_gpu=True,
        enable_tpu=False,
        enable_internet=False,
        keywords=["gpu", "chemistry"],
    )
    (output / "kernel-metadata.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built {KERNEL} at {output} ({len(raw)/1024:.1f} KB, {len(nb['cells'])} cells, {len(datasets)} datasets)")


if __name__ == "__main__":
    build()
