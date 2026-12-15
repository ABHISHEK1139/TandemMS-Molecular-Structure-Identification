"""Build CASMI 2026 v165 kernel: Zero-New-Checkpoints SetT79 + D2-E1 + MultiTier Meta-Ranker.

Extends v163 (0.532 Iter17 base + Cell 40 in-place C2a swap + Cell 41 DreamsFP D2 w_d2=0.15)
with the zero-pickle `v165_sett79_d2e1_multitier` bundle (`abhishek6545/casmi26-meta-ranker-v165`):
  - 79 domain-invariant features (52 base + 22 structural/isomer-graph consensus + 5 D2-E1 multi-spectrum)
  - 5-fold All-tier + D2-only (LGBMRanker + LGBMClassifier + LogReg + MLP) + 5-seed Edge-Biased SetRankerNet
  - C2a blind R1 shield (`c2a_real_audit.json`), `d_max < 0.80 & K >= 3`, `r1_margin = 0.35`.

Emits `artifacts/kaggle_v165_kernel/`.
"""
from __future__ import annotations

import ast
import base64
import copy
import inspect
import json
import lzma
import sys
import textwrap
from pathlib import Path

MAIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN_ROOT))

from scripts.build_iter17_kernel import SOURCES, check_cells  # noqa: E402
from scripts.build_v163_kernel import (  # noqa: E402
    D2_DATASET,
    patch_cell40_direct_swap,
    patch_cell41_d2_cal,
)

SOURCE_DIR = MAIN_ROOT / "artifacts/ref_kernels/casmi_20261214/3"
DEFAULT_OUTPUT = MAIN_ROOT / "artifacts/kaggle_v165_kernel"
KERNEL = "abhishek6545/casmi26-v165-sett79-d2e1-multitier"
TITLE = "CASMI26 v165 SetT79 D2E1 MultiTier"
META_DATASET = "abhishek6545/casmi26-meta-ranker-v165"


def embedded_helpers(version: int) -> str:
    """Package exactly the helper functions needed by this offline notebook."""
    helper = (MAIN_ROOT / 'src/inference/kaggle_mm_helpers.py').read_text(encoding='utf8')
    training = (MAIN_ROOT / 'src/models/fpnet.py').read_text(encoding='utf8')
    prep = next(node for node in ast.parse(training).body if getattr(node, 'name', '') == 'prep_peaks')
    code = ast.get_source_segment(training, prep).replace('def prep_peaks', 'def _prep_c3')
    helper = helper.replace('from src.models.fpnet import prep_peaks as _prep_c3',
                            code.replace('MAX_TRANSFORMER_PEAKS', '96'))
    split = helper.index('def _insert_candidates(')
    if version == 166:
        helper = helper[:split]
    elif version == 167:
        helper = helper[:helper.index('class _StubVal:')] + helper[split:]
    else:
        raise ValueError(version)
    compile(helper, 'kaggle_mm_helpers.py', 'exec')
    packed = base64.b85encode(lzma.compress(helper.encode())).decode('ascii')
    return f'''    if _mr_ranker is not None:
        try:
            import base64, lzma, types
            _mm_mod = types.ModuleType("kaggle_mm_helpers_v{version}")
            _mm_src = lzma.decompress(base64.b85decode({packed!r}))
            exec(compile(_mm_src, "kaggle_mm_helpers.py", "exec"), _mm_mod.__dict__)'''


def compact_notebook(nb):
    # A single source string per cell preserves the exact code and its hashes.
    for cell in nb['cells']:
        cell['source'] = [''.join(cell['source'])]
    return json.dumps(nb, separators=(',', ':'), ensure_ascii=False).encode('utf8')

def ranker_spectra(mids, frame, chem, fpnet, merge):
    """Match the exported D2 and Spec2Mol inputs. Only E1 uses energy bins."""
    import numpy as np
    groups = {str(k): list(g.iloc[:16].itertuples(index=False)) for k, g in frame.groupby('molecule_id', sort=False)}
    singles, ss, merged, ms, bins = [], [], [], [], {}

    def item(mz, it, prec, ad, n):
        pm, pi = fpnet.prep_peaks(mz, it, prec)
        return dict(mz=pm, it=pi, prec=float(prec), adduct_ix=chem.adduct_index(ad),
                    ce=0., ce_known=0., n_merged=min(n, 8), mode=1. if ad.endswith('+') else -1.)

    for mid in mids:
        rows = groups.get(str(mid), [])
        a, b = len(singles), len(merged)
        bins[mid] = []
        for r in rows:
            singles.append(item(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, str(r.adduct), 1))
            ev = np.asarray(getattr(r, 'collision_energy_ev', None), dtype=float).ravel()
            ev = ev[np.isfinite(ev) & (ev >= 0)]
            bins[mid].append(int(ev.min() // 10) * 10 if len(ev) else None)
        for positive in (True, False):
            g = [r for r in rows if str(r.adduct).endswith('+') == positive]
            if g:
                mz, it = merge([(r.ms2_mzs, r.ms2_normalized_intensities) for r in g])
                ads = [str(r.adduct) for r in g]
                merged.append(item(mz, it, np.median([r.precursor_mz for r in g]), max(ads, key=ads.count), len(g)))
        ss.append((a, len(singles)))
        ms.append((b, len(merged)))
    return singles, ss, merged, ms, bins


def ranker_input_code():
    # Use the exact v4b merge implementation even when v4g is the mounted package.
    src = (MAIN_ROOT / 'artifacts/ref_datasets/v4b/code/casmi/spectra.py').read_text(encoding='utf8')
    node = next(n for n in ast.parse(src).body if getattr(n, 'name', '') == 'merge_spectra')
    code = ast.get_source_segment(src, node) + '\n' + inspect.getsource(ranker_spectra)
    return textwrap.indent(code, '    ') + '''
    s_items, s_spans, m_items, m_spans, _ce_groups = ranker_spectra(
        active_mids, active_spec_df, chem_mod, fpnet6_mod, merge_spectra)
    audit['ranker_merged_specs'] = len(m_items)
'''

D2_RAW_AND_E1_PATCH = '''                d2_tan_raw[_mid] = _tan
                d2_cos_raw[_mid] = _cos
                assert len(_ce_groups[_mid]) == _b - _a, "D2 energy alignment failed"
                d2_smeta[_mid] = [
                    (float(_it["mode"]), int(_it["adduct_ix"]), _bin)
                    for _it, _bin in zip(s_items[_a:_b], _ce_groups[_mid])
                ]
                d2_sp_logits[_mid] = _d2_sz[_a:_b] if _b > _a else np.zeros((0, nbits), dtype=np.float32)
                d2_scores[_mid] = n5._zscore(0.5 * n5._zscore(_tan, _val) + 0.5 * n5._zscore(_cos, _val), _val)'''

META_LOADER_V165 = '''    # --- v165: Load zero-pickle SetT79 + D2-E1 + MultiTier Meta-Ranker ---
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
            print(f"[v165_meta] WARN: failed reading c2a_real_audit.json ({_ce})", flush=True)
    audit["c2a_fired_shielded"] = len(_c2a_fired_mids)
    _mr_zlib = n5._find_one(assets_root, "meta_models.json.zlib")
    _mr_infer = n5._find_one(assets_root, "meta_ranker_infer_v2.py")
    if _mr_zlib is not None and _mr_infer is not None and Path(_mr_zlib).is_file() and Path(_mr_infer).is_file():
        try:
            _tmr = time.time()
            _mr_dir = Path(_mr_zlib).parent
            _mr_spec = importlib.util.spec_from_file_location("meta_ranker_infer_v165", str(_mr_infer))
            _mr_mod = importlib.util.module_from_spec(_mr_spec)
            _mr_spec.loader.exec_module(_mr_mod)
            _mr_ranker = _mr_mod.SwarmMetaRankerV2(_mr_dir)
            audit["meta_ranker_ok"] = True
            audit["meta_ranker_seconds"] = round(time.time() - _tmr, 2)
            audit["meta_r1_margin"] = float(meta_r1_margin)
            audit["keep1"] = False
            print(f"[v165_meta] Loaded SwarmMetaRankerV2 ({_mr_ranker.version}, {_mr_ranker.n_folds} folds) in {audit['meta_ranker_seconds']:.2f}s", flush=True)
        except Exception as _me:
            _mr_mod = None
            _mr_ranker = None
            audit["meta_ranker_ok"] = False
            audit["meta_error"] = f"{type(_me).__name__}: {_me}"
            print(f"[v165_meta] WARN: meta-ranker load failed ({_me}), falling back to v163 KEEP1", flush=True)
    else:
        audit["meta_ranker_ok"] = False
'''

META_PER_MOL_V165 = '''        if _mr_ranker is not None and _mr_mod is not None:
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
            _cfp_m, _val_m = fp_by_mol[mid]
            _d2e1 = _mr_mod.compute_d2_e1_from_logits(
                d2_smeta.get(mid, ()),
                d2_sp_logits.get(mid, np.zeros((0, nbits), dtype=np.float32)),
                _cfp_m,
                _val_m,
            )
            _X_meta, _X79_meta, _pe_meta = _mr_mod.build_features_v2(
                top25, _cos8_mat, _jn4_raw, _d2t, _d2c, d2_e1=_d2e1,
            )
            _c2a_lock = (mid in _c2a_fired_mids)
            order = np.asarray(
                _mr_ranker.rerank_top25(
                    top25, _X_meta, _X79_meta, _pe_meta,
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
            order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])
            assert int(order[0]) == 0, "KEEP1 violation!"

        reordered = [top25[i] for i in order]
        if _mr_ranker is None:
            assert reordered[0] == top25[0], "KEEP1 SMILES violation!"'''


def patch_cell41_v165(source: str, alpha_jn: float = 0.65, w_d2: float = 0.15, w_log: float = 0.45, meta_r1_margin: float = 0.35) -> str:
    source = patch_cell41_d2_cal(source, alpha_jn=alpha_jn, w_d2=w_d2, w_log=w_log)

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

    old_d2_init = "    d2_scores: Dict[str, np.ndarray] = {}"
    new_d2_init = (
        "    d2_scores: Dict[str, np.ndarray] = {}\n"
        "    d2_tan_raw: Dict[str, np.ndarray] = {}\n"
        "    d2_cos_raw: Dict[str, np.ndarray] = {}\n"
        "    d2_smeta: Dict[str, List] = {}\n"
        "    d2_sp_logits: Dict[str, np.ndarray] = {}"
    )
    assert source.count(old_d2_init) == 1
    source = source.replace(old_d2_init, ranker_input_code() + new_d2_init, 1)
    amp = '_amp_d2 = str(device).startswith("cuda") and _dt_d2 != torch.float32'
    assert source.count(amp) == 1
    source = source.replace(amp, '_amp_d2 = False  # match FP32 training cache', 1)

    old_d2_assign = '                d2_scores[_mid] = n5._zscore(0.5 * n5._zscore(_tan, _val) + 0.5 * n5._zscore(_cos, _val), _val)'
    assert source.count(old_d2_assign) == 1
    source = source.replace(old_d2_assign, D2_RAW_AND_E1_PATCH, 1)

    m_anchor = '    audit["models_used"] = used_weights'
    assert source.count(m_anchor) == 1
    source = source.replace(m_anchor, META_LOADER_V165 + "\n" + m_anchor, 1)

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
    source = source.replace(old_ord_block, META_PER_MOL_V165, 1)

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

    compile(source, "<v165_cell41>", "exec")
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
    s41_new = patch_cell41_v165("".join(cells[c41_idx]["source"]), alpha_jn=alpha_jn, w_d2=w_d2, w_log=w_log, meta_r1_margin=meta_r1_margin)
    cells[c40_idx]["source"] = [l + "\n" for l in s40_new.splitlines()]
    cells[c41_idx]["source"] = [l + "\n" for l in s41_new.splitlines()]

    for ci in code_indices:
        if ci not in (c40_idx, c41_idx):
            assert ast.parse("".join(cells[ci]["source"]))

    header = (
        f"# {TITLE}\n\n"
        f"Extends `v163` (`cosmorin` Iter17 + true in-place C2a swap + DreamsFP D2 `w_d2={w_d2}`) with:\n"
        f"- **Zero-pickle `SetT79 + D2-E1 + MultiTier` Rank-1 Unlocker** (`79` features, `All+D2-only` + 5-seed Edge-Biased `SetRankerNet`, `r1_margin={meta_r1_margin}`, `d_max < 0.80 & K >= 3`).\n"
    )
    nb["cells"] = [{"cell_type": "markdown", "id": "v165_intro", "metadata": {}, "source": [l + "\n" for l in header.splitlines()]}] + cells
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    output.mkdir(parents=True, exist_ok=True)
    nb_filename = f"{KERNEL.split('/')[1]}.ipynb"
    raw = compact_notebook(nb)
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
