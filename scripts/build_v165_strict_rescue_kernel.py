"""Build the v165 ranker with the strict, protected-leader pool rescue.

This combines two mechanisms evaluated on the same local development set.

* v165's identity-held-out SetT79/D2-E1 ordering model; and
* v167's external candidate channel, restricted to one unanimous winner with
  a 0.30 margin over the strongest base candidate.

The external models are used only for the rescue channel.  They are not fed
back into the v165 ranker, which keeps the v165 feature contract and makes the
combination attributable.  The v167 model dataset is mounted separately so
the Class-3 encoder can be loaded without changing the v165 ranker weights.
"""
from __future__ import annotations

import ast
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_iter17_kernel import SOURCES, check_cells  # noqa: E402
from scripts.build_v163_kernel import D2_DATASET, patch_cell40_direct_swap  # noqa: E402
from scripts.build_v165_kernel import (  # noqa: E402
    META_DATASET,
    SOURCE_DIR,
    compact_notebook,
    embedded_helpers,
    patch_cell41_v165,
)
from scripts.build_v167_kernel import META_DATASET as C3_DATASET, PCL_DATASET, SPEC2MOL_DATASET  # noqa: E402

KERNEL = "abhishek6545/casmi26-v168-sett79-strict-rescue"
# The title slug must resolve exactly to KERNEL for Kaggle's metadata check.
TITLE = "CASMI26 v168 SetT79 Strict Rescue"
OUTPUT = ROOT / "artifacts/kaggle_v168_strict_kernel"


# The v167 runner computes the three independent rescue channels and retains
# their molecule encoders.  It is intentionally inserted after the v165
# ranker has loaded, while the v165 feature construction remains unchanged.
MM_RUN = '''    # --- v168: auxiliary channels for strict external rescue only ---
    _mm_mod = None
    _s2m_fp_by_mid: Dict[str, np.ndarray] = {}
    _s2m_ct_by_mid: Dict[str, np.ndarray] = {}
    _s2m_ctx: Dict[str, Any] = {}
    _c3_cos_by_mid: Dict[str, np.ndarray] = {}
    _c3_fp_by_mid: Dict[str, np.ndarray] = {}
    _c3_ctx: Dict[str, Any] = {}
    _reordered_by_mid: Dict[str, List[str]] = {}
    audit["s2m_ok"] = False
    audit["c3_ok"] = False
    audit["ext_rescue_ok"] = False
__EMBEDDED_HELPER__
            _top25_by_mid = {m: all_cands_by_mid[m][:25] for m in active_mids}
            try:
                _s2m_fp_by_mid, _s2m_ct_by_mid, _s2m_ctx, _s2m_info = _mm_mod.score_spec2mol_np(
                    assets_root, active_mids, s_items, s_spans, m_items, m_spans,
                    fp_by_mol, _top25_by_mid, nbits, fpnet6_mod, device, keep_model=True,
                )
                audit["s2m_ok"] = bool(_s2m_info.get("ok", False))
                audit["s2m_info"] = _s2m_info
            except Exception as _se:
                audit["s2m_error"] = f"{type(_se).__name__}: {_se}"
                print(f"[v168_mm] WARN: Spec2Mol-NP failed ({_se})", flush=True)
            try:
                _c3_file = n5._find_one(
                    assets_root, "class3_dual_contrast_net.pt",
                    must_contain="casmi26-meta-ranker-v167",
                )
                _c3_dir = Path(_c3_file).parent
                _c3_cos_by_mid, _c3_fp_by_mid, _c3_ctx, _c3_info = _mm_mod.score_class3_dual_contrast(
                    _c3_dir, active_mids, active_spec_df, s_items, s_spans,
                    _top25_by_mid, fpnet6_mod, device, keep_model=True,
                )
                audit["c3_ok"] = bool(_c3_info.get("ok", False))
                audit["c3_info"] = _c3_info
            except Exception as _ce3:
                audit["c3_error"] = f"{type(_ce3).__name__}: {_ce3}"
                print(f"[v168_mm] WARN: Class3DualContrastNet failed ({_ce3})", flush=True)
        except Exception as _he:
            audit["mm_helper_error"] = f"{type(_he).__name__}: {_he}"
            print(f"[v168_mm] WARN: helper load failed ({_he})", flush=True)
'''


STRICT_RESCUE = '''    # --- v168: one-candidate unanimous external rescue ---
    assert all(audit.get(k) for k in ('d2_ok','s2m_ok','c3_ok','meta_ranker_ok')), audit
    assert _mr_ranker.n_feat == 79 and set(_reordered_by_mid) == set(active_mids)
    assert all(n5._find_one(assets_root, f) for f in ('pubchemlite_curated.parquet','natural_products.parquet'))
    _rescued_by_mid, _ext_info = _mm_mod.conditional_pool_rescue_v167(
                assets_root=assets_root,
                active_mids=active_mids,
                active_spec_df=active_spec_df,
                reordered_by_mid=_reordered_by_mid,
                all_cands_by_mid=all_cands_by_mid,
                lib_max_by_mid=lib_max_map,
                d2_tan_raw=d2_tan_raw,
                d2_cos_raw=d2_cos_raw,
                d2_query_logits=d2_query_logits,
                s2m_fp_by_mid=_s2m_fp_by_mid,
                s2m_ct_by_mid=_s2m_ct_by_mid,
                s2m_ctx=_s2m_ctx,
                c3_cos_by_mid=_c3_cos_by_mid,
                c3_fp_by_mid=_c3_fp_by_mid,
                c3_ctx=_c3_ctx,
                fp_bits_10k=fp_bits,
                chem_mod=chem_mod,
                device=device,
                dmax_gate=float(lib_shield_tau),
                protect_k=1,
                margin_thr=0.30,
                max_add=1,
                ppm_tol=8.5,
                locked_mids=_c2a_fired_mids,
                strict_only=True,
            )
    assert _ext_info['ok'] and _rescued_by_mid.keys() == _reordered_by_mid.keys(), _ext_info
    audit.update(ext_rescue_ok=True, ext_rescue_info=_ext_info)
    _changed = set()
    for _i, mid in enumerate(sub_df['molecule_id']):
        if mid not in _reordered_by_mid:
            continue
        _base = _reordered_by_mid[mid]
        _after = _rescued_by_mid[mid]
        assert sorted(_base) == sorted(all_cands_by_mid[mid][:25])
        if _after == _base:
            continue
        _pos = int(mid in _c2a_fired_mids)
        _added = _after[_pos]
        assert _added not in all_cands_by_mid[mid]
        assert _after == (_base[:_pos] + [_added] + _base[_pos:])[:25]
        _changed.add(_i)
        new_preds[_i] = seps_by_mid[mid].join(_after)
    assert len(_changed) == _ext_info['rescued_mols'] == _ext_info['inserted_cands']
'''


def patch_cell41(source: str, meta_r1_margin: float = 0.35) -> str:
    """Add rescue-only channels to the untouched v165 ranker contract."""
    source = patch_cell41_v165(source, meta_r1_margin=meta_r1_margin)

    # Ensure the v165 ranker is selected even though the v167 dataset is also
    # mounted for the Class-3 encoder.
    for old, new in (
        (
            '    _mr_zlib = n5._find_one(assets_root, "meta_models.json.zlib")',
            '    _mr_zlib = n5._find_one(assets_root, "meta_models.json.zlib", must_contain="casmi26-meta-ranker-v165")',
        ),
        (
            '    _mr_infer = n5._find_one(assets_root, "meta_ranker_infer_v2.py")',
            '    _mr_infer = n5._find_one(assets_root, "meta_ranker_infer_v2.py", must_contain="casmi26-meta-ranker-v165")',
        ),
    ):
        assert source.count(old) == 1, old
        source = source.replace(old, new, 1)

    loader = '    audit["models_used"] = used_weights'
    assert source.count(loader) == 1
    source = source.replace(
        loader,
        '    assert _mr_ranker is not None and _mr_ranker.n_feat == 79, "Expected v165 ranker"\n'
        '    assert Path(_mr_infer).parent == _mr_dir\n'
        '    audit["ranker_version"] = _mr_ranker.version\n'
        + MM_RUN.replace("__EMBEDDED_HELPER__", embedded_helpers(167)) + "\n" + loader,
        1,
    )

    for old, new in (
        ('    d2_sp_logits: Dict[str, np.ndarray] = {}',
         '    d2_sp_logits: Dict[str, np.ndarray] = {}\n    d2_query_logits = {}'),
        ('                d2_cos_raw[_mid] = _cos',
         '                d2_cos_raw[_mid] = _cos\n                d2_query_logits[_mid] = _z64'),
    ):
        assert source.count(old) == 1, old
        source = source.replace(old, new, 1)

    append = '        new_preds.append(sep.join(reordered + cands[25:]))'
    assert source.count(append) == 1
    source = source.replace(
        append,
        '        _reordered_by_mid[mid] = reordered\n' + append,
        1,
    )

    new_df = '    new_df = sub_orig.copy()\n    new_df[col] = new_preds'
    assert source.count(new_df) == 1
    source = source.replace(new_df, STRICT_RESCUE + "\n" + new_df, 1)

    old_loop = '    for a, b in zip(sub_orig[col], new_df[col]):'
    assert source.count(old_loop) == 1
    source = source.replace(old_loop, '    for _i, (a, b) in enumerate(zip(sub_orig[col], new_df[col])):')
    old_check = '        assert sa == sb, "candidate set changed"'
    new_check = '        assert _i in _changed or sa == sb, "candidate set changed"'
    assert source.count(old_check) == 1
    source = source.replace(old_check, new_check, 1)

    old_st = '                assert _st_aud.get("meta_ranker_ok") is True, f"Meta-ranker failed self-test: {_st_aud}"'
    new_st = (
        old_st + '\n'
        '                assert _st_aud.get("s2m_ok") is True, f"Spec2Mol-NP failed self-test: {_st_aud}"\n'
        '                assert _st_aud.get("c3_ok") is True, f"Class3DualContrastNet failed self-test: {_st_aud}"\n'
        '                assert _st_aud.get("ext_rescue_ok") is True, f"Ext pool rescue failed self-test: {_st_aud}"'
    )
    assert source.count(old_st) == 1
    source = source.replace(old_st, new_st, 1)

    old_keys = '"d2_ok", "d2_seconds", "d2_scored", "meta_ranker_ok", "meta_ranker_seconds", "meta_r1_margin", "c2a_fired_shielded", "reranked", "top5_changed", "r1_moved", "seconds"'
    new_keys = '"d2_ok", "d2_seconds", "d2_scored", "s2m_ok", "s2m_info", "c3_ok", "c3_info", "ext_rescue_ok", "ext_rescue_info", "meta_ranker_ok", "meta_ranker_seconds", "meta_r1_margin", "c2a_fired_shielded", "reranked", "top5_changed", "r1_moved", "seconds"'
    assert source.count(old_keys) == 1
    source = source.replace(old_keys, new_keys, 1)
    compile(source, "<v168_cell41>", "exec")
    return source


def build(output: Path = OUTPUT, source: Path = SOURCE_DIR) -> None:
    source, output = Path(source), Path(output)
    metadata = json.loads((source / "kernel-metadata.json").read_bytes())
    notebook = json.loads((source / metadata["code_file"]).read_bytes())
    cells = copy.deepcopy(notebook["cells"])
    check_cells(cells)
    code_indices = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    assert len(code_indices) == 41
    c40, c41 = code_indices[38], code_indices[39]
    assert "def _c2_swap(" in "".join(cells[c40]["source"])
    assert "def run_neon17_e160_12arch_fdb_fusion(" in "".join(cells[c41]["source"])
    cells[c40]["source"] = [x + "\n" for x in patch_cell40_direct_swap("".join(cells[c40]["source"])).splitlines()]
    cells[c41]["source"] = [x + "\n" for x in patch_cell41("".join(cells[c41]["source"])).splitlines()]
    for i in code_indices:
        if i not in (c40, c41):
            ast.parse("".join(cells[i]["source"]))

    header = (
        f"# {TITLE}\n\n"
        "v165 SetT79/D2-E1/identity-held-out ordering with a strict external rescue.\n"
        "The rescue admits at most one candidate, requires unanimous channel wins,\n"
        "protects C2a leaders, and requires a 0.30 margin over every base candidate.\n"
    )
    notebook["cells"] = [{"cell_type": "markdown", "id": "v168_intro", "metadata": {},
                           "source": header.splitlines(True)}] + cells
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    output.mkdir(parents=True, exist_ok=True)
    filename = f"{KERNEL.split('/')[1]}.ipynb"
    raw = compact_notebook(notebook)
    assert len(raw) < 1_045_000, f"Notebook {len(raw)} bytes too close to Kaggle 1 MiB limit"
    (output / filename).write_bytes(raw)
    datasets = list(metadata["dataset_sources"])
    for ds in (D2_DATASET, META_DATASET, C3_DATASET, SPEC2MOL_DATASET, PCL_DATASET):
        if ds not in datasets:
            datasets.append(ds)
    out_meta = {k: metadata[k] for k in SOURCES if k != "dataset_sources"}
    out_meta.update(
        id=KERNEL, title=TITLE, code_file=filename, language="python", kernel_type="notebook",
        is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
        keywords=["gpu", "chemistry"], dataset_sources=datasets,
    )
    (output / "kernel-metadata.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf8")
    print(f"Built {KERNEL} at {output} ({len(raw)/1024:.1f} KB, {len(datasets)} datasets)")


if __name__ == "__main__":
    build()
