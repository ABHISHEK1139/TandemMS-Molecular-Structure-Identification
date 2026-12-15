"""Build CASMI 2026 v167 kernel: Dense MultiModal X87 + SetT79 + Conditional Class-3 Pool Rescue.

Extends v165 (`SetT79 + D2-E1 + MultiTier`) with:
  - `Spec2Mol-NP` (`s2m_fp`, `s2m_ct`) + `Class3DualContrastNet` (`c3_cos`, `c3_fp`) -> `X87` + `SetT79` (`r1_margin=0.35`)
  - **Conditional Class-3 Pool Rescue**: queries `PubChemLite_curated` (`abhishek6545/casmi26-coverage-pubchemlite`)
    + non-pool `natural_products.parquet` (`dmitriigluzdov/casmi26-natural-product-knowledge-table`) within 8.5 ppm
    for `lib_max < 0.80`, scores jointly with `0.40*z(D2) + 0.35*z(Spec2Mol-NP) + 0.25*z(Class3DualContrastNet)`,
    protects Rank-1 (`protect_k=1`), and inserts passing candidates (`margin > 0.30`, max 5) without reordering base!

Emits `artifacts/kaggle_v167_kernel/`.
"""
from __future__ import annotations

import ast
import copy
import json
import sys
from pathlib import Path

MAIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN_ROOT))

from scripts.build_iter17_kernel import SOURCES, check_cells  # noqa: E402
from scripts.build_v163_kernel import D2_DATASET, patch_cell40_direct_swap  # noqa: E402
from scripts.build_v165_kernel import compact_notebook, embedded_helpers, patch_cell41_v165  # noqa: E402

SOURCE_DIR = MAIN_ROOT / "artifacts/ref_kernels/casmi_20261214/3"
DEFAULT_OUTPUT = MAIN_ROOT / "artifacts/kaggle_v167_kernel"
KERNEL = "abhishek6545/casmi26-v167-class3-pool-rescue"
TITLE = "CASMI26 v167 Class3 Pool Rescue"
META_DATASET = "abhishek6545/casmi26-meta-ranker-v167"
SPEC2MOL_DATASET = "abhishek6545/casmi26-spec2mol-np"
PCL_DATASET = "abhishek6545/casmi26-coverage-pubchemlite"

MM_RUN_V167 = '''    # --- v167: Score Spec2Mol-NP & Class3DualContrastNet (keeping mol encoders for PCL+NP rescue) ---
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
                print(f"[v167_mm] WARN: Spec2Mol-NP failed ({_se})", flush=True)
            try:
                _c3_cos_by_mid, _c3_fp_by_mid, _c3_ctx, _c3_info = _mm_mod.score_class3_dual_contrast(
                    _mr_dir, active_mids, active_spec_df, s_items, s_spans,
                    _top25_by_mid, fpnet6_mod, device, keep_model=True,
                )
                audit["c3_ok"] = bool(_c3_info.get("ok", False))
                audit["c3_info"] = _c3_info
            except Exception as _ce3:
                audit["c3_error"] = f"{type(_ce3).__name__}: {_ce3}"
                print(f"[v167_mm] WARN: Class3DualContrastNet failed ({_ce3})", flush=True)
        except Exception as _he:
            audit["mm_helper_error"] = f"{type(_he).__name__}: {_he}"
            print(f"[v167_mm] WARN: helper load failed ({_he})", flush=True)
'''

EXT_RESCUE_APPLY_V167 = '''    # --- v167: Conditional PCL + Non-Pool NP Rescue (prot_k=1, margin=0.30, max_add=5) ---
    _ext_info: dict = {}
    if _mm_mod is not None and _mr_ranker is not None and len(_reordered_by_mid) > 0:
        try:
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
                max_add=5,
                ppm_tol=8.5,
                locked_mids=_c2a_fired_mids,
            )
            audit["ext_rescue_ok"] = bool(_ext_info.get("ok", False))
            audit["ext_rescue_info"] = _ext_info
            if audit["ext_rescue_ok"] and int(_ext_info.get("rescued_mols", 0)) > 0:
                _rebuilt_preds = []
                for row in sub_df.itertuples(index=False):
                    mid = str(row.molecule_id)
                    cands = all_cands_by_mid[mid]
                    sep = seps_by_mid[mid]
                    if mid in _rescued_by_mid:
                        _r_smis = _rescued_by_mid[mid]
                        if _r_smis == _reordered_by_mid.get(mid):
                            _rebuilt_preds.append(sep.join(_r_smis + cands[25:]))
                        else:
                            _rebuilt_preds.append(sep.join(_r_smis[:25]))
                    else:
                        _rebuilt_preds.append(sep.join(cands))
                new_preds = _rebuilt_preds
                print(f"[v167_rescue] Rescued {_ext_info.get('rescued_mols')} mols (+{_ext_info.get('inserted_cands')} cands)", flush=True)
        except Exception as _re_err:
            audit["ext_rescue_error"] = f"{type(_re_err).__name__}: {_re_err}"
            print(f"[v167_rescue] WARN: rescue failed ({_re_err}), keeping base order", flush=True)
'''

# A separately built strict arm keeps the protected leader and admits at most
# one external candidate only when it wins every independent channel.  The
# broad v167 artifact remains available as the historical comparison.
STRICT_EXT_RESCUE_APPLY_V167 = EXT_RESCUE_APPLY_V167.replace(
    "                locked_mids=_c2a_fired_mids,",
    "                locked_mids=_c2a_fired_mids,\n                strict_only=True,",
)
assert STRICT_EXT_RESCUE_APPLY_V167 != EXT_RESCUE_APPLY_V167


def patch_cell41_v167(
    source: str,
    alpha_jn: float = 0.65,
    w_d2: float = 0.15,
    w_log: float = 0.45,
    meta_r1_margin: float = 0.35,
    strict_only: bool = False,
) -> str:
    source = patch_cell41_v165(source, alpha_jn=alpha_jn, w_d2=w_d2, w_log=w_log, meta_r1_margin=meta_r1_margin)

    anchor_loader = '    audit["models_used"] = used_weights'
    assert source.count(anchor_loader) == 1
    source = source.replace(anchor_loader, MM_RUN_V167.replace('__EMBEDDED_HELPER__', embedded_helpers(167)) + "\n" + anchor_loader, 1)
    for anchor, extra in [('    d2_sp_logits: Dict[str, np.ndarray] = {}', '    d2_query_logits = {}'),
                          ('                d2_cos_raw[_mid] = _cos', '                d2_query_logits[_mid] = _z64')]:
        assert source.count(anchor) == 1
        source = source.replace(anchor, anchor + '\n' + extra, 1)

    old_bf = (
        "            _X_meta, _X79_meta, _pe_meta = _mr_mod.build_features_v2(\n"
        "                top25, _cos8_mat, _jn4_raw, _d2t, _d2c, d2_e1=_d2e1,\n"
        "            )"
    )
    new_bf = (
        "            _X_meta, _X79_meta, _pe_meta = _mr_mod.build_features_v2(\n"
        "                top25, _cos8_mat, _jn4_raw, _d2t, _d2c, d2_e1=_d2e1,\n"
        "                s2m_fp=_s2m_fp_by_mid.get(mid), s2m_ct=_s2m_ct_by_mid.get(mid),\n"
        "                c3_cos=_c3_cos_by_mid.get(mid), c3_fp=_c3_fp_by_mid.get(mid),\n"
        "                include_s2m_c3=True, include_fiora=False,\n"
        "            )"
    )
    assert source.count(old_bf) == 1
    source = source.replace(old_bf, new_bf, 1)

    old_append = '        new_preds.append(sep.join(reordered + cands[25:]))'
    new_append = '        _reordered_by_mid[mid] = reordered\n        new_preds.append(sep.join(reordered + cands[25:]))'
    assert source.count(old_append) == 1
    source = source.replace(old_append, new_append, 1)

    old_newdf = "    new_df = sub_orig.copy()\n    new_df[col] = new_preds"
    assert source.count(old_newdf) == 1
    rescue_block = STRICT_EXT_RESCUE_APPLY_V167 if strict_only else EXT_RESCUE_APPLY_V167
    source = source.replace(old_newdf, rescue_block + "\n" + old_newdf, 1)

    old_cand_chk = '        assert sa == sb, "candidate set changed"'
    new_cand_chk = (
        '        if int(_ext_info.get("rescued_mols", 0)) == 0:\n'
        '            assert sa == sb, "candidate set changed"\n'
        '        else:\n'
        '            assert 1 <= len(sb) <= max(25, len(sa)), f"invalid rescued len: {len(sb)}"'
    )
    assert source.count(old_cand_chk) == 1
    source = source.replace(old_cand_chk, new_cand_chk, 1)

    old_st_chk = '                assert _st_aud.get("meta_ranker_ok") is True, f"Meta-ranker failed self-test: {_st_aud}"'
    new_st_chk = (
        '                assert _st_aud.get("meta_ranker_ok") is True, f"Meta-ranker failed self-test: {_st_aud}"\n'
        '                assert _st_aud.get("s2m_ok") is True, f"Spec2Mol-NP failed self-test: {_st_aud}"\n'
        '                assert _st_aud.get("c3_ok") is True, f"Class3DualContrastNet failed self-test: {_st_aud}"\n'
        '                assert _st_aud.get("ext_rescue_ok") is True, f"Ext pool rescue failed self-test: {_st_aud}"'
    )
    assert source.count(old_st_chk) == 1
    source = source.replace(old_st_chk, new_st_chk, 1)

    old_st_keys = '"d2_ok", "d2_seconds", "d2_scored", "meta_ranker_ok"'
    new_st_keys = '"d2_ok", "d2_seconds", "d2_scored", "s2m_ok", "s2m_info", "c3_ok", "c3_info", "ext_rescue_ok", "ext_rescue_info", "meta_ranker_ok"'
    assert source.count(old_st_keys) == 1
    source = source.replace(old_st_keys, new_st_keys, 1)

    compile(source, "<v167_cell41>", "exec")
    return source


def build(source=SOURCE_DIR, output=DEFAULT_OUTPUT, alpha_jn: float = 0.65, w_d2: float = 0.15,
          w_log: float = 0.45, meta_r1_margin: float = 0.35, strict_only: bool = False,
          kernel: str = KERNEL, title: str = TITLE):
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
    s41_new = patch_cell41_v167("".join(cells[c41_idx]["source"]), alpha_jn=alpha_jn, w_d2=w_d2,
                                w_log=w_log, meta_r1_margin=meta_r1_margin, strict_only=strict_only)
    cells[c40_idx]["source"] = [l + "\n" for l in s40_new.splitlines()]
    cells[c41_idx]["source"] = [l + "\n" for l in s41_new.splitlines()]

    for ci in code_indices:
        if ci not in (c40_idx, c41_idx):
            assert ast.parse("".join(cells[ci]["source"]))

    header = (
        f"# {title}\n\n"
        f"Extends `v165` (`SetT79 + D2-E1 + MultiTier`) with Dense MultiModal + Conditional Class-3 Pool Rescue:\n"
        f"- `X87` (`Spec2Mol-NP` + `Class3DualContrastNet`) + `79`-feat `SetRankerNet` (`r1_margin={meta_r1_margin}`).\n"
        f"- **Conditional PCL + Non-Pool NP Rescue** (`prot_k=1`, `margin > 0.30`, `max_add={'1 strict' if strict_only else '5'}`, `d_max < 0.80`).\n"
    )
    nb["cells"] = [{"cell_type": "markdown", "id": "v167_intro", "metadata": {}, "source": [l + "\n" for l in header.splitlines()]}] + cells
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    output.mkdir(parents=True, exist_ok=True)
    nb_filename = f"{kernel.split('/')[1]}.ipynb"
    raw = compact_notebook(nb)
    assert len(raw) < 1_045_000, f"Notebook {len(raw)} bytes too close to Kaggle 1 MiB limit!"
    (output / nb_filename).write_bytes(raw)

    datasets = list(metadata["dataset_sources"])
    for ds in (D2_DATASET, META_DATASET, SPEC2MOL_DATASET, PCL_DATASET):
        if ds not in datasets:
            datasets.append(ds)

    out_meta = {k: metadata[k] for k in SOURCES if k != "dataset_sources"}
    out_meta["dataset_sources"] = datasets
    out_meta.update(
        id=kernel,
        title=title,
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
    print(f"Built {kernel} at {output} ({len(raw)/1024:.1f} KB, {len(nb['cells'])} cells, {len(datasets)} datasets)")


if __name__ == "__main__":
    build()
