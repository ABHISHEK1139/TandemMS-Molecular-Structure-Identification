"""Build CASMI 2026 v166 kernel: MultiModal (Spec2Mol-NP + Class3DualContrastNet + FIORA OS v1) + SetT79.

Extends v165 (`SetT79 + D2-E1 + MultiTier`) with:
  - `Spec2Mol-NP` (`s2m_fp`, `s2m_ct`) from `abhishek6545/casmi26-spec2mol-np`
  - `Class3DualContrastNet` (`c3_cos`, `c3_fp`) from `abhishek6545/casmi26-meta-ranker-v166`
  - `FIORA OS v1.0.0` forward MS/MS entropy similarity (`fiora_raw`) from `ahmedberatozer/casmi26-fiora-os-v1`
  - 90 domain-invariant tabular features (`X90`) + 79-feat `SetRankerNet` (`X79`), `r1_margin=0.30`.

Emits `artifacts/kaggle_v166_kernel/`.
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
DEFAULT_OUTPUT = MAIN_ROOT / "artifacts/kaggle_v166_kernel"
KERNEL = "abhishek6545/casmi26-v166-multimodal-c3-fiora-sett"
TITLE = "CASMI26 v166 MultiModal C3 FIORA SetT"
META_DATASET = "abhishek6545/casmi26-meta-ranker-v166"
SPEC2MOL_DATASET = "abhishek6545/casmi26-spec2mol-np"
FIORA_DATASET = "ahmedberatozer/casmi26-fiora-os-v1"

MM_RUN_V166 = '''    # --- v166: Score Spec2Mol-NP, Class3DualContrastNet, and FIORA OS v1 ---
    _mm_mod = None
    _s2m_fp_by_mid: Dict[str, np.ndarray] = {}
    _s2m_ct_by_mid: Dict[str, np.ndarray] = {}
    _c3_cos_by_mid: Dict[str, np.ndarray] = {}
    _c3_fp_by_mid: Dict[str, np.ndarray] = {}
    _fiora_by_mid: Dict[str, np.ndarray] = {}
    audit["s2m_ok"] = False
    audit["c3_ok"] = False
    audit["fiora_ok"] = False
__EMBEDDED_HELPER__
            _top25_by_mid = {m: all_cands_by_mid[m][:25] for m in active_mids}
            try:
                _s2m_fp_by_mid, _s2m_ct_by_mid, _, _s2m_info = _mm_mod.score_spec2mol_np(
                    assets_root, active_mids, s_items, s_spans, m_items, m_spans,
                    fp_by_mol, _top25_by_mid, nbits, fpnet6_mod, device, keep_model=False,
                )
                audit["s2m_ok"] = bool(_s2m_info.get("ok", False))
                audit["s2m_info"] = _s2m_info
            except Exception as _se:
                audit["s2m_error"] = f"{type(_se).__name__}: {_se}"
                print(f"[v166_mm] WARN: Spec2Mol-NP failed ({_se})", flush=True)
            try:
                _c3_cos_by_mid, _c3_fp_by_mid, _, _c3_info = _mm_mod.score_class3_dual_contrast(
                    _mr_dir, active_mids, active_spec_df, s_items, s_spans,
                    _top25_by_mid, fpnet6_mod, device, keep_model=False,
                )
                audit["c3_ok"] = bool(_c3_info.get("ok", False))
                audit["c3_info"] = _c3_info
            except Exception as _ce3:
                audit["c3_error"] = f"{type(_ce3).__name__}: {_ce3}"
                print(f"[v166_mm] WARN: Class3DualContrastNet failed ({_ce3})", flush=True)
            try:
                _fiora_budget = 240.0
                _nb_t0g = globals().get("NB_T0")
                if isinstance(_nb_t0g, (int, float)):
                    _rem = NEON17_END_HOURS * 3600.0 - (time.time() - float(_nb_t0g))
                    _fiora_budget = min(240.0, max(30.0, _rem - 600.0))
                _fiora_site = str(work_dir / "fiora_site")
                _fiora_by_mid, _fiora_info = _mm_mod.score_fiora_os_v1(
                    assets_root, active_mids, active_spec_df, _top25_by_mid,
                    device, site_dir=_fiora_site, max_seconds=_fiora_budget,
                )
                audit["fiora_ok"] = bool(_fiora_info.get("ok", False))
                audit["fiora_info"] = _fiora_info
            except Exception as _fe:
                audit["fiora_error"] = f"{type(_fe).__name__}: {_fe}"
                print(f"[v166_mm] WARN: FIORA OS v1 failed ({_fe})", flush=True)
        except Exception as _he:
            audit["mm_helper_error"] = f"{type(_he).__name__}: {_he}"
            print(f"[v166_mm] WARN: helper load failed ({_he})", flush=True)
'''


def patch_cell41_v166(
    source: str,
    alpha_jn: float = 0.65,
    w_d2: float = 0.15,
    w_log: float = 0.45,
    meta_r1_margin: float = 0.30,
) -> str:
    source = patch_cell41_v165(source, alpha_jn=alpha_jn, w_d2=w_d2, w_log=w_log, meta_r1_margin=meta_r1_margin)

    anchor_loader = '    audit["models_used"] = used_weights'
    assert source.count(anchor_loader) == 1
    source = source.replace(anchor_loader, MM_RUN_V166.replace('__EMBEDDED_HELPER__', embedded_helpers(166)) + "\n" + anchor_loader, 1)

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
        "                fiora_raw=_fiora_by_mid.get(mid),\n"
        "                include_s2m_c3=True, include_fiora=True,\n"
        "            )"
    )
    assert source.count(old_bf) == 1
    source = source.replace(old_bf, new_bf, 1)

    old_st_chk = '                assert _st_aud.get("meta_ranker_ok") is True, f"Meta-ranker failed self-test: {_st_aud}"'
    new_st_chk = (
        '                assert _st_aud.get("meta_ranker_ok") is True, f"Meta-ranker failed self-test: {_st_aud}"\n'
        '                assert _st_aud.get("s2m_ok") is True, f"Spec2Mol-NP failed self-test: {_st_aud}"\n'
        '                assert _st_aud.get("c3_ok") is True, f"Class3DualContrastNet failed self-test: {_st_aud}"\n'
        '                assert _st_aud.get("fiora_ok") is True, f"FIORA OS v1 failed self-test: {_st_aud}"'
    )
    assert source.count(old_st_chk) == 1
    source = source.replace(old_st_chk, new_st_chk, 1)

    old_st_keys = '"d2_ok", "d2_seconds", "d2_scored", "meta_ranker_ok"'
    new_st_keys = '"d2_ok", "d2_seconds", "d2_scored", "s2m_ok", "s2m_info", "c3_ok", "c3_info", "fiora_ok", "fiora_info", "meta_ranker_ok"'
    assert source.count(old_st_keys) == 1
    source = source.replace(old_st_keys, new_st_keys, 1)

    compile(source, "<v166_cell41>", "exec")
    return source


def build(source=SOURCE_DIR, output=DEFAULT_OUTPUT, alpha_jn: float = 0.65, w_d2: float = 0.15, w_log: float = 0.45, meta_r1_margin: float = 0.30):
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
    s41_new = patch_cell41_v166("".join(cells[c41_idx]["source"]), alpha_jn=alpha_jn, w_d2=w_d2, w_log=w_log, meta_r1_margin=meta_r1_margin)
    cells[c40_idx]["source"] = [l + "\n" for l in s40_new.splitlines()]
    cells[c41_idx]["source"] = [l + "\n" for l in s41_new.splitlines()]

    for ci in code_indices:
        if ci not in (c40_idx, c41_idx):
            assert ast.parse("".join(cells[ci]["source"]))

    header = (
        f"# {TITLE}\n\n"
        f"Extends `v165` (`SetT79 + D2-E1 + MultiTier`) with MultiModal Class-3 + Forward Physics:\n"
        f"- **Spec2Mol-NP** (`s2m_fp`, `s2m_ct`) + **Class3DualContrastNet** (`c3_cos`, `c3_fp`) + **FIORA OS v1.0.0** (`fiora_raw`).\n"
        f"- `90` tabular features + `79`-feat `SetRankerNet` (`r1_margin={meta_r1_margin}`, `d_max < 0.80 & K >= 3`).\n"
    )
    nb["cells"] = [{"cell_type": "markdown", "id": "v166_intro", "metadata": {}, "source": [l + "\n" for l in header.splitlines()]}] + cells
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
    for ds in (D2_DATASET, META_DATASET, SPEC2MOL_DATASET, FIORA_DATASET):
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
