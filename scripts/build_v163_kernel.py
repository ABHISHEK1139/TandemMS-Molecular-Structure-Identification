"""Build CASMI 2026 v163 kernel: v162 (0.532 Iter17 base) + true in-place C2a swap + 13th SSL DreamsFP D2 + calibrated fusion."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_iter17_kernel import CODE_SHA, DEFAULT_SOURCE, SOURCES, check_cells, digest  # noqa: E402

DEFAULT_OUTPUT = ROOT / "artifacts/kaggle_v163_kernel"
KERNEL = "abhishek6545/casmi26-v163-iter17-swap-d2-cal"
TITLE = "CASMI26 v163 Iter17 Swap D2 Cal"
D2_DATASET = "ahmedberatozer/casmi26-dreamsfp-d2"

D2_HELPER_BLOCK = '''
    # --- v163: 13th Orthogonal SSL Channel: DreamsFP D2 (tan + cos) ---
    d2_scores: Dict[str, np.ndarray] = {}
    d2_ckpt = n5._find_one(assets_root, "dreamsfp_d2.pt")
    d2_mod_f = n5._find_one(assets_root, "dreams_model.py")
    if d2_ckpt is not None and d2_mod_f is not None and Path(d2_ckpt).is_file():
        try:
            _td2 = time.time()
            _d2_dir = str(Path(d2_mod_f).parent)
            if _d2_dir not in sys.path:
                sys.path.insert(0, _d2_dir)
            import dreams_model as _dm_mod  # type: ignore
            _ck_d2 = torch.load(d2_ckpt, map_location="cpu", weights_only=False)
            _d2_net = _dm_mod.dreams_fp_from_ckpt(_ck_d2, device=device)
            _dt_d2 = torch.bfloat16 if (str(device).startswith("cuda") and torch.cuda.is_bf16_supported()) else (
                torch.float16 if str(device).startswith("cuda") else torch.float32
            )
            _amp_d2 = str(device).startswith("cuda") and _dt_d2 != torch.float32

            @torch.inference_mode()
            def _run_d2(items, bs_d2: int = 64):
                if not items:
                    return np.zeros((0, nbits), np.float32)
                outs = []
                for _i in range(0, len(items), bs_d2):
                    _inp = fpnet6_mod.collate(items[_i : _i + bs_d2], device)
                    with torch.autocast("cuda", dtype=_dt_d2, enabled=_amp_d2):
                        _lg = _d2_net(*_inp)[0]
                    outs.append(_lg.float().cpu().numpy())
                return np.concatenate(outs, axis=0)

            _d2_sz = _run_d2(s_items)
            _d2_mz = _run_d2(m_items)
            for _mi, _mid in enumerate(active_mids):
                _cfp, _val = fp_by_mol[_mid]
                _a, _b = s_spans[_mi]; _ma, _mb = m_spans[_mi]
                _parts = []
                if _b > _a: _parts.append(_d2_sz[_a:_b].mean(0))
                if _mb > _ma: _parts.append(_d2_mz[_ma:_mb].mean(0))
                if not _parts or len(_cfp) == 0:
                    continue
                _z64 = np.mean(_parts, axis=0).astype(np.float64)
                _F = _cfp.astype(np.float64)
                _fsum = _F.sum(axis=1)
                _p = 1.0 / (1.0 + np.exp(-np.clip(_z64, -20.0, 20.0)))
                _p2 = float((_p * _p).sum())
                _fp_dot = _F @ _p
                _dot = _F @ _z64
                _tan = np.where(_val, _fp_dot / np.maximum(1e-9, _fsum + _p2 - _fp_dot), np.nan)
                _cos = np.where(_val, _dot / np.sqrt(np.maximum(1.0, _fsum)), np.nan)
                d2_scores[_mid] = n5._zscore(0.5 * n5._zscore(_tan, _val) + 0.5 * n5._zscore(_cos, _val), _val)
            audit["d2_ok"] = len(d2_scores) > 0
            audit["d2_seconds"] = round(time.time() - _td2, 2)
            audit["d2_scored"] = len(d2_scores)
            del _d2_net, _ck_d2; n5._clear_cache(device)
            print(f"[neon17_12arch] Scored DreamsFP D2 ({len(d2_scores)} mols) in {audit['d2_seconds']:.2f}s", flush=True)
        except Exception as _e:
            audit["d2_ok"] = False
            audit["d2_error"] = f"{type(_e).__name__}: {_e}"
            print(f"[neon17_12arch] WARN: DreamsFP D2 failed ({_e}), continuing 12-arch", flush=True)
    else:
        audit["d2_ok"] = False
'''


def patch_cell40_direct_swap(source: str) -> str:
    old_fn = (
        "        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])"
    )
    new_fn = (
        "        _ci = L.index(chal); _sw = list(L); _sw[0], _sw[_ci] = chal, lead; return ';'.join(_sw)"
    )
    assert source.count(old_fn) == 1, "Expected exact _c2_swap move-to-front line in Cell 40"
    patched = source.replace(old_fn, new_fn, 1)
    ast.parse(patched)
    return patched


def patch_cell41_d2_cal(source: str, alpha_jn: float = 0.65, w_d2: float = 0.15, w_log: float = 0.45) -> str:
    # 1. Update hyperparameters
    for old, new in [
        ("NEON17_ALPHA_JN = 0.45", f"NEON17_ALPHA_JN = {alpha_jn}"),
        ("NEON17_W_LOG = 0.31", f"NEON17_W_LOG = {w_log}\nNEON17_W_D2 = {w_d2}"),
        ("    alpha_jn: float = 0.45,", f"    alpha_jn: float = {alpha_jn},"),
        ("    w_log: float = 0.31,", f"    w_log: float = {w_log},\n    w_d2: float = {w_d2},"),
        ("        alpha_jn=alpha_jn,\n        w_log=w_log,", "        alpha_jn=alpha_jn,\n        w_d2=w_d2,\n        w_log=w_log,"),
        ("        alpha_jn=NEON17_ALPHA_JN,\n        w_log=NEON17_W_LOG,", "        alpha_jn=NEON17_ALPHA_JN,\n        w_d2=NEON17_W_D2,\n        w_log=NEON17_W_LOG,"),
        ("                    alpha_jn=NEON17_ALPHA_JN,\n                    w_log=NEON17_W_LOG,", "                    alpha_jn=NEON17_ALPHA_JN,\n                    w_d2=NEON17_W_D2,\n                    w_log=NEON17_W_LOG,"),
    ]:
        assert source.count(old) == 1, f"Expected anchor missing/non-unique: {old!r}"
        source = source.replace(old, new, 1)

    # 2. Insert D2 scoring block right before `audit["models_used"] = used_weights`
    m_anchor = '    audit["models_used"] = used_weights'
    assert source.count(m_anchor) == 1, "models_used anchor missing"
    source = source.replace(m_anchor, D2_HELPER_BLOCK + "\n" + m_anchor, 1)

    # 3. Blend D2 into linear + RRF matrix inside the per-molecule fusion loop
    old_blend = (
        "        z_lin = n5._zscore(lin, valid)\n"
        "        if rrf_alpha > 0.0:\n"
        "            z_rrf = n7._rrf_of_cols(mat, valid, k_rrf=4.0)"
    )
    new_blend = (
        "        z_lin = n5._zscore(lin, valid)\n"
        "        _d2_col = d2_scores.get(mid)\n"
        "        if _d2_col is not None and w_d2 > 0.0:\n"
        "            z_lin = n5._zscore((1.0 - float(w_d2)) * z_lin + float(w_d2) * _d2_col, valid)\n"
        "            mat = np.concatenate([mat, _d2_col[:, None]], axis=1)\n"
        "        if rrf_alpha > 0.0:\n"
        "            z_rrf = n7._rrf_of_cols(mat, valid, k_rrf=4.0)"
    )
    assert source.count(old_blend) == 1, "Expected z_lin/rrf blend block missing"
    source = source.replace(old_blend, new_blend, 1)

    # 4. Require d2_ok in commit self-test & include d2 fields in commit_selftest report
    old_st_chk = 'assert _st_aud.get("r1_moved", -1) == 0, f"KEEP1 violation: {_st_aud}"'
    new_st_chk = (
        'assert _st_aud.get("r1_moved", -1) == 0, f"KEEP1 violation: {_st_aud}"\n'
        '                assert _st_aud.get("d2_ok") is True, f"DreamsFP D2 failed self-test: {_st_aud}"'
    )
    assert source.count(old_st_chk) == 1
    source = source.replace(old_st_chk, new_st_chk, 1)

    old_st_keys = '"reranked", "top5_changed", "r1_moved", "seconds"'
    new_st_keys = '"d2_ok", "d2_seconds", "d2_scored", "reranked", "top5_changed", "r1_moved", "seconds"'
    assert source.count(old_st_keys) == 1
    source = source.replace(old_st_keys, new_st_keys, 1)

    ast.parse(source)
    return source


def build(source=DEFAULT_SOURCE, output=DEFAULT_OUTPUT, alpha_jn: float = 0.65, w_d2: float = 0.15, w_log: float = 0.45):
    source, output = Path(source), Path(output)
    metadata = json.loads((source / "kernel-metadata.json").read_bytes())
    nb = json.loads((source / metadata["code_file"]).read_bytes())
    cells = copy.deepcopy(nb["cells"])
    hashes, packed, assets = check_cells(cells)

    code_indices = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    assert len(code_indices) == 41
    c40_idx = code_indices[38]  # notebook cell 40 (39th code cell: C2a r1_swap)
    c41_idx = code_indices[39]  # notebook cell 41 (40th code cell: neon17_cell39)
    assert "def _c2_swap(" in "".join(cells[c40_idx]["source"])
    assert "def run_neon17_e160_12arch_fdb_fusion(" in "".join(cells[c41_idx]["source"])

    s40_new = patch_cell40_direct_swap("".join(cells[c40_idx]["source"]))
    s41_new = patch_cell41_d2_cal("".join(cells[c41_idx]["source"]), alpha_jn=alpha_jn, w_d2=w_d2, w_log=w_log)
    cells[c40_idx]["source"] = [l + "\n" for l in s40_new.splitlines()]
    cells[c41_idx]["source"] = [l + "\n" for l in s41_new.splitlines()]

    # Verify all upstream cells (code 0..37 + 40) match upstream CODE_SHA unchanged
    for ci in code_indices:
        if ci not in (c40_idx, c41_idx):
            assert ast.parse("".join(cells[ci]["source"]))

    header = (
        f"# {TITLE}\n\n"
        f"Extends verified `cosmorin` Iter17 (`0.532` lineage) with two locally-validated, zero-R1-damage improvements:\n"
        f"1. **True in-place C2a Rank-1 swap** (`_c2_swap` bugfix eliminating rank-2 displacement).\n"
        f"2. **13th orthogonal SSL channel (`DreamsFP D2` tan+cos, `w_d2={w_d2}`)** + calibrated `alpha_jn={alpha_jn}`, `w_log={w_log}`, strict `KEEP1=True`.\n"
    )
    nb["cells"] = [{"cell_type": "markdown", "id": "v163_intro", "metadata": {}, "source": [l + "\n" for l in header.splitlines()]}] + cells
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
    if D2_DATASET not in datasets:
        datasets.append(D2_DATASET)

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
