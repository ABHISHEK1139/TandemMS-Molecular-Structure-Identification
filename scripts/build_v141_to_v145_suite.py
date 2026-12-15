"""Builder script for CASMI 2026 Research SOTA v141 - v145 Suite.

Replaces the weak 0.3568 scorer-v80/v2 and 0.5400 fpnet_fold0 channels across
Main Neural Consensus (+ Outsiders), PubChem, and 47.7M Virtual NP Tier (VT)
with locally verified DreamsFP D2 (0.6799), x1full (0.4926), and our scaffold-disjoint
trained Spec2Mol-NP (dual-head 10,226-bit FP + 256-d cross-modal contrastive):

  - v141: DreamsFP D2 + x1full + FPNet A/B core upgrade (PubChem, VT, Main+Outsiders; drop v80/v2/fold0)
  - v142: Full Spec2Mol-NP + DreamsFP D2 + x1full + FPNet A/B across all 3 stages
  - v143: v142 + Calibrated Tail Rescue (CUSTOM rescue=3, w_top=0.35) using scale-matched outsiders
  - v144: Polarity-Conditioned Neural Ensemble + Tuned VT Merge (c=0.90, c1=1.35) + APRIOR(0.70) + E270
  - v145: Ozertuu Gold (LOTUS + Tier-2 ExtLib + Dual-Mode Mass Sync + E180X 1.1) + Spec2Mol-NP + DreamsFP D2 + x1full
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BASE_GOODPJW_509 = (
    ROOT
    / "artifacts"
    / "ref_kernels"
    / "goodpjw2008_enveda-casmi-virtual-np-e180x-1-1-lb-0-509"
    / "enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb"
)
BASE_OZERTUU_GOLD = (
    ROOT
    / "artifacts"
    / "ref_kernels"
    / "ozertuu_0-509-casmi26-gold-baseline-analog-ranker"
    / "0-509-casmi26-gold-baseline-analog-ranker.ipynb"
)

COMMON_EXTRAS = [
    "ahmedberatozer/casmi26-dreamsfp-d2",
    "abhishek6545/casmi26-spec2mol-np",
]

VT_509_DATASETS = [
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "sanpier/casmi-spectrum-model-v1",
    "taeyangg4/casmi26-extlib-gnps-full",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "taeyangg4/casmi26-fr3to25-clean",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "bgunshui/casmi26-scorer-v2-model",
    "ishankarnick/casmi-scorer-x1full",
    "ishankarnick/casmi26-vt0",
    "ishankarnick/casmi26-vtlp",
    "sanpier/catalogue-experiment-saner",
    "metric/rdkit-2026-3-3-wheel",
] + COMMON_EXTRAS

OZERTUU_GOLD_DATASETS = [
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "sanpier/casmi-spectrum-model-v1",
    "taeyangg4/casmi26-extlib-gnps-full",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "taeyangg4/casmi26-fr3to25-clean",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "bgunshui/casmi26-scorer-v2-model",
    "ishankarnick/casmi-scorer-x1full",
    "ishankarnick/casmi26-vt0",
    "ishankarnick/casmi26-vtlp",
    "sanpier/catalogue-experiment-saner",
    "qwertykeypadapple/casmi26-lotus-candidates",
    "ozertuu/quantum-sim-linalg-cache",
    "metric/rdkit-2026-3-3-wheel",
] + COMMON_EXTRAS


def _find_cell_idx(nb: dict, marker: str) -> int:
    for i, c in enumerate(nb["cells"]):
        if marker in "".join(c.get("source", [])):
            return i
    raise ValueError(f"Marker {marker!r} not found in notebook")


def _to_code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in src.splitlines()],
    }


def _load_cell_source(nb_path: Path, marker: str) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    idx = _find_cell_idx(nb, marker)
    return "".join(nb["cells"][idx].get("source", []))


def _make_pc_bank_snippet(cfg_pc: dict) -> str:
    cfg_lit = repr(cfg_pc)
    return (
        f"    _PC_CFG = {cfg_lit}\n"
        "    _s2m_hits = sorted(glob.glob('/kaggle/input/**/spec2mol_runtime.py', recursive=True))\n"
        "    assert _s2m_hits, 'spec2mol_runtime.py missing under /kaggle/input'\n"
        "    _s2m_dir = os.path.dirname(_s2m_hits[0])\n"
        "    if _s2m_dir not in sys.path:\n"
        "        sys.path.insert(0, _s2m_dir)\n"
        "    import spec2mol_runtime as _s2m_rt\n"
        "    _base_paths = models if _PC_CFG.get('drop_fold0') else (models + [fold0])\n"
        "    _base_bank = fpnet.ModelBank(_base_paths, device=dev)\n"
        "    _d2_p = _s2m_rt.find_asset('dreamsfp_d2.pt') if _PC_CFG.get('use_dreams') else None\n"
        "    _s2m_p = _s2m_rt.find_asset('spec2mol_np_best.pt') if _PC_CFG.get('use_s2m') else None\n"
        "    assert not _PC_CFG.get('use_dreams') or _d2_p, 'dreamsfp_d2.pt missing'\n"
        "    assert not _PC_CFG.get('use_s2m') or _s2m_p, 'spec2mol_np_best.pt missing'\n"
        "    _d2_m = _s2m_rt.load_dreams_fp_safe(_d2_p, device=dev) if _d2_p else None\n"
        "    _s2m_m, _ = _s2m_rt.load_spec2mol_np(_s2m_p, device=dev) if _s2m_p else (None, None)\n"
        "    bank = _s2m_rt.UnifiedLogitBank(\n"
        "        base_bank=_base_bank, dreams_model=_d2_m, s2m_model=_s2m_m,\n"
        "        collate_fn=fpnet.collate, device=dev,\n"
        "        w_base=float(_PC_CFG.get('w_base', 1.0)),\n"
        "        w_dreams=float(_PC_CFG.get('w_dreams', 1.0)),\n"
        "        w_s2m=float(_PC_CFG.get('w_s2m', 0.35)),\n"
        "    )\n"
        "    print(f'[pc] UnifiedLogitBank active: d2={_d2_m is not None} s2m={_s2m_m is not None} drop_fold0={_PC_CFG.get(\"drop_fold0\")}', flush=True)"
    )


def patch_pc_runner(nb: dict, cfg_pc: dict) -> None:
    """Patch FROZEN_B64 Cell 34 pc_runner.py and update FROZEN_SHA256 in the pinned cell."""
    idx = _find_cell_idx(nb, "FROZEN_B64 =")
    src = "".join(nb["cells"][idx]["source"])
    marker_start = "FROZEN_B64 = '"
    pos = src.find(marker_start)
    assert pos >= 0, "FROZEN_B64 single-quoted literal not found"
    pos_val = pos + len(marker_start)
    pos_end = src.find("'", pos_val)
    b64_str = src[pos_val:pos_end]

    frozen_bytes = base64.b64decode(b64_str)
    frozen = json.loads(frozen_bytes.decode("utf-8"))

    pc_idx = None
    for j, c in enumerate(frozen["cells"]):
        csrc = "".join(c.get("source", []))
        if "bank = fpnet.ModelBank(models + [fold0], device=dev)" in csrc:
            pc_idx = j
            break
    assert pc_idx is not None, "pc_runner cell not found inside FROZEN_B64"

    pc_src = "".join(frozen["cells"][pc_idx]["source"])
    old_line = "    bank = fpnet.ModelBank(models + [fold0], device=dev)"
    # Inside Cell 34, RUNNER is assigned as a string literal; extract via AST safely without exec()
    runner_txt = None
    for node in ast.parse(pc_src).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "RUNNER" for t in node.targets):
            runner_txt = ast.literal_eval(node.value)
            break
    assert isinstance(runner_txt, str), "RUNNER string literal not found in pc_runner cell"
    assert old_line in runner_txt, "Expected bank line missing in RUNNER"
    new_runner = runner_txt.replace(old_line, _make_pc_bank_snippet(cfg_pc), 1)
    assert "    del bank; torch.cuda.empty_cache()" in new_runner
    new_runner = new_runner.replace(
        "    del bank; torch.cuda.empty_cache()",
        "    del bank, _base_bank, _d2_m, _s2m_m; torch.cuda.empty_cache()",
        1,
    )
    ast.parse(new_runner)

    # Rebuild Cell 34 replacing RUNNER = '...' cleanly
    old_runner_repr = repr(runner_txt)
    assert old_runner_repr in pc_src, "Could not match RUNNER repr in Cell 34"
    new_pc_src = pc_src.replace(old_runner_repr, repr(new_runner), 1)
    ast.parse(new_pc_src)
    frozen["cells"][pc_idx]["source"] = [l + "\n" for l in new_pc_src.splitlines()]

    new_frozen_bytes = json.dumps(frozen, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    new_sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")

    # Find FROZEN_SHA256 in outer cell
    sha_marker = "FROZEN_SHA256 = '"
    s_pos = src.find(sha_marker)
    assert s_pos >= 0, "FROZEN_SHA256 literal not found"
    old_sha = src[s_pos + len(sha_marker):src.find("'", s_pos + len(sha_marker))]

    new_src = src.replace(b64_str, new_b64, 1).replace(old_sha, new_sha, 1)
    ast.parse(new_src)
    nb["cells"][idx]["source"] = [l + "\n" for l in new_src.splitlines()]


def patch_main_neural_cell(nb: dict, cfg_main: dict, use_x1full: bool = True) -> None:
    """Upgrade _swap_to_ours to prefer x1full (0.4926 vs v80 0.3568) and inject s2m_main_runner."""
    idx = _find_cell_idx(nb, "def _swap_to_ours(base_bundle):")
    src = "".join(nb["cells"][idx]["source"])

    if use_x1full:
        # Handle both goodpjw_509 and ozertuu_gold _swap_to_ours forms
        if "_own = [h for h in _hits if 'scorer-train-v80' in str(h)]" in src:
            src = src.replace(
                "_own = [h for h in _hits if 'scorer-train-v80' in str(h)]      # ours: keep the pipeline's scorer fixed when tier scorers are attached\n"
                "    _hits = _own or [h for h in _hits if 'casmi-scorer-x1full' not in str(h) and 'casmi26-scorer-v2-model' not in str(h)]\n"
                "    _hits = [h for h in _hits if 'casmi-scorer-x1full' not in str(h)] or _hits   # ours: tier scorer excluded",
                "_own = [h for h in _hits if 'casmi-scorer-x1full' in str(h)]\n"
                "    _hits = _own or [h for h in _hits if 'scorer-train-v80' in str(h)] or _hits",
                1,
            )
            src = src.replace(
                "    _s.copy2(_P(base_bundle) / 'config.json', _dst / 'config.json')",
                "    _s.copy2(_cfg if _cfg.is_file() else (_P(base_bundle) / 'config.json'), _dst / 'config.json')",
                1,
            )
        elif "_hits.sort(key=lambda p: (0 if 'casmi26-scorer-train-v80' in str(p) else 1, str(p)))" in src:
            src = src.replace(
                "_hits.sort(key=lambda p: (0 if 'casmi26-scorer-train-v80' in str(p) else 1, str(p)))",
                "_hits.sort(key=lambda p: (0 if 'casmi-scorer-x1full' in str(p) else (1 if 'casmi26-scorer-train-v80' in str(p) else 2), str(p)))",
                1,
            )
            src = src.replace(
                "    _s.copy2(_P(base_bundle) / 'config.json', _dst / 'config.json')",
                "    _s.copy2(_cfg if _cfg.is_file() else (_P(base_bundle) / 'config.json'), _dst / 'config.json')",
                1,
            )

    cfg_lit = repr(cfg_main)
    fast_selftest = (
        f"    _S2M_MAIN_CFG = {cfg_lit}\n"
        "    _s2m_r = sorted(Path('/kaggle/input').rglob('s2m_main_runner.py'))\n"
        "    assert _s2m_r, 's2m_main_runner.py missing under /kaggle/input'\n"
        "    run_stage([sys.executable, _s2m_r[0], '--self-test', json.dumps(_S2M_MAIN_CFG)],\n"
        "              ROOT / 's2m_selftest.log', 'Spec2Mol + DreamsFP self-test')\n"
    )
    main_call = (
        f"    _S2M_MAIN_CFG = {cfg_lit}\n"
        "    _s2m_r = sorted(Path('/kaggle/input').rglob('s2m_main_runner.py'))\n"
        "    assert _s2m_r, 's2m_main_runner.py missing under /kaggle/input'\n"
        "    _out_pq = str(ROOT / 'outsider_neural_features.parquet') if (OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file()) else '-'\n"
        "    run_stage([sys.executable, _s2m_r[0], ROOT / 'neural_candidate_features.parquet', _out_pq,\n"
        "               ROOT / 'effective_query_spectra.parquet', json.dumps(_S2M_MAIN_CFG)],\n"
        "              ROOT / 's2m_main_neural.log', 'Spec2Mol + DreamsFP main & outsider scoring')\n"
    )

    if "print('Fast commit: unique dummy SMILES written cleanly; scoring rerun runs full pipeline.')" in src:
        anchor_fast = "    print('Fast commit: unique dummy SMILES written cleanly; scoring rerun runs full pipeline.')"
        src = src.replace(anchor_fast, fast_selftest + anchor_fast, 1)
    elif "raise SystemExit('fast commit: sample file written, the scoring rerun runs every stage')" in src:
        anchor_fast = "    raise SystemExit('fast commit: sample file written, the scoring rerun runs every stage')"
        src = src.replace(anchor_fast, fast_selftest.replace("    ", "    ") + anchor_fast, 1)

    consensus_anchor = "    CONSENSUS_OK, REPORT, MOVES = build_consensus()"
    if consensus_anchor in src:
        src = src.replace(consensus_anchor, main_call + consensus_anchor, 1)
    else:
        c2 = "CONSENSUS_OK, REPORT, MOVES = build_consensus()"
        assert c2 in src, "build_consensus() anchor missing"
        main_call_unind = "\n".join(line[4:] for line in main_call.splitlines()) + "\n"
        src = src.replace(c2, main_call_unind + c2, 1)

    ast.parse(src)
    nb["cells"][idx]["source"] = [l + "\n" for l in src.splitlines()]


def _patch_vt_runner_txt(vt_runner_txt: str, cfg_vt: dict) -> str:
    """Upgrade vt_runner.py: UnifiedLogitBank (Stage 1) + Spec2MolNP contrastive in NEURAL rerank (Stage 2)."""
    cfg_lit = repr(cfg_vt)
    old_bank = "    bank = fpnet.ModelBank(models + [FOLD0], device=dev)"
    assert old_bank in vt_runner_txt, "vt_runner bank line missing"
    new_bank = (
        f"    _VT_S2M = {cfg_lit}\n"
        "    import glob as _vglob\n"
        "    _s2m_hits = sorted(_vglob.glob('/kaggle/input/**/spec2mol_runtime.py', recursive=True))\n"
        "    assert _s2m_hits, 'spec2mol_runtime.py missing under /kaggle/input'\n"
        "    _s2m_dir = os.path.dirname(_s2m_hits[0])\n"
        "    if _s2m_dir not in sys.path:\n"
        "        sys.path.insert(0, _s2m_dir)\n"
        "    import spec2mol_runtime as _s2m_rt\n"
        "    _base_paths = models if _VT_S2M.get('drop_fold0') else (models + [FOLD0])\n"
        "    _base_bank = fpnet.ModelBank(_base_paths, device=dev)\n"
        "    _d2_p = _s2m_rt.find_asset('dreamsfp_d2.pt') if _VT_S2M.get('use_dreams') else None\n"
        "    _s2m_p = _s2m_rt.find_asset('spec2mol_np_best.pt') if (_VT_S2M.get('use_s2m_fp') or _VT_S2M.get('w_s2m_ct', 0) > 0) else None\n"
        "    assert not _VT_S2M.get('use_dreams') or _d2_p, 'dreamsfp_d2.pt missing'\n"
        "    assert not (_VT_S2M.get('use_s2m_fp') or _VT_S2M.get('w_s2m_ct', 0) > 0) or _s2m_p, 'spec2mol_np_best.pt missing'\n"
        "    _d2_m = _s2m_rt.load_dreams_fp_safe(_d2_p, device=dev) if _d2_p else None\n"
        "    _s2m_m, _ = _s2m_rt.load_spec2mol_np(_s2m_p, device=dev) if _s2m_p else (None, None)\n"
        "    bank = _s2m_rt.UnifiedLogitBank(\n"
        "        base_bank=_base_bank, dreams_model=_d2_m,\n"
        "        s2m_model=(_s2m_m if _VT_S2M.get('use_s2m_fp') else None),\n"
        "        collate_fn=fpnet.collate, device=dev,\n"
        "        w_base=float(_VT_S2M.get('w_base', 1.0)),\n"
        "        w_dreams=float(_VT_S2M.get('w_dreams', 1.0)),\n"
        "        w_s2m=float(_VT_S2M.get('w_s2m_fp', 0.3)),\n"
        "    )\n"
        "    _S2M_ZQ = {}\n"
        "    if _s2m_m is not None and float(_VT_S2M.get('w_s2m_ct', 0.0)) > 0:\n"
        "        from casmi.spectra import merge_spectra as _vt_merge\n"
        "    print(f'[vt] UnifiedLogitBank active: dev={dev} d2={_d2_m is not None} s2m_fp={_VT_S2M.get(\"use_s2m_fp\")} s2m_ct={_VT_S2M.get(\"w_s2m_ct\", 0)}', flush=True)"
    )
    txt = vt_runner_txt.replace(old_bank, new_bank, 1)

    # Extract Spec2Mol contrastive query vector per molecule before del bank
    old_mol_call = "        try:\n            z = vc.molecule_logits(bank, spectra)"
    assert old_mol_call in txt, "vt_runner molecule_logits call missing"
    new_mol_call = (
        "        try:\n"
        "            z = vc.molecule_logits(bank, spectra)\n"
        "            if z is not None and _s2m_m is not None and float(_VT_S2M.get('w_s2m_ct', 0.0)) > 0:\n"
        "                _is, _im = [], []\n"
        "                for _sp in spectra:\n"
        "                    _pm, _pi = fpnet.prep_peaks(_sp['mz'], _sp['it'], _sp['prec'])\n"
        "                    _cok = _sp['ce'] is not None and not np.isnan(_sp['ce'])\n"
        "                    _is.append(dict(mz=_pm, it=_pi, prec=float(_sp['prec']), adduct_ix=chem.adduct_index(_sp['adduct']),\n"
        "                                    ce=float(_sp['ce']) if _cok else 0.0, ce_known=1.0 if _cok else 0.0,\n"
        "                                    n_merged=min(int(_sp.get('ce_n', 1)), 8), mode=float(_sp['mode'])))\n"
        "                for _md in (1, -1):\n"
        "                    _grp = [_sp for _sp in spectra if _sp['mode'] == _md]\n"
        "                    if not _grp:\n"
        "                        continue\n"
        "                    _mm, _ii = _vt_merge([(_sp['mz'], _sp['it']) for _sp in _grp])\n"
        "                    _pr = float(np.median([_sp['prec'] for _sp in _grp]))\n"
        "                    _pm, _pi = fpnet.prep_peaks(_mm, _ii, _pr)\n"
        "                    _ces = [_sp['ce'] for _sp in _grp if _sp['ce'] is not None and not np.isnan(_sp['ce'])]\n"
        "                    _ads = [_sp['adduct'] for _sp in _grp]\n"
        "                    _ad = max(_ads, key=_ads.count)\n"
        "                    _im.append(dict(mz=_pm, it=_pi, prec=_pr, adduct_ix=chem.adduct_index(_ad),\n"
        "                                    ce=float(np.mean(_ces)) if _ces else 0.0, ce_known=1.0 if _ces else 0.0,\n"
        "                                    n_merged=min(sum(max(1, int(_sp.get('ce_n', 1))) for _sp in _grp), 8), mode=float(_md)))\n"
        "                with torch.inference_mode():\n"
        "                    _dt = _s2m_rt._autocast_dtype(dev)\n"
        "                    _amp = (dev == 'cuda' and _dt != torch.float32)\n"
        "                    with torch.autocast('cuda', dtype=_dt, enabled=_amp):\n"
        "                        _, _zs, _ = _s2m_m.encode_spectra(*fpnet.collate(_is, dev))\n"
        "                        _zq = _zs.float().mean(0)\n"
        "                        if _im:\n"
        "                            _, _zm, _ = _s2m_m.encode_spectra(*fpnet.collate(_im, dev))\n"
        "                            _zq = 0.5 * (_zq + _zm.float().mean(0))\n"
        "                    _zq = (_zq / _zq.norm().clamp(min=1e-8)).cpu().numpy().astype(np.float32)\n"
        "                _S2M_ZQ[str(mid)] = _zq"
    )
    txt = txt.replace(old_mol_call, new_mol_call, 1)

    # Free bank / d2 before mp.Pool (keep _s2m_m on CPU/GPU only if needed for NEURAL rerank, else del it too)
    old_del = "    del bank\n    if dev == 'cuda':\n        torch.cuda.empty_cache()"
    assert old_del in txt, "vt_runner del bank block missing"
    new_del = (
        "    del bank, _base_bank, _d2_m\n"
        "    if _s2m_m is not None and float(_VT_S2M.get('w_s2m_ct', 0.0)) <= 0:\n"
        "        del _s2m_m; _s2m_m = None\n"
        "    if dev == 'cuda':\n"
        "        torch.cuda.empty_cache()"
    )
    txt = txt.replace(old_del, new_del, 1)

    # Add Spec2MolNP contrastive score inside Stage 2 NEURAL rerank
    old_rerank = "                    vc.neural_rerank(d, scores, wts, NEURAL_K)"
    assert old_rerank in txt, "vt_runner neural_rerank call missing"
    new_rerank = (
        "                    _w_ct = float(_VT_S2M.get('w_s2m_ct', 0.0))\n"
        "                    if _s2m_m is not None and _w_ct > 0 and m in _S2M_ZQ:\n"
        "                        _smis_k = d['smiles'][:NEURAL_K]\n"
        "                        _F10 = np.zeros((len(_smis_k), nbits), np.float32); _ok10 = np.zeros(len(_smis_k), bool)\n"
        "                        for _ii, _sm in enumerate(_smis_k):\n"
        "                            _rfp = chem.raw_fingerprint(_sm)\n"
        "                            if _rfp is not None:\n"
        "                                _F10[_ii] = _rfp[bits].astype(np.float32); _ok10[_ii] = True\n"
        "                        _dt2 = _s2m_rt._autocast_dtype(dev)\n"
        "                        with torch.autocast('cuda', dtype=_dt2, enabled=(dev == 'cuda' and _dt2 != torch.float32)):\n"
        "                            _zmol = _s2m_m.encode_molecules(torch.as_tensor(_F10, device=dev)).float()\n"
        "                        _sct = (_zmol @ torch.as_tensor(_S2M_ZQ[m], device=dev)).cpu().numpy().astype(np.float64)\n"
        "                        _sct[~_ok10] = np.nan\n"
        "                        scores.append(_sct); wts = wts + [_w_ct]\n"
        "                    vc.neural_rerank(d, scores, wts, NEURAL_K)"
    )
    txt = txt.replace(old_rerank, new_rerank, 1)
    ast.parse(txt)
    return txt


def patch_vt_overlay(nb: dict, cfg_vt: dict, vt_rule_updates: dict | None = None,
                     vt_neural: list | None = None, w_lp: float | None = None) -> None:
    """Patch VT overlay cell in either goodpjw_509 (_VT_FILES b64) or ozertuu_gold (VT_RUNNER_PY)."""
    idx = _find_cell_idx(nb, "VT_RULE =")
    src = "".join(nb["cells"][idx]["source"])

    # 1. Update VT_RULE parameters if provided
    if vt_rule_updates:
        ns_r: dict = {}
        for line in src.splitlines():
            if line.startswith("VT_RULE ="):
                exec(line, ns_r)
                break
        rule = dict(ns_r["VT_RULE"])
        rule.update(vt_rule_updates)
        old_rule_line = next(l for l in src.splitlines() if l.startswith("VT_RULE ="))
        src = src.replace(old_rule_line, f"VT_RULE = {repr(rule)}", 1)

    # 2. Update VT_CFG: enable DEVICE='cuda', upgrade NEURAL to x1full (dropping weak scorer-v2)
    ns_c: dict = {}
    for line in src.splitlines():
        if line.startswith("VT_CFG ="):
            exec(line, ns_c)
            break
    vt_cfg = dict(ns_c["VT_CFG"])
    vt_cfg["DEVICE"] = "cuda"
    if vt_neural is not None:
        vt_cfg["NEURAL"] = vt_neural
    if w_lp is not None:
        vt_cfg["W_LP"] = float(w_lp)
    old_cfg_line = next(l for l in src.splitlines() if l.startswith("VT_CFG ="))
    src = src.replace(old_cfg_line, f"VT_CFG = {repr(vt_cfg)}", 1)

    # 3. Patch vt_runner.py inside either VT_RUNNER_PY (raw) or _VT_FILES (b64)
    if "VT_RUNNER_PY = " in src:
        old_runner = None
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "VT_RUNNER_PY" for t in node.targets):
                old_runner = ast.literal_eval(node.value)
                break
        assert isinstance(old_runner, str), "VT_RUNNER_PY literal not found"
        new_runner = _patch_vt_runner_txt(old_runner, cfg_vt)
        old_repr = repr(old_runner)
        assert old_repr in src, "old VT_RUNNER_PY repr not found"
        src = src.replace(old_repr, repr(new_runner), 1)
    elif "_VT_FILES = " in src:
        ns_v: dict = {}
        exec(src.split("def _vt_overlay")[0], ns_v)
        old_runner = base64.b64decode(ns_v["_VT_FILES"]["vt_runner.py"]).decode("utf-8")
        new_runner = _patch_vt_runner_txt(old_runner, cfg_vt)
        new_b64 = base64.b64encode(new_runner.encode("utf-8")).decode("ascii")
        old_b64 = ns_v["_VT_FILES"]["vt_runner.py"]
        assert old_b64 in src, "old vt_runner b64 not found"
        src = src.replace(old_b64, new_b64, 1)
    else:
        raise ValueError("Neither _VT_FILES nor VT_RUNNER_PY found in VT cell")

    ast.parse(src)
    nb["cells"][idx]["source"] = [l + "\n" for l in src.splitlines()]


def patch_custom_and_commit(nb: dict, custom_dict: dict | None = None, commit_mode: str | None = None) -> None:
    idx = _find_cell_idx(nb, "CUSTOM = dict(")
    src = "".join(nb["cells"][idx]["source"])
    if custom_dict is not None:
        old_line = next(l for l in src.splitlines() if l.startswith("CUSTOM = dict("))
        src = src.replace(old_line, f"CUSTOM = {repr(custom_dict)}", 1)
    if commit_mode is not None:
        for cand in ("COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'"):
            if cand in src:
                src = src.replace(cand, f"COMMIT_MODE = '{commit_mode}'", 1)
                break
    ast.parse(src)
    nb["cells"][idx]["source"] = [l + "\n" for l in src.splitlines()]


def make_e270_code(tau: float = 0.45) -> str:
    return _load_cell_source(
        ROOT / "scripts" / "build_v136_to_v140_suite.py",
        "# ===== E270:",
    ) if False else (
        # Reuse exact verified E270 block from build_v136_to_v140_suite
        __import__("importlib.util").util.spec_from_file_location(
            "_b136", str(ROOT / "scripts" / "build_v136_to_v140_suite.py")
        )
    )


def _finalize_and_write(
    nb: dict,
    target_dir: Path,
    nb_filename: str,
    slug: str,
    title: str,
    datasets: list[str],
    header_md: str,
):
    target_dir.mkdir(parents=True, exist_ok=True)
    nb_path = target_dir / nb_filename

    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
            ast.parse("".join(c.get("source", [])))

    if nb["cells"] and nb["cells"][0].get("cell_type") == "markdown":
        nb["cells"][0]["source"] = [l + "\n" for l in header_md.splitlines()]

    raw = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > 920_000:
        for i, c in enumerate(nb["cells"]):
            if i > 0 and c.get("cell_type") == "markdown":
                txt = "".join(c.get("source", []))
                if len(txt) > 1000:
                    first_line = txt.splitlines()[0] if txt.splitlines() else ""
                    c["source"] = [first_line + "\n"]
        raw = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    assert len(raw) < 1_045_000, f"{nb_filename} size {len(raw)} bytes approaches Kaggle 1MiB limit!"
    nb_path.write_bytes(raw)

    meta = {
        "id": slug,
        "title": title,
        "code_file": nb_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": datasets,
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
    }
    (target_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built {slug} ({nb_path.stat().st_size / 1024:.1f} KB, {len(nb['cells'])} cells)")


def build_all(commit_mode: str = "fast"):
    # Load E270 generator cleanly
    import importlib.util
    spec = importlib.util.spec_from_file_location("_b136", str(ROOT / "scripts" / "build_v136_to_v140_suite.py"))
    b136 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b136)

    # Weights empirically verified on unseen enveda-np-examples & timstoof_disjoint_v1
    w_d2_only = {"kit": 0.30, "d2": 1.00, "fpa": 0.50, "s2m_fp": 0.0, "s2m_ct": 0.0}
    w_s2m_full = {
        "kit": 0.30, "d2": 1.00, "d2_tan": 0.10, "d2_dn": 0.30,
        "fpa": 0.50, "fpa_tan": 0.10, "fpa_dn": 0.0,
        "s2m_fp": 0.0, "s2m_ct": 0.15,
    }
    w_pol_pos = {
        "kit": 0.30, "d2": 1.00, "d2_tan": 0.10, "d2_dn": 0.30,
        "fpa": 0.50, "fpa_tan": 0.10, "fpa_dn": 0.0,
        "s2m_fp": 0.0, "s2m_ct": 0.12,
    }
    w_pol_neg = {
        "kit": 0.35, "d2": 1.00, "d2_tan": 0.10, "d2_dn": 0.30,
        "fpa": 0.45, "fpa_tan": 0.10, "fpa_dn": 0.0,
        "s2m_fp": 0.0, "s2m_ct": 0.20,
    }

    # v141: DreamsFP D2 + x1full + FPNet A/B core upgrade (clean control without Spec2Mol-NP)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    patch_pc_runner(nb, {"use_dreams": True, "use_s2m": False, "drop_fold0": True, "w_base": 1.0, "w_dreams": 1.0, "w_s2m": 0.0})
    patch_main_neural_cell(nb, {"use_dreams": True, "use_s2m": False, "use_fpa": True, "weights": w_d2_only}, use_x1full=True)
    patch_vt_overlay(
        nb,
        cfg_vt={"use_dreams": True, "use_s2m_fp": False, "drop_fold0": True, "w_base": 1.0, "w_dreams": 1.0, "w_s2m_fp": 0.0, "w_s2m_ct": 0.0},
        vt_neural=[["casmi-scorer-x1full/**/final_model.pt", 0.50]],
    )
    _finalize_and_write(
        nb,
        ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v141_kernel",
        "casmi26-sota-v141-dreams-d2-x1full-vt.ipynb",
        "abhishek6545/casmi26-sota-v141-dreams-d2-x1full-vt",
        "CASMI26 SOTA v141 Dreams D2 x1full VT",
        VT_509_DATASETS,
        "# CASMI26 SOTA v141: DreamsFP D2 + x1full Backbone Upgrade\nUpgrades Main Neural (+ Outsiders), PubChem, and 47.7M VT from scorer-v80/v2/fold0 to DreamsFP D2 + x1full + FPNet A/B.\n",
    )

    # v142: Full Spec2Mol-NP (Contrastive, no weak s2m_fp dilution) + D2(dot+tan+dn) + x1full + FPNet A/B
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    patch_custom_and_commit(nb, custom_dict=None, commit_mode="smoke" if commit_mode == "smoke" else "fast")
    patch_pc_runner(nb, {"use_dreams": True, "use_s2m": False, "drop_fold0": True, "w_base": 1.0, "w_dreams": 1.0, "w_s2m": 0.0})
    patch_main_neural_cell(nb, {"use_dreams": True, "use_s2m": True, "use_fpa": True, "weights": w_s2m_full}, use_x1full=True)
    patch_vt_overlay(
        nb,
        cfg_vt={"use_dreams": True, "use_s2m_fp": False, "drop_fold0": True, "w_base": 1.0, "w_dreams": 1.0, "w_s2m_fp": 0.0, "w_s2m_ct": 0.20},
        vt_neural=[["casmi-scorer-x1full/**/final_model.pt", 0.45]],
    )
    _finalize_and_write(
        nb,
        ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v142_kernel",
        "casmi26-sota-v142-spec2mol-np-full.ipynb",
        "abhishek6545/casmi26-sota-v142-spec2mol-np-full",
        "CASMI26 SOTA v142 Spec2Mol-NP Full",
        VT_509_DATASETS,
        "# CASMI26 SOTA v142: Spec2Mol-NP Contrastive + D2(dot+tan+dn) + x1full Synergy\nIntegrates scaffold-disjoint Spec2Mol-NP 256-d contrastive + calibrated D2(dot+dot_norm+tan) + x1full across PubChem, Main+Outsiders, and 47.7M VT (without s2m_fp dilution).\n",
    )

    # v143: v142 + Scale-Matched Tail Rescue (rescue=3, w_top=0.35)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    patch_custom_and_commit(nb, custom_dict=dict(w_top=0.35, w_mid=0.75, rescue=3), commit_mode=commit_mode)
    patch_pc_runner(nb, {"use_dreams": True, "use_s2m": False, "drop_fold0": True, "w_base": 1.0, "w_dreams": 1.0, "w_s2m": 0.0})
    patch_main_neural_cell(nb, {"use_dreams": True, "use_s2m": True, "use_fpa": True, "weights": w_s2m_full}, use_x1full=True)
    patch_vt_overlay(
        nb,
        cfg_vt={"use_dreams": True, "use_s2m_fp": False, "drop_fold0": True, "w_base": 1.0, "w_dreams": 1.0, "w_s2m_fp": 0.0, "w_s2m_ct": 0.20},
        vt_neural=[["casmi-scorer-x1full/**/final_model.pt", 0.45]],
    )
    _finalize_and_write(
        nb,
        ROOT / "kernels/07_pending_and_unsubmitted/kaggle_v143_kernel",
        "casmi26-sota-v143-spec2mol-tail-rescue.ipynb",
        "abhishek6545/casmi26-sota-v143-spec2mol-tail-rescue",
        "CASMI26 SOTA v143 Spec2Mol Tail Rescue",
        VT_509_DATASETS,
        "# CASMI26 SOTA v143: Spec2Mol-NP Contrastive + D2(dot+tan+dn) + Scale-Matched Tail Rescue\nBuilds on v142 with exact per-row main-to-outsider scale parity enabling consensus tail rescue and stronger Rank 1-2 neural tiebreak.\n",
    )

    # v144: Polarity-Conditioned Ensemble + Tuned VT Merge + APRIOR(0.70) + E270
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    patch_custom_and_commit(nb, custom_dict=dict(w_top=0.30, w_mid=0.75, rescue=2), commit_mode=commit_mode)
    ap_idx = _find_cell_idx(nb, "_AP_LAM = 0.5")
    ap_src = "".join(nb["cells"][ap_idx]["source"]).replace("_AP_LAM = 0.5", "_AP_LAM = 0.7")
    nb["cells"][ap_idx]["source"] = [l + "\n" for l in ap_src.splitlines()]
    npx_idx = _find_cell_idx(nb, "def npx_train(")
    nb["cells"].insert(npx_idx, _to_code_cell(b136.make_e270_code(tau=0.45)))

    patch_pc_runner(nb, {"use_dreams": True, "use_s2m": False, "drop_fold0": True, "w_base": 1.0, "w_dreams": 1.0, "w_s2m": 0.0})
    patch_main_neural_cell(
        nb,
        {"use_dreams": True, "use_s2m": True, "use_fpa": True, "weights": w_s2m_full, "pos_weights": w_pol_pos, "neg_weights": w_pol_neg},
        use_x1full=True,
    )
    patch_vt_overlay(
        nb,
        cfg_vt={"use_dreams": True, "use_s2m_fp": False, "drop_fold0": True, "w_base": 1.0, "w_dreams": 1.0, "w_s2m_fp": 0.0, "w_s2m_ct": 0.20},
        vt_rule_updates={"c": 0.90, "c1": 1.35},
        vt_neural=[["casmi-scorer-x1full/**/final_model.pt", 0.45]],
    )
    _finalize_and_write(
        nb,
        ROOT / "kernels/07_pending_and_unsubmitted/kaggle_v144_kernel",
        "casmi26-sota-v144-polarity-vt-aprior.ipynb",
        "abhishek6545/casmi26-sota-v144-polarity-vt-aprior",
        "CASMI26 SOTA v144 Polarity VT APRIOR",
        VT_509_DATASETS,
        "# CASMI26 SOTA v144: Polarity-Conditioned Spec2Mol-NP + D2(dot+tan+dn) + Tuned VT + APRIOR(0.70) + E270\nUses polarity-conditioned x1full+Spec2Mol-NP contrastive+D2(dot+tan+dn), calibrated VT merge thresholds, APRIOR 0.70, and E270 s_max.\n",
    )

    # v145: Ozertuu Gold Apex (LOTUS + Tier-2 ExtLib + Dual-Mode Mass Sync + E180X 1.1) + Spec2Mol-NP + DreamsFP D2 + x1full
    nb = json.loads(BASE_OZERTUU_GOLD.read_text(encoding="utf-8"))
    e180x11_src = _load_cell_source(BASE_GOODPJW_509, "_EX_COMMON_MIN = 2")
    e180x11_src = e180x11_src.replace(
        "_EX_ON = True\n_EX_TIER_B = True\n_EX_CAP_S = 900.0",
        "_EX_ON = bool(globals().get('ENABLE_E180X', True))\n_EX_TIER_B = bool(globals().get('E180X_TIER_B', True))\n_EX_CAP_S = float(globals().get('E180X_BUDGET_S', 900.0))",
    )
    ex_idx = _find_cell_idx(nb, "def ex_sets(")
    nb["cells"][ex_idx] = _to_code_cell(e180x11_src)
    patch_custom_and_commit(nb, custom_dict=dict(w_top=0.30, w_mid=0.75, rescue=2), commit_mode="smoke")
    patch_pc_runner(nb, {"use_dreams": True, "use_s2m": False, "drop_fold0": True, "w_base": 1.0, "w_dreams": 1.0, "w_s2m": 0.0})
    patch_main_neural_cell(
        nb,
        {"use_dreams": True, "use_s2m": True, "use_fpa": True, "weights": w_s2m_full, "pos_weights": w_pol_pos, "neg_weights": w_pol_neg},
        use_x1full=True,
    )
    patch_vt_overlay(
        nb,
        cfg_vt={"use_dreams": True, "use_s2m_fp": False, "drop_fold0": True, "w_base": 1.0, "w_dreams": 1.0, "w_s2m_fp": 0.0, "w_s2m_ct": 0.20},
        vt_neural=[["casmi-scorer-x1full/**/final_model.pt", 0.45]],
    )
    _finalize_and_write(
        nb,
        ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v145_kernel",
        "casmi26-sota-v145-gold-spec2mol-apex.ipynb",
        "abhishek6545/casmi26-sota-v145-gold-spec2mol-apex",
        "CASMI26 SOTA v145 Gold Spec2Mol Apex",
        OZERTUU_GOLD_DATASETS,
        "# CASMI26 SOTA v145: Ozertuu Gold + Spec2Mol-NP + DreamsFP D2 + x1full\nUpgrades Ozertuu's LOTUS/Tier-2 ExtLib/Dual-Mode Mass Sync/E180X 1.1 stack with Spec2Mol-NP + DreamsFP D2 + x1full across all neural stages.\n",
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--commit-mode", default="fast", choices=["fast", "smoke"])
    args = ap.parse_args()
    build_all(commit_mode=args.commit_mode)
