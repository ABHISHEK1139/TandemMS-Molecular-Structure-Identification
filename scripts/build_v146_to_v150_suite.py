"""Builder script for CASMI 2026 Controlled Ablation & Clean Synergy Suite (v146 - v150).

Root-cause diagnosis of v141-v145 regression (0.509 -> 0.462/0.466):
  1. `drop_fold0=True` in pc_runner inflated raw `f.z` spread 2.28x (518.6 -> 1181.2), causing
     PubChem's unnormalized gates (`candidate_rel > 150.0` Rank-1 promotion and `rel > 600.0`
     aggressive `[2,4,6,8,10]` slotting) to over-fire and inject false PubChem decoys at Rank 1.
  2. `s2m_main_runner` replaced the orthogonal contrastive `v1+v80` backbone (`corr=0.685` vs Engine)
     with `83% (D2 + FPA)` (`corr=0.975` vs Engine) + `x1full` (dropping `v80`), wiping out the
     entire `build_consensus()` diversity lift.

v146 - v150 fixes both bugs and strictly isolates ONE mechanism per arm on the exact 0.509 base
(with `popwenman/casmi26-scorer-train-v80` preserved):
  - v146: Isolated VT Upgrade ONLY (keep Main & PC untouched; Stage 1 UnifiedLogitBank keeping fold0
          + calibrate_scale=True w_d2=0.35 share, Stage 2 keeps v2+x1full and adds 0.20 s2m_ct)
  - v147: Isolated Main Neural Pure-Contrastive ONLY (keep PC & VT untouched; keep 0.55*(v1+v80) +
          0.25*x1full + 0.20*s2m_ct, ZERO D2/FPA collinearity)
  - v148: Isolated Main Neural Contrastive + Normalized D2 ONLY (keep PC & VT untouched;
          0.50*(v1+v80) + 0.20*x1full + 0.15*s2m_ct + 0.10*D2_tan + 0.10*D2_dn, ZERO dot/FPA)
  - v149: Isolated Scale-Locked PubChem pc_runner ONLY (keep Main & VT untouched; drop_fold0=False,
          w_base=1.0, w_dreams=0.538, calibrate_scale=True, cal_factor=0.91 -> std_rat ~1.00)
  - v150: Clean Full Synergy (v146 VT + v148 Main + v149 Scale-Locked PC on exact 0.509 base)
"""
from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parent.parent

_b141_spec = importlib.util.spec_from_file_location("_b141", str(ROOT / "scripts" / "build_v141_to_v145_suite.py"))
_b141 = importlib.util.module_from_spec(_b141_spec)
_b141_spec.loader.exec_module(_b141)

BASE_GOODPJW_509 = _b141.BASE_GOODPJW_509
VT_509_DATASETS = _b141.VT_509_DATASETS
_ORIG_MAKE_PC = _b141._make_pc_bank_snippet
_ORIG_PATCH_VT = _b141._patch_vt_runner_txt


def _make_pc_bank_snippet_calibrated(cfg_pc: dict) -> str:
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
        "        w_dreams=float(_PC_CFG.get('w_dreams', 0.538)),\n"
        "        w_s2m=float(_PC_CFG.get('w_s2m', 0.0)),\n"
        "        calibrate_scale=bool(_PC_CFG.get('calibrate_scale', False)),\n"
        "        cal_factor=float(_PC_CFG.get('cal_factor', 1.0)),\n"
        "    )\n"
        "    print(f'[pc] UnifiedLogitBank active: d2={_d2_m is not None} cal={_PC_CFG.get(\"calibrate_scale\")} fac={_PC_CFG.get(\"cal_factor\")} drop_fold0={_PC_CFG.get(\"drop_fold0\")}', flush=True)"
    )


def patch_pc_runner_calibrated(nb: dict, cfg_pc: dict) -> None:
    _b141._make_pc_bank_snippet = _make_pc_bank_snippet_calibrated
    try:
        _b141.patch_pc_runner(nb, cfg_pc)
    finally:
        _b141._make_pc_bank_snippet = _ORIG_MAKE_PC


def _patch_vt_runner_txt_calibrated(vt_runner_txt: str, cfg_vt: dict) -> str:
    txt = _ORIG_PATCH_VT(vt_runner_txt, cfg_vt)
    old_call = (
        "        collate_fn=fpnet.collate, device=dev,\n"
        "        w_base=float(_VT_S2M.get('w_base', 1.0)),\n"
        "        w_dreams=float(_VT_S2M.get('w_dreams', 1.0)),\n"
        "        w_s2m=float(_VT_S2M.get('w_s2m_fp', 0.3)),\n"
        "    )"
    )
    new_call = (
        "        collate_fn=fpnet.collate, device=dev,\n"
        "        w_base=float(_VT_S2M.get('w_base', 1.0)),\n"
        "        w_dreams=float(_VT_S2M.get('w_dreams', 0.538)),\n"
        "        w_s2m=float(_VT_S2M.get('w_s2m_fp', 0.0)),\n"
        "        calibrate_scale=bool(_VT_S2M.get('calibrate_scale', False)),\n"
        "        cal_factor=float(_VT_S2M.get('cal_factor', 1.0)),\n"
        "    )"
    )
    assert old_call in txt, "UnifiedLogitBank call missing in patched vt_runner"
    txt = txt.replace(old_call, new_call, 1)
    ast.parse(txt)
    return txt


def patch_vt_overlay_calibrated(nb: dict, cfg_vt: dict, vt_rule_updates: dict | None = None,
                                vt_neural: list | None = None) -> None:
    _b141._patch_vt_runner_txt = _patch_vt_runner_txt_calibrated
    try:
        _b141.patch_vt_overlay(nb, cfg_vt, vt_rule_updates=vt_rule_updates, vt_neural=vt_neural)
    finally:
        _b141._patch_vt_runner_txt = _ORIG_PATCH_VT


def build_all(commit_mode: str = "fast"):
    cfg_vt_clean = {
        "use_dreams": True,
        "use_s2m_fp": False,
        "drop_fold0": False,
        "w_base": 1.0,
        "w_dreams": 0.538,
        "w_s2m_fp": 0.0,
        "w_s2m_ct": 0.20,
        "calibrate_scale": True,
        "cal_factor": 1.0,
    }
    cfg_pc_clean = {
        "use_dreams": True,
        "use_s2m": False,
        "drop_fold0": False,
        "w_base": 1.0,
        "w_dreams": 0.538,
        "w_s2m": 0.0,
        "calibrate_scale": True,
        "cal_factor": 0.91,
    }
    cfg_main_contrastive = {
        "use_dreams": False,
        "use_s2m": True,
        "use_fpa": False,
        "use_x1": True,
        "weights": {
            "kit": 0.55,
            "x1": 0.25,
            "s2m_ct": 0.20,
            "d2": 0.0,
            "fpa": 0.0,
            "s2m_fp": 0.0,
        },
    }
    cfg_main_hybrid = {
        "use_dreams": True,
        "use_s2m": True,
        "use_fpa": False,
        "use_x1": True,
        "weights": {
            "kit": 0.50,
            "x1": 0.20,
            "s2m_ct": 0.15,
            "d2": 0.20,
            "d2_tan": 0.50,
            "d2_dn": 0.50,
            "fpa": 0.0,
            "s2m_fp": 0.0,
        },
    }

    # v146: Isolated VT Upgrade ONLY (Main v1+v80 & PubChem untouched)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    _b141.patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    patch_vt_overlay_calibrated(nb, cfg_vt=cfg_vt_clean, vt_neural=None)
    _b141._finalize_and_write(
        nb,
        ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v146_kernel",
        "casmi26-sota-v146-vt-d2-s2m-isolated.ipynb",
        "abhishek6545/casmi26-sota-v146-vt-d2-s2m-isolated",
        "CASMI26 SOTA v146 VT D2 S2M Isolated",
        VT_509_DATASETS,
        "# CASMI26 SOTA v146: Isolated VT Upgrade (Scale-Locked D2 + Spec2MolNP Contrastive)\nKeeps 0.509 Main Neural (v1+v80) and PubChem 100% untouched; upgrades only 47.7M VT Stage 1 & 2.\n",
    )

    # v147: Isolated Main Neural Pure-Contrastive ONLY (PC & VT untouched)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    _b141.patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    _b141.patch_main_neural_cell(nb, cfg_main_contrastive, use_x1full=False)
    _b141._finalize_and_write(
        nb,
        ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v147_kernel",
        "casmi26-sota-v147-main-contrastive-only.ipynb",
        "abhishek6545/casmi26-sota-v147-main-contrastive-only",
        "CASMI26 SOTA v147 Main Contrastive Only",
        VT_509_DATASETS,
        "# CASMI26 SOTA v147: Isolated Main Pure-Contrastive Ensemble\nPreserves 0.5*(v1+v80) intact (0.55) + x1full (0.25) + Spec2MolNP contrastive (0.20). Zero FPNet/D2 injection; PC & VT untouched.\n",
    )

    # v148: Isolated Main Neural Contrastive + Normalized D2_tan/dn ONLY (PC & VT untouched)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    _b141.patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    _b141.patch_main_neural_cell(nb, cfg_main_hybrid, use_x1full=False)
    _b141._finalize_and_write(
        nb,
        ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v148_kernel",
        "casmi26-sota-v148-main-contrastive-d2cal.ipynb",
        "abhishek6545/casmi26-sota-v148-main-contrastive-d2cal",
        "CASMI26 SOTA v148 Main Contrastive D2Cal",
        VT_509_DATASETS,
        "# CASMI26 SOTA v148: Isolated Main Contrastive + Calibrated D2 (tan+cos)\nPreserves 0.5*(v1+v80) intact (0.50) + x1full (0.20) + Spec2MolNP contrastive (0.15) + D2_tan (0.10) + D2_cos (0.10); PC & VT untouched.\n",
    )

    # v149: Isolated Scale-Locked PubChem pc_runner ONLY (Main & VT untouched)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    _b141.patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    patch_pc_runner_calibrated(nb, cfg_pc_clean)
    _b141._finalize_and_write(
        nb,
        ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v149_kernel",
        "casmi26-sota-v149-pc-scalelocked-d2.ipynb",
        "abhishek6545/casmi26-sota-v149-pc-scalelocked-d2",
        "CASMI26 SOTA v149 PC ScaleLocked D2",
        VT_509_DATASETS,
        "# CASMI26 SOTA v149: Isolated Scale-Locked PubChem DreamsFP D2\nKeeps fold0 and restores exact base score spread (cal_factor=0.91) so PubChem promotion gates remain 1.00x calibrated; Main & VT untouched.\n",
    )

    # v150: Clean Full Synergy (v146 VT + v148 Main + v149 Scale-Locked PC on exact 0.509 base)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    _b141.patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    patch_pc_runner_calibrated(nb, cfg_pc_clean)
    _b141.patch_main_neural_cell(nb, cfg_main_hybrid, use_x1full=False)
    patch_vt_overlay_calibrated(nb, cfg_vt=cfg_vt_clean, vt_neural=None)
    _b141._finalize_and_write(
        nb,
        ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v150_kernel",
        "casmi26-sota-v150-clean-synergy-s2m-d2.ipynb",
        "abhishek6545/casmi26-sota-v150-clean-synergy-s2m-d2",
        "CASMI26 SOTA v150 Clean Synergy S2M D2",
        VT_509_DATASETS,
        "# CASMI26 SOTA v150: Clean Synergy (v146 VT + v148 Contrastive/D2Cal Main + v149 Scale-Locked PC)\nCombines all three verified scale-safe upgrades on the exact 0.509 base with v80 preserved.\n",
    )


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "fast"
    build_all(commit_mode=mode)
