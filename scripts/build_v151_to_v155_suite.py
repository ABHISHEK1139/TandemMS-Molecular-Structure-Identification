"""Builder script for CASMI 2026 Locally-Validated Clean Suite (v151 - v155, Dec 03 UTC).

Every arm isolates ONE genuine research-validated improvement on top of the verified
`v136` / `v140` (`0.509`) baseline, stripping out the regressions identified in v146-v150
(`s2m_ct`, `UnifiedLogitBank(D2)` stage-1 displacement, `pc_runner` scale/dilution,
and `neural_ok.all()` silent dropout):

  - v151 (`abhishek6545/casmi26-sota-v151-vt-d2tancos-clean`):
      Isolated Clean VT Stage-2 Upgrade ONLY (`Main`, `PC`, `RR8` untouched).
      Stage-1 `fpnet.ModelBank` window logits (`d['s']`) remain 100% unchanged!
      Stage-2 `neural_rerank` (Top-40) drops weak `scorer-v2` (0.3568 NP250) and adds
      `0.15 * zs(D2_tan) + 0.15 * zs(D2_cos)` alongside `0.375 * zs(x1full)` (ZERO `s2m_ct`).
      Local CV (`eval_main_and_vt_clean.py`): TD348 +0.0129 (0.9631), TD_f0 +0.0293 (0.9595),
      NP250 +0.0259 (0.6760, R@1 0.5240).

  - v152 (`abhishek6545/casmi26-sota-v152-main-3way-d2-clean`):
      Isolated Clean Scale-Locked Main Neural Upgrade ONLY (`PC`, `RR8`, `VT` untouched).
      Preserves `0.5*z(v1) + 0.5*z(v80)` intact, fixes `neural_ok.all()` per-row masking bug,
      blends `0.70*z(v1+v80) + 0.15*z(x1full) + 0.075*z(D2_tan) + 0.075*z(D2_cos)` (ZERO `s2m_ct`),
      and restores exact per-molecule `(mu_kit, sd_kit)` variance on main + mirrored onto outsiders.
      Local CV: NP250 +0.0135 (0.6385), TD_f0 +0.0023 (0.9122), TD348 +0.0010 (0.9462).

  - v153 (`abhishek6545/casmi26-sota-v153-trainret-mp4-monotonic`):
      Isolated Post-VT Monotonic `TrainRet (mp>=4)` Spectral Retrieval ONLY.
      Indexes non-`enveda-180` spectra in `train.parquet` (0.01 Da sqrt cosine, cap=40 peaks,
      12 ppm + 0.003 Da window, `matched_peaks >= 4`), promotes >=0.97->Rank 1, >=0.90->Rank 2,
      >=0.85->Rank 4 strictly monotonically (never demoting any higher-ranked key14), and
      recovers out-of-list `normalized_smiles` cleanly with RDKit stereochem-free key14 dedup.
      Local CV (`eval_train_ret_refined.py`): dC1=+0.0275, dC2=-0.0003, weighted NET=+0.00412.

  - v154 (`abhishek6545/casmi26-sota-v154-rr8-lock1-alpha050`):
      Isolated Calibrated Same-Formula Isomer Reranker (`RR8`) ONLY (`V8 = 'BOTH'`).
      Fixes why public disabled RR8 (`alpha=1.0, lock1=False` lost -0.0094 on NP250): locks Rank 1
      (`frozen[smis[0]] = True`) and calibrates `RR8_ALPHA = 0.5`.
      Local CV (`eval_rr8_top5_isomers.py`): NP250 +0.0026 (0.6678 -> 0.6705), 0 Rank-1 damage.

  - v155 (`abhishek6545/casmi26-sota-v155-clean-synergy-v2`):
      Clean Non-Interfering Full Synergy (`v151` Clean VT + `v152` Clean Main + `v153` Monotonic
      TrainRet + `v154` Calibrated RR8) on exact `0.509` baseline.
"""
from __future__ import annotations

import ast
import base64
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_b141_spec = importlib.util.spec_from_file_location(
    "_b141", str(ROOT / "scripts" / "build_v141_to_v145_suite.py")
)
_b141 = importlib.util.module_from_spec(_b141_spec)
_b141_spec.loader.exec_module(_b141)

BASE_GOODPJW_509 = _b141.BASE_GOODPJW_509
VT_509_DATASETS = _b141.VT_509_DATASETS


# ---------------------------------------------------------------------------
# v151 helper: Clean Stage-2 VT D2 (tan + cos) rerank, Stage-1 d['s'] intact
# ---------------------------------------------------------------------------

def _patch_vt_runner_v151(vt_runner_txt: str, d2_w_tan: float = 0.15, d2_w_cos: float = 0.15) -> str:
    """Keep Stage-1 `fpnet.ModelBank` untouched; load DreamsFP D2 solely for Stage-2 Top-40 `neural_rerank`."""
    old_bank = "    bank = fpnet.ModelBank(models + [FOLD0], device=dev)"
    assert old_bank in vt_runner_txt, "vt_runner bank line missing"
    new_bank = (
        "    bank = fpnet.ModelBank(models + [FOLD0], device=dev)\n"
        "    _s2m_hits = sorted(glob.glob('/kaggle/input/**/spec2mol_runtime.py', recursive=True))\n"
        "    assert _s2m_hits, 'spec2mol_runtime.py missing under /kaggle/input'\n"
        "    _s2m_dir = os.path.dirname(_s2m_hits[0])\n"
        "    if _s2m_dir not in sys.path:\n"
        "        sys.path.insert(0, _s2m_dir)\n"
        "    import spec2mol_runtime as _s2m_rt\n"
        "    _d2_p = _s2m_rt.find_asset('dreamsfp_d2.pt')\n"
        "    assert _d2_p, 'dreamsfp_d2.pt missing under /kaggle/input'\n"
        "    _d2_m = _s2m_rt.load_dreams_fp_safe(_d2_p, device=dev)\n"
        "    _D2_Z = {}\n"
        "    from casmi.spectra import merge_spectra as _vt_merge\n"
        "    print(f'[vt-v151] Stage-1 fpnet untouched; D2 loaded on {dev} for Stage-2 tan={float("
        + repr(d2_w_tan) + ")},cos={float(" + repr(d2_w_cos) + ")}', flush=True)"
    )
    txt = vt_runner_txt.replace(old_bank, new_bank, 1)

    old_mol_call = "        try:\n            z = vc.molecule_logits(bank, spectra)"
    assert old_mol_call in txt, "vt_runner molecule_logits call missing"
    new_mol_call = (
        "        try:\n"
        "            z = vc.molecule_logits(bank, spectra)\n"
        "            if z is not None and _d2_m is not None:\n"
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
        "                if _is:\n"
        "                    _dt = _s2m_rt._autocast_dtype(dev)\n"
        "                    _amp = (dev == 'cuda' and _dt != torch.float32)\n"
        "                    with torch.inference_mode(), torch.autocast('cuda', dtype=_dt, enabled=_amp):\n"
        "                        _zs = _d2_m(*fpnet.collate(_is, dev))[0].float().mean(0)\n"
        "                        if _im:\n"
        "                            _zm = _d2_m(*fpnet.collate(_im, dev))[0].float().mean(0)\n"
        "                            _zavg = 0.5 * (_zs + _zm)\n"
        "                        else:\n"
        "                            _zavg = _zs\n"
        "                    _D2_Z[str(mid)] = _zavg.cpu().numpy().astype(np.float32)"
    )
    txt = txt.replace(old_mol_call, new_mol_call, 1)

    old_del = "    del bank\n    if dev == 'cuda':\n        torch.cuda.empty_cache()"
    assert old_del in txt, "vt_runner del bank block missing"
    new_del = (
        "    del bank, _d2_m\n"
        "    _d2_m = None\n"
        "    if dev == 'cuda':\n"
        "        torch.cuda.empty_cache()"
    )
    txt = txt.replace(old_del, new_del, 1)

    old_rerank = "                    vc.neural_rerank(d, scores, wts, NEURAL_K)"
    assert old_rerank in txt, "vt_runner neural_rerank call missing"
    new_rerank = (
        "                    _d2z = _D2_Z.get(m)\n"
        "                    if _d2z is not None:\n"
        "                        if '_D2_FP_CACHE' not in locals():\n"
        "                            _D2_FP_CACHE = {}\n"
        "                        _smis_k = d['smiles'][:NEURAL_K]\n"
        "                        _F10 = np.zeros((len(_smis_k), nbits), np.float32)\n"
        "                        _ok10 = np.zeros(len(_smis_k), bool)\n"
        "                        for _ii, _sm in enumerate(_smis_k):\n"
        "                            _cached = _D2_FP_CACHE.get(_sm)\n"
        "                            if _cached is None:\n"
        "                                _rfp = chem.raw_fingerprint(_sm)\n"
        "                                _cached = _rfp[bits].astype(np.float32) if _rfp is not None else False\n"
        "                                _D2_FP_CACHE[_sm] = _cached\n"
        "                            if _cached is not False:\n"
        "                                _F10[_ii] = _cached\n"
        "                                _ok10[_ii] = True\n"
        "                        _z64 = _d2z.astype(np.float64)\n"
        "                        _dot = _F10.astype(np.float64) @ _z64\n"
        "                        _fsum = _F10.sum(axis=1).astype(np.float64)\n"
        "                        _p = 1.0 / (1.0 + np.exp(-np.clip(_z64, -20.0, 20.0)))\n"
        "                        _fp_dot = _F10.astype(np.float64) @ _p\n"
        "                        _tan = _fp_dot / np.maximum(1e-9, _fsum + float((_p * _p).sum()) - _fp_dot)\n"
        "                        _cos = _dot / np.sqrt(np.maximum(1.0, _fsum))\n"
        "                        _tan[~_ok10] = np.nan\n"
        "                        _cos[~_ok10] = np.nan\n"
        f"                        scores.extend([_tan, _cos]); wts = wts + [{float(d2_w_tan)}, {float(d2_w_cos)}]\n"
        "                    vc.neural_rerank(d, scores, wts, NEURAL_K)"
    )
    txt = txt.replace(old_rerank, new_rerank, 1)

    ast.parse(txt)
    return txt


def patch_vt_v151(nb: dict, d2_w_tan: float = 0.15, d2_w_cos: float = 0.15) -> None:
    """Replace weak `scorer-v2` (0.125) in VT Stage-2 `NEURAL` with `D2_tan + D2_cos` (0.15+0.15) alongside `x1full` (0.375)."""
    idx = _b141._find_cell_idx(nb, "VT_RULE =")
    src = "".join(nb["cells"][idx]["source"])

    ns_c: dict = {}
    for line in src.splitlines():
        if line.startswith("VT_CFG ="):
            exec(line, ns_c)
            break
    vt_cfg = dict(ns_c["VT_CFG"])
    vt_cfg["DEVICE"] = "cuda"
    # Drop casmi26-scorer-v2-model (0.125); keep casmi-scorer-x1full (0.375)
    vt_cfg["NEURAL"] = [["casmi-scorer-x1full/**/final_model.pt", 0.375]]
    old_cfg_line = next(l for l in src.splitlines() if l.startswith("VT_CFG ="))
    src = src.replace(old_cfg_line, f"VT_CFG = {repr(vt_cfg)}", 1)

    ns_v: dict = {}
    exec(src.split("def _vt_overlay")[0], ns_v)
    old_runner = base64.b64decode(ns_v["_VT_FILES"]["vt_runner.py"]).decode("utf-8")
    new_runner = _patch_vt_runner_v151(old_runner, d2_w_tan=d2_w_tan, d2_w_cos=d2_w_cos)
    old_b64 = ns_v["_VT_FILES"]["vt_runner.py"]
    new_b64 = base64.b64encode(new_runner.encode("utf-8")).decode("ascii")
    assert old_b64 in src, "old vt_runner b64 not found"
    src = src.replace(old_b64, new_b64, 1)

    # Also add fast-commit assertion verifying D2 checkpoint + spec2mol_runtime exist cleanly
    fast_hook = "    else:\n        print('VT fast commit:"
    if fast_hook in src:
        fast_check = (
            "    else:\n"
            "        _d2_chk = _vt_find('dreamsfp_d2.pt')\n"
            "        _s2m_chk = _vt_find('spec2mol_runtime.py')\n"
            "        print(f'[vt-v151] fast commit D2 check OK: {os.path.basename(_d2_chk)}, {os.path.basename(_s2m_chk)}', flush=True)\n"
            "        print('VT fast commit:"
        )
        src = src.replace(fast_hook, fast_check, 1)

    ast.parse(src)
    nb["cells"][idx]["source"] = [l + "\n" for l in src.splitlines()]


# ---------------------------------------------------------------------------
# v152 helper: Clean Scale-Locked Main 3-way (v1+v80+x1full) + D2(tan+cos)
# ---------------------------------------------------------------------------

CLEAN_MAIN_RUNNER_PY = r'''"""Clean Scale-Locked Main Neural Upgrade (0.70*(v1+v80) + 0.15*x1full + 0.075*D2_tan + 0.075*D2_cos).

Fixes all three bugs of v147/v148:
  1. Drops weak `s2m_ct` (0.4092 NP250) completely.
  2. Fixes `neural_ok.all()` bug by masking `kit` per row via `neural_ok`.
  3. Uses exact `D2_tan` (sigmoid prob Tanimoto) & `D2_cos` (dot / sqrt(fsum)) verified in local CV,
     then restores original per-molecule `(mu_kit, sd_kit)` variance on main and mirrors onto outsiders.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch


def _z_stats(x: np.ndarray, mu: float | None = None, sd: float | None = None):
    arr = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(arr)
    if mu is None or sd is None:
        if int(fin.sum()) < 2:
            return np.zeros_like(arr), 0.0, 1.0
        vals = arr[fin]
        mu = float(vals.mean())
        sd = float(vals.std(ddof=0))
        if sd < 1e-8:
            return np.zeros_like(arr), mu, 1.0
    out = np.zeros_like(arr)
    if sd >= 1e-8:
        out[fin] = (arr[fin] - mu) / sd
    return out, float(mu), float(sd)


def _find_assets():
    rt_hits = sorted(Path('/kaggle/input').rglob('spec2mol_runtime.py'))
    assert rt_hits, 'spec2mol_runtime.py missing under /kaggle/input'
    sys.path.insert(0, str(rt_hits[0].parent))
    import spec2mol_runtime as rt

    v3_eng = rt.find_asset('casmi26-v3-models/**/casmi/engine.py') or rt.find_asset('casmi/engine.py')
    assert v3_eng, 'casmi/engine.py missing'
    v3_code = str(Path(v3_eng).parent.parent)
    pool_meta = rt.find_asset('pool_meta.parquet')
    assert pool_meta, 'pool_meta.parquet missing'
    bits_path = str(Path(pool_meta).parent / 'fp_bits.npy')
    d2_path = rt.find_asset('dreamsfp_d2.pt')
    assert d2_path, 'dreamsfp_d2.pt missing'
    v1_mod = rt.find_asset('casmi-spectrum-model-v1/**/model.py')
    x1_ckpt = rt.find_asset('casmi-scorer-x1full/**/final_model.pt')
    assert v1_mod and x1_ckpt, 'x1full or v1 model.py missing'
    return rt, v3_code, bits_path, d2_path, (str(Path(v1_mod).parent), str(Path(x1_ckpt).parent))


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == '--self-test':
        t0 = time.time()
        rt, v3_code, bits_path, d2_path, x1_bundle = _find_assets()
        sys.path.insert(0, v3_code)
        from casmi import chem, fpnet
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        d2 = rt.load_dreams_fp_safe(d2_path, device=dev)
        q_dummy = pd.DataFrame([dict(
            molecule_id='TEST',
            ms2_mzs=np.array([105.03, 121.05, 195.08], np.float64),
            ms2_normalized_intensities=np.array([0.5, 0.8, 1.0], np.float64),
            precursor_mz=250.15, adduct='[M+H]+', ionization_mode='positive', collision_energy_ev=20.0,
        )])
        sc, ok = rt.compute_extra_kit_scores(x1_bundle[0], x1_bundle[1], {'TEST': q_dummy}, ['TEST'], ['CCO'], device=dev)
        assert 'TEST' in sc and bool(ok.all()) and np.isfinite(sc['TEST']).all()
        items = [dict(mz=np.array([105.03, 121.05], np.float32), it=np.array([0.5, 1.0], np.float32),
                      prec=250.15, adduct_ix=chem.adduct_index('[M+H]+'), ce=20.0, ce_known=1.0, n_merged=1, mode=1.0)]
        lg, _ = d2(*fpnet.collate(items, dev))
        assert lg.shape == (1, 10226) and torch.isfinite(lg).all()
        print(f'[main-v152] self-test OK on {dev}: d2=True x1=True bits={Path(bits_path).name} ({time.time()-t0:.1f}s)', flush=True)
        return

    main_pq, out_pq, queries_pq, cfg_json = sys.argv[1:5]
    cfg = json.loads(cfg_json)
    w_kit = float(cfg.get('w_kit', 0.70))
    w_x1 = float(cfg.get('w_x1', 0.15))
    w_d2_tan = float(cfg.get('w_d2_tan', 0.075))
    w_d2_cos = float(cfg.get('w_d2_cos', 0.075))

    t0 = time.time()
    rt, v3_code, bits_path, d2_path, x1_bundle = _find_assets()
    sys.path.insert(0, v3_code)
    from casmi import chem, fpnet, spectra as spmod

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    main_df = pd.read_parquet(main_pq)
    has_out = bool(out_pq != '-' and Path(out_pq).is_file())
    out_df = pd.read_parquet(out_pq) if has_out else None
    if out_df is not None and out_df.empty:
        out_df = None
        has_out = False

    bits = np.load(bits_path)
    nbits = len(bits)
    all_smis = set(main_df['smiles'].astype(str).tolist())
    if has_out:
        all_smis.update(out_df['smiles'].astype(str).tolist())
    uniq_smis = sorted(all_smis)
    smi2uid = {s: i for i, s in enumerate(uniq_smis)}

    fp_mat = np.zeros((len(uniq_smis), nbits), dtype=np.float32)
    fp_ok = np.zeros(len(uniq_smis), dtype=bool)
    for i, s in enumerate(uniq_smis):
        fp = chem.raw_fingerprint(s)
        if fp is not None:
            fp_mat[i] = fp[bits].astype(np.float32)
            fp_ok[i] = True

    q_df = pd.read_parquet(queries_pq)
    q_df['molecule_id'] = q_df['molecule_id'].astype(str)
    q_groups = {str(m): g for m, g in q_df.groupby('molecule_id', sort=False)}
    active_mids = sorted(set(main_df.loc[main_df['processed'].astype(bool), 'molecule_id'].astype(str)))

    x1_by_mid, x1_ok = rt.compute_extra_kit_scores(x1_bundle[0], x1_bundle[1], q_groups, active_mids, uniq_smis, device=dev)

    d2_model = rt.load_dreams_fp_safe(d2_path, device=dev)
    dtype = rt._autocast_dtype(dev)
    use_amp = (dev == 'cuda' and dtype != torch.float32)
    items_s, map_s, items_m, map_m = [], [], [], []
    for mid in active_mids:
        sub = q_groups.get(mid)
        if sub is None or sub.empty:
            continue
        is_, im_ = rt.build_mol_items(sub, fpnet, chem, spmod, max_spec=16)
        items_s.extend(is_); map_s.extend([mid] * len(is_))
        items_m.extend(im_); map_m.extend([mid] * len(im_))

    def _run_d2(items):
        if not items:
            return np.zeros((0, nbits), np.float32)
        out = []
        with torch.inference_mode():
            for st in range(0, len(items), 64):
                inp = fpnet.collate(items[st:st + 64], dev)
                with torch.autocast('cuda', dtype=dtype, enabled=use_amp):
                    out.append(d2_model(*inp)[0].float().cpu().numpy())
        return np.concatenate(out, axis=0)

    fs = _run_d2(items_s)
    fm = _run_d2(items_m)
    by_s, by_m = {}, {}
    for m, v in zip(map_s, fs):
        by_s.setdefault(m, []).append(v)
    for m, v in zip(map_m, fm):
        by_m.setdefault(m, []).append(v)
    d2_logits = {}
    for m in active_mids:
        if m in by_s:
            vs = np.mean(by_s[m], axis=0)
            d2_logits[m] = (0.5 * (vs + np.mean(by_m[m], axis=0)) if m in by_m else vs).astype(np.float32)

    del d2_model
    if dev == 'cuda':
        torch.cuda.empty_cache()

    out_groups = {str(m): g.index.to_numpy() for m, g in out_df.groupby('molecule_id', sort=False)} if has_out else {}
    main_new = main_df['neural_score'].astype(np.float64).to_numpy().copy()
    out_new = out_df['neural_score'].astype(np.float64).to_numpy().copy() if has_out else None
    m_kit_ok_col = main_df['neural_ok'].astype(bool).to_numpy()
    o_kit_ok_col = out_df['neural_ok'].astype(bool).to_numpy() if has_out else None

    rescored = 0
    for mid, grp in main_df.groupby('molecule_id', sort=False):
        mid_s = str(mid)
        if not bool(grp['processed'].iloc[0]):
            continue
        m_idx = grp.index.to_numpy()
        o_idx = out_groups.get(mid_s)

        m_uids = np.array([smi2uid[s] for s in grp['smiles'].astype(str)], dtype=np.int64)
        m_F = fp_mat[m_uids]
        m_valid = fp_ok[m_uids]
        m_fsum = m_F.sum(axis=1).astype(np.float64)

        if o_idx is not None and len(o_idx) > 0:
            o_uids = np.array([smi2uid[s] for s in out_df.loc[o_idx, 'smiles'].astype(str)], dtype=np.int64)
            o_F = fp_mat[o_uids]
            o_valid = fp_ok[o_uids]
            o_fsum = o_F.sum(axis=1).astype(np.float64)
        else:
            o_uids = o_F = o_valid = o_fsum = None

        comb_m = np.zeros(len(m_idx), dtype=np.float64)
        comb_o = np.zeros(len(o_idx), dtype=np.float64) if o_idx is not None else None
        has_kit = False
        mu_k, sd_k = 0.0, 1.0

        m_k_ok = m_kit_ok_col[m_idx]
        if m_k_ok.any():
            raw_km = np.where(m_k_ok, main_new[m_idx], np.nan)
            zk, mu_k, sd_k = _z_stats(raw_km)
            comb_m += w_kit * zk
            has_kit = True
            if o_idx is not None and comb_o is not None:
                o_k_ok = o_kit_ok_col[o_idx]
                if o_k_ok.any():
                    raw_ko = np.where(o_k_ok, out_new[o_idx], np.nan)
                    zo, _, _ = _z_stats(raw_ko, mu_k, sd_k)
                    comb_o += w_kit * zo

        if w_x1 > 0 and mid_s in x1_by_mid:
            xv = x1_by_mid[mid_s]
            raw_xm = np.where(m_valid & x1_ok[m_uids], xv[m_uids], np.nan)
            zx, mux, sdx = _z_stats(raw_xm)
            comb_m += w_x1 * zx
            if o_uids is not None and comb_o is not None:
                raw_xo = np.where(o_valid & x1_ok[o_uids], xv[o_uids], np.nan)
                zxo, _, _ = _z_stats(raw_xo, mux, sdx)
                comb_o += w_x1 * zxo

        vec = d2_logits.get(mid_s)
        if vec is not None:
            z64 = vec.astype(np.float64)
            dot_m = (m_F @ z64).astype(np.float64)
            p = 1.0 / (1.0 + np.exp(-np.clip(z64, -20.0, 20.0)))
            p2 = float((p * p).sum())
            fp_m = (m_F @ p).astype(np.float64)

            if w_d2_tan > 0:
                rtm = np.where(m_valid, fp_m / np.maximum(1e-9, m_fsum + p2 - fp_m), np.nan)
                ztm, mut, sdt = _z_stats(rtm)
                comb_m += w_d2_tan * ztm
                if o_F is not None and comb_o is not None:
                    fp_o = (o_F @ p).astype(np.float64)
                    rto = np.where(o_valid, fp_o / np.maximum(1e-9, o_fsum + p2 - fp_o), np.nan)
                    zto, _, _ = _z_stats(rto, mut, sdt)
                    comb_o += w_d2_tan * zto

            if w_d2_cos > 0:
                rcm = np.where(m_valid, dot_m / np.sqrt(np.maximum(1.0, m_fsum)), np.nan)
                zcm, muc, sdc = _z_stats(rcm)
                comb_m += w_d2_cos * zcm
                if o_F is not None and comb_o is not None:
                    dot_o = (o_F @ z64).astype(np.float64)
                    rco = np.where(o_valid, dot_o / np.sqrt(np.maximum(1.0, o_fsum)), np.nan)
                    zco, _, _ = _z_stats(rco, muc, sdc)
                    comb_o += w_d2_cos * zco

        zf_m, mu_f, sd_f = _z_stats(comb_m)
        # Preserve original per-molecule `(mu_k, sd_k)` distribution of v1+v80 for downstream ranker!
        tgt_mu = mu_k if has_kit else 0.0
        tgt_sd = sd_k if (has_kit and sd_k >= 1e-6) else 1.0
        main_new[m_idx] = tgt_mu + tgt_sd * zf_m
        main_df.loc[m_idx, 'neural_ok'] = True
        if comb_o is not None and out_new is not None:
            zf_o, _, _ = _z_stats(comb_o, mu_f, sd_f)
            out_new[o_idx] = tgt_mu + tgt_sd * zf_o
            out_df.loc[o_idx, 'neural_ok'] = out_df.loc[o_idx, 'neural_ok'].astype(bool) | o_valid
        rescored += 1

    main_df['neural_score'] = main_new
    main_df.to_parquet(main_pq + '.tmp', index=False)
    os.replace(main_pq + '.tmp', main_pq)
    if has_out and out_df is not None and out_new is not None:
        out_df['neural_score'] = out_new
        out_df.to_parquet(out_pq + '.tmp', index=False)
        os.replace(out_pq + '.tmp', out_pq)
    print(f'[main-v152] clean rescored {rescored}/{len(active_mids)} mols (scale-locked) in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
'''


def patch_main_v152(nb: dict, cfg_main: dict | None = None) -> None:
    """Embed & call CLEAN_MAIN_RUNNER_PY cleanly inside Cell 9 without breaking outsiders or v1+v80 scale."""
    cfg_main = cfg_main or {"w_kit": 0.70, "w_x1": 0.15, "w_d2_tan": 0.075, "w_d2_cos": 0.075}
    idx = _b141._find_cell_idx(nb, "def _swap_to_ours(base_bundle):")
    src = "".join(nb["cells"][idx]["source"])
    cfg_lit = repr(cfg_main)
    runner_lit = repr(CLEAN_MAIN_RUNNER_PY)

    setup_once = (
        f"_CLEAN_MAIN_PY = {runner_lit}\n"
        "(ROOT / '_clean_main_runner.py').write_text(_CLEAN_MAIN_PY, encoding='utf-8')\n"
        f"_CLEAN_MAIN_CFG = {cfg_lit}\n"
    )
    fast_selftest = (
        "    run_stage([sys.executable, ROOT / '_clean_main_runner.py', '--self-test', json.dumps(_CLEAN_MAIN_CFG)],\n"
        "              ROOT / 'clean_main_selftest.log', 'Clean Main 3way+D2 self-test')\n"
    )
    main_call = (
        "    _out_pq = str(ROOT / 'outsider_neural_features.parquet') if (OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file()) else '-'\n"
        "    run_stage([sys.executable, ROOT / '_clean_main_runner.py', ROOT / 'neural_candidate_features.parquet', _out_pq,\n"
        "               ROOT / 'effective_query_spectra.parquet', json.dumps(_CLEAN_MAIN_CFG)],\n"
        "              ROOT / 'clean_main_neural.log', 'Clean Main 3way+D2 (scale-locked) scoring')\n"
    )

    pre_anchor = "if not PIPELINE_DONE and not IS_RERUN and COMMIT_MODE == 'fast':"
    assert pre_anchor in src, "PIPELINE_DONE fast-commit branch missing in Cell 9"
    src = src.replace(pre_anchor, setup_once + pre_anchor, 1)

    anchor_fast = "    print('Fast commit: unique dummy SMILES written cleanly; scoring rerun runs full pipeline.')"
    assert anchor_fast in src, "fast commit print missing in Cell 9"
    src = src.replace(anchor_fast, fast_selftest + anchor_fast, 1)

    consensus_anchor = "    CONSENSUS_OK, REPORT, MOVES = build_consensus()"
    assert consensus_anchor in src, "build_consensus() anchor missing in Cell 9"
    src = src.replace(consensus_anchor, main_call + consensus_anchor, 1)

    ast.parse(src)
    nb["cells"][idx]["source"] = [l + "\n" for l in src.splitlines()]


# ---------------------------------------------------------------------------
# v153 helper: Post-VT Monotonic TrainRet (mp>=4) Spectral Retrieval
# ---------------------------------------------------------------------------

def make_trainret_v153_cell(t1: float = 0.97, t2: float = 0.90, t4: float = 0.85, min_mp: int = 4,
                            ppm_lim: float = 12.0, excl_e180: bool = True) -> str:
    return f'''# ===== Post-VT Monotonic TrainRet Spectral Retrieval (mp >= {min_mp}, Never-Demote Rule) =====
# Indexes train.parquet spectra (0.01 Da sqrt cosine, cap=40, matched_peaks >= {min_mp}) across
# both positive & negative modes (excluding synthetic enveda-180={excl_e180}).
# Promotes >= {t1} -> Rank 1, >= {t2} -> Rank 2, >= {t4} -> Rank 4 monotonically without ever demoting.
def _run_trainret_v153(work=None, inp=None):
    import os, time
    from pathlib import Path
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')

    t0 = time.time()
    work = Path(work or globals().get('ROOT', '/kaggle/working'))
    sub_path = work / 'submission.csv'
    comp = globals().get('COMP')
    if comp is None:
        for p in sorted(Path(inp or '/kaggle/input').glob('*')):
            if (p / 'train.parquet').is_file() and (p / 'test.parquet').is_file():
                comp = p
                break
    else:
        comp = Path(comp)

    assert comp is not None and (comp / 'train.parquet').is_file(), 'train.parquet missing'
    assert (comp / 'test.parquet').is_file(), 'test.parquet missing'

    def _prep_spec(mz, it, cap=40):
        a_mz = np.asarray(mz, np.float32)
        a_it = np.asarray(it, np.float32)
        k = a_it > 0
        a_mz, a_it = a_mz[k], a_it[k]
        if len(a_mz) < 3:
            return None
        if len(a_mz) > cap:
            o = np.argpartition(-a_it, cap)[:cap]
            a_mz, a_it = a_mz[o], a_it[o]
        bins = np.rint(a_mz * 100.0).astype(np.int32)
        w = np.sqrt(a_it).astype(np.float32)
        nrm = float(np.linalg.norm(w))
        if nrm <= 0:
            return None
        w /= nrm
        o = np.argsort(bins)
        return bins[o], w[o]

    def _cos_mp(b1, w1, b2, w2):
        i = j = 0
        n1, n2 = len(b1), len(b2)
        s, mp = 0.0, 0
        while i < n1 and j < n2:
            if b1[i] == b2[j]:
                s += float(w1[i] * w2[j])
                mp += 1
                i += 1; j += 1
            elif b1[i] < b2[j]:
                i += 1
            else:
                j += 1
        return s, mp

    pf_tr = pq.ParquetFile(comp / 'train.parquet')
    tr_cols = pf_tr.schema_arrow.names
    smi_col = 'normalized_smiles' if 'normalized_smiles' in tr_cols else ('canonical_smiles' if 'canonical_smiles' in tr_cols else 'smiles')

    if not globals().get('PIPELINE_DONE'):
        # Fast-commit self-test: verify exact schema & metric-safe SMILES helper
        t_df = pq.read_table(comp / 'test.parquet', columns=['molecule_id', 'precursor_mz', 'ionization_mode', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas().head(5)
        for r in t_df.itertuples(index=False):
            sp = _prep_spec(r.ms2_mzs, r.ms2_normalized_intensities)
            if sp is not None:
                c, mp = _cos_mp(sp[0], sp[1], sp[0], sp[1])
                assert c > 0.999 and mp == len(sp[0])
        print(f'[trainret-v153] fast commit self-test passed (smi_col={{smi_col}}, rows={{pf_tr.metadata.num_rows}}).', flush=True)
        return

    if not sub_path.is_file():
        return

    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(50)
    ik_cache = {{}}

    def _key14(s):
        if s not in ik_cache:
            k = None
            try:
                m = Chem.MolFromSmiles(str(s))
                if m is not None:
                    Chem.RemoveStereochemistry(m)
                    try:
                        cm = taut.Canonicalize(m)
                    except Exception:
                        cm = m
                    ik = Chem.MolToInchiKey(cm)
                    if ik and len(ik) >= 14:
                        k = ik[:14]
            except Exception:
                k = None
            ik_cache[s] = k
        return ik_cache[s]

    q_df = pq.read_table(comp / 'test.parquet', columns=['molecule_id', 'precursor_mz', 'ionization_mode', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
    q_by_mol = {{}}
    all_q_precs = []
    for r in q_df.itertuples(index=False):
        sp = _prep_spec(r.ms2_mzs, r.ms2_normalized_intensities)
        if sp is None:
            continue
        p = float(r.precursor_mz)
        md = 1 if 'pos' in str(r.ionization_mode).lower() else -1
        q_by_mol.setdefault(str(r.molecule_id), []).append((p, md, sp[0], sp[1]))
        all_q_precs.append(p)

    if not all_q_precs:
        return
    q_precs = np.sort(np.asarray(all_q_precs, dtype=np.float64))
    max_tol = q_precs * ({ppm_lim}e-6) + 0.003 + 1e-4

    sc = pq.read_table(comp / 'train.parquet', columns=['ingest_lib', 'precursor_mz', 'ionization_mode', 'inchikey14'])
    precs = sc['precursor_mz'].to_numpy(zero_copy_only=False).astype(np.float64)
    libs = sc['ingest_lib'].to_pandas().astype(str).to_numpy()
    modes = sc['ionization_mode'].to_pandas().astype(str).str.lower().str.contains('pos').to_numpy()
    iks_tr = sc['inchikey14'].to_pandas().astype(str).to_numpy()

    idx = np.searchsorted(q_precs, precs)
    near = np.zeros(len(precs), dtype=bool)
    ok_r = idx < len(q_precs)
    near[ok_r] |= np.abs(q_precs[idx[ok_r]] - precs[ok_r]) <= max_tol[idx[ok_r]]
    ok_l = idx > 0
    near[ok_l] |= np.abs(q_precs[idx[ok_l] - 1] - precs[ok_l]) <= max_tol[idx[ok_l] - 1]
    if {excl_e180}:
        near &= (libs != 'enveda-180')
    match_rows = np.where(near)[0]

    ref_recs = []
    rg_off = pos_ptr = 0
    m_len = len(match_rows)
    for rg in range(pf_tr.num_row_groups):
        n_rg = pf_tr.metadata.row_group(rg).num_rows
        end_ptr = pos_ptr
        while end_ptr < m_len and match_rows[end_ptr] < rg_off + n_rg:
            end_ptr += 1
        if end_ptr > pos_ptr:
            local_idxs = match_rows[pos_ptr:end_ptr] - rg_off
            d = pf_tr.read_row_group(rg, columns=['ms2_mzs', 'ms2_normalized_intensities', smi_col]).take(local_idxs).to_pydict()
            for k, gi in enumerate(match_rows[pos_ptr:end_ptr]):
                sp = _prep_spec(d['ms2_mzs'][k], d['ms2_normalized_intensities'][k])
                rsmi = d[smi_col][k]
                if sp is not None and rsmi:
                    ref_recs.append((precs[gi], 1 if modes[gi] else -1, iks_tr[gi], str(rsmi), sp[0], sp[1]))
            pos_ptr = end_ptr
        rg_off += n_rg

    if not ref_recs:
        return
    ref_recs.sort(key=lambda x: x[0])
    r_prec = np.asarray([x[0] for x in ref_recs], dtype=np.float64)

    mids, rows = [], []
    with open(sub_path, 'r', encoding='utf-8') as fh:
        fh.readline()
        for line in fh:
            line = line.rstrip('\\n')
            if line:
                mid, smi = line.split(',', 1)
                mids.append(mid)
                rows.append([s for s in smi.split(';') if s])

    promo_r1 = promo_r2 = promo_r4 = new_ins = 0
    new_rows = []
    for mid, rlist in zip(mids, rows):
        best = (0.0, None, None)
        for p, md, qb, qw in q_by_mol.get(str(mid), []):
            tol = p * ({ppm_lim}e-6) + 0.003
            lo = int(np.searchsorted(r_prec, p - tol, 'left'))
            hi = int(np.searchsorted(r_prec, p + tol, 'right'))
            for r_i in range(lo, hi):
                rp, rmd, rik, rsmi, rb, rw = ref_recs[r_i]
                if rmd != md:
                    continue
                c, mp = _cos_mp(qb, qw, rb, rw)
                if mp >= {min_mp} and c > best[0]:
                    best = (c, rik, rsmi)

        c, rik, rsmi = best
        if rsmi is None or c < {t4}:
            new_rows.append(rlist[:25])
            continue
        k_hit = _key14(rsmi) or rik
        if not k_hit:
            new_rows.append(rlist[:25])
            continue
        if c >= {t1}:
            target_pos = 0
        elif c >= {t2}:
            target_pos = 1
        else:
            target_pos = 3

        cur_keys = [_key14(s) for s in rlist]
        if k_hit in cur_keys:
            old_i = cur_keys.index(k_hit)
            if old_i <= target_pos:
                new_rows.append(rlist[:25])
                continue
            cand_smi = rlist[old_i]
            out = [s for idx_s, s in enumerate(rlist) if idx_s != old_i]
        else:
            if _key14(rsmi) is None:
                new_rows.append(rlist[:25])
                continue
            cand_smi = rsmi
            out = list(rlist)
            new_ins += 1

        out.insert(min(target_pos, len(out)), cand_smi)
        # Ensure strict unique SMILES & cap at 25
        seen_s, dedup = set(), []
        for s in out:
            if s not in seen_s:
                seen_s.add(s)
                dedup.append(s)
            if len(dedup) >= 25:
                break
        new_rows.append(dedup)
        if target_pos == 0:
            promo_r1 += 1
        elif target_pos == 1:
            promo_r2 += 1
        else:
            promo_r4 += 1

    changed_total = promo_r1 + promo_r2 + promo_r4
    print(f'[trainret-v153] refs={{len(ref_recs)}} | promos={{changed_total}} (r1={{promo_r1}}, r2={{promo_r2}}, r4={{promo_r4}}, ins={{new_ins}}) in {{time.time()-t0:.1f}}s', flush=True)
    if changed_total > 0:
        tmp = str(sub_path) + '.tr153_tmp'
        with open(tmp, 'w', encoding='utf-8', newline='') as fh:
            fh.write('molecule_id,smiles\\n')
            for mid, r in zip(mids, new_rows):
                fh.write(str(mid) + ',' + ';'.join(r) + '\\n')
        os.replace(tmp, str(sub_path))


try:
    _run_trainret_v153()
except Exception:
    import traceback
    traceback.print_exc()
    print('[trainret-v153] error occurred; submission preserved.', flush=True)
'''


# ---------------------------------------------------------------------------
# v154 helper: Calibrated Same-Formula Isomer RR8 (lock1=True, alpha=0.50)
# ---------------------------------------------------------------------------

def patch_rr8_v154(nb: dict, alpha: float = 0.50) -> None:
    """Enable Cell 15 RR8 (`V8 = 'BOTH'`), calibrate `RR8_ALPHA = 0.50`, and enforce Rank-1 Lock (`frozen[smis[0]] = True`)."""
    c2_idx = _b141._find_cell_idx(nb, "V8 = 'MASS'")
    s2 = "".join(nb["cells"][c2_idx]["source"])
    assert "RR8_ALPHA = 1.0" in s2
    s2 = s2.replace("V8 = 'MASS'", "V8 = 'BOTH'", 1).replace("RR8_ALPHA = 1.0", f"RR8_ALPHA = {float(alpha)}", 1)
    ast.parse(s2)
    nb["cells"][c2_idx]["source"] = [l + "\n" for l in s2.splitlines()]

    c15_idx = _b141._find_cell_idx(nb, "_RR8_OVERLAY =")
    s15 = "".join(nb["cells"][c15_idx]["source"])
    ov_line = next(l for l in s15.splitlines() if l.startswith("_RR8_OVERLAY = "))
    ov_str = ast.literal_eval(ov_line[len("_RR8_OVERLAY = "):])
    old_frz = "                frozen = {s: (facts(s)[1] in train_keys) for s in group}"
    assert old_frz in ov_str, "frozen line missing inside _RR8_OVERLAY"
    import hashlib as _hl
    old_ov_sha = _hl.sha256(ov_str.encode()).hexdigest()
    new_frz = "                frozen = {s: ((s == smis[0]) or (facts(s)[1] in train_keys)) for s in group}"
    new_ov_str = ov_str.replace(old_frz, new_frz, 1)
    new_ov_sha = _hl.sha256(new_ov_str.encode()).hexdigest()
    assert old_ov_sha in s15, f"Expected _RR8_OVERLAY sha {old_ov_sha} missing in Cell 15"
    s15 = s15.replace(ov_line, f"_RR8_OVERLAY = {repr(new_ov_str)}", 1).replace(old_ov_sha, new_ov_sha, 1)
    ast.parse(s15)
    nb["cells"][c15_idx]["source"] = [l + "\n" for l in s15.splitlines()]


def _finalize_and_write(
    nb: dict,
    target_dir: Path,
    nb_filename: str,
    slug: str,
    title: str,
    datasets: list[str],
    header_md: str,
):
    # Trim decorative non-header markdown cells (>300 chars) if needed to keep synergy well under Kaggle 1MiB cap
    for i, c in enumerate(nb["cells"]):
        if i > 0 and c.get("cell_type") == "markdown":
            txt = "".join(c.get("source", []))
            if len(txt) > 300:
                first_line = txt.splitlines()[0] if txt.splitlines() else ""
                c["source"] = [first_line + "\n"]
    _b141._finalize_and_write(
        nb=nb,
        target_dir=target_dir,
        nb_filename=nb_filename,
        slug=slug,
        title=title,
        datasets=datasets,
        header_md=header_md,
    )


def build_all(commit_mode: str = "fast"):
    # v151: Isolated Clean VT Top-40 neural_rerank D2(tan+cos) + x1full (ZERO s2m_ct, ZERO Stage-1 D2)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    _b141.patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    patch_vt_v151(nb, d2_w_tan=0.15, d2_w_cos=0.15)
    _finalize_and_write(
        nb,
        ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v151_kernel",
        "casmi26-sota-v151-vt-d2tancos-clean.ipynb",
        "abhishek6545/casmi26-sota-v151-vt-d2tancos-clean",
        "CASMI26 SOTA v151 VT D2TanCos Clean",
        VT_509_DATASETS,
        "# CASMI26 SOTA v151: Isolated Clean VT Stage-2 D2 (tan+cos) Upgrade\nKeeps Stage-1 fpnet window untouched; swaps weak scorer-v2 for D2_tan+D2_cos (0.15+0.15) alongside x1full (0.375).\n",
    )

    # v152: Isolated Clean Scale-Locked Main 3way+D2(tan+cos) (ZERO s2m_ct, per-row neural_ok)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    _b141.patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    patch_main_v152(nb, {"w_kit": 0.70, "w_x1": 0.15, "w_d2_tan": 0.075, "w_d2_cos": 0.075})
    _finalize_and_write(
        nb,
        ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v152_kernel",
        "casmi26-sota-v152-main-3way-d2-clean.ipynb",
        "abhishek6545/casmi26-sota-v152-main-3way-d2-clean",
        "CASMI26 SOTA v152 Main 3way D2 Clean",
        VT_509_DATASETS,
        "# CASMI26 SOTA v152: Isolated Clean Main 3way (v1+v80+x1) + D2 (tan+cos)\nScale-locked per-molecule Main + Outsider upgrade, per-row neural_ok fix, zero s2m_ct.\n",
    )

    # v153: Isolated Post-VT Monotonic TrainRet (mp>=4)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    _b141.patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    nb["cells"].append(_b141._to_code_cell(make_trainret_v153_cell(t1=0.97, t2=0.90, t4=0.85, min_mp=4, ppm_lim=12.0, excl_e180=True)))
    _finalize_and_write(
        nb,
        ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v153_kernel",
        "casmi26-sota-v153-trainret-mp4-monotonic.ipynb",
        "abhishek6545/casmi26-sota-v153-trainret-mp4-monotonic",
        "CASMI26 SOTA v153 TrainRet mp4 Monotonic",
        VT_509_DATASETS,
        "# CASMI26 SOTA v153: Isolated Post-VT Monotonic TrainRet (mp >= 4)\nIndexes non-e180 train.parquet spectra (0.01 Da cosine, mp>=4) with strict never-demote promotions (0.97->1, 0.90->2, 0.85->4).\n",
    )

    # v154: Isolated Calibrated Same-Formula Isomer RR8 (lock1=True, alpha=0.50)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    _b141.patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    patch_rr8_v154(nb, alpha=0.50)
    _finalize_and_write(
        nb,
        ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v154_kernel",
        "casmi26-sota-v154-rr8-lock1-alpha050.ipynb",
        "abhishek6545/casmi26-sota-v154-rr8-lock1-alpha050",
        "CASMI26 SOTA v154 RR8 Lock1 Alpha050",
        VT_509_DATASETS,
        "# CASMI26 SOTA v154: Isolated Calibrated RR8 Isomer Reranker (lock1=True, alpha=0.50)\nEnables V8='BOTH' with strict Rank-1 lock and calibrated alpha=0.50 for same-formula ranks 2..25 isomers.\n",
    )

    # v155: Clean Non-Interfering Synergy (v151 + v152 + v153 + v154)
    nb = json.loads(BASE_GOODPJW_509.read_text(encoding="utf-8"))
    _b141.patch_custom_and_commit(nb, custom_dict=None, commit_mode=commit_mode)
    patch_main_v152(nb, {"w_kit": 0.70, "w_x1": 0.15, "w_d2_tan": 0.075, "w_d2_cos": 0.075})
    patch_rr8_v154(nb, alpha=0.50)
    patch_vt_v151(nb, d2_w_tan=0.15, d2_w_cos=0.15)
    nb["cells"].append(_b141._to_code_cell(make_trainret_v153_cell(t1=0.97, t2=0.90, t4=0.85, min_mp=4, ppm_lim=12.0, excl_e180=True)))
    _finalize_and_write(
        nb,
        ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v155_kernel",
        "casmi26-sota-v155-clean-synergy-v2.ipynb",
        "abhishek6545/casmi26-sota-v155-clean-synergy-v2",
        "CASMI26 SOTA v155 Clean Synergy V2",
        VT_509_DATASETS,
        "# CASMI26 SOTA v155: Clean Synergy V2 (VT D2 + Main 3way+D2 + RR8 lock1 a0.50 + TrainRet mp>=4)\nCombines all 4 locally-proven orthogonal improvements with zero s2m_ct and zero Stage-1 interference.\n",
    )


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "fast"
    build_all(commit_mode=mode)
    print("Built v151 - v155 suite cleanly!")
