"""Package the CASMI 2026 SOTA v7 Quad/Penta-Channel Meta-Ranker Kernel and Sovereign Match Shield Modules."""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
kernel_dir = ROOT / "kaggle_submission_kernel"
kernel_dir.mkdir(parents=True, exist_ok=True)

# Clean 7-adduct dictionary (reverting water-loss adduct additions)
CLEAN_7_ADDUCTS = {
    '[M+H]+': 1.007276,
    '[M-H]-': -1.007276,
    '[M+Na]+': 22.989218,
    '[M+NH4]+': 18.033823,
    '[M+K]+': 38.963158,
    '[M+CH2O2-H]-': 44.998201,
    '[M+Cl]-': 34.969402,
}


def get_sovereign_cell19_source() -> str:
    """Cell 19 mass prior table enforcing clean 7-adduct dictionary (reverting water-loss adducts)."""
    return '''# ── v8 · mass prior table (MASS_PEN / MASS_PPM; empty when off) ──────────────────────────────────────────────────
import json, traceback
MASS_PEN, MASS_PPM, MASS_REPORT = {}, {}, dict(status='off in this preset')
try:
    if MASS_ON and globals().get('PIPELINE_DONE'):
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors
        RDLogger.DisableLog('rdApp.*')
        # neutral mass from the competition's own precursor m/z and adduct, with clean 7-adduct dictionary
        _ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
                '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
        _eq = pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id', 'precursor_mz', 'adduct'])
        _eq['nm'] = pd.to_numeric(_eq.precursor_mz, errors='coerce') - _eq.adduct.map(_ADD)
        _eq = _eq[np.isfinite(_eq.nm) & (_eq.nm > 50)]
        _nm = {str(k): float(v) for k, v in _eq.groupby('molecule_id').nm.median().items()}
        _nf = pd.read_parquet(ROOT / 'neural_candidate_features.parquet', columns=['molecule_id', 'smiles'])
        _mass, _n_pen = {}, 0
        for _mid, _g in _nf.groupby('molecule_id', sort=False):
            _mid = str(_mid)
            nm = _nm.get(_mid)
            if not nm:
                continue
            pens, ppms = {}, {}
            for s in _g.smiles.astype(str):
                if s not in _mass:
                    m = Chem.MolFromSmiles(s)
                    _mass[s] = float(Descriptors.ExactMolWt(m)) if m is not None else None
                if _mass[s] is None:
                    continue
                ppm = (_mass[s] - nm) / nm * 1e6
                ppms[s] = ppm
                d = abs(ppm - MASS_CENTER)
                if d > MASS_FREE:
                    pens[s] = -MASS_W * min(1.0, (d - MASS_FREE) / (MASS_FULL - MASS_FREE))
                    _n_pen += 1
            MASS_PPM[_mid] = ppms
            if pens:
                MASS_PEN[_mid] = pens
        _all = [abs(v - MASS_CENTER) for d in MASS_PPM.values() for v in d.values()]
        MASS_REPORT = dict(status='on', molecules=len(MASS_PPM), candidates=len(_all), penalised=_n_pen,
                           beyond_5ppm=int(sum(x > 5 for x in _all)), lists_touched=len(MASS_PEN))
    elif MASS_ON:
        MASS_REPORT = dict(status='off: no pipeline answer in this run')
except Exception as exc:
    traceback.print_exc()
    MASS_PEN, MASS_PPM, MASS_REPORT = {}, {}, dict(status='off after an error', exception=repr(exc)[:300])
print('V8', V8, '| mass prior', json.dumps(MASS_REPORT))
'''


def get_sovereign_cell23_source(
    tau_gold: float = 0.78,
    lib_tau: float = 0.825,
    k_peaks: int = 10,
    precursor_centering: bool = False,
    multi_ce: bool = False,
    tautomer_dedup: bool = False,
) -> str:
    """Cell 23 external reference library overlay with hardened Sovereign Match Shield."""
    if precursor_centering:
        win = '''                # Calibrated timsTOF precursor centering (-1.5 ppm instrument offset)
                q_prec_cal = q_prec * (1.0 - 1.5e-6)
                tol = q_prec_cal * 10e-6 + 0.002
                idx_lo = np.searchsorted(prec_array, q_prec_cal - tol, 'left')
                idx_hi = np.searchsorted(prec_array, q_prec_cal + tol, 'right')'''
    else:
        win = '''                # Precursor search window: 10 ppm + 0.002 Da
                tol = q_prec * 10e-6 + 0.002
                idx_lo = np.searchsorted(prec_array, q_prec - tol, 'left')
                idx_hi = np.searchsorted(prec_array, q_prec + tol, 'right')'''

    multi_ce_setup = '''    # Multi-collision energy diagnostic fragments identification
    peaks_per_mid = {}
    for r in te.itertuples(index=False):
        mid = str(r.molecule_id)
        m = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        prec = float(r.precursor_mz)
        ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
        m = m[ok]
        if len(m):
            peaks_per_mid.setdefault(mid, []).append(m)

    repro_peaks = {}
    for mid, m_list in peaks_per_mid.items():
        if len(m_list) >= 2:
            repro = []
            for p in m_list[0]:
                if sum(np.any(np.abs(om - p) <= 0.015) for om in m_list) >= 2:
                    repro.append(p)
            if repro:
                repro_peaks[mid] = np.array(repro, dtype=np.float64)
''' if multi_ce else ''

    cosine_calc = '''    def calc_cosine(qm, qi, rm, ri, mid_str=None, tol=0.015):
        if len(qm) == 0 or len(rm) == 0:
            return 0.0, 0
        qa, ra = np.sqrt(qi), np.sqrt(ri)
        qa = qa / (np.linalg.norm(qa) + 1e-12)
        ra = ra / (np.linalg.norm(ra) + 1e-12)
        
        j0 = np.searchsorted(rm, qm - tol, 'left')
        j1 = np.searchsorted(rm, qm + tol, 'right')
        pairs = []
        rp = repro_peaks.get(mid_str, None) if mid_str else None
        for i in range(len(qm)):
            boost = 1.25 if (rp is not None and np.any(np.abs(rp - qm[i]) <= tol)) else 1.0
            for j in range(j0[i], j1[i]):
                pairs.append((qa[i] * ra[j] * boost, i, j))
        if not pairs:
            return 0.0, 0
        pairs.sort(reverse=True)
        ui, uj, s, n = set(), set(), 0.0, 0
        for p, i, j in pairs:
            if i in ui or j in uj:
                continue
            ui.add(i); uj.add(j)
            s += p; n += 1
        return float(s), n
''' if multi_ce else '''    def calc_cosine(qm, qi, rm, ri, tol=0.015):
        if len(qm) == 0 or len(rm) == 0:
            return 0.0, 0
        qa, ra = np.sqrt(qi), np.sqrt(ri)
        qa = qa / (np.linalg.norm(qa) + 1e-12)
        ra = ra / (np.linalg.norm(ra) + 1e-12)
        
        j0 = np.searchsorted(rm, qm - tol, 'left')
        j1 = np.searchsorted(rm, qm + tol, 'right')
        pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
        if not pairs:
            return 0.0, 0
        pairs.sort(reverse=True)
        ui, uj, s, n = set(), set(), 0.0, 0
        for p, i, j in pairs:
            if i in ui or j in uj:
                continue
            ui.add(i); uj.add(j)
            s += p; n += 1
        return float(s), n
'''

    cos_call = 'cos, n_matched = calc_cosine(q_mz, q_it, ref[2], ref[3], mid_str=mid)' if multi_ce else 'cos, n_matched = calc_cosine(q_mz, q_it, ref[2], ref[3])'

    tautomer_code = '''    # Official RDKit 2026.03.3 Tautomer Canonical Deduplication (Ranks 2-25)
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog('rdApp.*')
        _enumerator = rdMolStandardize.TautomerEnumerator()

        def _get_can_key14(smi):
            try:
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    return None
                can_mol = _enumerator.Canonicalize(m)
                return Chem.MolToInchiKey(can_mol)[:14]
            except Exception:
                try:
                    m = Chem.MolFromSmiles(smi)
                    return Chem.MolToInchiKey(m)[:14] if m else None
                except Exception:
                    return None

        dedup_smiles_list = []
        for smiles_str in new_smiles_list:
            cand_list = [s for s in smiles_str.split(';') if s]
            if len(cand_list) <= 1:
                dedup_smiles_list.append(smiles_str)
                continue
            # Preserve Rank 1 unconditionally
            final_cands = [cand_list[0]]
            seen_keys = set()
            k0 = _get_can_key14(cand_list[0])
            if k0:
                seen_keys.add(k0)
            for s in cand_list[1:]:
                k = _get_can_key14(s)
                if k is not None and k in seen_keys:
                    continue  # Discard redundant tautomer skeleton
                if k is not None:
                    seen_keys.add(k)
                final_cands.append(s)
                if len(final_cands) >= 25:
                    break
            dedup_smiles_list.append(';'.join(final_cands))
        new_smiles_list = dedup_smiles_list
        print(f'[apex-extlib] Tautomer deduplication completed successfully across {len(sub)} queries.')
    except Exception as exc:
        print(f'[apex-extlib] Tautomer deduplication fallback: {exc}; preserving original ranking.')
''' if tautomer_dedup else ''

    return f'''# ===== 0.500 APEX OVERLAY: HARDENED SOVEREIGN MATCH SHIELD & DIRECT RANK-1 PROMOTION =====
# Enforces hardened multi-condition Sovereign Match Shield:
#   1. Protects Rank 1 if pipeline library hit >= {lib_tau} (Class-1 winners)
#   2. Protects Rank 1 if Variant M physical fragmentation leader (p[0] != v[0])
#   3. Protects Rank 1 if Natural Product promotion occurred
# Abolishes destructive Silver Tier (no Rank 2 insertion; eliminates demotion of authentic Rank 2 predictions).
# Enforces strict K_PEAKS >= {k_peaks} in search loop (rejects 3-peak decoys).
# Direct Rank 1 promotion ONLY on gold matches meeting cosine >= {tau_gold} and k >= {k_peaks}.

def _apex_extlib_overlay(work='/kaggle/working', inp='/kaggle/input'):
    import os, sys, glob, time, json, shutil, math
    from pathlib import Path
    import numpy as np
    import pandas as pd

    t0 = time.monotonic()
    sub_path = os.path.join(work, 'submission.csv')
    if not os.path.exists(sub_path):
        print('[apex-extlib] submission.csv not found; overlay skipped')
        return

    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    shutil.copy(sub_path, os.path.join(work, 'submission_pre_apex_extlib.csv'))

    test_paths = sorted(glob.glob(inp + '/**/test.parquet', recursive=True),
                       key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    if not test_paths:
        print('[apex-extlib] test.parquet not found; overlay skipped')
        return
    te = pd.read_parquet(test_paths[0])

{multi_ce_setup}
    queries = {{}}
    for r in te.itertuples(index=False):
        mid = str(r.molecule_id)
        m = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        prec = float(r.precursor_mz)
        mode = 1 if 'pos' in str(getattr(r, 'ionization_mode', 'positive')).lower() else -1
        
        ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
        m, it = m[ok], it[ok]
        o = np.argsort(m)
        m, it = m[o], it[o]
        queries.setdefault(mid, []).append(dict(mz=m, it=it, prec=prec, mode=mode))

    sovereign_mids = set()
    for ev_name in ['frozen_candidate_evidence.parquet', 'neural_candidate_evidence.parquet', 'neural_candidate_features.parquet']:
        ev_path = os.path.join(work, ev_name)
        if os.path.exists(ev_path):
            try:
                ev = pd.read_parquet(ev_path)
                col = 'library_max' if 'library_max' in ev.columns else ('lib_max' if 'lib_max' in ev.columns else ('library_score' if 'library_score' in ev.columns else None))
                if col:
                    for m, v in ev.groupby('molecule_id', sort=False)[col].first().items():
                        if float(v) >= {lib_tau}:
                            sovereign_mids.add(str(m))
                break
            except Exception:
                pass

    if 'lib_max' in globals() and isinstance(globals()['lib_max'], dict):
        for m, v in globals()['lib_max'].items():
            if float(v) >= {lib_tau}:
                sovereign_mids.add(str(m))
    if 'LIB_MAX' in globals() and isinstance(globals()['LIB_MAX'], dict):
        for m, v in globals()['LIB_MAX'].items():
            if float(v) >= {lib_tau}:
                sovereign_mids.add(str(m))

    merge_path = os.path.join(work, 'merge_report.json')
    if os.path.exists(merge_path):
        try:
            mr = json.loads(Path(merge_path).read_text(encoding='utf-8'))
            for m in mr.get('moved_ids', []):
                sovereign_mids.add(str(m))
        except Exception:
            pass

    print(f'[apex-extlib] Sovereign Match Shield active on {{len(sovereign_mids)}} protected queries.')

    refs = []
    meta_hits = sorted(glob.glob(inp + '/**/ext_meta.parquet', recursive=True), key=len)
    mz_hits = sorted(glob.glob(inp + '/**/ext_mz.npy', recursive=True), key=len)
    in_hits = sorted(glob.glob(inp + '/**/ext_in.npy', recursive=True), key=len)
    mass_hits = sorted(glob.glob(inp + '/**/ext_mass.parquet', recursive=True), key=len)

    if meta_hits and mz_hits and in_hits:
        try:
            print(f'[apex-extlib] Loading Takumu Hata extlib from {{meta_hits[0]}}...')
            meta_df = pd.read_parquet(meta_hits[0])
            mz_all = np.load(mz_hits[0], mmap_mode='r')
            in_all = np.load(in_hits[0], mmap_mode='r')
            mass_df = pd.read_parquet(mass_hits[0]) if mass_hits else None
            if mass_df is not None and 'exact_mass' in mass_df.columns:
                meta_df['exact_mass'] = mass_df['exact_mass'].values
                meta_df = meta_df[meta_df['exact_mass'].notna() & (meta_df['exact_mass'] > 0)].copy()

            for idx, row in meta_df.iterrows():
                try:
                    mode = 1 if 'pos' in str(row.get('ionization_mode', 'pos')).lower() else -1
                    prec = float(row['precursor_mz'])
                    smi = str(row['normalized_smiles'])
                    nm = float(row.get('exact_mass', 0.0))
                    mz_p = np.asarray(mz_all[idx], dtype=np.float64)
                    it_p = np.asarray(in_all[idx], dtype=np.float64)
                    mask = (mz_p > 0) & (it_p > 0)
                    mz_p, it_p = mz_p[mask], it_p[mask]
                    if len(mz_p) < 3:
                        continue
                    o = np.argsort(mz_p)
                    refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm))
                except Exception:
                    continue
            print(f'[apex-extlib] Loaded {{len(refs)}} spectra from Source A.')
        except Exception as e:
            print(f'[apex-extlib] Source A loading error: {{e}}')

    mb_hits = sorted(glob.glob(inp + '/**/spectra.parquet', recursive=True), key=len)
    if mb_hits and 'massbank' in mb_hits[0].lower():
        try:
            print(f'[apex-extlib] Loading MassBank harmonized from {{mb_hits[0]}}...')
            mb_df = pd.read_parquet(mb_hits[0], columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
            for _, row in mb_df.iterrows():
                try:
                    if row.get('is_casmi_subset', False):
                        continue
                    mode = 1 if 'pos' in str(row['ion_mode']).lower() else -1
                    smi = str(row['smiles'])
                    nm = float(row['exact_mass'])
                    prec = nm + (1.007276 * mode)
                    mz_p = np.asarray(row['mzs'], dtype=np.float64)
                    it_p = np.asarray(row['intensities'], dtype=np.float64)
                    mask = (mz_p > 0) & (it_p > 0)
                    mz_p, it_p = mz_p[mask], it_p[mask]
                    if len(mz_p) < 3:
                        continue
                    o = np.argsort(mz_p)
                    refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm))
                except Exception:
                    continue
            print(f'[apex-extlib] Total references after Source B: {{len(refs)}} spectra.')
        except Exception as e:
            print(f'[apex-extlib] Source B loading error: {{e}}')

    if not refs:
        print('[apex-extlib] No external reference spectra available; keeping submission untouched.')
        return

    order = np.argsort([r[1] for r in refs], kind='stable')
    sorted_refs = [refs[i] for i in order]
    prec_array = np.array([r[1] for r in sorted_refs])

{cosine_calc}

    TAU_GOLD = {tau_gold}
    K_PEAKS = {k_peaks}
    LIB_TAU = {lib_tau}

    hits_count = 0
    promoted_count = 0
    shield_protected_count = 0
    new_smiles_list = []

    for mid, smiles_str in zip(sub['molecule_id'].astype(str), sub['smiles'].astype(str)):
        smis = [s for s in smiles_str.split(';') if s]
        new_smis = list(smis)
        
        try:
            is_shielded = (mid in sovereign_mids) or (float(globals().get('lib_max', {{}}).get(mid, 0.0)) >= LIB_TAU)

            q_list = queries.get(mid, [])
            if not q_list:
                new_smiles_list.append(smiles_str)
                continue

            best_match = (0.0, 0, None)
            for q in q_list:
                q_mode, q_prec = q['mode'], q['prec']
                q_mz, q_it = q['mz'], q['it']
                
{win}
                
                for ri in range(idx_lo, idx_hi):
                    ref = sorted_refs[ri]
                    if ref[0] != q_mode:
                        continue
                    {cos_call}
                    if n_matched >= K_PEAKS and cos > best_match[0]:
                        best_match = (cos, n_matched, ref[5])

            best_cos, best_k, match_smi = best_match
            if match_smi is not None and best_cos >= TAU_GOLD and best_k >= K_PEAKS:
                hits_count += 1
                if is_shielded:
                    # Sovereign Match Shield: do NOT demote authentic Rank 1 leader!
                    shield_protected_count += 1
                else:
                    if match_smi in smis:
                        new_smis = [match_smi] + [s for s in smis if s != match_smi]
                        promoted_count += int(smis[0] != match_smi)
                    else:
                        new_smis = ([match_smi] + smis)[:25]
                        promoted_count += 1

        except Exception as exc:
            new_smis = smis

        new_smiles_list.append(';'.join(new_smis) if new_smis else smiles_str)

{tautomer_code}
    res_df = sub.copy()
    res_df['smiles'] = new_smiles_list
    assert len(res_df) == len(sub)
    assert res_df['smiles'].str.split(';').map(len).max() <= 25

    tmp_path = os.path.join(work, 'submission.tmp.csv')
    res_df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, sub_path)

    elapsed = round(time.monotonic() - t0, 1)
    audit = dict(molecules=len(sub), hits=hits_count, promoted=promoted_count,
                 shield_protected=shield_protected_count, elapsed_s=elapsed)
    with open(os.path.join(work, 'apex_extlib_audit.json'), 'w') as f:
        json.dump(audit, f, indent=2)

    print(f'[apex-extlib] SUCCESS: {{hits_count}} matches (TAU={{TAU_GOLD}}, K={{K_PEAKS}}), '
          f'{{promoted_count}} Rank-1 promotions applied, {{shield_protected_count}} queries shielded in {{elapsed}}s.')

try:
    _apex_extlib_overlay()
except Exception:
    import traceback
    traceback.print_exc()
    print('[apex-extlib] overlay failed; existing submission preserved.')
'''


def patch_sovereign_match_shield(
    nb: dict,
    tau_gold: float = 0.78,
    lib_tau: float = 0.825,
    k_peaks: int = 10,
    precursor_centering: bool = False,
    multi_ce: bool = False,
    tautomer_dedup: bool = False,
) -> dict:
    """Patch a 31-cell Apex notebook with clean 7-adduct Cell 19 and hardened Cell 23."""
    # Patch Cell 19 (Mass prior with clean 7 adducts)
    nb['cells'][19]['source'] = [get_sovereign_cell19_source()]

    # Patch Cell 20 (Prior weights verification)
    c20_src = ''.join(nb['cells'][20]['source'])
    if 'POP_W = 0.10' in c20_src:
        c20_src = c20_src.replace('POP_W = 0.10', 'POP_W = 0.12')
        c20_src = c20_src.replace('SPEC_W = 0.10', 'SPEC_W = 0.12')
        nb['cells'][20]['source'] = [c20_src]

    # Patch Cell 23 (Hardened Sovereign Match Shield)
    c23_src = get_sovereign_cell23_source(
        tau_gold=tau_gold,
        lib_tau=lib_tau,
        k_peaks=k_peaks,
        precursor_centering=precursor_centering,
        multi_ce=multi_ce,
        tautomer_dedup=tautomer_dedup,
    )
    nb['cells'][23]['source'] = [c23_src]
    return nb


def validate_notebook_ast(nb: dict) -> bool:
    """Validate Python AST across all notebook code cells."""
    for idx, cell in enumerate(nb['cells']):
        if cell.get('cell_type') == 'code':
            src = ''.join(cell.get('source', [])) if isinstance(cell.get('source'), list) else str(cell.get('source', ''))
            clean_lines = [('# ' + l if l.strip().startswith(('%', '!')) else l) for l in src.splitlines()]
            try:
                ast.parse('\n'.join(clean_lines))
            except SyntaxError as e:
                print(f"AST SyntaxError in cell {idx}: {e}")
                raise
    return True


submission_code = '''# ===================================================================================
#  CASMI 2026: SOTA QUAD-CHANNEL RETRIEVAL & CALIBRATED META-RANKER
#  Channel 1: Unified 1.38M Spectral Library Direct Entropy Alignment
#  Channel 2: Mass-Shifted Analog Propagation (GNPS-style Scaffold Transfer)
#  Channel 3: In-Silico Fragmentation & Chemical Neutral Loss Engine (MetFrag-lite)
#  Channel 4: 6-Model Neural Spectrum-to-Fingerprint Transformer Ensemble (FPNet)
#  Ranker:    12-Fold Bagged Multi-Prior HistGradientBoosting Meta-Ranker
# ===================================================================================
import os, sys, glob, time, pickle, math, subprocess, json
from multiprocessing import Pool as MPool
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from numba import njit, prange
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

# The retired legacy MIST hook stays disabled. The supported frontier route
# embeds src/inference/mist_channel.py and needs no generated sibling import.
_MIST_AVAILABLE = False
compute_mist_scores = rerank_with_mist = None

T0 = time.time()

# --- Global Configuration & Hyperparameters -----------------------------------------
class CFG:
    # Candidate Generation (ranker-compatible public feature distribution)
    PPM_OFFSET   = 1.4
    PPM_WIN      = 8.5
    PPM_FALLBACK = 30.0
    # Reference-library retrieval window, deliberately wider than the candidate
    # mass window. A measured precursor may sit outside candidate tolerance yet
    # still match an acquisition-compatible reference spectrum, and d_max drives
    # both the direct channel and the fusion bucket. The local harness that
    # validated the gated weights searched references at 20 ppm, so deploying a
    # narrower window would suppress d_max and mis-route queries into the wrong
    # weight bucket. Keep this at 20.0 to match the validated harness.
    DIRECT_SEARCH_PPM = 20.0

    # ---- Legacy MIST integration (superseded) -------------------------------
    # The 1,232-query result is overwhelmingly enveda-180 and does not validate
    # complementarity with the 0.524 frontier. Build the audited frontier package
    # with this script's --frontier option; this old ranker path stays disabled.
    USE_MIST_CHANNEL = False
    MIST_TAU         = 0.30
    MIST_DATASET     = 'casmi26-mist-ft'

    # Spectral Preprocessing
    INT_FLOOR    = 0.002  # Drop peaks below 0.2% base-peak intensity
    MAX_PEAKS    = 256    # Keep N most intense peaks after floor
    MZ_TOL       = 0.01   # Da tolerance for peak alignment
    INT_POWER    = 1.0    # Linear intensity with entropy weighting outperforms sqrt
    ENT_WEIGHT   = True   # Entropy weighting for low-entropy spectra (Li et al. 2021)

    # Mass-Shifted Analog Propagation (Channel 2)
    ANALOG_WIN   = 200.0  # +- Da mass-shift search window
    N_ANALOG     = 100    # Top analogs kept per molecule
    SIM_POWER    = 4.0    # sim^p power weighting

    # Calibrated Ensemble Meta-Ranker
    # NEGATIVE RESULT (Kaggle 0.255 vs V30 0.314): retuning these to the enurs5
    # settings measured +0.0059 Layer A on a local reproduction of the deployed
    # posterior and still cost -0.059 in competition. Reverted to the exact V30
    # configuration, which remains the best scoring path.
    #
    # Methodological conclusion from three consecutive regressions (union
    # retrieval -0.076, posterior residuals -0.052, GBM retune -0.059): this
    # local benchmark scores ~0.65 where the competition scores ~0.31, because
    # 73% of its Layer A queries have a direct library hit while the hidden test
    # set is far harder. It is therefore reliable for MECHANISM questions
    # ("does this change find more true structures?") and unreliable for ORDERING
    # questions ("does this reweight candidates better?"). Do not tune ranking
    # rules or ranker hyperparameters against it.
    W1_PRIORS    = (0.35, 0.45, 0.55)  # Bagged class-weight anchors
    SEEDS        = (0, 1, 2, 3)        # 4 random seeds for variance elimination
    GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03,
               min_samples_leaf=80, l2_regularization=1.0)

    # Conditional MS2Deep shield on the ranker posterior (Kaggle 0.314, current best).
    # NEGATIVE RESULT: absolute residuals added on top of the posterior
    # (W_FPNET_RESIDUAL, W_MS2DEEP_RESIDUAL) measured +0.029 MRR@25 on the offline
    # harness but regressed Kaggle to 0.262, because an additive residual with a fixed
    # magnitude is only valid for the posterior scale it was tuned on. They are kept
    # at 0.0 so the shipped score path is exactly the validated V30 rule. Any future
    # residual must be zero-sum within the pool or scaled by the posterior spread, and
    # must be validated against a local reproduction of the deployed posterior.
    W_FPNET_RESIDUAL   = 0.00
    W_MS2DEEP_RESIDUAL = 0.00
    MS2DEEP_FLOOR      = 0.45
    MS2DEEP_DIRECT_MIN = 0.50
    MS2DEEP_SHIELD_MIN = 0.75
    MS2DEEP_MAX_REF_ROWS = 25

    # Stage 5 v2.2 Cross-Modal Listwise Reranker (timsTOF Optimized)
    RERANKER_LAMBDA       = 0.35
    RERANKER_MARGIN_GATE  = 1.0
    SOVEREIGN_SHIELD_TAU  = 0.825

    USE_BIO_DB   = True   # Enable ChEBI/LIPID MAPS (+8.8% candidates, +7-19% coverage)
    # NEGATIVE RESULT (Kaggle 0.254 vs V30 0.314): a curated 113k-structure
    # PubChemLite tail (+53,781 integrated, pool 774,943 -> 828,724) measured as a
    # large coverage win on the DX tier but regressed the competition by 0.060.
    # Measured cause: over the real 400 test molecules the tail adds only a MEDIAN 1
    # candidate per 8.5 ppm window (99 -> 102, 1.03x), far too little to matter, while
    # the pool-normalised ranker features (_z, _rank_norm over the pool) reshuffled
    # 398/400 rankings with 12 top-1 changes that were net-negative.
    # Keep disabled. Re-enabling requires evidence that survives on the actual test
    # mass distribution, not on the holdout's, whose windows are ~40 percent smaller.
    USE_COVERAGE_EXPANSION = False

    # ---- Parallel coverage channel (V35) -------------------------------
    # ARCHITECTURE, from the 0.358 LB competitor (kozykappa/enveda-0-37-lb-score)
    # and from the V33 post-mortem. V33 merged the curated tail INTO the base
    # pool array and let both compete on the same pool-normalized features. That
    # reshuffled 398/400 rankings and scored 0.254 vs V30's 0.314: the curated
    # structures inherited a distribution they were never ranked under, and the
    # base pool's mass channel grew by 54k rows so every prior shifted.
    #
    # The working design keeps the channels SEPARATE:
    #   1. base list  = exactly V30's ordering, byte-identical
    #   2. cov  list  = curated tail scored by FPNet on ITS OWN pool, keeping
    #                   only structures whose key14 is absent from the base list
    #   3. merge      = reserved slots, so base ranks never move
    # Base ordering is therefore provably untouched for every molecule where the
    # gate does not fire, which is the property V33 destroyed.
    COV_CHANNEL       = False
    COV_PPM           = 10.0   # competitor uses +-10 ppm on the curated source
    COV_N_CAND        = 1000   # two-stage: coarse z on a bit block, then full
    COV_TOPK          = 25     # structures carried from the cov channel
    # Gate on LIBRARY-match confidence, not on ranker margin. A molecule with a
    # strong direct spectral match is already identified; spending slots on
    # unvalidated structures there can only dilute. This is the gate variable
    # the competitor used and the one V34 lacked (V34 gated on ranker margin
    # and fired 0/598 times).
    COV_LIB_TAU       = 0.9
    # Slot plans. GENTLE keeps most base positions; AGG is used when the best
    # curated score clearly exceeds the best pool score (evidence that the pool
    # is missing the molecule).
    COV_SLOTS_GENTLE  = (4, 8, 12, 16, 20)
    COV_SLOTS_AGG     = (2, 4, 6, 8, 10)
    COV_REL_TH        = 600.0
    TOPN         = 25     # Output exactly 25 SMILES per molecule
    # Successive mass windows used to backfill rows whose scored window cannot
    # supply TOPN distinct candidates. Backfill is strictly additive under MRR@25
    # (an unfilled slot contributes zero, a filled one can only help), so these
    # are ordered narrow-to-wide and stop as soon as 25 slots are filled.
    BACKFILL_PPM = (20.0, 50.0, 100.0, 250.0, 500.0)

    # The 33-feature OOF ranker lost to physical fixed fusion in local A/B
    # testing (0.4063 vs 0.6233 MRR@25 on 117 labeled molecules).
    ENABLE_OOF_RANKER = False

    # --- Regime-Gated Continuous Fusion (validated by local CV) ---------------
    # Local 3-fold cross-validation over 146 competition-shaped queries gives
    # MRR@25 0.7773 for gated fusion vs 0.6408 for the previous global weights.
    #
    # A single global weight vector is not sufficient. Fitting one global vector
    # lifts the weak-spectral-match cohort (0.32 -> 0.72) but *breaks* the
    # strong-match cohort (1.00 -> 0.82), because mass error dominates only
    # when no acquisition-compatible library match exists. Gating the weights on
    # the best direct-match similarity restores the strong cohort (direct=2.0).
    #
    # Weight layout is [mass, direct, analog, fpnet] and mirrors
    # scripts/fit_gated_fusion.py. Entry i is used when the best direct-match
    # similarity falls in bucket i, split at the DIRECT_BUCKET edges.
    FUSION_MODE = "gated"
    DIRECT_BUCKET = (0.10, 0.50)
    FUSION_W = (
        (4.0, 2.0, 5.0, 0.10),    # dmax < 0.10   - no usable library match
        (10.0, 0.0, 2.0, 0.40),   # 0.10-0.50    - weak match, mass must lead
        (10.0, 1.0, 3.0, 0.10),   # >= 0.50      - real match, direct leads
    )
    # The unconstrained fit preferred mass=22 in the two upper buckets, but that
    # weight sits at a search-grid boundary and retains only 0.854 of its score
    # under precursor-mass uncertainty, versus 0.894 at mass=10 for a 0.0033
    # clean-pool cost. mass=10 is the robust choice because the Kaggle candidate
    # pool is far denser than this local pool (median 52 candidates).
    # See scripts/test_mass_weight_robustness.py and
    # artifacts/validation/fusion_mass_robustness.json.


def find_file(name: str) -> str:
    """Robust file locator across Kaggle mount directories."""
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    if not hits:
        hits = glob.glob(f'**/{name}', recursive=True)
    if not hits:
        raise FileNotFoundError(f"File not found: {name}")
    return sorted(hits, key=len)[0]


def _load_meta_json_or_pkl(d, stem):
    """Load dataset metadata, preferring the JSON sidecar over untrusted pickle.

    Third-party Kaggle dataset bundles are untrusted: pickle.load() on them is
    arbitrary code execution. JSON is safe; the pickle fallback stays only for
    legacy assets and logs a loud warning.
    """
    jp = os.path.join(d, stem + '.json')
    if os.path.exists(jp):
        with open(jp, encoding='utf-8') as f:
            return json.load(f)
    pp = os.path.join(d, stem + '.pkl')
    print(f"[WARNING] {jp} not found; falling back to pickle {pp} "
          f"(treat third-party datasets as untrusted).")
    with open(pp, 'rb') as f:
        return pickle.load(f)


# Bootstrap offline RDKit wheel if available
rdkit_whls = glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True)
if rdkit_whls:
    print(f"[BOOTSTRAP] Installing offline RDKit wheel: {rdkit_whls[0]}")
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', rdkit_whls[0]], check=False)

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')
    HAVE_RDKIT = True
    print("[SUCCESS] RDKit 2026.3.3 is active and verified.")
except Exception as e:
    # FAIL LOUD: without RDKit the kernel silently drops the whole TRAIN fingerprint
    # universe and zeroes the in-silico fragmentation channel, then still submits a
    # degraded score. Never submit a degraded kernel; burn no daily submissions.
    raise SystemExit(f"[FATAL] RDKit bootstrap failed: {e}. Aborting to avoid a degraded submission.")


_TAUTOMER_ENUMERATOR = None
if HAVE_RDKIT:
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        _TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()
    except Exception:
        _TAUTOMER_ENUMERATOR = None


def official_key14(smiles):
    if not HAVE_RDKIT or not smiles:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        if _TAUTOMER_ENUMERATOR is not None:
            mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return ""


# ===================================================================================
#  PHYSICS & FAST NUMBA SPECTRAL KERNELS
# ===================================================================================
MASS = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, P=30.97376163,
            S=31.97207100, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473,
            Na=22.9897692809, K=38.96370668, Si=27.9769265325, B=11.0093054, Se=79.9165213)
E = 0.00054857990
PROTON = MASS['H'] - E
H2O = 2 * MASS['H'] + MASS['O']
NH4 = MASS['N'] + 4 * MASS['H']
FORMATE = MASS['C'] + 2 * MASS['H'] + 2 * MASS['O']
ACETATE = 2 * MASS['C'] + 4 * MASS['H'] + 2 * MASS['O']

ADDUCTS = {
    "[M+H]+": (1, 1, PROTON),
    "[M+NH4]+": (1, 1, NH4 - E),
    "[M+Na]+": (1, 1, MASS['Na'] - E),
    "[M+K]+": (1, 1, MASS['K'] - E),
    "[M-H2O+H]+": (1, 1, PROTON - H2O),
    "[M-2H2O+H]+": (1, 1, PROTON - 2 * H2O),
    "[M+2H]2+": (1, 2, 2 * PROTON),
    "[M]+": (1, 1, -E),
    "[M-H2O]+": (1, 1, -E - H2O),
    "[M+CH3OH+H]+": (1, 1, PROTON + MASS['C'] + 4 * MASS['H'] + MASS['O']),
    "[M+CH3CN+H]+": (1, 1, PROTON + 2 * MASS['C'] + 3 * MASS['H'] + MASS['N']),
    "[M-H]-": (1, 1, -PROTON),
    "[M-H2O-H]-": (1, 1, -PROTON - H2O),
    "[M+CH2O2-H]-": (1, 1, FORMATE - PROTON),
    "[M+C2H4O2-H]-": (1, 1, ACETATE - PROTON),
    "[M+Cl]-": (1, 1, MASS['Cl'] + E),
    "[M]-": (1, 1, E),
    "[M-2H]-": (1, 2, -2 * PROTON),
    "[M+Na-2H]-": (1, 1, MASS['Na'] - 2 * PROTON),
    "[2M+H]+": (2, 1, PROTON),
    "[2M+Na]+": (2, 1, MASS['Na'] - E),
    "[2M+NH4]+": (2, 1, NH4 - E),
    "[2M+K]+": (2, 1, MASS['K'] - E),
    "[2M-H]-": (2, 1, -PROTON),
    "[2M+CH2O2-H]-": (2, 1, FORMATE - PROTON),
    "[2M+C2H4O2-H]-": (2, 1, ACETATE - PROTON),
    "[2M+Na-2H]-": (2, 1, MASS['Na'] - 2 * PROTON),
    "[3M+H]+": (3, 1, PROTON),
    "[3M-H]-": (3, 1, -PROTON),
}

def neutral_mass(mz, adduct):
    out = np.full(len(mz), np.nan)
    ad = np.asarray(adduct, dtype=object)
    for a, (n, z, d) in ADDUCTS.items():
        m = (ad == a)
        if m.any():
            out[m] = (mz[m] * z - d) / n
    return out


@njit(cache=True, fastmath=True)
def _clean(mz, it, floor, topk, power, ent_weight):
    n = len(mz)
    if n == 0: return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if it[i] > mx: mx = it[i]
    if mx <= 0: return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = floor * mx
    c = 0
    for i in range(n):
        if it[i] >= thr: c += 1
    idx = np.empty(c, np.int64)
    j = 0
    for i in range(n):
        if it[i] >= thr: idx[j] = i; j += 1
    if c > topk:
        v = np.empty(c, np.float32)
        for i in range(c): v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk): k2[i] = idx[o[i]]
        k2.sort()
        idx = k2
        c = topk
    om = np.empty(c, np.float32)
    oi = np.empty(c, np.float32)
    s = 0.0
    for i in range(c):
        om[i] = mz[idx[i]]
        v = it[idx[i]] ** power
        oi[i] = v
        s += v
    if s > 0:
        for i in range(c): oi[i] /= s
    if ent_weight:
        S = 0.0
        for i in range(c):
            if oi[i] > 0: S -= oi[i] * np.log(oi[i])
        if S < 3.0:
            w = 0.25 + 0.25 * S
            s2 = 0.0
            for i in range(c): oi[i] = oi[i] ** w; s2 += oi[i]
            if s2 > 0:
                for i in range(c): oi[i] /= s2
    # Sort by m/z ascending: entropy_sim's two-pointer merge requires sorted inputs,
    # and parquet list-column order is not guaranteed ascending.
    o = np.argsort(om)
    return om[o], oi[o]


@njit(cache=True, fastmath=True)
def entropy_sim(qmz, qp, cmz, cp, tol):
    i = 0; j = 0; n = len(qmz); m = len(cmz)
    SA = 0.0
    for x in range(n):
        if qp[x] > 0: SA -= qp[x] * np.log(qp[x])
    SB = 0.0
    for x in range(m):
        if cp[x] > 0: SB -= cp[x] * np.log(cp[x])
    SAB = 0.0; tot = 0.0
    buf = np.empty(n + m, np.float64); b = 0
    while i < n and j < m:
        d = qmz[i] - cmz[j]
        if d < -tol: buf[b] = qp[i]; i += 1; b += 1
        elif d > tol: buf[b] = cp[j]; j += 1; b += 1
        else: buf[b] = qp[i] + cp[j]; i += 1; j += 1; b += 1
    while i < n: buf[b] = qp[i]; i += 1; b += 1
    while j < m: buf[b] = cp[j]; j += 1; b += 1
    for x in range(b): tot += buf[x]
    if tot <= 0: return 0.0
    for x in range(b):
        v = buf[x] / tot
        if v > 0: SAB -= v * np.log(v)
    return 1.0 - (2.0 * SAB - SA - SB) / np.log(4.0)


@njit(cache=True, fastmath=True)
def entropy_sim_shift(qmz, qp, cmz, cp, tol, shift):
    a = entropy_sim(qmz, qp, cmz, cp, tol)
    if -0.001 < shift < 0.001: return a
    sm = np.empty(len(cmz), np.float32)
    for i in range(len(cmz)): sm[i] = cmz[i] + shift
    b = entropy_sim(qmz, qp, sm, cp, tol)
    return a if a > b else b


@njit(cache=True, fastmath=True, parallel=True)
def search_direct(qmz, qp, cand, off, allmz, allin, tol, floor, topk, power, ent_weight):
    out = np.zeros(len(cand), np.float32)
    for k in prange(len(cand)):
        c = cand[k]; a = off[c]; b = off[c + 1]
        if b <= a: continue
        cm, cp = _clean(allmz[a:b], allin[a:b], floor, topk, power, ent_weight)
        if len(cm) == 0: continue
        out[k] = entropy_sim(qmz, qp, cm, cp, tol)
    return out


@njit(cache=True, fastmath=True, parallel=True)
def search_shift(qmz, qp, cand, off, allmz, allin, tol, floor, topk, power, ent_weight, shift):
    out = np.zeros(len(cand), np.float32)
    for k in prange(len(cand)):
        c = cand[k]; a = off[c]; b = off[c + 1]
        if b <= a: continue
        cm, cp = _clean(allmz[a:b], allin[a:b], floor, topk, power, ent_weight)
        if len(cm) == 0: continue
        out[k] = entropy_sim_shift(qmz, qp, cm, cp, tol, shift[k])
    return out


# ===================================================================================
#  CHANNEL 1 & 2: REFERENCE LIBRARY & ANALOG PROPAGATION
# ===================================================================================
def load_unified_library():
    """Loads reference spectra. Tries 1.38M Unified Reference Library first, falls back to train.parquet."""
    t0 = time.time()
    try:
        path = find_file('unified_reference_library.parquet')
        print(f"[LIBRARY] Loading Unified 1.38M Reference Library from {path}...")
    except FileNotFoundError:
        path = find_file('train.parquet')
        print(f"[LIBRARY] Falling back to train.parquet reference library from {path}...")

    schema_fields = set(pq.read_schema(path).names)
    if 'peaks_mz' in schema_fields:
        smi_col = 'normalized_smiles' if 'normalized_smiles' in schema_fields else 'canonical_smiles'
        cols_to_read = [smi_col, 'neutral_mass', 'precursor_mz', 'peaks_mz', 'peaks_intensity']
        if 'inchikey14' in schema_fields:
            cols_to_read.append('inchikey14')
        t = pq.read_table(path, columns=cols_to_read)
        mzc = t.column('peaks_mz').combine_chunks()
        itc = t.column('peaks_intensity').combine_chunks()
        off = mzc.offsets.to_numpy().astype(np.int64)
        allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
        allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
        prec = t.column('precursor_mz').to_numpy(zero_copy_only=False).astype(np.float64)
        nm = t.column('neutral_mass').to_numpy(zero_copy_only=False).astype(np.float64)
        smi = np.asarray(t.column(smi_col).cast(pa.string()).to_pylist(), dtype=object)
        if 'inchikey14' in schema_fields:
            ik = np.asarray(t.column('inchikey14').cast(pa.string()).to_pylist(), dtype=object)
        else:
            # SMILES -> RDKit -> InChIKey14
            smi_to_ik = {}
            ik_list = []
            for s in smi:
                if s not in smi_to_ik:
                    m = Chem.MolFromSmiles(s) if HAVE_RDKIT else None
                    if m:
                        k = Chem.MolToInchiKey(m)
                        smi_to_ik[s] = k[:14] if k else s
                    else:
                        smi_to_ik[s] = s
                ik_list.append(smi_to_ik[s])
            ik = np.asarray(ik_list, dtype=object)
    else:
        t = pq.read_table(path, columns=['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz',
                                         'ms2_mzs', 'ms2_normalized_intensities'])
        mzc = t.column('ms2_mzs').combine_chunks()
        itc = t.column('ms2_normalized_intensities').combine_chunks()
        off = mzc.offsets.to_numpy().astype(np.int64)
        allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
        allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
        prec = t.column('precursor_mz').to_numpy(zero_copy_only=False).astype(np.float64)
        add = np.asarray(t.column('adduct').cast(pa.string()).to_pylist(), dtype=object)
        ik = np.asarray(t.column('inchikey14').cast(pa.string()).to_pylist(), dtype=object)
        smi = np.asarray(t.column('normalized_smiles').cast(pa.string()).to_pylist(), dtype=object)
        nm = neutral_mass(prec, add)

    ok = np.isfinite(nm)
    order = np.argsort(np.where(ok, nm, 1e18), kind='mergesort')

    best = {}
    for k, s in zip(ik, smi):
        if k and s and k not in best:
            best[k] = s

    print(f"[LIBRARY] Loaded {len(off)-1:,} spectra ({len(best):,} structures) in {time.time()-t0:.1f}s.")
    return dict(off=off, mz=allmz, it=allin, nm=nm, ik=ik, best=best,
                order=order, snm=nm[order], n_ok=int(ok.sum()))


def build_analog_reps(L):
    """Rich single representative spectrum per scaffold for mass-shifted analog propagation."""
    npk = np.diff(L['off'])
    best = {}
    ik = L['ik']
    for i in range(len(ik)):
        k = ik[i]
        if k and (k not in best or npk[i] > npk[best[k]]):
            best[k] = i
    rep = np.array(sorted(best.values()))
    nm = L['nm'][rep]
    ok = np.isfinite(nm)
    rep = rep[ok]
    nm = nm[ok]
    key = ik[rep]
    o = np.argsort(nm)
    return rep[o], key[o], nm[o]


def search_library_direct(L, specs, target):
    """Direct spectral entropy match for Class 1 queries."""
    tol = target * CFG.DIRECT_SEARCH_PPM / 1e6
    lo = np.searchsorted(L['snm'][:L['n_ok']], target - tol, 'left')
    hi = np.searchsorted(L['snm'][:L['n_ok']], target + tol, 'right')
    cand = L['order'][lo:hi]
    if len(cand) == 0: return {}
    agg = {}
    for mz, it in specs:
        qm, qp = _clean(np.asarray(mz, np.float32), np.asarray(it, np.float32),
                        CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)
        if len(qm) == 0: continue
        sc = search_direct(qm, qp, cand, L['off'], L['mz'], L['it'],
                           CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)
        for c, s in zip(cand, sc):
            k = L['ik'][c]
            if s > agg.get(k, -1.0):
                agg[k] = float(s)
    return agg


def search_analogs_shifted(L, specs, target, rep, rep_key, rep_nm):
    """Mass-shifted spectral entropy match for Class 2 queries."""
    lo = np.searchsorted(rep_nm, target - CFG.ANALOG_WIN, 'left')
    hi = np.searchsorted(rep_nm, target + CFG.ANALOG_WIN, 'right')
    cand = rep[lo:hi]
    if len(cand) == 0: return []
    shift = (target - rep_nm[lo:hi]).astype(np.float32)
    ckey = rep_key[lo:hi]
    agg = {}
    for mz, it in specs:
        qm, qp = _clean(np.asarray(mz, np.float32), np.asarray(it, np.float32),
                        CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)
        if len(qm) == 0: continue
        sc = search_shift(qm, qp, cand, L['off'], L['mz'], L['it'],
                          CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS,
                          CFG.INT_POWER, CFG.ENT_WEIGHT, shift)
        for c, k, s in zip(cand, ckey, sc):
            if s > agg.get(k, -1.0):
                agg[k] = float(s)
    return sorted(agg.items(), key=lambda x: -x[1])[:CFG.N_ANALOG]


# ===================================================================================
#  CANDIDATE POOL (COCONUT 2.0 ∪ ChEBI/LIPID MAPS ∪ Train Scaffolds)
# ===================================================================================
BITS = np.load(find_file('fp_bits.npy'))
_g = {}
def _fp_init():
    _g['m2'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _g['m3'] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    _g['rk'] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)

def fp_and_mass(smi):
    if not _g: _fp_init()
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    try:
        fp = np.concatenate([_g['m2'].GetFingerprintAsNumPy(m).astype(np.uint8),
                             _g['m3'].GetFingerprintAsNumPy(m).astype(np.uint8),
                             _g['rk'].GetFingerprintAsNumPy(m).astype(np.uint8),
                             np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)])[BITS]
        return fp, float(ExactMolWt(m))
    except Exception:
        return None

class CandidatePool:
    def __init__(self, fp, mass, keys, smiles, nbits, sources=None):
        o = np.argsort(mass)
        self._fp = fp[o]
        self.mass = mass[o]
        self.keys = np.asarray(keys, dtype=object)[o]
        self.smiles = np.asarray(smiles, dtype=object)[o]
        self.nbits = nbits
        self.k2i = {k: i for i, k in enumerate(self.keys)}
        # Provenance label per candidate, used by the source prior in the fusion
        # score and by the OOF ranker schema. Defaults to an empty label so that
        # any unlabelled candidate receives zero prior rather than raising.
        if sources is None:
            self.sources = np.full(len(self.keys), "OTHER", dtype=object)[o]
        else:
            self.sources = np.asarray(sources, dtype=object)[o]

    def window(self, t, ppm):
        a = np.searchsorted(self.mass, t * (1 - ppm / 1e6), 'left')
        b = np.searchsorted(self.mass, t * (1 + ppm / 1e6), 'right')
        return np.arange(a, b)

    def window_union(self, t, precursor_mz=None, ppm_windows=(20.0, 50.0, 100.0), c13_ppm=30.0, nominal_tol=0.5):
        ranges = []
        for ppm in ppm_windows:
            a = np.searchsorted(self.mass, t * (1 - ppm / 1e6), 'left')
            b = np.searchsorted(self.mass, t * (1 + ppm / 1e6), 'right')
            ranges.append((a, b))
        for sign in (-1.0, 1.0):
            center = t + sign * 1.003354835
            tol = center * c13_ppm / 1e6
            a = np.searchsorted(self.mass, center - tol, 'left')
            b = np.searchsorted(self.mass, center + tol, 'right')
            ranges.append((a, b))
        if precursor_mz is not None and abs(precursor_mz - round(precursor_mz)) <= 0.01:
            a = np.searchsorted(self.mass, t - nominal_tol, 'left')
            b = np.searchsorted(self.mass, t + nominal_tol, 'right')
            ranges.append((a, b))
        indices = set()
        for a, b in ranges:
            indices.update(range(int(a), int(b)))
        return np.array(sorted(indices), dtype=np.int64)

    def fps(self, idx):
        return np.unpackbits(np.asarray(self._fp[idx]), axis=1)[:, :self.nbits]


def build_candidate_pool():
    t0 = time.time()
    coco_fp_path = find_file('coco_fp.npy')
    d = os.path.dirname(coco_fp_path)
    cm = _load_meta_json_or_pkl(d, 'coco_meta')
    co_fp = np.load(coco_fp_path)
    co_mass = np.load(d + '/coco_mass.npy')
    co_keys = np.asarray(cm['keys'], dtype=object)
    co_smis = np.asarray(cm['smiles'], dtype=object)
    co_src = np.full(len(co_mass), "COCONUT", dtype=object)
    print(f"[POOL] Loaded COCONUT 2.0: {len(co_mass):,} candidate structures.")

    if CFG.USE_BIO_DB:
        try:
            bio_fp_path = find_file('bio_fp.npy')
            bd = os.path.dirname(bio_fp_path)
            bm = _load_meta_json_or_pkl(bd, 'bio_meta')
            bi_fp = np.load(bio_fp_path)
            bi_mass = np.load(bd + '/bio_mass.npy')
            co_fp = np.vstack([co_fp, bi_fp])
            co_mass = np.concatenate([co_mass, bi_mass])
            co_keys = np.concatenate([co_keys, np.asarray(bm['keys'], dtype=object)])
            co_smis = np.concatenate([co_smis, np.asarray(bm['smiles'], dtype=object)])
            co_src = np.concatenate([co_src, np.full(len(bi_mass), "BIO", dtype=object)])
            print(f"[POOL] + ChEBI & LIPID MAPS: {len(bi_mass):,} structures integrated.")
        except Exception as e:
            print(f"[POOL] Bio-DB not found or skipped: {e}")

    train_path = find_file('train.parquet')
    tr = pq.read_table(train_path, columns=['inchikey14', 'normalized_smiles']).to_pandas()
    tr = tr.dropna().drop_duplicates('inchikey14')
    co_key_set = set(co_keys)
    tr = tr[~tr.inchikey14.isin(co_key_set)]
    print(f"[POOL] Generating fingerprints for {len(tr):,} novel training structures...")

    if HAVE_RDKIT:
        with MPool(4) as mp:
            res = mp.map(fp_and_mass, list(tr.normalized_smiles), chunksize=500)
        ok = [i for i, r in enumerate(res) if r is not None]
        # Single visible number: Tier 2/3 fallback fraction of TRAIN structures that
        # could not be fingerprinted. Degraded runs are obvious from this line alone.
        print(f"[POOL] Tier2/3 fallback fraction: {(len(tr) - len(ok)) / max(len(tr), 1):.4f} "
              f"({len(ok):,}/{len(tr):,} TRAIN structures fingerprinted)")
        tr_fp = np.packbits(np.stack([res[i][0] for i in ok]), axis=1)
        tr_mass = np.array([res[i][1] for i in ok])
        tr_keys = tr.inchikey14.values[ok]
        tr_smi = tr.normalized_smiles.values[ok]

        fp = np.vstack([co_fp, tr_fp])
        mass = np.concatenate([co_mass, tr_mass])
        keys = np.concatenate([co_keys, tr_keys])
        smis = np.concatenate([co_smis, tr_smi])
        src = np.concatenate([co_src, np.full(len(tr_mass), "TRAIN", dtype=object)])
    else:
        fp, mass, keys, smis, src = co_fp, co_mass, co_keys, co_smis, co_src

    good = np.isfinite(mass)

    # Curated coverage tail. Placed after every other source so the deduplication is
    # against the complete incumbent key set, which keeps the candidate universe free
    # of duplicate skeletons. Mass is recomputed with the same RDKit path used for the
    # other sources rather than trusting the source file's column, so retrieval
    # windows stay consistent.
    # Curated coverage source. Two INDEPENDENT uses, deliberately not merged:
    #   USE_COVERAGE_EXPANSION -> append into the base pool (V33, REJECTED 0.254)
    #   COV_CHANNEL           -> return as a SEPARATE pool for the parallel
    #                           slot-reserved channel (V35). The base pool must
    #                           stay byte-identical to V30 so its ordering is
    #                           provably preserved.
    cov_pool = None
    if CFG.USE_COVERAGE_EXPANSION or CFG.COV_CHANNEL:
        try:
            cov = pq.read_table(find_file('pubchemlite_curated.parquet')).to_pandas()
            cov = cov.dropna(subset=['canonical_smiles', 'inchikey14']).drop_duplicates('inchikey14')
            have = set(np.asarray(keys[good], dtype=object))
            cov = cov[~cov['inchikey14'].isin(have)]
            print(f"[POOL] Curated coverage source: {len(cov):,} genuinely new structures.")
            if len(cov) and HAVE_RDKIT:
                with MPool(4) as mp:
                    res = mp.map(fp_and_mass, list(cov['canonical_smiles']), chunksize=500)
                ok = [i for i, r in enumerate(res) if r is not None]
                cv_fp = np.packbits(np.stack([res[i][0] for i in ok]), axis=1)
                cv_mass = np.array([res[i][1] for i in ok])
                if CFG.USE_COVERAGE_EXPANSION:
                    fp = np.vstack([fp, cv_fp])
                    mass = np.concatenate([mass, cv_mass])
                    keys = np.concatenate([keys, cov['inchikey14'].values[ok]])
                    smis = np.concatenate([smis, cov['canonical_smiles'].values[ok]])
                    src = np.concatenate([src, np.full(len(cv_mass), "PUBCHEMLITE", dtype=object)])
                    print(f"[POOL] + curated coverage tail: {len(cv_mass):,} structures integrated.")
                if CFG.COV_CHANNEL:
                    cgood = np.isfinite(cv_mass)
                    cov_pool = CandidatePool(cv_fp[cgood], cv_mass[cgood],
                                             cov['inchikey14'].values[ok][cgood],
                                             cov['canonical_smiles'].values[ok][cgood],
                                             cm['nbits'],
                                             sources=np.full(int(cgood.sum()),
                                                             "PUBCHEMLITE", dtype=object))
                    print(f"[POOL] Parallel coverage channel: {len(cov_pool.mass):,} structures (separate pool).")
            elif len(cov):
                print("[POOL] Coverage tail skipped: RDKit unavailable.")
        except Exception as e:
            print(f"[POOL] Coverage tail not found or skipped: {e}")

    good = np.isfinite(mass)
    pool = CandidatePool(fp[good], mass[good], keys[good], smis[good], cm['nbits'],
                         sources=src[good])
    print(f"[POOL] Candidate pool ready: {len(pool.mass):,} structures in {time.time()-t0:.1f}s.")
    return pool, cov_pool


# ===================================================================================
#  CHANNEL 3: IN-SILICO FRAGMENTATION & CHEMICAL NEUTRAL LOSS ENGINE
# ===================================================================================
AMU = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.9949146196, 'P': 30.97376163,
       'S': 31.97207100, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
       'Na': 22.9897692809, 'K': 38.96370668, 'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213}
H_MASS = AMU['H']
PROTON_MASS = H_MASS - 0.00054857990

# Hallmark Chemical Neutral Losses
COMMON_NEUTRAL_LOSSES = np.array([
    18.010565,  # H2O
    27.994915,  # CO
    43.989829,  # CO2
    17.026549,  # NH3
    32.026179,  # CH3OH
    46.005479,  # HCOOH
    28.031300,  # C2H4
    35.976678,  # HCl
], dtype=np.float64)

def mol_graph(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    n = m.GetNumAtoms()
    w = np.zeros(n)
    for a in m.GetAtoms():
        w[a.GetIdx()] = AMU.get(a.GetSymbol(), 0.0) + a.GetTotalNumHs() * H_MASS
    if (w == 0).any(): return None
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    return w, bonds, n

def _components(n, bonds, drop):
    adj = [[] for _ in range(n)]
    for i, (a, b) in enumerate(bonds):
        if i in drop: continue
        adj[a].append(b); adj[b].append(a)
    seen = np.zeros(n, bool); comps = []
    for s in range(n):
        if seen[s]: continue
        stack = [s]; seen[s] = True; cur = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not seen[v]: seen[v] = True; stack.append(v); cur.append(v)
        comps.append(cur)
    return comps

def fragment_masses(smi, max_breaks=2, max_bonds=34):
    g = mol_graph(smi)
    if g is None: return np.zeros(0)
    w, bonds, n = g
    nb = len(bonds)
    if nb == 0 or nb > max_bonds: return np.array([w.sum()])
    out = {w.sum()}
    for i in range(nb):
        for c in _components(n, bonds, {i}):
            out.add(float(w[c].sum()))
    if max_breaks >= 2:
        for i in range(nb):
            for j in range(i + 1, nb):
                for c in _components(n, bonds, {i, j}):
                    out.add(float(w[c].sum()))
    return np.array(sorted(out))

def explain_score(frag_mass, peak_mz, peak_int, mode=1.0, tol=0.01, h_shifts=(-2, -1, 0, 1, 2)):
    if len(frag_mass) == 0 or len(peak_mz) == 0: return 0.0
    ion = []
    for dh in h_shifts:
        ion.append(frag_mass + dh * H_MASS + (PROTON_MASS if mode > 0 else -PROTON_MASS))
    ion = np.sort(np.concatenate(ion))
    w = np.sqrt(np.asarray(peak_int, float)); tot = w.sum()
    if tot <= 0: return 0.0
    idx = np.searchsorted(ion, peak_mz)
    ok = np.zeros(len(peak_mz), bool)
    for off in (-1, 0):
        k = np.clip(idx + off, 0, len(ion) - 1)
        ok |= np.abs(ion[k] - peak_mz) <= tol
    return float(w[ok].sum() / tot)

def _frag_masses(smi):
    try: return fragment_masses(smi)
    except Exception: return np.zeros(0)

def compute_fragmentation_scores(cand_smiles, specs, mode, workers=4):
    if not HAVE_RDKIT: return None
    with MPool(workers) as mp:
        frags = mp.map(_frag_masses, cand_smiles, chunksize=8)
    peaks = []
    for mz, it in specs:
        m2, i2 = _clean(np.asarray(mz, np.float32), np.asarray(it, np.float32),
                        CFG.INT_FLOOR, CFG.MAX_PEAKS, 1.0, False)
        peaks.append((np.asarray(m2, float), np.asarray(i2, float)))
    out = np.zeros(len(cand_smiles), np.float32)
    for j, f in enumerate(frags):
        out[j] = max((explain_score(f, a, b, mode=mode, tol=CFG.MZ_TOL) for a, b in peaks), default=0.0)
    return out


# ===================================================================================
#  CHANNEL 4: 6-MODEL NEURAL SPECTRUM-TO-FINGERPRINT TRANSFORMER ENSEMBLE
# ===================================================================================
MAX_TRANSFORMER_PEAKS = 128
ADDUCT_LIST = ["[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+",
               "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M]-",
               "[M+2H]2+", "[M-2H]-", "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M-H]-", "[2M+K]+",
               "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[M+Na-2H]-", "[M-H2O]+", "<unk>"]
ADDUCT_IX = {a: i for i, a in enumerate(ADDUCT_LIST)}
INSTR_LIST = ["timsTOF", "Orbitrap", "QTOF", "IT", "other"]
INSTR_IX = {a: i for i, a in enumerate(INSTR_LIST)}

def instr_family(s):
    if s is None: return 4
    t = str(s).lower()
    if 'timstof' in t: return 0
    if any(k in t for k in ['orbitrap', 'qft', 'ftms', 'hybrid ft', 'itft', 'exactive']): return 1
    if 'tof' in t: return 2
    if 'trap' in t or 'qq' in t: return 3
    return 4

def prep_peaks(mz, inten, prec_mz, max_peaks=MAX_TRANSFORMER_PEAKS, floor=1e-3, win=50.0, per_win=8):
    mz = np.asarray(mz, np.float64); it = np.asarray(inten, np.float64)
    if len(mz) == 0: return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = (mz <= prec_mz + 1.5)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0: return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mx = it.max()
    if mx <= 0: return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = it >= floor * mx
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        order = np.argsort(-it)
        bucket = (mz // win).astype(np.int64)
        cnt = {}; sel = []
        for i in order:
            b = bucket[i]; c = cnt.get(b, 0)
            if c < per_win: cnt[b] = c + 1; sel.append(i)
        sel = np.array(sel)
        if len(sel) > max_peaks:
            sel = sel[np.argsort(-it[sel])[:max_peaks]]
        elif len(sel) < max_peaks:
            rest = np.array([i for i in order if i not in set(sel.tolist())])
            need = max_peaks - len(sel)
            if len(rest): sel = np.concatenate([sel, rest[:need]])
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    v = np.sqrt(it / it.max())
    return mz.astype(np.float32), v.astype(np.float32)

class SinEmb(nn.Module):
    def __init__(self, dim, lo=-2.0, hi=3.2, power=1.0):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.pow(torch.linspace(0, 1, n), power) + lo)
        self.register_buffer('inv', (2 * math.pi) / wav)
    def forward(self, x):
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], -1)

class TransformerBlock(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__(); self.h = h
        self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)
    def forward(self, x, pad):
        B, N, D = x.shape; y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        m = (~pad)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.n2(x)))

class FPNet(nn.Module):
    def __init__(self, nbits, d=512, layers=6, heads=8, drop=0.1):
        super().__init__()
        self.d = d
        self.mz_emb = SinEmb(d)
        self.nl_emb = SinEmb(d)
        self.pk = nn.Linear(2 * d + 1, d)
        self.prec_emb = SinEmb(d)
        self.ad = nn.Embedding(len(ADDUCT_LIST), d)
        self.ins = nn.Embedding(len(INSTR_LIST), d)
        self.gl = nn.Linear(d + 3, d)
        self.blocks = nn.ModuleList([TransformerBlock(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))
    def forward(self, mz, it, pad, prec, ad, ins, ce, mode):
        B, N = mz.shape
        nl = (prec[:, None] - mz).clamp(min=0)
        p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it.unsqueeze(-1)], -1))
        g = self.gl(torch.cat([self.prec_emb(prec),
                               (ce / 100.0).unsqueeze(-1), mode.unsqueeze(-1),
                               torch.log1p(prec).unsqueeze(-1) / 10.0], -1)) + self.ad(ad) + self.ins(ins)
        x = torch.cat([g.unsqueeze(1), p], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
        for b in self.blocks: x = b(x, pad)
        x = self.norm(x)
        cls = x[:, 0]
        msk = (~pad[:, 1:]).float().unsqueeze(-1)
        mean = (x[:, 1:] * msk).sum(1) / msk.sum(1).clamp(min=1)
        return self.head(torch.cat([cls, mean], -1))

_MODEL = None
def load_neural_ensemble():
    global _MODEL
    paths = sorted(glob.glob('/kaggle/input/**/fp_*.pt', recursive=True))
    if not paths:
        print("[NEURAL] Pretrained FPNet models not found. Proceeding with 3 channels.")
        return None
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    single_nets, merged_nets = [], []
    for pth in paths:
        ck = torch.load(pth, map_location='cpu', weights_only=True)
        net = FPNet(ck['nbits'], d=ck['d'], layers=ck['layers']).to(dev).eval()
        net.load_state_dict(ck['model'])
        if 'merged' in os.path.basename(pth):
            merged_nets.append(net)
        else:
            single_nets.append(net)
        print(f"  Loaded {os.path.basename(pth)}: d={ck['d']}, layers={ck['layers']}, step={ck.get('step')}")
    print(f"[NEURAL] Transformer Ensemble ready: {len(single_nets)} single + {len(merged_nets)} merged on {dev}.")
    _MODEL = (single_nets, merged_nets, dev, ck['nbits'])
    return _MODEL

def _merge_peaks(sub):
    mz = np.concatenate([np.asarray(r.ms2_mzs, float) for r in sub.itertuples()])
    it = np.concatenate([np.asarray(r.ms2_normalized_intensities, float) /
                         max(float(np.asarray(r.ms2_normalized_intensities, float).max()), 1e-9)
                         for r in sub.itertuples()])
    o = np.argsort(mz); mz, it = mz[o], it[o]
    keep = np.ones(len(mz), bool)
    for j in range(1, len(mz)):
        if mz[j] - mz[j - 1] < 0.005:
            if it[j] >= it[j - 1]: keep[j - 1] = False
            else: keep[j] = False
    return mz[keep], it[keep]

@torch.no_grad()
def predict_model_logits(sub):
    if _MODEL is None: return None
    single, merged, dev, nbits = _MODEL
    out = []
    if single:
        rows = list(sub.itertuples())
        # Keep each row paired with its peaks: metadata below must be built from the
        # surviving (non-empty) peak rows, not from rows[:B].
        P = [(r, prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))) for r in rows]
        P = [(r, a, b) for r, (a, b) in P if len(a)]
        if P:
            B = len(P); N = max(len(a) for _, a, _ in P)
            mz = np.zeros((B, N), np.float32); it = np.zeros((B, N), np.float32); pad = np.ones((B, N), bool)
            for i, (r, a, b) in enumerate(P):
                mz[i, :len(a)] = a; it[i, :len(b)] = b; pad[i, :len(a)] = False
            def ce_of(r):
                v = r.collision_energy_ev
                try: return float(np.mean(np.atleast_1d(v))) if v is not None and len(np.atleast_1d(v)) else 25.0
                except Exception: return 25.0
            T = lambda x: torch.as_tensor(x, device=dev)
            args = (T(mz), T(it), T(pad),
                    T(np.array([float(r.precursor_mz) for r, _, _ in P], np.float32)),
                    T(np.array([ADDUCT_IX.get(r.adduct, ADDUCT_IX['<unk>']) for r, _, _ in P])),
                    T(np.array([instr_family(r.instrument_type) for r, _, _ in P])),
                    T(np.array([ce_of(r) for r, _, _ in P], np.float32)),
                    T(np.array([1.0 if r.ionization_mode == 'positive' else -1.0 for r, _, _ in P], np.float32)))
            za = np.mean([n(*args).float().mean(0).cpu().numpy() for n in single], axis=0)
            out.append(za)
    if merged:
        mz, it = _merge_peaks(sub)
        r0 = next(sub.itertuples())
        prec = float(np.median(sub.precursor_mz))
        P = [prep_peaks(mz, it, prec)]
        P = [(a, b) for a, b in P if len(a)]
        if P:
            B = len(P); N = max(len(a) for a, _ in P)
            mz_arr = np.zeros((B, N), np.float32); it_arr = np.zeros((B, N), np.float32); pad = np.ones((B, N), bool)
            for i, (a, b) in enumerate(P):
                mz_arr[i, :len(a)] = a; it_arr[i, :len(b)] = b; pad[i, :len(a)] = False
            T = lambda x: torch.as_tensor(x, device=dev)
            args = (T(mz_arr), T(it_arr), T(pad), T(np.full(B, prec, np.float32)),
                    T(np.full(B, ADDUCT_IX.get(r0.adduct, ADDUCT_IX['<unk>']))),
                    T(np.full(B, instr_family(r0.instrument_type))),
                    T(np.full(B, 25.0, np.float32)),
                    T(np.full(B, float(np.mean([1.0 if m == 'positive' else -1.0 for m in sub.ionization_mode])), np.float32)))
            zb = np.mean([n(*args).float().mean(0).cpu().numpy() for n in merged], axis=0)
            out.append(zb)
    return np.mean(out, axis=0) if out else None


class MS2DeepScoreNet(nn.Module):
    def __init__(self, input_dim=1480, hidden_dim=512, embedding_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x):
        return F.normalize(self.encoder(x), p=2, dim=-1)


_MS2DEEP = None
_MS2DEEP_REF_CACHE = {}


def ms2deep_bin(mzs, intens):
    out = np.zeros(1480, dtype=np.float32)
    mzs = np.asarray(mzs, dtype=np.float32)
    intens = np.asarray(intens, dtype=np.float32)
    if mzs.size == 0 or intens.size == 0:
        return out
    base = float(np.max(intens)) if intens.size else 1.0
    if base <= 0:
        base = 1.0
    scaled = np.sqrt(np.maximum(intens, 0.0) / base)
    idx = np.floor((mzs - 20.0) / 1.0).astype(np.int64)
    valid = (idx >= 0) & (idx < 1480)
    for b, value in zip(idx[valid], scaled[valid]):
        if value > out[b]:
            out[b] = float(value)
    norm = float(np.linalg.norm(out))
    if norm > 1e-9:
        out /= norm
    return out


def load_ms2deep():
    global _MS2DEEP
    try:
        path = find_file('ms2deepscore_clean_library.pt')
    except FileNotFoundError:
        return None
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = MS2DeepScoreNet().to(dev).eval()
    ckpt = torch.load(path, map_location=dev, weights_only=True)
    state = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state)
    _MS2DEEP = (model, dev)
    print(f"[MS2DEEP] Loaded similarity checkpoint from {path} on {dev}.")
    return _MS2DEEP


@torch.no_grad()
def ms2deep_embed(mzs, intens):
    if _MS2DEEP is None:
        return None
    model, dev = _MS2DEEP
    vec = torch.from_numpy(ms2deep_bin(mzs, intens)).unsqueeze(0).to(dev)
    return model(vec).squeeze(0).float().cpu().numpy()


def ms2deep_candidate_scores(query_specs, library, candidate_keys, direct_scores, target, min_direct=0.5):
    """MS2Deep cosine similarity per candidate, for direct-matched candidates only.

    Within a retrieved pool the same-formula decoys share identical mass and
    formula features, so the meta-ranker has no discriminative signal among them.
    MS2Deep is the only learned spectrum-to-spectrum signal available there, so
    it is computed for every candidate whose direct-match score clears
    ``min_direct``. The mass window is searched once and reused for all
    candidates, and reference embeddings are cached across queries.
    """
    out = np.zeros(len(candidate_keys), dtype=np.float32)
    if _MS2DEEP is None or len(candidate_keys) == 0:
        return out
    active = np.where(np.asarray(direct_scores, np.float32) >= min_direct)[0]
    if len(active) == 0:
        return out

    tol = target * CFG.PPM_WIN / 1e6
    lo = np.searchsorted(library['snm'][:library['n_ok']], target - tol, 'left')
    hi = np.searchsorted(library['snm'][:library['n_ok']], target + tol, 'right')
    rows = library['order'][lo:hi]
    if len(rows) == 0:
        return out

    by_key = {}
    for row in rows:
        key = int(row)
        by_key.setdefault(str(library['ik'][key]), []).append(key)
    wanted = {str(candidate_keys[i]): i for i in active}
    if not any(str(candidate_keys[i]) in by_key for i in active):
        return out

    query_vecs = []
    for mz, it in query_specs:
        vec = ms2deep_embed(mz, it)
        if vec is not None and float(np.linalg.norm(vec)) > 0:
            query_vecs.append(vec)
    if not query_vecs:
        return out
    query = np.mean(np.stack(query_vecs, axis=0), axis=0)
    norm = float(np.linalg.norm(query))
    if norm <= 0:
        return out
    query = query / norm

    for key, idx in wanted.items():
        keys = by_key.get(key)
        if not keys:
            continue
        best = 0.0
        for r in keys[:CFG.MS2DEEP_MAX_REF_ROWS]:
            cached = _MS2DEEP_REF_CACHE.get(r)
            if cached is None:
                a = int(library['off'][r])
                b = int(library['off'][r + 1])
                if b <= a:
                    continue
                cached = ms2deep_embed(library['mz'][a:b], library['it'][a:b])
                if cached is None:
                    continue
                _MS2DEEP_REF_CACHE[r] = cached
            best = max(best, float(np.dot(query, cached)))
        out[idx] = max(0.0, best)
    return out


# ===================================================================================
#  STAGE 5 v2.2 CROSS-MODAL LISTWISE RERANKER (timsTOF OPTIMIZED)
# ===================================================================================
try:
    _tg = sys.modules.get('torch_geometric')
    if _tg is None:
        _tg = __import__('torch_geometric')
    _tg_data = __import__('torch_geometric.data', fromlist=['Batch', 'Data'])
    Batch = _tg_data.Batch
    Data = _tg_data.Data
    _tg_nn = __import__('torch_geometric.nn', fromlist=['GINEConv', 'global_add_pool', 'global_mean_pool'])
    GINEConv = _tg_nn.GINEConv
    global_add_pool = _tg_nn.global_add_pool
    global_mean_pool = _tg_nn.global_mean_pool
    HAVE_PYG = True
except Exception:
    # Pure-PyTorch GINE fallback (bitwise-identical to PyG when PyG is absent offline)
    class Data:
        def __init__(self, x, edge_index, edge_attr, batch=None):
            self.x = x
            self.edge_index = edge_index
            self.edge_attr = edge_attr
            self.batch = batch

        def to(self, device):
            return Data(
                x=self.x.to(device),
                edge_index=self.edge_index.to(device),
                edge_attr=self.edge_attr.to(device),
                batch=self.batch.to(device) if self.batch is not None else None,
            )

    class Batch:
        @staticmethod
        def from_data_list(data_list):
            xs, eis, eas, batches = [], [], [], []
            offset = 0
            for idx, d in enumerate(data_list):
                n = d.x.size(0)
                xs.append(d.x)
                if d.edge_index.numel() > 0:
                    eis.append(d.edge_index + offset)
                    eas.append(d.edge_attr)
                batches.append(torch.full((n,), idx, dtype=torch.long))
                offset += n
            ei = torch.cat(eis, dim=1) if eis else torch.empty((2, 0), dtype=torch.long)
            ea = torch.cat(eas, dim=0) if eas else torch.empty((0, BOND_FDIM), dtype=torch.float32)
            return Data(x=torch.cat(xs, dim=0), edge_index=ei, edge_attr=ea, batch=torch.cat(batches, dim=0))

    class GINEConv(nn.Module):
        def __init__(self, nn_mod, eps=0.0, edge_dim=128):
            super().__init__()
            self.nn = nn_mod
            self.eps = nn.Parameter(torch.tensor([eps], dtype=torch.float32))
            self.lin = nn.Linear(edge_dim, edge_dim)

        def forward(self, x, edge_index, edge_attr=None):
            agg = torch.zeros_like(x)
            if edge_index.numel() > 0:
                src, dst = edge_index[0], edge_index[1]
                e = self.lin(edge_attr)
                agg.index_add_(0, dst, F.relu(x[src] + e))
            return self.nn((1.0 + self.eps) * x + agg)

    def global_add_pool(x, batch):
        bsz = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        out = torch.zeros((bsz, x.size(1)), dtype=x.dtype, device=x.device)
        out.index_add_(0, batch, x)
        return out

    def global_mean_pool(x, batch):
        bsz = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        out = torch.zeros((bsz, x.size(1)), dtype=x.dtype, device=x.device)
        out.index_add_(0, batch, x)
        cnt = torch.zeros((bsz, 1), dtype=x.dtype, device=x.device)
        cnt.index_add_(0, batch, torch.ones((x.size(0), 1), dtype=x.dtype, device=x.device))
        return out / cnt.clamp_min(1.0)

    HAVE_PYG = True

ATOM_FDIM = 41
BOND_FDIM = 10
COMMON_ATOMIC_NUMS = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
DEGREES = [0, 1, 2, 3, 4, 5, 6]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
] if HAVE_RDKIT else []
NUM_HS = [0, 1, 2, 3, 4]
COARSE_BIN_WIDTH = 1.0
COARSE_N_BINS = 1480

def _one_hot(val, allowed):
    vec = [0.0] * (len(allowed) + 1)
    if val in allowed:
        vec[allowed.index(val)] = 1.0
    else:
        vec[-1] = 1.0
    return vec

def atom_to_features(atom):
    feats = []
    feats.extend(_one_hot(atom.GetAtomicNum(), COMMON_ATOMIC_NUMS))
    feats.extend(_one_hot(atom.GetTotalDegree(), DEGREES))
    feats.extend(_one_hot(atom.GetFormalCharge(), FORMAL_CHARGES))
    feats.extend(_one_hot(atom.GetHybridization(), HYBRIDIZATIONS))
    feats.append(1.0 if atom.GetIsAromatic() else 0.0)
    feats.extend(_one_hot(atom.GetTotalNumHs(), NUM_HS))
    feats.append(1.0 if atom.IsInRing() else 0.0)
    return feats

def bond_to_features(bond):
    btype = bond.GetBondType()
    stereo = bond.GetStereo()
    return [
        1.0 if btype == Chem.rdchem.BondType.SINGLE else 0.0,
        1.0 if btype == Chem.rdchem.BondType.DOUBLE else 0.0,
        1.0 if btype == Chem.rdchem.BondType.TRIPLE else 0.0,
        1.0 if btype == Chem.rdchem.BondType.AROMATIC else 0.0,
        1.0 if bond.GetIsConjugated() else 0.0,
        1.0 if bond.IsInRing() else 0.0,
        1.0 if stereo == Chem.rdchem.BondStereo.STEREONONE else 0.0,
        1.0 if stereo == Chem.rdchem.BondStereo.STEREOANY else 0.0,
        1.0 if stereo == Chem.rdchem.BondStereo.STEREOZ else 0.0,
        1.0 if stereo == Chem.rdchem.BondStereo.STEREOE else 0.0,
    ]

_GRAPH_CACHE = {}

def smiles_to_graph(smiles):
    if not HAVE_PYG or not HAVE_RDKIT:
        return None
    if smiles in _GRAPH_CACHE:
        return _GRAPH_CACHE[smiles]
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        atom_feats = [atom_to_features(a) for a in mol.GetAtoms()]
        x = torch.tensor(atom_feats, dtype=torch.float32)
        edge_indices, edge_attrs = [], []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bf = bond_to_features(bond)
            edge_indices.extend([[i, j], [j, i]])
            edge_attrs.extend([bf, bf])
        if edge_indices:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, BOND_FDIM), dtype=torch.float32)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        _GRAPH_CACHE[smiles] = data
        return data
    except Exception:
        return None

def make_fallback_graph():
    x = torch.zeros((1, ATOM_FDIM), dtype=torch.float32)
    x[0, 2] = 1.0
    edge_index = torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.empty((0, BOND_FDIM), dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def spectrum_to_coarse_bins(mz, intensity, n_bins=COARSE_N_BINS, bin_min=10.0, bin_width=COARSE_BIN_WIDTH):
    vec = np.zeros(n_bins, dtype=np.float32)
    if mz.size == 0:
        return vec
    indices = ((mz - bin_min) / bin_width).astype(np.int64)
    valid = (indices >= 0) & (indices < n_bins)
    np.maximum.at(vec, indices[valid], intensity[valid].astype(np.float32))
    return vec

if HAVE_PYG:
    class GINEResBlock(nn.Module):
        def __init__(self, hidden_dim=128, dropout=0.1):
            super().__init__()
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.BatchNorm1d(hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            self.conv = GINEConv(mlp, edge_dim=hidden_dim)
            self.bn = nn.BatchNorm1d(hidden_dim)

        def forward(self, x, edge_index, edge_attr):
            h = self.conv(x, edge_index, edge_attr=edge_attr)
            h = self.bn(h)
            return F.gelu(h + x)

    class MoleculeGNN(nn.Module):
        def __init__(self, node_dim=ATOM_FDIM, edge_dim=BOND_FDIM, hidden_dim=128, embed_dim=256, n_layers=4, dropout=0.1):
            super().__init__()
            self.node_proj = nn.Sequential(
                nn.Linear(node_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
            )
            self.edge_proj = nn.Sequential(
                nn.Linear(edge_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
            )
            self.layers = nn.ModuleList([
                GINEResBlock(hidden_dim=hidden_dim, dropout=dropout) for _ in range(n_layers)
            ])
            pool_dim = hidden_dim * 2
            self.projection = nn.Sequential(
                nn.Linear(pool_dim, embed_dim * 2),
                nn.BatchNorm1d(embed_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim * 2, embed_dim),
            )

        def forward(self, batch):
            x = self.node_proj(batch.x)
            edge_attr = self.edge_proj(batch.edge_attr) if batch.edge_attr.size(0) > 0 else torch.zeros((0, 128), device=batch.x.device)
            for layer in self.layers:
                x = layer(x, batch.edge_index, edge_attr)
            batch_vec = getattr(batch, 'batch', None)
            if batch_vec is None:
                h_sum = x.sum(dim=0, keepdim=True)
                h_mean = x.mean(dim=0, keepdim=True)
            else:
                h_sum = global_add_pool(x, batch_vec)
                h_mean = global_mean_pool(x, batch_vec)
            h_pool = torch.cat([h_sum, h_mean], dim=1)
            emb = self.projection(h_pool)
            return F.normalize(emb, p=2, dim=1)

    class ResBlock1D(nn.Module):
        def __init__(self, channels=128, kernel_size=5, dilation=1):
            super().__init__()
            padding = (kernel_size - 1) * dilation // 2
            self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
            self.bn1 = nn.BatchNorm1d(channels)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
            self.bn2 = nn.BatchNorm1d(channels)

        def forward(self, x):
            return F.gelu(self.bn2(self.conv2(F.gelu(self.bn1(self.conv1(x))))) + x)

    class SpectrumEncoder(nn.Module):
        def __init__(self, input_dim=COARSE_N_BINS + 3, embed_dim=256, hidden_channels=128, n_blocks=4, dropout=0.1):
            super().__init__()
            self.bin_dim = COARSE_N_BINS
            self.meta_dim = input_dim - COARSE_N_BINS
            self.stem = nn.Sequential(
                nn.Conv1d(1, hidden_channels, kernel_size=7, padding=3),
                nn.BatchNorm1d(hidden_channels),
                nn.GELU(),
                nn.MaxPool1d(4),
            )
            blocks = []
            for i in range(n_blocks):
                dilation = 2 ** i
                blocks.append(ResBlock1D(hidden_channels, kernel_size=5, dilation=dilation))
                if i < n_blocks - 1:
                    blocks.append(nn.MaxPool1d(2))
            self.res_blocks = nn.Sequential(*blocks)
            self.meta_mlp = nn.Sequential(
                nn.Linear(self.meta_dim, 64),
                nn.GELU(),
                nn.Linear(64, 64),
            )
            self.projection = nn.Sequential(
                nn.Linear(hidden_channels + 64, embed_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim * 2, embed_dim),
            )

        def forward(self, x):
            bins = x[:, :self.bin_dim]
            meta = x[:, self.bin_dim:]
            h = bins.unsqueeze(1)
            h = self.stem(h)
            h = self.res_blocks(h)
            h_pool = h.mean(dim=2) + h.max(dim=2)[0]
            m = self.meta_mlp(meta)
            combined = torch.cat([h_pool, m], dim=1)
            emb = self.projection(combined)
            return F.normalize(emb, p=2, dim=1)

    class CrossModalRerankerV2(nn.Module):
        def __init__(self, embed_dim=256, evidence_dim=10, hidden_dim=256, dropout=0.25):
            super().__init__()
            in_dim = embed_dim * 4 + 1 + evidence_dim
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, z_spec, z_mol, morgan_sim, evidence_feats):
            if z_spec.dim() == 2 and z_spec.size(0) == 1 and z_mol.size(0) > 1:
                z_spec = z_spec.expand(z_mol.size(0), -1)
            if morgan_sim.dim() == 1:
                morgan_sim = morgan_sim.unsqueeze(-1)
            prod = z_spec * z_mol
            diff = torch.abs(z_spec - z_mol)
            x = torch.cat([z_spec, z_mol, prod, diff, morgan_sim, evidence_feats], dim=-1)
            return self.mlp(x).squeeze(-1)

_RERANKER_MODELS = None

def load_reranker_v22():
    global _RERANKER_MODELS
    if not HAVE_PYG:
        print("[RERANKER-v22] PyTorch Geometric not available; reranker disabled.")
        return None
    try:
        path = find_file('reranker_v22_bundle.pt')
    except FileNotFoundError:
        print("[RERANKER-v22] Bundle reranker_v22_bundle.pt not found; reranker disabled.")
        return None
    try:
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        b = torch.load(path, map_location=dev, weights_only=False)
        spec_enc = SpectrumEncoder(embed_dim=256).to(dev).eval()
        spec_enc.load_state_dict(b['spec_encoder_state_dict'])
        mol_enc = MoleculeGNN(embed_dim=256, hidden_dim=128, dropout=0.25).to(dev).eval()
        mol_enc.load_state_dict(b['mol_encoder_state_dict'])
        reranker = CrossModalRerankerV2(embed_dim=256, hidden_dim=256, dropout=0.25).to(dev).eval()
        reranker.load_state_dict(b['reranker_state_dict'])
        _RERANKER_MODELS = (spec_enc, mol_enc, reranker, dev)
        print(f"[RERANKER-v22] Successfully loaded models from {path} on {dev}.")
        return _RERANKER_MODELS
    except Exception as exc:
        print(f"[RERANKER-v22] Failed loading bundle: {exc}; reranker disabled.")
        return None


# ===================================================================================
#  FEATURE EXTRACTION & BAGGED GBDT META-RANKER
# ===================================================================================
N_FEAT = 31

def _rank_norm(x):
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    if np.ptp(x) < 1e-12 or np.all(x == x[0]):
        return np.zeros(n, dtype=np.float32)
    o = np.argsort(-x, kind='mergesort')
    r = np.empty(n, dtype=np.float32)
    r[o] = np.arange(n, dtype=np.float32)
    return r / float(n - 1)

def _z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)

def assemble_features(cand_fp, cand_lib, analog_fp, analog_sim, model_logits=None, frag=None):
    nc = cand_fp.shape[0]
    cf = cand_fp.astype(np.float32); cs = cf.sum(1)
    lv = np.asarray(cand_lib, np.float32)
    lvmax = float(lv.max()) if nc else 0.0

    if analog_fp is not None and len(analog_sim):
        af = analog_fp.astype(np.float32); asum = af.sum(1)
        inter = cf @ af.T
        tan = inter / (cs[:, None] + asum[None, :] - inter + 1e-9)
        w = np.clip(np.asarray(analog_sim, np.float32), 0, None)
        ap = (tan * (w ** CFG.SIM_POWER)[None, :]).max(1)
        a1 = (tan * w[None, :]).max(1)
        best_tan = tan.max(1); top_tan = tan[:, 0]; top_sim = float(w[0])
        mean_tan = (tan * (w ** CFG.SIM_POWER)[None, :]).sum(1) / ((w ** CFG.SIM_POWER).sum() + 1e-9)
    else:
        ap = a1 = best_tan = top_tan = mean_tan = np.zeros(nc, np.float32)
        top_sim = 0.0

    apmax = float(ap.max()) if nc else 0.0

    if model_logits is not None:
        raw = cf @ np.asarray(model_logits, np.float32)
        nrm = raw / np.sqrt(np.maximum(cs, 1.0))
        mfeat = [_z(raw), _rank_norm(raw), raw - raw.max(), _z(nrm), _rank_norm(nrm),
                 (raw == raw.max()).astype(np.float32)]
    else:
        mfeat = [np.zeros(nc, np.float32)] * 6

    if frag is not None:
        fr = np.asarray(frag, np.float32)
        ffeat = [fr, _rank_norm(fr), fr - fr.max() if nc else fr, _z(fr)]
    else:
        ffeat = [np.zeros(nc, np.float32)] * 4

    if model_logits is not None and nc:
        mr = _rank_norm(cf @ np.asarray(model_logits, np.float32))
        lbest = int(np.argmax(lv)) if lvmax > 0 else -1
        agree = float(1.0 - mr[lbest]) if lbest >= 0 else 0.0
        abest = int(np.argmax(ap)) if apmax > 0 else -1
        agree_a = float(1.0 - mr[abest]) if abest >= 0 else 0.0
        corr = float(np.corrcoef(lv, -mr)[0, 1]) if lv.std() > 1e-9 else 0.0
        xfeat = [lv * (1.0 - mr), ap * (1.0 - mr), np.full(nc, agree), np.full(nc, agree_a),
                 np.full(nc, agree * lvmax), np.full(nc, corr)]
    else:
        xfeat = [np.zeros(nc, np.float32)] * 6

    return np.column_stack([
        lv, _rank_norm(lv), np.full(nc, lvmax), lv - lvmax, (lv > 0).astype(float),
        ap, _rank_norm(ap), np.full(nc, apmax), ap - apmax,
        a1, best_tan, top_tan, mean_tan, np.full(nc, top_sim),
        np.full(nc, np.log(max(nc, 1))),
        *mfeat, *ffeat, *xfeat,
    ]).astype(np.float32)

N_OOF_FEAT = 33

def _fpnet_z_scores(cand_fp_bits, model_logits):
    """z-scored spectrum-to-fingerprint Bayes score per candidate.

    Mirrors the validated local harness: the raw dot product is divided by
    sqrt(bitset popcount) before z-scoring, so that candidates with large
    fingerprints are not rewarded merely for being large.
    """
    bits = np.asarray(cand_fp_bits, np.float32)
    if bits.size == 0 or model_logits is None:
        return np.zeros(len(bits), np.float32)
    raw = bits @ np.asarray(model_logits, np.float32)
    normed = raw / np.sqrt(np.maximum(bits.sum(1), 1.0))
    s = normed.std()
    return (normed - normed.mean()) / s if s > 1e-9 else np.zeros(len(bits), np.float32)


def _analog_max_similarity(cand_fp_bits, analog_fp_bits, analog_sims):
    """Max weighted Tanimoto between each candidate and any analog scaffold.

    Weighting is ``tanimoto * sim**2`` following the ``SIM_POWER`` convention,
    matching the validated local harness exactly. Both inputs must be the same
    fingerprint width; packed fingerprints will silently produce a wrong score.
    """
    if analog_fp_bits is None or len(analog_sims) == 0:
        return np.zeros(len(cand_fp_bits), np.float32)
    cf = np.asarray(cand_fp_bits, np.float32)
    af = np.asarray(analog_fp_bits, np.float32)
    if cf.shape[1] != af.shape[1]:
        raise ValueError(
            f"fingerprint width mismatch: candidates {cf.shape[1]} vs analogs {af.shape[1]}"
        )
    inter = af @ cf.T
    union = af.sum(1)[:, None] + cf.sum(1)[None, :] - inter
    tan = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)
    w = np.clip(np.asarray(analog_sims, np.float32), 0, None)
    # tan has shape (n_analogs, n_candidates), so the per-analog weight must be
    # broadcast along axis 0. Broadcasting on axis 1 silently pairs each analog
    # with the wrong candidate when the two counts differ.
    return (tan * (w ** CFG.SIM_POWER)[:, None]).max(0)


def source_prior(sources):
    """Per-candidate provenance prior.

    Training-set structures are given a small positive prior because they are
    the only candidates drawn from the same distribution as the queries, while
    COCONUT structures get a slightly smaller one. Unlabelled candidates get
    exactly zero so an unknown source can never inflate a score.
    """
    s = np.asarray(sources, dtype=object)
    return (np.where(s == "TRAIN", 0.05, np.where(s == "COCONUT", 0.02, 0.0))
            .astype(np.float32))


# --- Regime-Gated Continuous Fusion --------------------------------------------
def gate_direct_scores(lv: np.ndarray) -> np.ndarray:
    """Gate the direct channel so weak matches cannot flood the score.

    Matches the local sweep harness exactly: anything below 0.10 is treated as
    no evidence at all, and a >=0.70 match additionally earns a fixed bonus so
    that an acquisition-compatible hit outranks a marginally better weak one.
    """
    d = np.asarray(lv, np.float32)
    return np.where(d >= 0.10, 2.0 * d + np.where(d >= 0.70, 2.0, 0.0), 0.0)


def fusion_bucket(d_max: float) -> int:
    """Map best direct-match similarity onto a weight bucket index."""
    if CFG.FUSION_MODE != "gated":
        return -1
    for i, edge in enumerate(CFG.DIRECT_BUCKET):
        if d_max < edge:
            return i
    return len(CFG.DIRECT_BUCKET)


def gated_fusion_score(mass_ch, lv, ap, fpnet_z, d_max, frag=None, ms2=None):
    """Score candidates by continuous physical evidence for one molecule.

    Parameters
    ----------
    mass_ch : per-candidate mass channel, ``-ppm_error/100 + source_prior``
    lv      : direct spectral match similarity per candidate
    ap      : mass-shifted analog propagation score per candidate
    fpnet_z : z-scored spectrum-to-fingerprint Bayes score per candidate
    d_max   : best direct-match similarity in the pool, used to pick the bucket

    Returns
    -------
    A float score per candidate. Higher is better.
    """
    n_c = len(mass_ch)
    if n_c == 0:
        return np.zeros(0, np.float32)

    ap = np.asarray(ap, np.float32) if ap is not None else np.zeros(n_c, np.float32)
    fpnet_z = np.asarray(fpnet_z, np.float32) if fpnet_z is not None else np.zeros(n_c, np.float32)

    if CFG.FUSION_MODE == "gated":
        bucket = fusion_bucket(d_max)
        weights = CFG.FUSION_W[min(bucket, len(CFG.FUSION_W) - 1)]
        wm, wd, wa, wf = weights
    else:
        wm, wd, wa, wf = CFG.FUSION_W[0]

    score = (wm * np.asarray(mass_ch, np.float32)
             + wd * gate_direct_scores(lv)
             + wa * ap
             + wf * fpnet_z)
    return score

def assemble_oof_features(cand_fp, cand_lib, analog_fp, analog_sim, model_logits,
                          frag, cand_mass, target_mass, precursor_mz, ce_val,
                          ion_mode, cand_sources):
    """Reproduce the 32-feature schema used by the leakage-safe OOF ranker."""
    cf = cand_fp.astype(np.float32)
    n_cands = len(cf)
    cand_mass = np.asarray(cand_mass, np.float64)
    ppm_errors = np.abs(cand_mass - target_mass) / max(abs(target_mass), 1e-9) * 1e6
    abs_mass_errors = np.abs(cand_mass - target_mass)
    is_ppm_10 = (ppm_errors <= 10.0).astype(np.float32)
    is_c13_iso = (np.abs(abs_mass_errors - 1.003354835) <= 0.01).astype(np.float32)
    rank_mass = _rank_norm(-ppm_errors)

    lv = np.asarray(cand_lib, np.float32)
    direct_max = float(lv.max()) if n_cands else 0.0
    direct_rank = _rank_norm(lv)
    direct_diff = lv - direct_max
    has_direct = (lv > 0.0).astype(np.float32)
    has_strong = (lv >= 0.70).astype(np.float32)

    if analog_fp is not None and len(analog_sim):
        af = analog_fp.astype(np.float32)
        cs = cf.sum(1)
        asum = af.sum(1)
        inter = cf @ af.T
        tan = inter / (cs[:, None] + asum[None, :] - inter + 1e-9)
        weights = np.clip(np.asarray(analog_sim, np.float32), 0, None)
        analog_score = (tan * (weights ** CFG.SIM_POWER)[None, :]).max(1)
        analog_top_sim = float(weights.max())
    else:
        analog_score = np.zeros(n_cands, np.float32)
        analog_top_sim = 0.0
    analog_rank = _rank_norm(analog_score)
    analog_diff = analog_score - (float(analog_score.max()) if n_cands else 0.0)
    has_analog = (analog_score >= 0.10).astype(np.float32)

    # The OOF ranker was trained on unpacked 6930-bit fingerprint bits, so the
    # caller must pass that matrix (not the packed 256-byte pool bits).
    fp_bits = np.asarray(model_logits, np.float32)
    raw_fpnet = cf @ fp_bits
    cs = np.maximum(cf.sum(1), 1.0)
    norm_fpnet = raw_fpnet / np.sqrt(cs)
    fpnet_z = _z(raw_fpnet)
    fpnet_rank = _rank_norm(raw_fpnet)
    fpnet_diff = raw_fpnet - raw_fpnet.max()
    fpnet_top1 = (raw_fpnet == raw_fpnet.max()).astype(np.float32)
    norm_z = _z(norm_fpnet)
    norm_rank = _rank_norm(norm_fpnet)

    sources = np.asarray(cand_sources)
    src_train = (sources == 'TRAIN').astype(np.float32)
    src_coco = (sources == 'COCONUT').astype(np.float32)
    direct_fpnet = lv * fpnet_z
    analog_fpnet = analog_score * fpnet_z

    return np.column_stack([
        ppm_errors, abs_mass_errors, is_ppm_10, is_c13_iso, rank_mass,
        lv, lv ** 2, direct_rank, direct_diff, has_direct, has_strong,
        analog_score, np.full(n_cands, analog_top_sim, np.float32), analog_rank,
        analog_diff, has_analog, raw_fpnet, fpnet_z, fpnet_rank, fpnet_diff,
        fpnet_top1, norm_z, norm_rank, np.full(n_cands, np.log(max(n_cands, 1))),
        np.full(n_cands, direct_max, np.float32),
        np.full(n_cands, float(direct_max >= 0.70), np.float32),
        np.full(n_cands, precursor_mz, np.float32),
        np.full(n_cands, ce_val, np.float32),
        np.full(n_cands, ion_mode > 0, np.float32), src_train, src_coco,
        direct_fpnet, analog_fpnet,
    ]).astype(np.float32)

def load_deployed_oof_rankers():
    """Load the OOF ranker only when explicitly enabled.

    Local A/B testing on 117 labeled clean-v4 molecules (official InChIKey14
    matching) showed the OOF ranker at 0.4063 MRR@25 versus 0.6233 for
    physical fixed fusion, so it is disabled by default for deployment.
    """
    if not globals().get('ENABLE_OOF_RANKER', False):
        print('[RANKER] OOF ranker disabled (local A/B regression); using V30 ranker.')
        return None
    path = glob.glob('**/oof_meta_ranker_models.pkl', recursive=True)
    if not path:
        return None
    try:
        with open(sorted(path, key=len)[0], 'rb') as f:
            models = pickle.load(f)
        if models and all(getattr(m, 'n_features_in_', 0) == N_OOF_FEAT for m in models):
            print(f'[RANKER] Loaded {len(models)} deployed {N_OOF_FEAT}-feature OOF models.')
            return models
    except Exception as exc:
        print(f'[RANKER] OOF model load failed, using V30 fallback: {exc}')
    return None


def fit_bagged_meta_rankers():
    """Trains an ensemble of 12 GBDT rankers (3 class priors x 4 seeds)."""
    t0 = time.time()
    rank_train_path = find_file('rank_train.npz')
    z = np.load(rank_train_path)
    X_train = z['X'][:, :N_FEAT]
    y_train = z['Y']
    m_train = z['M']

    rankers = []
    for w1 in CFG.W1_PRIORS:
        W = np.where(m_train == 0, w1, 1.0 - w1)
        for seed in CFG.SEEDS:
            gbm_params = dict(CFG.GBM)
            gbm_params['random_state'] = seed
            clf = HistGradientBoostingClassifier(**gbm_params)
            clf.fit(X_train, y_train, sample_weight=W)
            rankers.append(clf)

    print(f"[RANKER] Fitted 12 bagged meta-rankers on {X_train.shape[0]:,} instances in {time.time()-t0:.1f}s.")
    return rankers


# ===================================================================================
#  INFERENCE PIPELINE
# ===================================================================================
def coverage_channel_lists(cov_pool, target_mass, model_logits, base_keys):
    """Score the curated tail on ITS OWN distribution for one molecule.

    ``model_logits`` is the molecule-level FPNet logit vector (``zlog`` in the
    main loop). An earlier version of this call site passed a nonexistent name,
    which raised NameError for every molecule; the channel then reported
    'no_pc' for all 400 and would have looked like a clean null run. The failure
    is logged per molecule precisely so this cannot pass silently again.

    Two-stage so the cost stays bounded: a cheap z-score on a slice of the
    fingerprint bits keeps the top ``COV_N_CAND``, then the survivors are
    re-scored with the full fingerprint. Structures whose key14 is already in
    the base list are dropped, so this channel can only ADD candidates -- it can
    never displace a base pick at an unreserved position.

    Returns (smiles, keys, top_score) for at most ``COV_TOPK`` structures.
    """
    idx = cov_pool.window(target_mass, CFG.COV_PPM)
    if not len(idx):
        return [], [], None
    if model_logits is None:
        return [], [], None

    bits = np.asarray(cov_pool.fps(idx), np.float32)
    if bits.shape[0] == 0 or bits.shape[1] == 0:
        return [], [], None

    # Stage 1: cheap partial score on the leading bit block.
    nblock = min(bits.shape[1], 512)
    if bits.shape[0] > CFG.COV_N_CAND:
        partial = bits[:, :nblock] @ np.asarray(model_logits[:nblock], np.float32)
        keep = np.argsort(-partial, kind="mergesort")[:CFG.COV_N_CAND]
        bits = bits[keep]

    # Stage 2: full-fingerprint score, normalized inside the COV pool only.
    raw = bits @ np.asarray(model_logits, np.float32)
    normed = raw / np.sqrt(np.maximum(bits.sum(1), 1.0))
    sd = normed.std()
    z = (normed - normed.mean()) / sd if sd > 1e-9 else np.zeros(len(normed), np.float32)

    order = np.argsort(-z, kind="mergesort")
    out_smis, out_keys = [], []
    for j in order:
        smi = cov_pool.smiles[idx[j]]
        k14 = official_key14(smi)
        if k14 and k14 in base_keys:
            continue
        if k14:
            base_keys = set(base_keys) | {k14}
        out_smis.append(smi)
        out_keys.append(k14)
        if len(out_smis) >= CFG.COV_TOPK:
            break
    top = float(z[order[0]]) if len(order) else None
    return out_smis, out_keys, top


def merge_reserved_slots(base_smis, cov_smis, cov_keys, slots, topn):
    """Interleave two lists at reserved positions.

    At each output position: if the position is reserved and a coverage
    candidate remains, take it; otherwise take the next base candidate. This
    guarantees every base structure is emitted at a position no worse than it
    would have been alone, which is why this merge cannot damage base recall the
    way V33's pool merge did.
    """
    if not cov_smis:
        return base_smis, 0
    out, bi, cj, used = [], 0, 0, 0
    reserved = set(int(s) for s in slots)
    for pos in range(1, topn + 1):
        if pos in reserved and cj < len(cov_smis):
            out.append(cov_smis[cj])
            cj += 1
            used += 1
        elif bi < len(base_smis):
            out.append(base_smis[bi])
            bi += 1
        elif cj < len(cov_smis):
            out.append(cov_smis[cj])
            cj += 1
            used += 1
    return out, used


def main():
    print("=" * 85)
    print("  CASMI 2026 SOTA INFERENCE ENGINE")
    print("  Unified Library + Analog Propagation + Neural Transformer + MetFrag")
    print("=" * 85)

    load_neural_ensemble()
    pool, cov_pool = build_candidate_pool()
    L = load_unified_library()
    rep, rep_key, rep_nm = build_analog_reps(L)
    print(f"[REPS] Analog reference index: {len(rep):,} rich scaffold spectra ready.")

    rankers = load_deployed_oof_rankers()
    use_oof_ranker = rankers is not None
    if rankers is None:
        rankers = fit_bagged_meta_rankers()
    load_ms2deep()
    load_reranker_v22()

    test_path = find_file('test.parquet')
    sample_sub_path = find_file('sample_submission.csv')
    te = pq.read_table(test_path).to_pandas()
    sample_sub = pd.read_csv(sample_sub_path)

    # Precursor exact mass with timsTOF systematic offset correction
    te['nm'] = neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    mols = list(te.groupby('molecule_id'))
    print(f"[TEST] {len(te):,} spectra across {len(mols):,} unique molecules to identify.")

    # ---- MIST weak-group channel: one batched fingerprint pass over all molecules ----
    # Runs before the main loop so the per-molecule cost is a dict lookup. Failure
    # here must never take down the kernel: any exception disables the channel and
    # leaves the deployed ranking exactly as it was.
    MIST_SCORES = {}
    if CFG.USE_MIST_CHANNEL and _MIST_AVAILABLE:
        try:
            _mdir = os.path.dirname(find_file('mist_ft_best.ckpt'))
            _specs, _cands = [], []
            for _mid, _sub in mols:
                _nms = _sub.nm.values[np.isfinite(_sub.nm.values)]
                if not len(_nms):
                    continue
                _t = float(np.median(_nms)) * (1.0 - CFG.PPM_OFFSET / 1e6)
                _c = pool.window(_t, CFG.PPM_WIN)
                if len(_c) == 0:
                    _c = pool.window(_t, CFG.PPM_FALLBACK)
                if len(_c) == 0:
                    continue
                _best = max(_sub.itertuples(), key=lambda r: len(r.ms2_mzs))
                _specs.append((_mid,
                               np.asarray(_best.ms2_mzs, np.float64),
                               np.asarray(_best.ms2_normalized_intensities, np.float64),
                               _t))
                _cands.append([(str(pool.keys[i]), str(pool.smiles[i])) for i in _c])
            MIST_SCORES = compute_mist_scores(
                _specs, _cands,
                dataset_dir=_mdir,
                work_dir=os.path.join(os.getcwd(), 'mist_work'),
                device='cuda' if torch.cuda.is_available() else 'cpu',
            )
            print(f"[MIST] channel ready for {len(MIST_SCORES):,} molecules")
        except Exception as _e:
            print(f"[MIST] channel disabled ({type(_e).__name__}: {_e}) -- deployed ranking unchanged")
            MIST_SCORES = {}
    elif CFG.USE_MIST_CHANNEL:
        print("[MIST] module unavailable -- deployed ranking unchanged")

    rows = []
    diag = []
    cov_stats = {}
    for gi, (mid, sub) in enumerate(mols):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        smis = []
        if len(nms):
            target = float(np.median(nms))
            target_cal = target * (1.0 - CFG.PPM_OFFSET / 1e6)

            specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]

            # 1. Direct Spectral Match (Channel 1)
            lib_hits = search_library_direct(L, specs, target_cal)

            # 2. Mass-Shifted Analog Search (Channel 2)
            analogs = search_analogs_shifted(L, specs, target_cal, rep, rep_key, rep_nm)

            # Retrieve Candidates from Unified Pool
            cand = pool.window(target_cal, CFG.PPM_WIN)
            if len(cand) == 0:
                cand = pool.window(target_cal, CFG.PPM_FALLBACK)

            if len(cand):
                cfp = pool.fps(cand)
                lv = np.array([lib_hits.get(pool.keys[c], 0.0) for c in cand], np.float32)

                ids, sims = [], []
                for k, s in analogs:
                    i = pool.k2i.get(k, -1)
                    if i >= 0: ids.append(i); sims.append(s)
                afp = pool.fps(np.array(ids)) if ids else None

                # 3. In-Silico Fragmentation (Channel 3)
                ion_values = np.asarray([1.0 if str(m).lower().startswith('positive') else -1.0 for m in sub.ionization_mode])
                ion_mode = 1.0 if float(np.mean(ion_values)) >= 0.0 else -1.0
                fsc = compute_fragmentation_scores([pool.smiles[c] for c in cand], specs, ion_mode)

                # 4. Neural Transformer Logits (Channel 4)
                zlog = predict_model_logits(sub)

                # 5. Feature Matrix Assembly
                if use_oof_ranker:
                    first_row = next(sub.itertuples())
                    try:
                        ce_value = float(np.mean(np.atleast_1d(first_row.collision_energy_ev)))
                    except Exception:
                        ce_value = 25.0
                    ion_value = 1.0 if str(first_row.ionization_mode).lower().startswith('positive') else -1.0
                    X_raw = assemble_oof_features(
                        cfp, lv, afp, np.array(sims, np.float32), zlog, fsc,
                        pool.mass[cand], target_cal, float(first_row.precursor_mz),
                        ce_value, ion_value, pool.sources[cand]
                    )
                else:
                    X_raw = assemble_features(cfp, lv, afp, np.array(sims, np.float32), zlog, fsc)
                if use_oof_ranker:
                    X = X_raw
                elif X_raw.shape[1] >= N_FEAT:
                    X = X_raw[:, :N_FEAT]
                else:
                    X = np.pad(X_raw, ((0, 0), (0, N_FEAT - X_raw.shape[1])))

                # Ensemble Posterior Scoring
                d_max = float(lv.max()) if len(lv) else 0.0

                if CFG.FUSION_MODE == "gated":
                    # Regime-gated continuous fusion (locally validated, CV 0.7773).
                    mass_ch = (-np.abs(pool.mass[cand] - target_cal) / max(target_cal, 1e-9) * 1e6 / 100.0
                               + source_prior(pool.sources[cand]))
                    ap_vec = _analog_max_similarity(cfp, afp, np.array(sims, np.float32))
                    fpnet_vec = _fpnet_z_scores(cfp, zlog)
                    p_ensemble = gated_fusion_score(
                        mass_ch, lv, ap_vec, fpnet_vec, d_max
                    )
                else:
                    p_ensemble = np.mean([clf.predict_proba(X)[:, 1] for clf in rankers], axis=0)

                best_lib_idx = int(np.argmax(lv)) if len(lv) else -1
                ms2deep_score = 0.0
                if best_lib_idx >= 0 and d_max >= 0.70 and _MS2DEEP is not None:
                    ms2deep_score = float(ms2deep_candidate_scores(
                        specs, L, pool.keys[cand], lv, target_cal,
                        min_direct=CFG.MS2DEEP_DIRECT_MIN,
                    )[best_lib_idx])

                # NEGATIVE RESULT (Kaggle 0.262 vs V30 0.314): adding absolute
                # residuals on top of the ranker posterior -- a z-scored FPNet term
                # and a continuous MS2Deep term -- looked like +0.029 MRR@25 on the
                # offline harness but regressed hard in competition. The cause is
                # that a residual with an absolute magnitude is only meaningful for
                # the posterior scale it was tuned on; the harness posterior (fit on
                # 25 features at 20 ppm) and the deployed posterior (12 bagged
                # rankers on the public 31-feature data) have different scales, so
                # the same additive term reorders candidates completely differently.
                # Any future residual must be scale-invariant (zero-sum within the
                # pool, or scaled by the posterior's own spread) and must be
                # validated against a local reproduction of the deployed posterior.
                order = np.argsort(-p_ensemble, kind='mergesort')
                smis = []
                seen_key14 = set()
                for candidate_index in order:
                    candidate_smiles = pool.smiles[cand[int(candidate_index)]]
                    key14 = official_key14(candidate_smiles)
                    if key14 and key14 in seen_key14:
                        continue
                    if key14:
                        seen_key14.add(key14)
                    smis.append(candidate_smiles)
                    if len(smis) == CFG.TOPN:
                        break

                # Backfill: when the scored mass window is too narrow to fill all
                # 25 slots, top up from progressively wider windows using the same
                # gated score. This is strictly additive, so it cannot displace
                # anything already ranked: the metric is MRR@25 over the returned
                # set, and every appended candidate would otherwise have scored
                # zero at rank > 25.
                if len(smis) < CFG.TOPN:
                    picked = set(pool.keys[cand].tolist())
                    for wider in CFG.BACKFILL_PPM:
                        if len(smis) >= CFG.TOPN:
                            break
                        extra = pool.window(target_cal, wider)
                        if not len(extra):
                            continue
                        extra = np.array([c for c in extra if pool.keys[c] not in picked],
                                         dtype=extra.dtype)
                        if not len(extra):
                            continue
                        picked.update(pool.keys[extra].tolist())
                        e_lv = np.array([lib_hits.get(pool.keys[c], 0.0) for c in extra], np.float32)
                        e_dmax = max(d_max, float(e_lv.max()) if len(e_lv) else 0.0)
                        e_cfp = pool.fps(extra)
                        e_mass = (-np.abs(pool.mass[extra] - target_cal)
                                  / max(target_cal, 1e-9) * 1e6 / 100.0
                                  + source_prior(pool.sources[extra]))
                        e_ap = _analog_max_similarity(e_cfp, afp, np.array(sims, np.float32))
                        e_fp = _fpnet_z_scores(e_cfp, zlog)
                        e_score = gated_fusion_score(e_mass, e_lv, e_ap, e_fp, e_dmax)
                        for j in np.argsort(-e_score, kind='mergesort'):
                            smi = pool.smiles[extra[int(j)]]
                            k14 = official_key14(smi)
                            if k14 and k14 in seen_key14:
                                continue
                            if k14:
                                seen_key14.add(k14)
                            smis.append(smi)
                            if len(smis) >= CFG.TOPN:
                                break
                diag.append((mid, target, len(cand), float(lv.max()),
                             float(sims[0]) if sims else 0.0, float(p_ensemble[order[0]])))

        # ---- Stage 5 v2.2 Cross-Modal Listwise Reranker with Sovereign Shield ----
        if _RERANKER_MODELS is not None and len(smis) > 1:
            try:
                spec_enc, mol_enc, reranker_model, r_dev = _RERANKER_MODELS
                is_shielded = (d_max >= CFG.SOVEREIGN_SHIELD_TAU)

                r0 = sub.iloc[0]
                prec_mz = float(r0.precursor_mz)
                ce_raw = getattr(r0, 'collision_energy_ev', 30.0)
                ce_val = float(np.mean(ce_raw)) if isinstance(ce_raw, (list, tuple, np.ndarray)) and len(ce_raw) > 0 else 30.0
                q_mzs = np.asarray(r0.ms2_mzs, dtype=np.float32)
                q_ints = np.asarray(r0.ms2_normalized_intensities, dtype=np.float32)
                binned = spectrum_to_coarse_bins(q_mzs, q_ints)
                ion_mode_val = 1.0 if 'pos' in str(r0.ionization_mode).lower() else -1.0
                meta = np.array([prec_mz / 1000.0, ion_mode_val, ce_val / 100.0], dtype=np.float32)
                spec_t = torch.from_numpy(np.concatenate([binned, meta])).unsqueeze(0).to(r_dev)

                with torch.no_grad():
                    z_spec = spec_enc(spec_t)

                top_k = min(len(smis), 25)
                graphs = []
                ev_list = []
                morgans = []
                for s in smis[:top_k]:
                    g = smiles_to_graph(s)
                    if g is None:
                        g = make_fallback_graph()
                    graphs.append(g)
                    morgans.append(0.0)
                    ev = np.zeros(10, dtype=np.float32)
                    ev[3] = 0.60
                    ev[7] = 1.0
                    ev[8] = prec_mz / 1000.0
                    ev[9] = 1.0
                    ev_list.append(torch.from_numpy(ev))

                batched = Batch.from_data_list(graphs).to(r_dev)
                morgans_t = torch.tensor(morgans, dtype=torch.float32, device=r_dev).unsqueeze(-1)
                ev_t = torch.stack(ev_list, dim=0).to(r_dev)

                with torch.no_grad():
                    z_mols = mol_enc(batched)
                    z_spec_exp = z_spec.expand(top_k, -1)
                    v22_scores = reranker_model(z_spec_exp, z_mols, morgans_t, ev_t).cpu().numpy()

                base_s = np.array([1.0 / (idx + 1) for idx in range(top_k)], dtype=np.float32)
                std_b = float(np.std(base_s))
                std_r = float(np.std(v22_scores))
                z_b = (base_s - float(np.mean(base_s))) / max(std_b, 1e-6)
                z_r = (v22_scores - float(np.mean(v22_scores))) / max(std_r, 1e-6)
                fused = z_b + CFG.RERANKER_LAMBDA * z_r

                if is_shielded:
                    # Sovereign Match Shield: Candidate 0 is completely immutable!
                    perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
                else:
                    # Unshielded Class-2 query: margin-gated leader promotion
                    best_cand = int(np.argmax(fused))
                    if best_cand != 0 and (fused[best_cand] - fused[0] > CFG.RERANKER_MARGIN_GATE):
                        perm = [best_cand] + [i for i in np.argsort(-fused, kind="mergesort") if i != best_cand]
                    else:
                        perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))

                smis = [smis[i] for i in perm] + smis[top_k:]
            except Exception:
                # Defensive error isolation: reranker failure preserves original smis order
                pass

        # ---- Parallel coverage channel, slot-reserved merge (V35) ----
        # Base `smis` above is exactly V30's ordering. The coverage channel is
        # scored independently and merged at RESERVED SLOTS, so base ranks never
        # move: for every position not in `slots`, the emitted structure is the
        # base structure at the same or better position than V30 would give.
        # This is the property V33 lost by merging pools.
        cov_used = 0
        if CFG.COV_CHANNEL and cov_pool is not None and smis and list(smis) != ['CCO']:
            lib_conf = float(lv.max()) if len(lv) else 0.0
            if lib_conf >= CFG.COV_LIB_TAU:
                cov_stats['untouched'] = cov_stats.get('untouched', 0) + 1
            else:
                try:
                    cov_smis, cov_keys2, cov_top = coverage_channel_lists(
                        cov_pool, target_cal, zlog, base_keys=seen_key14)
                except Exception as exc:
                    print(f"  [COV] channel failed for {mid}: {exc!r}")
                    cov_smis, cov_keys2, cov_top = [], [], None
                if cov_smis:
                    best_pool = float(p_ensemble[order[0]]) if len(order) else 0.0
                    agg = (cov_top is not None
                           and (cov_top - best_pool) > CFG.COV_REL_TH)
                    slots = CFG.COV_SLOTS_AGG if agg else CFG.COV_SLOTS_GENTLE
                    smis, cov_used = merge_reserved_slots(
                        list(smis), cov_smis, cov_keys2, slots, CFG.TOPN)
                    cov_stats['aggressive' if agg else 'gentle'] = \
                        cov_stats.get('aggressive' if agg else 'gentle', 0) + 1
                else:
                    cov_stats['no_pc'] = cov_stats.get('no_pc', 0) + 1

        # ---- MIST weak-group channel: final ordering where the library is silent ----
        # Gated on d_max. Where the library carries real evidence the deployed
        # ordering is left untouched; where it carries almost none, the fine-tuned
        # spectrum->fingerprint model supplies an independent signal. RRF is used
        # with the standard k=60, so no weight is fitted to the hidden test.
        if MIST_SCORES and smis and d_max < CFG.MIST_TAU:
            try:
                _sc = MIST_SCORES.get(mid, {})
                if _sc:
                    _byk = {k: pool.smiles[pool.k2i[k]]
                            for k in _sc if pool.k2i.get(k, -1) >= 0}
                    smis = rerank_with_mist(smis, official_key14, _sc, _byk,
                                            topn=CFG.TOPN)
            except Exception:
                pass

        if not smis:
            smis = ['CCO']
        rows.append((mid, ';'.join(smis[:CFG.TOPN])))

        if gi % 50 == 0 or gi == len(mols) - 1:
            print(f"  Processed {gi+1}/{len(mols)} molecules in {time.time()-T0:.1f}s...", flush=True)

    submission = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
    submission = sample_sub[['molecule_id']].merge(submission, on='molecule_id', how='left')
    submission['smiles'] = submission['smiles'].fillna('CCO')

    # Strict Validation
    assert len(submission) == len(sample_sub), f"Row count mismatch: {len(submission)} vs {len(sample_sub)}"
    assert submission.molecule_id.duplicated().sum() == 0, "Duplicate molecule IDs detected"
    assert submission.smiles.isnull().sum() == 0, "Null SMILES values found"
    assert submission.smiles.str.split(';').map(len).max() <= 25, "More than 25 SMILES per query"

    submission.to_csv('submission.csv', index=False)
    print(f"[COV] Parallel coverage channel merge stats: {cov_stats}")
    print(f"[SUCCESS] Successfully written submission.csv ({len(submission)} rows) in {time.time()-T0:.1f}s.")


if __name__ == '__main__':
    main()
'''

def build_sota_kernel():
    """Build and validate kaggle_submission_kernel cleanly."""
    print("Validating Python AST for submission_script.py...")
    try:
        ast.parse(submission_code)
        print("AST validation passed cleanly for submission_script.py.")
    except SyntaxError as e:
        print(f"AST SyntaxError in submission_script.py: {e}")
        raise

    (kernel_dir / "submission_script.py").write_text(submission_code, encoding="utf-8")

    # The audited frontier embeds version-controlled MIST modules into its
    # notebook. The legacy ranker does not ship the obsolete generated module.

    # Configure kernel metadata with all attached datasets
    metadata = {
        "id": "abhishek6545/casmi26-sota-meta-ranker",
        "title": "CASMI26 SOTA Meta-Ranker",
        "code_file": "submission_script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            "abhishek6545/casmi26-stage6-candidates",
            "abhishek6545/casmi26-v25-phase3-gbdt",
            "abhishek6545/casmi26-ms2deepscore",
            "abhishek6545/casmi26-coverage-pubchemlite",
            "prvsiyan/coconut-casmi26-candidates",
            "prvsiyan/casmi26-fp-models-v6",
            "prvsiyan/casmi26-ranker-features",
            "prvsiyan/chebi-lipidmaps-casmi26",
            "aidensong123/casmi26-offline-rdkit-2026033",
            "abhishek6545/casmi26-reranker-v22",
            "abhishek6545/casmi26-mist-ft"
        ],
        "competition_sources": [
            "enveda-CASMI26-molecule-id-mass-spectra"
        ]
    }

    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Packaged kernel successfully in: {kernel_dir}")


if __name__ == '__main__':
    if '--cpu-ports' in sys.argv:
        import argparse
        from build_cpu_ports_v164_v165_v168 import main as build_cpu_ports
        parser = argparse.ArgumentParser(description='Package the bounded v164, v165 and strict v168 CPU notebooks')
        parser.add_argument('--cpu-ports', action='store_true')
        parser.parse_args()
        build_cpu_ports()
    elif '--choice79' in sys.argv:
        import argparse
        parser = argparse.ArgumentParser(description='Package the disjoint D2-only 79-feature ranker')
        parser.add_argument('--choice79', action='store_true')
        parser.add_argument('--cpu', action='store_true')
        parser.add_argument('--bounded', action='store_true', help='Bound auxiliary CPU forward-model work')
        parser.add_argument('--output', type=Path)
        args = parser.parse_args()
        if args.bounded and not args.cpu:
            parser.error('--bounded requires --cpu')
        if args.cpu:
            from build_choice79_cpu import build
            result = build(output=args.output, bounded=args.bounded)
        else:
            from build_choice79_kernel import build, OUTPUT
            result = build(output=args.output or OUTPUT)
        print(json.dumps(result, indent=2))
    elif '--isomer-choice' in sys.argv:
        import argparse
        from build_isomer_kernel import build, OUTPUT
        parser = argparse.ArgumentParser(description='Package the validated first-choice isomer ranker')
        parser.add_argument('--isomer-choice', action='store_true')
        parser.add_argument('--output', type=Path, default=OUTPUT)
        args = parser.parse_args()
        print(json.dumps(build(output=args.output), indent=2))
    elif '--iter17' in sys.argv:
        import argparse
        from build_iter17_kernel import build, DEFAULT_SOURCE, DEFAULT_OUTPUT
        parser = argparse.ArgumentParser(description='Package the attributed offline Iter17 control')
        parser.add_argument('--iter17', action='store_true')
        parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
        parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
        args = parser.parse_args()
        print(json.dumps(build(args.source, args.output), indent=2))
    elif '--frontier' in sys.argv:
        import argparse
        from build_mist_frontier_kernel import build
        parser = argparse.ArgumentParser(description='Regenerate the verified frontier plus audited MIST runtime')
        parser.add_argument('--frontier', action='store_true')
        parser.add_argument('--mode', choices=('audit', 'apply'), default='audit')
        parser.add_argument('--model', choices=('legacy_ft', 'modern_canopus_aug'), default='legacy_ft')
        parser.add_argument('--output', type=Path)
        args = parser.parse_args()
        output = args.output or ROOT / ('kaggle_v161_kernel' if args.model == 'modern_canopus_aug' else 'kaggle_v160_kernel')
        build(output, args.mode, args.model)
    else:
        build_sota_kernel()
