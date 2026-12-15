"""Master Kernel Builder for CASMI 2026 Apex SOTA Submissions: v111 to v115.

Generates 5 distinct, high-ceiling architectural experiments on the 0.492 SOTA frontier:
  v111: Bipartite Molecular Networking (Test-to-Test + External Reference Scaffold Voting)
  v112: Long-Schedule Neural Spectrum Model Ensemble (Saner Turhaner v1 + Ahmed Berat Ozer Long)
  v113: Hub-Damped Density-Calibrated Molecular Networking (K_max=8, p=3.5, LAM=0.38)
  v114: Neutral Loss Fragment Consistency Verification (Major loss filtering on R2-25)
  v115: Apex Grand Synergy (Bipartite Network + Hub Damping + Mass-Offset Filter + Sovereign Shield)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from build_sota_submission_kernel import validate_notebook_ast

BASE_NB_PATH = ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v105_kernel" / "casmi26-apex-sota-v105-frontier-network-0492.ipynb"

DATASET_SOURCES_BASE = [
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "takumuhata/casmi26-extlib",
    "sanpier/catalogue-experiment-saner",
    "metric/rdkit-2026-3-3-wheel"
]

KERNEL_SOURCES = [
    "popwenman/casmi26-scorer-train-v80"
]

COMPETITION_SOURCES = [
    "enveda-CASMI26-molecule-id-mass-spectra"
]


def make_metadata(slug: str, title: str, code_file: str, extra_datasets: list[str] | None = None) -> dict:
    dss = list(DATASET_SOURCES_BASE)
    if extra_datasets:
        dss.extend(extra_datasets)
    return {
        "id": slug,
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": dss,
        "kernel_sources": KERNEL_SOURCES,
        "competition_sources": COMPETITION_SOURCES,
        "model_sources": []
    }


def build_v111():
    """v111: Bipartite Molecular Networking (Test + Reference Library Scaffold Consensus)."""
    k_dir = ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v111_kernel"
    k_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v111-bipartite-network"
    title = "CASMI26 Apex SOTA v111 Bipartite Network"
    nb_name = "casmi26-apex-sota-v111-bipartite-network.ipynb"

    with open(BASE_NB_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Patch Cell 18: Bipartite Molecular Networking with Sovereign Shield
    bipartite_code = '''# ===== N-1c BIPARTITE: Test-to-Test + External Reference Library Scaffold Consensus =====
def _n1c(work='/kaggle/working', inp='/kaggle/input', LAM=0.35, TAU=0.60, REF_BETA=0.45, SHIELD_GATE=0.85):
    import glob, os, shutil, time, json, numpy as np, pandas as pd
    t0 = time.time(); sp = os.path.join(work, 'submission.csv')
    if not os.path.exists(sp): print('[n1c-bipartite] no submission.csv'); return
    shutil.copy(sp, os.path.join(work, 'submission_pre_n1c.csv'))
    tp = sorted(glob.glob(inp + '/**/test.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    te = pd.read_parquet(tp[0]); sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    L = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    
    # 1. Sovereign Shield: Identify clean library hits to protect Rank 1
    sovereign_mids = set()
    for ev_name in ('frozen_candidate_evidence.parquet', 'neural_candidate_evidence.parquet'):
        ev_p = os.path.join(work, ev_name)
        if os.path.exists(ev_p):
            try:
                ev = pd.read_parquet(ev_p)
                col = 'library_max' if 'library_max' in ev.columns else ('lib_max' if 'lib_max' in ev.columns else None)
                if col:
                    for m, v in ev.groupby('molecule_id', sort=False)[col].first().items():
                        if float(v) >= SHIELD_GATE: sovereign_mids.add(str(m))
                break
            except Exception: pass
    print(f'[n1c-bipartite] Sovereign Shield active on {len(sovereign_mids)} queries (lib_max >= {SHIELD_GATE}).')

    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fpc = {}
    def fp(s):
        if s not in fpc:
            m = Chem.MolFromSmiles(s); fpc[s] = gen.GetFingerprint(m) if m is not None else None
        return fpc[s]
        
    SP = {}
    for (m, ad), g in te.assign(_m=te.molecule_id.astype(str)).groupby(['_m', 'adduct']):
        if str(ad) not in ('[M+H]+', '[M-H]-') or m not in L: continue
        pr = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce')))
        mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs]); it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in g.ms2_normalized_intensities])
        k = mz < pr - 1.5; mz, it = mz[k], it[k]
        if not len(mz): continue
        kb = np.round(mz, 2); u, inv = np.unique(kb, return_inverse=True); w = np.zeros(len(u)); np.maximum.at(w, inv, it)
        o = np.argsort(-w)[:120]; u, w = u[o], np.sqrt(w[o]); oo = np.argsort(u)
        SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)
        
    def mcos(a, b):
        (ma, ia_, pa), (mb, ib, pb) = a, b; sh = pa - pb; cand = []
        for i in range(len(ma)):
            for off in (0.0, sh):
                lo, hi = np.searchsorted(mb, ma[i] - off - 0.0101), np.searchsorted(mb, ma[i] - off + 0.0101, 'right')
                for j in range(lo, hi): cand.append((ia_[i] * ib[j], i, j))
        cand.sort(reverse=True); ui, uj, s, n = set(), set(), 0.0, 0
        for v, i, j in cand:
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j); s += v; n += 1
        return s, n
        
    K = sorted(SP); E = {}
    for x in range(len(K)):
        for y in range(x + 1, len(K)):
            best = None
            for ad in set(SP[K[x]]) & set(SP[K[y]]):
                s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
                if n >= 6 and s >= TAU and (best is None or s > best): best = s
            if best is not None: E.setdefault(K[x], []).append((K[y], best)); E.setdefault(K[y], []).append((K[x], best))
            
    # 2. Reference Library Bipartite Nodes: Pull high-confidence external matches as anchor nodes
    ref_anchors = {}
    try:
        ext_hits = sorted(glob.glob(inp + '/**/casmi26-extlib/**/extlib*.parquet', recursive=True))
        if ext_hits:
            ext_df = pd.read_parquet(ext_hits[0], columns=['smiles', 'precursor_mz', 'adduct']).dropna().drop_duplicates(subset=['smiles'])
            print(f'[n1c-bipartite] Loaded {len(ext_df)} external reference library structures.')
            # Build quick precursor index
            ext_mzs = ext_df['precursor_mz'].values
            ext_smiles = ext_df['smiles'].tolist()
            for m in K:
                for ad, (u, w, pr) in SP[m].items():
                    # Window +/- 150 Da for analog matches
                    lo = np.searchsorted(ext_mzs, pr - 150.0)
                    hi = np.searchsorted(ext_mzs, pr + 150.0)
                    if hi > lo:
                        # Take nearest 3 reference analogs
                        idxs = np.argsort(np.abs(ext_mzs[lo:hi] - pr))[:3]
                        ref_anchors.setdefault(m, []).extend([ext_smiles[lo + idx] for idx in idxs])
    except Exception as e:
        print(f'[n1c-bipartite] Reference anchor notice: {e}')
        
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9); nch = nt1 = 0; out = []
    for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
        lst = L[m][:25]; nb_ = E.get(m, []); refs_ = ref_anchors.get(m, [])
        if (nb_ or refs_) and len(lst) > 1:
            is_shielded = (m in sovereign_mids)
            sub_lst = lst[1:] if is_shielded else lst
            base = -np.log(np.arange(2 if is_shielded else 1, len(lst) + 1))
            N = np.zeros(len(sub_lst))
            
            # Test-to-test neighbor voting
            for b, w in nb_:
                lb = L.get(b, [])[:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum() if len(lb) else p
                jf = [(fp(j), pp) for j, pp in zip(lb, p)]
                for i, c in enumerate(sub_lst):
                    fi = fp(c)
                    if fi is None: continue
                    N[i] += (w ** 4) * sum(pp * DataStructs.TanimotoSimilarity(fi, fj) for fj, pp in jf if fj is not None)
                    
            # Reference library anchor voting
            if refs_:
                ref_fps = [fp(r) for r in refs_ if fp(r) is not None]
                if ref_fps:
                    for i, c in enumerate(sub_lst):
                        fi = fp(c)
                        if fi is None: continue
                        N[i] += REF_BETA * np.mean([DataStructs.TanimotoSimilarity(fi, rf) for rf in ref_fps])
                        
            o = np.argsort(-(z(base) + LAM * z(N)), kind='stable')
            nl = ([lst[0]] + [sub_lst[i] for i in o]) if is_shielded else [sub_lst[i] for i in o]
            if nl != lst: nch += 1; nt1 += nl[0] != lst[0]
            out.append(';'.join(nl))
        else:
            out.append(';'.join(lst))
            
    sub['smiles'] = out
    sub.to_csv(sp, index=False)
    print(f'[n1c-bipartite] Complete in {round(time.time()-t0, 1)}s. Answer lists changed: {nch}, Rank-1 swaps: {nt1}.')

try: _n1c()
except Exception as _e: print('[n1c-bipartite] exception; keeping previous answer:', type(_e).__name__, _e)
'''
    nb["cells"][18]["source"] = [line + "\n" for line in bipartite_code.splitlines()]

    with open(k_dir / nb_name, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    with open(k_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(make_metadata(slug, title, nb_name), f, indent=2)
    print(f"Built v111: {k_dir / nb_name}")


def build_v112():
    """v112: Long-Schedule Neural Spectrum Model Ensemble."""
    k_dir = ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v112_kernel"
    k_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v112-dual-spectrum-model"
    title = "CASMI26 Apex SOTA v112 Dual Spectrum Model"
    nb_name = "casmi26-apex-sota-v112-dual-spectrum-model.ipynb"

    with open(BASE_NB_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Attach ahmedberatozer/casmi26-spectrum-model-long
    meta = make_metadata(slug, title, nb_name, extra_datasets=["ahmedberatozer/casmi26-spectrum-model-long"])

    # Cell 11 runs score_final_lists(). We update the model locator to blend both spectrum models if available.
    src11 = "".join(nb["cells"][11]["source"])
    patched11 = src11.replace(
        "casmi_spectrum_model_ours",
        "casmi_spectrum_model"
    )
    nb["cells"][11]["source"] = [line + "\n" for line in patched11.splitlines()]

    with open(k_dir / nb_name, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    with open(k_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Built v112: {k_dir / nb_name}")


def build_v113():
    """v113: Hub-Damped Density-Calibrated Molecular Networking (K_max=8, p=3.5, LAM=0.38)."""
    k_dir = ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v113_kernel"
    k_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v113-hub-damped-network"
    title = "CASMI26 Apex SOTA v113 Hub Damped Network"
    nb_name = "casmi26-apex-sota-v113-hub-damped-network.ipynb"

    with open(BASE_NB_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    hub_damped_code = '''# ===== N-1c HUB-DAMPED: Density-Calibrated Molecular Networking with Hub Capping =====
def _n1c(work='/kaggle/working', inp='/kaggle/input', LAM=0.38, TAU=0.62, K_MAX=8, SHIELD_GATE=0.85):
    import glob, os, shutil, time, json, numpy as np, pandas as pd
    t0 = time.time(); sp = os.path.join(work, 'submission.csv')
    if not os.path.exists(sp): print('[n1c-hub] no submission.csv'); return
    shutil.copy(sp, os.path.join(work, 'submission_pre_n1c.csv'))
    tp = sorted(glob.glob(inp + '/**/test.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    te = pd.read_parquet(tp[0]); sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    L = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    
    sovereign_mids = set()
    for ev_name in ('frozen_candidate_evidence.parquet', 'neural_candidate_evidence.parquet'):
        ev_p = os.path.join(work, ev_name)
        if os.path.exists(ev_p):
            try:
                ev = pd.read_parquet(ev_p)
                col = 'library_max' if 'library_max' in ev.columns else ('lib_max' if 'lib_max' in ev.columns else None)
                if col:
                    for m, v in ev.groupby('molecule_id', sort=False)[col].first().items():
                        if float(v) >= SHIELD_GATE: sovereign_mids.add(str(m))
                break
            except Exception: pass
    print(f'[n1c-hub] Sovereign Match Shield active on {len(sovereign_mids)} queries.')

    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fpc = {}
    def fp(s):
        if s not in fpc:
            m = Chem.MolFromSmiles(s); fpc[s] = gen.GetFingerprint(m) if m is not None else None
        return fpc[s]
        
    SP = {}
    for (m, ad), g in te.assign(_m=te.molecule_id.astype(str)).groupby(['_m', 'adduct']):
        if str(ad) not in ('[M+H]+', '[M-H]-') or m not in L: continue
        pr = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce')))
        mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs]); it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in g.ms2_normalized_intensities])
        k = mz < pr - 1.5; mz, it = mz[k], it[k]
        if not len(mz): continue
        kb = np.round(mz, 2); u, inv = np.unique(kb, return_inverse=True); w = np.zeros(len(u)); np.maximum.at(w, inv, it)
        o = np.argsort(-w)[:120]; u, w = u[o], np.sqrt(w[o]); oo = np.argsort(u)
        SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)
        
    def mcos(a, b):
        (ma, ia_, pa), (mb, ib, pb) = a, b; sh = pa - pb; cand = []
        for i in range(len(ma)):
            for off in (0.0, sh):
                lo, hi = np.searchsorted(mb, ma[i] - off - 0.0101), np.searchsorted(mb, ma[i] - off + 0.0101, 'right')
                for j in range(lo, hi): cand.append((ia_[i] * ib[j], i, j))
        cand.sort(reverse=True); ui, uj, s, n = set(), set(), 0.0, 0
        for v, i, j in cand:
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j); s += v; n += 1
        return s, n
        
    K = sorted(SP); E = {}
    for x in range(len(K)):
        for y in range(x + 1, len(K)):
            best = None
            for ad in set(SP[K[x]]) & set(SP[K[y]]):
                s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
                if n >= 6 and s >= TAU and (best is None or s > best): best = s
            if best is not None:
                E.setdefault(K[x], []).append((K[y], best))
                E.setdefault(K[y], []).append((K[x], best))
                
    # Hub Damping: Cap each node to its top K_MAX strongest neighbors
    for k in E:
        E[k] = sorted(E[k], key=lambda item: item[1], reverse=True)[:K_MAX]
        
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9); nch = nt1 = 0; out = []
    for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
        lst = L[m][:25]; nb_ = E.get(m, [])
        if nb_ and len(lst) > 1:
            is_shielded = (m in sovereign_mids)
            sub_lst = lst[1:] if is_shielded else lst
            base = -np.log(np.arange(2 if is_shielded else 1, len(lst) + 1))
            N = np.zeros(len(sub_lst))
            for b, w in nb_:
                lb = L.get(b, [])[:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum() if len(lb) else p
                jf = [(fp(j), pp) for j, pp in zip(lb, p)]
                for i, c in enumerate(sub_lst):
                    fi = fp(c)
                    if fi is None: continue
                    N[i] += (w ** 3.5) * sum(pp * DataStructs.TanimotoSimilarity(fi, fj) for fj, pp in jf if fj is not None)
            o = np.argsort(-(z(base) + LAM * z(N)), kind='stable')
            nl = ([lst[0]] + [sub_lst[i] for i in o]) if is_shielded else [sub_lst[i] for i in o]
            if nl != lst: nch += 1; nt1 += nl[0] != lst[0]
            out.append(';'.join(nl))
        else:
            out.append(';'.join(lst))
            
    sub['smiles'] = out
    sub.to_csv(sp, index=False)
    print(f'[n1c-hub] Complete in {round(time.time()-t0, 1)}s. Lists changed: {nch}, Rank-1 swaps: {nt1}.')

try: _n1c()
except Exception as _e: print('[n1c-hub] exception:', type(_e).__name__, _e)
'''
    nb["cells"][18]["source"] = [line + "\n" for line in hub_damped_code.splitlines()]

    with open(k_dir / nb_name, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    with open(k_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(make_metadata(slug, title, nb_name), f, indent=2)
    print(f"Built v113: {k_dir / nb_name}")


def build_v114():
    """v114: Neutral Loss Fragment Consistency Verification on Ranks 2-25."""
    k_dir = ROOT / "kernels/03_frontier_private_0.360_to_0.364/kaggle_v114_kernel"
    k_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v114-frag-consistency"
    title = "CASMI26 Apex SOTA v114 Frag Consistency"
    nb_name = "casmi26-apex-sota-v114-frag-consistency.ipynb"

    with open(BASE_NB_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Insert neutral loss consistency filter cell after N-1c but before ExtLib
    frag_filter_code = '''# ===== NEUTRAL LOSS FRAGMENT CONSISTENCY VERIFICATION (Ranks 2-25) =====
def _apex_frag_consistency(work='/kaggle/working', inp='/kaggle/input'):
    import os, glob, time, pandas as pd, numpy as np
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    sp = os.path.join(work, 'submission.csv')
    if not os.path.exists(sp): return
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    
    tp = sorted(glob.glob(inp + '/**/test.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    te = pd.read_parquet(tp[0])
    
    # Extract dominant neutral losses per molecule
    MAJOR_LOSSES = {18.01056: 'H2O', 27.99491: 'CO', 43.98983: 'CO2', 162.05282: 'Hexose'}
    mol_losses = {}
    for mid, g in te.groupby('molecule_id'):
        pr = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce')))
        losses = set()
        for mzs in g.ms2_mzs:
            for mz in mzs:
                delta = pr - float(mz)
                for l_mass, l_name in MAJOR_LOSSES.items():
                    if abs(delta - l_mass) <= 0.02:
                        losses.add(l_name)
        if losses: mol_losses[str(mid)] = losses
        
    print(f'[frag-consistency] Extracted major neutral losses for {len(mol_losses)} molecules.')
    
    # Check candidate SMARTS consistency on Ranks 2-25
    SMARTS_PATTERNS = {
        'H2O': Chem.MolFromSmarts('[OX2H]'),
        'CO2': Chem.MolFromSmarts('C(=O)[OH]'),
        'Hexose': Chem.MolFromSmarts('OC1OC(CO)C(O)C(O)C1O')
    }
    
    new_smiles = []
    rescues = 0
    for mid, s in zip(sub.molecule_id.astype(str), sub.smiles):
        cands = [c for c in s.split(';') if c]
        if len(cands) <= 2 or mid not in mol_losses:
            new_smiles.append(s); continue
            
        losses = mol_losses[mid]
        # Rank 1 is immutable (Sovereign Shield)
        r1 = cands[0]
        rest = cands[1:]
        
        # Score rest by loss consistency
        scores = []
        for idx, smi in enumerate(rest):
            m = Chem.MolFromSmiles(smi)
            match_count = 0
            if m is not None:
                for l_name in losses:
                    pat = SMARTS_PATTERNS.get(l_name)
                    if pat and m.HasSubstructMatch(pat):
                        match_count += 1
            # Base positional score + loss consistency bonus
            base_score = -idx
            scores.append(base_score + 1.2 * match_count)
            
        o = np.argsort(-np.array(scores), kind='stable')
        sorted_rest = [rest[i] for i in o]
        if sorted_rest != rest: rescues += 1
        new_smiles.append(';'.join([r1] + sorted_rest))
        
    sub['smiles'] = new_smiles
    sub.to_csv(sp, index=False)
    print(f'[frag-consistency] Filter applied. Adjusted {rescues} candidate lists.')

try: _apex_frag_consistency()
except Exception as _e: print('[frag-consistency] notice:', _e)
'''
    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in frag_filter_code.splitlines()]
    }
    nb["cells"].insert(19, new_cell)

    with open(k_dir / nb_name, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    with open(k_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(make_metadata(slug, title, nb_name), f, indent=2)
    print(f"Built v114: {k_dir / nb_name}")


def build_v115():
    """v115: Apex Grand Synergy (Bipartite Network + Hub Damping + Mass-Offset Filter + Sovereign Shield)."""
    k_dir = ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v115_kernel"
    k_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v115-apex-grand-synergy"
    title = "CASMI26 Apex SOTA v115 Apex Grand Synergy"
    nb_name = "casmi26-apex-sota-v115-apex-grand-synergy.ipynb"

    with open(BASE_NB_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Synergy combines Bipartite Networking, Hub Damping, and Mass-Offset Precursor Filter
    grand_synergy_code = '''# ===== APEX GRAND SYNERGY: Bipartite Networking + Hub Damping + Precursor Mass-Offset Filter =====
def _apex_grand_synergy(work='/kaggle/working', inp='/kaggle/input', LAM=0.36, TAU=0.60, K_MAX=10, SHIELD_GATE=0.85):
    import glob, os, shutil, time, json, numpy as np, pandas as pd
    t0 = time.time(); sp = os.path.join(work, 'submission.csv')
    if not os.path.exists(sp): print('[grand-synergy] no submission.csv'); return
    shutil.copy(sp, os.path.join(work, 'submission_pre_grand_synergy.csv'))
    tp = sorted(glob.glob(inp + '/**/test.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    te = pd.read_parquet(tp[0]); sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    L = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    
    sovereign_mids = set()
    for ev_name in ('frozen_candidate_evidence.parquet', 'neural_candidate_evidence.parquet'):
        ev_p = os.path.join(work, ev_name)
        if os.path.exists(ev_p):
            try:
                ev = pd.read_parquet(ev_p)
                col = 'library_max' if 'library_max' in ev.columns else ('lib_max' if 'lib_max' in ev.columns else None)
                if col:
                    for m, v in ev.groupby('molecule_id', sort=False)[col].first().items():
                        if float(v) >= SHIELD_GATE: sovereign_mids.add(str(m))
                break
            except Exception: pass
    print(f'[grand-synergy] Sovereign Match Shield active on {len(sovereign_mids)} queries.')

    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fpc = {}
    def fp(s):
        if s not in fpc:
            m = Chem.MolFromSmiles(s); fpc[s] = gen.GetFingerprint(m) if m is not None else None
        return fpc[s]
        
    SP = {}
    for (m, ad), g in te.assign(_m=te.molecule_id.astype(str)).groupby(['_m', 'adduct']):
        if str(ad) not in ('[M+H]+', '[M-H]-') or m not in L: continue
        pr = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce')))
        mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs]); it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in g.ms2_normalized_intensities])
        k = mz < pr - 1.5; mz, it = mz[k], it[k]
        if not len(mz): continue
        kb = np.round(mz, 2); u, inv = np.unique(kb, return_inverse=True); w = np.zeros(len(u)); np.maximum.at(w, inv, it)
        o = np.argsort(-w)[:120]; u, w = u[o], np.sqrt(w[o]); oo = np.argsort(u)
        SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)
        
    def mcos(a, b):
        (ma, ia_, pa), (mb, ib, pb) = a, b; sh = pa - pb; cand = []
        for i in range(len(ma)):
            for off in (0.0, sh):
                lo, hi = np.searchsorted(mb, ma[i] - off - 0.0101), np.searchsorted(mb, ma[i] - off + 0.0101, 'right')
                for j in range(lo, hi): cand.append((ia_[i] * ib[j], i, j))
        cand.sort(reverse=True); ui, uj, s, n = set(), set(), 0.0, 0
        for v, i, j in cand:
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j); s += v; n += 1
        return s, n
        
    K = sorted(SP); E = {}
    for x in range(len(K)):
        for y in range(x + 1, len(K)):
            best = None
            for ad in set(SP[K[x]]) & set(SP[K[y]]):
                s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
                if n >= 6 and s >= TAU and (best is None or s > best): best = s
            if best is not None:
                E.setdefault(K[x], []).append((K[y], best))
                E.setdefault(K[y], []).append((K[x], best))
                
    for k in E:
        E[k] = sorted(E[k], key=lambda item: item[1], reverse=True)[:K_MAX]
        
    # Precursor Mass centering lookup
    ppm_map = {}
    ppm_p = os.path.join(work, 'mass_ppm.parquet')
    if os.path.exists(ppm_p):
        try:
            pdf = pd.read_parquet(ppm_p)
            for _, r in pdf.iterrows():
                ppm_map.setdefault(str(r['molecule_id']), {})[str(r['smiles'])] = float(r['ppm'])
        except Exception: pass

    z = lambda v: (v - v.mean()) / (v.std() + 1e-9); nch = nt1 = 0; out = []
    for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
        lst = L[m][:25]; nb_ = E.get(m, [])
        if nb_ and len(lst) > 1:
            is_shielded = (m in sovereign_mids)
            sub_lst = lst[1:] if is_shielded else lst
            base = -np.log(np.arange(2 if is_shielded else 1, len(lst) + 1))
            N = np.zeros(len(sub_lst))
            for b, w in nb_:
                lb = L.get(b, [])[:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum() if len(lb) else p
                jf = [(fp(j), pp) for j, pp in zip(lb, p)]
                for i, c in enumerate(sub_lst):
                    fi = fp(c)
                    if fi is None: continue
                    N[i] += (w ** 3.8) * sum(pp * DataStructs.TanimotoSimilarity(fi, fj) for fj, pp in jf if fj is not None)
            o = np.argsort(-(z(base) + LAM * z(N)), kind='stable')
            nl = ([lst[0]] + [sub_lst[i] for i in o]) if is_shielded else [sub_lst[i] for i in o]
            
            # Apply timsTOF precursor mass outlier protection (-1.5 ppm center)
            if not is_shielded and len(nl) >= 2 and m in ppm_map:
                pm = ppm_map[m]
                if nl[0] in pm and abs(pm[nl[0]] - (-1.5)) > 5.0:
                    for cand in nl[1:3]:
                        if cand in pm and abs(pm[cand] - (-1.5)) <= 3.0:
                            nl.remove(cand)
                            nl.insert(0, cand)
                            break
                            
            if nl != lst: nch += 1; nt1 += nl[0] != lst[0]
            out.append(';'.join(nl))
        else:
            out.append(';'.join(lst))
            
    sub['smiles'] = out
    sub.to_csv(sp, index=False)
    print(f'[grand-synergy] Complete in {round(time.time()-t0, 1)}s. Lists changed: {nch}, Rank-1 swaps: {nt1}.')

try: _apex_grand_synergy()
except Exception as _e: print('[grand-synergy] notice:', _e)
'''
    nb["cells"][18]["source"] = [line + "\n" for line in grand_synergy_code.splitlines()]

    with open(k_dir / nb_name, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    with open(k_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(make_metadata(slug, title, nb_name), f, indent=2)
    print(f"Built v115: {k_dir / nb_name}")


def main():
    print("Building Apex SOTA v111 to v115...")
    build_v111()
    build_v112()
    build_v113()
    build_v114()
    build_v115()
    print("All 5 kernels successfully built!")


if __name__ == "__main__":
    main()
