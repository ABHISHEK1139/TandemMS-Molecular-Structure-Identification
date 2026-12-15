"""Build Kaggle Version 11 notebook: SOTA Base (0.439) + MetFrag-Lite In-Silico Fragmentation + Neutral Losses & Motifs + Sovereign Shields."""
import json
import os
import shutil

METFRAG_INJECTION = '''
# ═══════════════════════════════════════════════════════════════════════════════════
# IN-SILICO BOND-CLEAVAGE FRAGMENTATION ENGINE (MetFrag-Lite Parsimonious Cleavage)
# ═══════════════════════════════════════════════════════════════════════════════════
from numba import njit
H_MASS = 1.007825032
PROTON = 1.007276467
ELECTRON = 0.00054858
CHEM_MASS = {
    'H': 1.007825032, 'C': 12.0, 'N': 14.003074, 'O': 15.99491462,
    'F': 18.99840322, 'Na': 22.98976928, 'P': 30.97376163, 'S': 31.972071,
    'Cl': 34.96885268, 'K': 38.96370668, 'Br': 78.9183371, 'I': 126.904473
}

def _mol_graph(smiles: str):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    n = m.GetNumAtoms()
    w = np.zeros(n, np.float64)
    for a in m.GetAtoms():
        sym = a.GetSymbol()
        if sym not in CHEM_MASS:
            return None
        w[a.GetIdx()] = CHEM_MASS[sym] + a.GetTotalNumHs() * H_MASS
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()], np.int32).reshape(-1, 2)
    return w, bonds

@njit(cache=True)
def _components(n, bonds, drop1, drop2, comp):
    for i in range(n):
        comp[i] = -1
    E = bonds.shape[0]
    ncomp = 0
    stack = np.empty(n, np.int64)
    for s in range(n):
        if comp[s] >= 0:
            continue
        top = 0
        stack[top] = s; top += 1
        comp[s] = ncomp
        while top > 0:
            top -= 1
            u = stack[top]
            for e in range(E):
                if e == drop1 or e == drop2:
                    continue
                a = bonds[e, 0]; b = bonds[e, 1]
                v = -1
                if a == u: v = b
                elif b == u: v = a
                if v >= 0 and comp[v] < 0:
                    comp[v] = ncomp
                    stack[top] = v; top += 1
        ncomp += 1
    return ncomp

@njit(cache=True)
def _fragment_masses(w, bonds, max_depth, max_out):
    n = len(w); E = bonds.shape[0]
    out = np.empty(max_out, np.float64)
    k = 0
    tot = 0.0
    for i in range(n): tot += w[i]
    out[k] = tot; k += 1
    comp = np.empty(n, np.int32)
    cm = np.empty(n, np.float64)
    if E > 0:
        for e1 in range(E):
            nc = _components(n, bonds, e1, -1, comp)
            if nc > 1:
                for c in range(nc): cm[c] = 0.0
                for i in range(n): cm[comp[i]] += w[i]
                for c in range(nc):
                    if k < max_out:
                        out[k] = cm[c]; k += 1
            if max_depth >= 2:
                for e2 in range(e1 + 1, E):
                    nc2 = _components(n, bonds, e1, e2, comp)
                    if nc2 > 1:
                        for c in range(nc2): cm[c] = 0.0
                        for i in range(n): cm[comp[i]] += w[i]
                        for c in range(nc2):
                            if k < max_out:
                                out[k] = cm[c]; k += 1
    res = out[:k]
    r = np.empty(k, np.float64)
    for i in range(k):
        r[i] = np.floor(res[i] * 1000.0 + 0.5) / 1000.0
    r.sort()
    u = np.empty(k, np.float64)
    m = 0
    for i in range(k):
        if i == 0 or r[i] != r[i - 1]:
            u[m] = r[i]; m += 1
    return u[:m]

def _fragments_for_smiles(smiles: str, max_depth: int = 2) -> np.ndarray:
    g = _mol_graph(smiles)
    if g is None:
        return np.zeros(0, np.float64)
    w, bonds = g
    if len(bonds) == 0:
        return np.array([w.sum()])
    return _fragment_masses(w, bonds, max_depth, max_out=100000)

@njit(cache=True, fastmath=True)
def _explain_peaks(frag, peak_mz, peak_w, ion_delta, hshift_max, tol_da, tol_ppm):
    n = len(peak_mz); m = len(frag)
    ok = np.zeros(n, np.bool_)
    if m == 0:
        return ok
    for i in range(n):
        p = peak_mz[i]
        t = tol_da
        pt = p * tol_ppm * 1e-6
        if pt > t:
            t = pt
        for s in range(-hshift_max, hshift_max + 1):
            target = p - ion_delta - s * H_MASS
            j = np.searchsorted(frag, target)
            if j < m and abs(frag[j] - target) <= t:
                ok[i] = True; break
            if j > 0 and abs(frag[j - 1] - target) <= t:
                ok[i] = True; break
    return ok

def _ion_deltas(adduct: str):
    is_pos = adduct.endswith('+')
    if is_pos:
        out = [PROTON]
        if 'Na' in adduct: out.append(CHEM_MASS['Na'] - ELECTRON)
        if 'NH4' in adduct: out.append(CHEM_MASS['N'] + 4 * H_MASS - ELECTRON)
        return out
    else:
        out = [-PROTON]
        if 'Cl' in adduct: out.append(CHEM_MASS['Cl'] + ELECTRON)
        if 'CH2O2' in adduct or 'HCOO' in adduct: out.append(CHEM_MASS['C'] + 2 * H_MASS + 2 * CHEM_MASS['O'] - PROTON)
        return out

def compute_in_silico_frag_scores(candidates, query_specs, tol_da=0.005, tol_ppm=10.0, hshift=2):
    scores = {}
    if not query_specs or not candidates:
        return {s: 0.0 for s in candidates}
    peaks = []
    for s in query_specs:
        mzs = np.asarray(s.get('mz', []), dtype=np.float64)
        its = np.asarray(s.get('it', []), dtype=np.float64)
        adduct = str(s.get('adduct', '[M+H]+'))
        if len(mzs) > 0 and len(its) > 0:
            ok = np.isfinite(mzs) & np.isfinite(its) & (mzs > 0) & (its > 0)
            if np.any(ok):
                peaks.append((mzs[ok], its[ok], adduct))
    if not peaks:
        return {s: 0.0 for s in candidates}
    
    for smi in candidates:
        try:
            frags = _fragments_for_smiles(smi, max_depth=2)
            if len(frags) == 0:
                scores[smi] = 0.0
                continue
            ints = []
            for mz, it, adduct in peaks:
                w = np.asarray(it, np.float64) # Linear peak intensity
                tot = w.sum()
                if tot <= 0: continue
                ok = np.zeros(len(mz), bool)
                for d in _ion_deltas(adduct):
                    ok |= _explain_peaks(frags, mz, w, d, hshift, tol_da, tol_ppm)
                ints.append(w[ok].sum() / tot)
            scores[smi] = float(np.mean(ints)) if ints else 0.0
        except Exception:
            scores[smi] = 0.0
    return scores
'''

def main():
    nb = json.load(open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v10_kernel/casmi26-v10.ipynb', encoding='utf-8'))
    
    # 1. Update Title and Header Cell
    nb['cells'][0]['source'] = [
        "# CASMI 26 | Apex Sovereign Titan v11 [Target: LB 0.455 - 0.475+ Top 10]\n",
        "### Proven 0.439 SOTA Base + In-Silico MetFrag-Lite Bond-Cleavage Intensity Engine\n",
        "### + Diagnostic Neutral Loss & Substructure Motif Isomer Engine + timsTOF Precursor Calibration + Sovereign Shields\n"
    ]
    
    # 2. Modify Cell 23 (The Multi-Reranker Cell)
    c23_src = ''.join(nb['cells'][23]['source'])
    
    # Insert METFRAG_INJECTION before compute_chemical_scores
    target_split = 'def compute_chemical_scores'
    assert target_split in c23_src, "target_split not found in Cell 23"
    pre, post = c23_src.split(target_split, 1)
    new_c23 = pre + METFRAG_INJECTION + '\n' + target_split + post
    
    # Update EXPERIMENT name
    new_c23 = new_c23.replace(
        "EXPERIMENT = 'apex_sovereign_titan_v10_chemical_fusion'",
        "EXPERIMENT = 'apex_sovereign_titan_v11_metfrag_chemical_fusion'"
    )
    
    # Add _frag_dict computation and update _dicts / _lams in rerank_multi
    target_block = """        # Compute chemical diagnostic loss & motif scores
        _chem_dict = compute_chemical_scores(_candidates, _sub_specs, target_nm=_target_nm)
        
        # Check Unanimous Consensus & Sovereign Shield on Rank 1
        _is_unanimous = (len(_first) > 0 and len(_engine['smiles']) > 0 and 
                         (metric_identity(_first[0]) == metric_identity(_engine['smiles'][0])))
        _shield_cand = _candidates[0] if len(_candidates) else None
        
        # Simulator & Chemical Multi-Reranker
        try:
            _dicts = [(_ice if CELL19_ICE else {}), _gl, _chem_dict]
            _lams = [ICE_LAM, GL_LAM, CHEM_LAM]
            _order = gl_fuse.rerank_multi(
                _candidates, _keys, _scores, [_form2(s) for s in _candidates],
                _dicts, _lams, top_n=len(_candidates)
            )"""

    replacement_block = """        # Compute chemical diagnostic loss & motif scores
        _chem_dict = compute_chemical_scores(_candidates, _sub_specs, target_nm=_target_nm)
        _frag_dict = compute_in_silico_frag_scores(_candidates, _sub_specs)
        
        # Check Unanimous Consensus & Sovereign Shield on Rank 1
        _is_unanimous = (len(_first) > 0 and len(_engine['smiles']) > 0 and 
                         (metric_identity(_first[0]) == metric_identity(_engine['smiles'][0])))
        _shield_cand = _candidates[0] if len(_candidates) else None
        
        # Simulator, Chemical & In-Silico Fragmentation Multi-Reranker
        try:
            FRAG_LAM = 0.40
            _dicts = [(_ice if CELL19_ICE else {}), _gl, _chem_dict, _frag_dict]
            _lams = [ICE_LAM, GL_LAM, CHEM_LAM, FRAG_LAM]
            _order = gl_fuse.rerank_multi(
                _candidates, _keys, _scores, [_form2(s) for s in _candidates],
                _dicts, _lams, top_n=len(_candidates)
            )"""

    assert target_block in new_c23, "target_block not found in Cell 23"
    new_c23 = new_c23.replace(target_block, replacement_block)
    
    nb['cells'][23]['source'] = [line + '\n' for line in new_c23.split('\n')[:-1]] + [new_c23.split('\n')[-1]]
    
    os.makedirs('kernels/05_baseline_private_0.290_to_0.354/kaggle_v11_kernel', exist_ok=True)
    out_nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v11_kernel/casmi26-v11.ipynb'
    with open(out_nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Successfully wrote {out_nb_path} ({os.path.getsize(out_nb_path)} bytes)")
    
    # Write metadata
    meta = json.load(open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v10_kernel/kernel-metadata.json', encoding='utf-8'))
    meta['id'] = 'abhishek6545/casmi26-apex-sovereign-titan-v11'
    meta['title'] = 'CASMI26 Apex Sovereign Titan v11'
    meta['code_file'] = 'casmi26-v11.ipynb'
    with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v11_kernel/kernel-metadata.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f"Successfully wrote kaggle_v11_kernel/kernel-metadata.json")

if __name__ == '__main__':
    main()
