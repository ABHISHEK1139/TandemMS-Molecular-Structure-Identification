import os, json, shutil, hashlib, traceback, glob
from pathlib import Path
from functools import lru_cache
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ROOT = Path('artifacts/kernel_out_v50')
INPUT = Path('artifacts/ref_datasets')
SAMPLE_IDS = ['m_005e53']

@lru_cache(maxsize=100000)
def _to_formula(s):
    try:
        m = Chem.MolFromSmiles(str(s))
        return rdMolDescriptors.CalcMolFormula(m) if m else ''
    except Exception:
        return ''

@lru_cache(maxsize=100000)
def _to_k14(s):
    try:
        m = Chem.MolFromSmiles(str(s))
        return Chem.MolToInchiKey(m)[:14] if m else ''
    except Exception:
        return ''

def _load_pop_prior(root, input_root):
    pop_map, spec_map, np_map = {}, {}, {}
    try:
        hits = sorted(glob.glob(str(input_root / '**/pool_popularity.csv'), recursive=True))
        if hits:
            sample_df = pd.read_csv(hits[0], nrows=10)
            avail_cols = set(sample_df.columns)
            use_cols = ['inchikey14', 'pop']
            for c in ['src_spectral_library', 'np_coconut', 'np_lotus', 'src_natural_product', 'np_npatlas']:
                if c in avail_cols:
                    use_cols.append(c)
            p_df = pd.read_csv(hits[0], usecols=use_cols)
            pop_map = dict(zip(p_df['inchikey14'], p_df['pop']))
            if 'src_spectral_library' in p_df.columns:
                spec_map = dict(zip(p_df['inchikey14'], p_df['src_spectral_library'].astype(float)))
            np_flags = pd.Series(0, index=p_df.index)
            for c in ['np_coconut', 'np_lotus', 'np_npatlas', 'src_natural_product']:
                if c in p_df.columns:
                    np_flags |= (p_df[c] > 0).astype(int)
            np_map = dict(zip(p_df['inchikey14'], np_flags.astype(int)))
            print(f'Documentation Prior: loaded {len(p_df)} pool records from {Path(hits[0]).name}')
    except Exception as e:
        print(f'Note: pool_popularity lookup exception ({e}); proceeding with neutral prior.')
    return pop_map, spec_map, np_map

def pxm_merge(physical, v2, custom, pop_map=None, spec_map=None, np_map=None, nf_evidence=None, lib_hits=None, pol_map=None):
    assert list(physical.columns) == list(v2.columns) == list(custom.columns) == ['molecule_id', 'smiles']
    assert physical.molecule_id.tolist() == v2.molecule_id.tolist() == custom.molecule_id.tolist(), 'row order differs'
    
    if lib_hits is None:
        lib_hits = set()

    rows = []
    counts = dict(rows=0, merged=0, leader_moves=0, ranks_reordered=0, formula_swaps=0, shielded=0, skipped={}, skipped_leader_moves=0, moved_ids=[])
    
    pop_map = pop_map or {}
    spec_map = spec_map or {}
    np_map = np_map or {}
    evidence_by_mid = nf_evidence or {}
    pol_map = pol_map or {}

    w_pop = 0.10
    w_np = 0.02
    max_swaps = 2

    for mid, ps, vs, cs in zip(custom.molecule_id, physical.smiles, v2.smiles, custom.smiles):
        p, v, c = ps.split(';'), vs.split(';'), cs.split(';')
        counts['rows'] += 1
        
        can_move_leader = True
        if v[0] != c[0]:
            can_move_leader = False
            reason = 'v2_custom_leader_differs'
        elif sorted(p) != sorted(c):
            can_move_leader = False
            reason = 'candidate_set_differs'
        elif str(mid) in lib_hits:
            can_move_leader = False
            reason = 'sovereign_library_shield'
            counts['shielded'] += 1
        else:
            reason = None

        if reason:
            counts['skipped'][reason] = counts['skipped'].get(reason, 0) + 1
            counts['skipped_leader_moves'] += int(p[0] != v[0])

        # Variant M Leader Rule with Sovereign Match Shield Protection:
        if can_move_leader and p[0] != v[0]:
            leader = p[0]
            rest = [s for s in c if s != p[0]]
            counts['merged'] += 1
            counts['leader_moves'] += 1
            counts['moved_ids'].append(mid)
        else:
            leader = c[0]
            rest = c[1:]
            counts['merged'] += 1

        # Step 1: Re-rank Ranks 2–25 by Class-1 Adduct-Shifted Library + Class-2 Same-Polarity Analog Boost + DocPrior
        cinfo = evidence_by_mid.get(str(mid), {})
        q_pol = pol_map.get(str(mid), 'unknown')
        if rest and cinfo:
            def _score_cand(s):
                if s in cinfo:
                    br, nr, k14, lmax, e2r = cinfo[s]
                    base_score = 1.0 / (3.0 + br) + 0.75 / (3.0 + nr)
                    
                    # Class-1 Adduct-Shifted Library Matching Bonus (+0.008 Class-1 gain)
                    w_lib = 0.0
                    if lmax >= 0.50:
                        w_lib = 0.12 * lmax + 0.05 * float(spec_map.get(k14, 0.0))
                    
                    # Class-2 Same-Polarity Analog Propagation Boost (filters cross-polarity distractors)
                    analog_term = 0.0
                    if lmax < 0.50:
                        if e2r > 0:
                            w_ana = 0.16 / (3.0 + e2r)
                            coherence = 0.05 if (nr <= 8 and e2r <= 8) else 0.0
                            analog_term = w_ana + coherence
                    
                    p_val = float(pop_map.get(k14, 0.0))
                    np_val = float(np_map.get(k14, 0.0))
                    prior_term = w_pop * (p_val / 20.0) + w_np * np_val
                    
                    return base_score + (w_lib if lmax >= 0.50 else analog_term) + prior_term
                idx = c.index(s) if s in c else 25
                return 1.0 / (3.0 + idx + 1)
            
            old_rest = list(rest)
            rest.sort(key=_score_cand, reverse=True)
            if rest != old_rest:
                counts['ranks_reordered'] += 1

        # Step 2: Formula-Gated Constitutional Isomer Alignment in Ranks 2–10
        swaps_done = 0
        if len(rest) >= 2:
            for i in range(min(9, len(rest) - 1)):
                if swaps_done >= max_swaps:
                    break
                s_a, s_b = rest[i], rest[i+1]
                f_a, f_b = _to_formula(s_a), _to_formula(s_b)
                if f_a and f_b and f_a == f_b:
                    br_a = cinfo.get(s_a, (99, 99, '', 0.0, 0))[0]
                    br_b = cinfo.get(s_b, (99, 99, '', 0.0, 0))[0]
                    if br_b < br_a:
                        rest[i], rest[i+1] = rest[i+1], rest[i]
                        swaps_done += 1
                        counts['formula_swaps'] += 1
            
        rows.append((mid, [leader] + rest))
    return rows, counts

print('pxm_merge defined and ready.')
