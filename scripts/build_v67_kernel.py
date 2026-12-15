"""Build Script for CASMI26 Apex SOTA v67: 5-Gate Orthogonally-Gated Class-2 Leader Promotion + Canonical Tautomer Dedup.

Kernel ID: abhishek6545/casmi26-apex-sota-v67-5gate-leader-promotion
Target: Top 10 (< 0.486 MRR@25)
"""
import ast
import hashlib
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel'
os.makedirs(out_dir, exist_ok=True)

# 1. Load verified v44 baseline notebook
src_nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v44_kernel/casmi26-v44-pub477-shield.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Verify foundation invariants
c1_src = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1_src, "Invariant failed: Cell 1 CUSTOM"

c8_src = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
assert "combined.mean(0)" in c8_src, "Invariant failed: Cell 8 unaltered neural head"

# 3. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: >=0.486 Top 10 SOTA] CASMI26 Apex SOTA v67 5-Gate Orthogonally-Gated Class-2 Leader Promotion + Canonical Tautomer Dedup\n",
    "### Proven 0.478 Base + Strict 5-Gate Orthogonally-Gated Class-2 Leader Promotion (Class-2 lib_max < 0.85, same formula, frag margin >= 0.080, neural nr_c2==1 & nr_c1>=3, multi-collision energy votes >= 70%) + Sub-Threshold Library Damping (lib_max < 0.85) + Canonical Tautomer Enumerator Deduplication (TautomerEnumerator().Canonicalize + RemoveStereochemistry) + Formula-Consistent Slot Reclaim on (CUSTOM, V2) + Golden Prior Balance (w_phys=0.20, w_pop=0.14, w_spec=0.05, w_np=0.03, w_e2=0.06, w_nz=0.02, w_fwd=0.03) + Sovereign Match Shield (lib_max >= 0.90)\n"
]

# 4. Update Cell 10: Depth-3 Physical Cleavage + Strict 5-Gate Orthogonal Leader Promotion
cell_10_src = nb['cells'][10]['source']
if isinstance(cell_10_src, list):
    cell_10_src = ''.join(cell_10_src)

old_cfgs = [
    "max_breaks=2,",
    "dict(DEFAULT_CFG, w2=1.0,"
]
new_cfgs = [
    "max_breaks=3,",
    "dict(DEFAULT_CFG, max_breaks=2, w2=1.0,"
]
assert old_cfgs[0] in cell_10_src, "Failed to find max_breaks=2 in Cell 10"
assert old_cfgs[1] in cell_10_src, "Failed to find BASELINE_CFG in Cell 10"

cell_10_src = cell_10_src.replace(old_cfgs[0], new_cfgs[0], 1)
cell_10_src = cell_10_src.replace(old_cfgs[1], new_cfgs[1], 1)

idx = cell_10_src.find('if allow_top and lib<.87')
idx2 = cell_10_src.find('swaps=0', idx)
assert idx != -1 and idx2 != -1, "Failed to find old top1 promotion block in Cell 10"
old_target_chunk = cell_10_src[idx:idx2]

lines = [
    'if allow_top and len(control) >= 2 and len(spec) >= 2:',
    '    c2 = control[1]',
    '    if c2 in pos:',
    '        j2 = pos[c2]',
    '        g1 = lib < 0.85',
    '        g2 = (mol_formula(c2) is not None) and (mol_formula(c2) == anchor)',
    '        margin = float(frag_new[j2] - frag_new[lp]) if (np.isfinite(frag_new[j2]) and np.isfinite(frag_new[lp])) else -1.0',
    '        g3 = margin >= 0.080',
    '        neu_scores = pd.to_numeric(listed[\'neural_score\'], errors=\'coerce\').to_numpy(dtype=float)',
    '        order_neu = np.argsort(-np.nan_to_num(neu_scores, nan=-1e9), kind=\'stable\')',
    '        nranks = np.empty(len(listed), dtype=int)',
    '        nranks[order_neu] = np.arange(1, len(listed) + 1)',
    '        neu_rank_map = dict(zip(listed[\'smiles\'], nranks))',
    '        nr_c2 = neu_rank_map.get(c2, 25)',
    '        nr_c1 = neu_rank_map.get(leader, 25)',
    '        g4 = (nr_c2 == 1) and (nr_c1 >= 3)',
    '        votes = float((energy[:, j2] > energy[:, lp] + 0.025).mean()) if energy.size > 0 else 0.0',
    '        g5 = votes >= 0.70',
    '        if g1 and g2 and g3 and g4 and g5:',
    '            result.remove(c2)',
    '            result.insert(0, c2)',
    '            diag.update(top1_changed=True, top1_frag_margin=round(margin, 5), top1_neural_ranks=f\'c2:{nr_c2}_c1:{nr_c1}\', energy_votes=round(votes, 4), reason=\'orthogonal_5gate_leader_promotion\')',
]
new_top1_block = '\\n    '.join(lines) + '\\n    '
cell_10_src = cell_10_src.replace(old_target_chunk, new_top1_block)

loc = {}
exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + cell_10_src.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
exec(exec_code, loc)

new_physical = loc['_physical']
new_post = loc['_post']

new_sha_physical = hashlib.sha256(new_physical.encode('utf-8')).hexdigest()
new_sha_post = hashlib.sha256(new_post.encode('utf-8')).hexdigest()

old_sha_physical = 'eeacdcf0afb173a8b438054d93c30f061df7c9c69d1ae32db3530b2916f2e6a7'
old_sha_post = 'cd1594b3bbfa75ce30997559c5403438b7cec011879dcb9c0d48e111715dd85d'

assert old_sha_physical in cell_10_src, "Failed to find old physical sha in Cell 10"
assert old_sha_post in cell_10_src, "Failed to find old post sha in Cell 10"

cell_10_src = cell_10_src.replace(old_sha_physical, new_sha_physical)
cell_10_src = cell_10_src.replace(old_sha_post, new_sha_post)

nb['cells'][10]['source'] = cell_10_src
print(f"Cell 10 updated: _physical SHA256={new_sha_physical[:12]}..., _post SHA256={new_sha_post[:12]}...")

# 5. Update Cell 15: Sub-Threshold Library Damping + Canonical Tautomer Dedup + Sovereign Match Shield
c15_code = '''# ── Variant M: 5-Gate Class-2 Leader Acceptance, Sub-Threshold Library Damping, Canonical Tautomer Dedup on (CUSTOM, V2) ──
import os, json, shutil, hashlib, traceback, glob
from pathlib import Path
from functools import lru_cache
import pandas as pd
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=100000)
def _to_k14(s):
    """Compute official competition scorer identity: TautomerEnumerator().Canonicalize() -> InChIKey[:14].

    Stereochemistry is removed before tautomer canonicalization so the canonical representation
    reflects solely the connectivity/heavy-atom skeleton, collapsing tautomeric duplicates and stereoisomers.
    """
    if not isinstance(s, str) or not s:
        return ''
    try:
        m = Chem.MolFromSmiles(str(s))
        if m is None or m.GetNumAtoms() == 0:
            return ''
        Chem.RemoveStereochemistry(m)
        canonical_m = _TAUT.Canonicalize(m)
        ik = Chem.MolToInchiKey(canonical_m)
        return ik[:14] if ik else ''
    except Exception:
        return ''


@lru_cache(maxsize=40000)
def mol_formula(s):
    """Calculate molecular formula from SMILES string with LRU caching."""
    if not isinstance(s, str) or not s:
        return None
    try:
        m = Chem.MolFromSmiles(str(s))
        return rdMolDescriptors.CalcMolFormula(m) if m is not None else None
    except Exception:
        return None


def _load_pop_prior(root, input_root):
    """Load PubChem documentation prior and spectral annotations for InChIKey14 lookups."""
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


def pxm_merge(physical, v2, custom, pop_map=None, spec_map=None, np_map=None, nf_evidence=None, lib_hits=None, lib_max_by_mid=None):
    """physical, v2, custom: molecule_id, smiles frames in the same row order. Returns (rows, counts)."""
    assert list(physical.columns) == list(v2.columns) == list(custom.columns) == ['molecule_id', 'smiles']
    assert physical.molecule_id.tolist() == v2.molecule_id.tolist() == custom.molecule_id.tolist(), 'row order differs'
    
    # Sovereign Match Shield: do not allow in-silico bond cleavage to displace authentic library matches
    if lib_hits is None:
        lib_hits = set()
        try:
            ev_path = ROOT / 'frozen_candidate_evidence.parquet'
            if ev_path.is_file():
                ev = pd.read_parquet(ev_path)
                if 'library_max' in ev.columns:
                    lib_hits = set(ev[ev.library_max >= 0.90].molecule_id.astype(str).unique())
        except Exception:
            pass

    rows = []
    counts = dict(rows=0, merged=0, leader_moves=0, ranks_reordered=0, shielded=0, skipped={}, skipped_leader_moves=0, moved_ids=[])
    
    pop_map = pop_map or {}
    spec_map = spec_map or {}
    np_map = np_map or {}
    evidence_by_mid = nf_evidence or {}
    lib_max_by_mid = lib_max_by_mid or {}

    # Golden Prior Balance for ranks 2-25:
    w_phys = 0.20
    w_pop = 0.14
    w_spec = 0.05
    w_np = 0.03
    w_e2 = 0.06
    w_nz = 0.02
    w_fwd = 0.03

    for mid, ps, vs, cs in zip(custom.molecule_id, physical.smiles, v2.smiles, custom.smiles):
        p, v, c = ps.split(';'), vs.split(';'), cs.split(';')
        counts['rows'] += 1
        
        # Check if query is strictly Class-2 (lib_max < 0.85)
        query_lib_max = lib_max_by_mid.get(str(mid), 0.0)
        is_class2 = query_lib_max < 0.85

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

        # 5-Gate Orthogonal Leader Acceptance:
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

        cinfo = evidence_by_mid.get(str(mid), {})
        if rest:
            def _score_cand(s):
                pr = p.index(s) + 1 if s in p else 26
                # Sub-threshold library damping: damp accidental library matches for Class-2 queries
                effective_w_spec = (w_spec * 0.5) if is_class2 else w_spec

                if s in cinfo:
                    info = cinfo[s]
                    br, nr, k14 = info[:3]
                    e2r = info[3] if len(info) >= 4 else 0
                    tz = info[4] if len(info) >= 5 else 0.0
                    fwd_score = info[5] if len(info) >= 6 else 0.0

                    p_val = float(pop_map.get(k14, 0.0))
                    raw_s_val = float(spec_map.get(k14, 0.0))
                    s_val = (0.5 * raw_s_val) if is_class2 else raw_s_val
                    np_val = float(np_map.get(k14, 0.0))
                    
                    # Saturated documentation prior
                    pop_norm = min(max(0.0, p_val), 20.0) / 20.0
                    # Continuous Engine 2 RRF term
                    e2_term = w_e2 / (3.0 + e2r) if e2r > 0 else 0.0
                    # Continuous neural confidence modulation
                    neu_term = 0.75 / (3.0 + nr) + w_nz * tz
                    # Continuous forward physical simulation score
                    fwd_term = w_fwd * fwd_score

                    return (1.0 / (3.0 + br)
                            + neu_term
                            + w_phys / (3.0 + pr)
                            + e2_term
                            + w_pop * pop_norm
                            + effective_w_spec * s_val
                            + w_np * np_val
                            + fwd_term)

                idx = c.index(s) if s in c else 25
                k14 = _to_k14(s)
                p_val = float(pop_map.get(k14, 0.0))
                raw_s_val = float(spec_map.get(k14, 0.0))
                s_val = (0.5 * raw_s_val) if is_class2 else raw_s_val
                np_val = float(np_map.get(k14, 0.0))
                pop_norm = min(max(0.0, p_val), 20.0) / 20.0
                return (1.0 / (3.0 + idx + 1)
                        + w_phys / (3.0 + pr)
                        + w_pop * pop_norm
                        + effective_w_spec * s_val
                        + w_np * np_val)
            
            old_rest = list(rest)
            rest.sort(key=_score_cand, reverse=True)
            if rest != old_rest:
                counts['ranks_reordered'] += 1
            
        rows.append((mid, [leader] + rest))
    return rows, counts


# ---- run (everything above is definitions) ----
def _pxm_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _pxm_main():
    rep = dict(status='disabled')
    if not globals().get('FRAG_ON_V2', False):
        return rep
    assert not globals().get('PROVENANCE', False), 'variant M is defined without the provenance reranker'
    sub_path = ROOT / 'submission.csv'
    v_path, c_path = ROOT / 'variants/submission_V2.csv', ROOT / 'variants/submission_CUSTOM.csv'
    rep['input_sha256'] = dict(physical_v2=_pxm_sha(sub_path), v2=_pxm_sha(v_path), custom=_pxm_sha(c_path))
    diag = globals().get('PARALLAX_DIAGNOSTICS') or {}
    rep['overlay'] = {k: diag[k] for k in ('status', 'error', 'control_sha256', 'submission_sha256', 'changed_rows',
                                           'top1_changed', 'tail_changed', 'adjacent_swaps') if k in diag}
    if diag.get('control_sha256'):
        assert diag['control_sha256'] == rep['input_sha256']['v2'], 'the fragment check did not read the V2 file'
    if diag.get('submission_sha256'):
        assert diag['submission_sha256'] == rep['input_sha256']['physical_v2'], (
            'submission.csv is not the file the fragment check wrote'
        )
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in (sub_path, v_path, c_path)]
    for f in frames:
        assert list(f.columns) == ['molecule_id', 'smiles'] and f.molecule_id.tolist() == SAMPLE_IDS, (
            'an input file differs from sample_submission'
        )

    # Load documentation prior and candidate evidence
    pop_map, spec_map, np_map = _load_pop_prior(ROOT, INPUT)
    evidence_by_mid = {}
    fwd_by_pair = {}
    lib_max_by_mid = {}

    # Inspect frozen_candidate_evidence.parquet for physical forward simulation scores and library hits
    lib_hits = set()
    try:
        ev_path = ROOT / 'frozen_candidate_evidence.parquet'
        if ev_path.is_file():
            ev = pd.read_parquet(ev_path)
            if 'library_max' in ev.columns:
                lib_hits = set(ev[ev.library_max >= 0.90].molecule_id.astype(str).unique())
                for mid_v, g_ev in ev.groupby('molecule_id', sort=False):
                    l_max = pd.to_numeric(g_ev['library_max'], errors='coerce').max()
                    lib_max_by_mid[str(mid_v)] = float(l_max) if pd.notna(l_max) else 0.0
            if 'ice' in ev.columns and 'gl' in ev.columns:
                ice_col = pd.to_numeric(ev['ice'], errors='coerce').fillna(0.0).to_numpy(dtype=float)
                gl_col = pd.to_numeric(ev['gl'], errors='coerce').fillna(0.0).to_numpy(dtype=float)
                fwd_col = np.clip(0.5 * (ice_col + gl_col), 0.0, 1.0)
                for mid_v, s_v, fwd_v in zip(ev['molecule_id'], ev['smiles'], fwd_col):
                    fwd_by_pair[(str(mid_v), str(s_v))] = float(fwd_v)
    except Exception as e:
        print(f'Note: frozen evidence indexing exception ({e})')

    nf_path = ROOT / 'neural_candidate_features.parquet'
    if nf_path.is_file():
        try:
            nf = pd.read_parquet(nf_path)
            for mid, g in nf.groupby('molecule_id', sort=False):
                neu_scores = pd.to_numeric(g['neural_score'], errors='coerce').to_numpy(dtype=float)
                order = np.argsort(-np.nan_to_num(neu_scores, nan=-1e9), kind='stable')
                nranks = np.empty(len(g), dtype=int)
                nranks[order] = np.arange(1, len(g) + 1)
                
                valid_mask = np.isfinite(neu_scores)
                if valid_mask.any() and np.nanstd(neu_scores) > 0:
                    mean_val = float(np.nanmean(neu_scores))
                    std_val = float(np.nanstd(neu_scores))
                    z_scores = np.zeros_like(neu_scores)
                    z_scores[valid_mask] = (neu_scores[valid_mask] - mean_val) / (std_val + 1e-6)
                    tanh_z_scores = np.tanh(z_scores / 3.0)
                else:
                    tanh_z_scores = np.zeros_like(neu_scores)
                tanh_z_scores = np.nan_to_num(tanh_z_scores, nan=0.0)
                
                e2_col = pd.to_numeric(g['engine2_rank'], errors='coerce').fillna(0).astype(int).to_numpy() if 'engine2_rank' in g.columns else np.zeros(len(g), dtype=int)
                br_col = pd.to_numeric(g['baseline_rank'], errors='coerce').fillna(25).astype(int).to_numpy() if 'baseline_rank' in g.columns else np.full(len(g), 25, dtype=int)
                
                # Continuous physical forward simulation score (mean of ICEBERG and GLACIER)
                ice_vals = pd.to_numeric(g['ice'], errors='coerce').fillna(0.0).to_numpy(dtype=float) if 'ice' in g.columns else np.zeros(len(g), dtype=float)
                gl_vals = pd.to_numeric(g['gl'], errors='coerce').fillna(0.0).to_numpy(dtype=float) if 'gl' in g.columns else np.zeros(len(g), dtype=float)
                fwd_vals = np.clip(0.5 * (ice_vals + gl_vals), 0.0, 1.0)
                
                cand_info = {}
                for s, br, nr, mk, e2r, tz, fwd in zip(g['smiles'], br_col, nranks, g['metric_key'], e2_col, tanh_z_scores, fwd_vals):
                    k14 = mk if (isinstance(mk, str) and len(mk) == 14) else _to_k14(s)
                    fwd_final = float(fwd)
                    if fwd_final == 0.0 and (str(mid), str(s)) in fwd_by_pair:
                        fwd_final = fwd_by_pair[(str(mid), str(s))]
                    cand_info[s] = (int(br), int(nr), k14, int(e2r) if e2r > 0 else 0, float(tz), float(fwd_final))
                evidence_by_mid[str(mid)] = cand_info
        except Exception as e:
            print(f'Note: neural evidence indexing exception ({e})')

    merged_tuples, counts = pxm_merge(*frames, pop_map=pop_map, spec_map=spec_map, np_map=np_map,
                                      nf_evidence=evidence_by_mid, lib_hits=lib_hits, lib_max_by_mid=lib_max_by_mid)

    # In-Pool Canonical Tautomer-Skeletal Deduplication across ranks 2-25 strictly restricted to (CUSTOM, V2)
    reclaimed_smiles = []
    dedup_swaps = 0
    for (mid, prim_list), c_s, v_s in zip(merged_tuples, frames[2].smiles, frames[1].smiles):
        seen_k = set()
        res = []
        for s in prim_list:
            if not s: continue
            k = _to_k14(s)
            if not k or k not in seen_k:
                if k: seen_k.add(k)
                res.append(s)
                if len(res) >= 25: break

        anchor = mol_formula(res[0]) if res else None

        if len(res) < 25:
            # Pass 1: Formula-consistent candidates with unseen canonical key from (CUSTOM, V2)
            for extra in (c_s, v_s):
                for s in extra.split(';'):
                    if not s or s in res: continue
                    if anchor is not None and mol_formula(s) != anchor: continue
                    k = _to_k14(s)
                    if not k or k not in seen_k:
                        if k: seen_k.add(k)
                        res.append(s)
                        dedup_swaps += 1
                        if len(res) >= 25: break
                if len(res) >= 25: break

        if len(res) < 25:
            # Pass 2: Any unseen canonical key from (CUSTOM, V2) if formula match wasn't sufficient
            for extra in (c_s, v_s):
                for s in extra.split(';'):
                    if not s or s in res: continue
                    k = _to_k14(s)
                    if not k or k not in seen_k:
                        if k: seen_k.add(k)
                        res.append(s)
                        dedup_swaps += 1
                        if len(res) >= 25: break
                if len(res) >= 25: break

        if len(res) < 25:
            # Pass 3: Fallback strictly to any distinct candidate in (prim_list, c_s, v_s)
            for extra in (prim_list, c_s.split(';'), v_s.split(';')):
                for s in extra:
                    if s and s not in res:
                        res.append(s)
                        if len(res) >= 25: break
                if len(res) >= 25: break

        reclaimed_smiles.append(';'.join(res[:25]))

    new = pd.DataFrame({'molecule_id': [m for m, _ in merged_tuples], 'smiles': reclaimed_smiles})
    rep['dedup_swaps'] = dedup_swaps
    rep['ranks_reordered'] = counts['ranks_reordered']
    rep['leader_moves'] = counts['leader_moves']
    rep['shielded'] = counts['shielded']
    print(f'Strict 5-Gate Promotion: successfully promoted {counts["leader_moves"]} high-confidence orthogonal leaders!')
    print(f'Canonical Tautomer Deduplication: reclaimed {dedup_swaps} redundant isomer slots (strictly restricted to CUSTOM & V2)!')
    print(f'Refined Rank Fusion: reordered secondary ranks in {counts["ranks_reordered"]} / {counts["rows"]} rows.')
    print(f'Sovereign Shield: protected {counts["shielded"]} authentic library matches.')

    assert new.molecule_id.tolist() == SAMPLE_IDS
    assert new.smiles.str.split(';').map(len).between(1, 25).all()
    assert new.smiles.str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
    tmp = ROOT / 'submission.merge.tmp'
    new.to_csv(tmp, index=False)
    out_sha = _pxm_sha(tmp)
    os.replace(tmp, sub_path)
    rep.update(status='applied', **counts, output_sha256=out_sha,
               output_equals_custom=out_sha == rep['input_sha256']['custom'])
    return rep


try:
    if not PIPELINE_DONE and not IS_RERUN and COMMIT_MODE == 'fast':
        MERGE_REPORT = {'status': 'skipped_fast_commit'}
    else:
        MERGE_REPORT = _pxm_main()
except Exception as e:
    traceback.print_exc()
    MERGE_REPORT = {'status': 'failed', 'error': repr(e)}
print('MERGE_REPORT', json.dumps(MERGE_REPORT, indent=2))
'''

nb['cells'][15]['source'] = [line + '\n' for line in c15_code.splitlines()]

# 6. Validate AST across all cells
print("Validating Python AST across all notebook code cells...")
for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        try:
            ast.parse(src)
        except SyntaxError as e:
            print(f"AST SyntaxError in cell {idx}: {e}")
            sys.exit(1)
print("AST validation passed cleanly across all cells.")

# 7. Write destination notebook
dst_nb = os.path.join(out_dir, 'casmi26-v67-5gate-leader-promotion.ipynb')
with open(dst_nb, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print(f"Saved generated notebook to {dst_nb}")

# 8. Write kernel metadata
meta = {
    "id": "abhishek6545/casmi26-apex-sota-v67-5gate-leader-promotion",
    "title": "CASMI26 Apex SOTA v67 5Gate Leader Promotion",
    "code_file": "casmi26-v67-5gate-leader-promotion.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": ["gpu", "chemistry"],
    "dataset_sources": [
        "sanpier/casmi-spectrum-model-v1",
        "dmitriigluzdov/casmi26-fold-safe-fpnet",
        "dmitriigluzdov/casmi26-natural-product-knowledge-table",
        "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
        "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
        "sanpier/catalogue-experiment-saner",
        "metric/rdkit-2026-3-3-wheel"
    ],
    "kernel_sources": [],
    "competition_sources": [
        "enveda-CASMI26-molecule-id-mass-spectra"
    ],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435",
    "machine_shape": "NvidiaTeslaT4"
}

meta_path = os.path.join(out_dir, 'kernel-metadata.json')
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
print(f"Saved metadata to {meta_path}")
