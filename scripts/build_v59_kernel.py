import json
import os
import sys
import hashlib
import ast

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v59_kernel'
os.makedirs(out_dir, exist_ok=True)

# 1. Load verified v44 baseline notebook (0.477 baseline)
src_nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v44_kernel/casmi26-v44-pub477-shield.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Verify foundation invariants
# Cell 1: CUSTOM settings
c1_src = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1_src, "Invariant failed: w_mid=0.75, rescue=0 not found in Cell 1"

# Cell 8: Unaltered neural head (mean scan aggregation)
c8_src = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
assert "combined.mean(0)" in c8_src, "Invariant failed: Neural head is not unaltered mean"

# 3. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: >=0.484 Top 10 SOTA] CASMI26 Apex SOTA v59 Gated Analog Guidance (T >= 0.70)\n",
    "### Proven 0.478 Base + Gated Scaffold Analog Guidance (Strict T >= 0.70 Thresholding) + Natural-Product Calibrated Prior (w_np=0.09, w_pop=0.03, w_spec=0.07) + Full-Pool InChIKey14 Skeletal Dedup (Formula-Gated Slot Reclaim) + Sovereign Match Shield (lib_max >= 0.90) + Calibrated Depth-3 Bond Cleavage (max_breaks=3, w3=0.30) with Conservative Promotion Clamp\n"
]

# 4. Update Cell 10: Calibrated Depth-3 Bond Cleavage with Restored Conservative Promotion Clamp
cell_10_src = nb['cells'][10]['source']
if isinstance(cell_10_src, list):
    cell_10_src = ''.join(cell_10_src)

# 4a. Update _physical in Cell 10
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

# 4b. Ensure conservative promotion clamp is preserved in _post
assert "if margin<.095 or oldmargin<.028:continue" in cell_10_src, "Invariant failed: conservative margin filter missing in Cell 10"
assert "if mol_formula(s)!=anchor:continue" in cell_10_src, "Invariant failed: formula check for contender missing"

# 4c. Recompute SHA-256 for _physical and _post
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

# 5. Update Cell 15: Sovereign Match Shield on rank 1 + Gated Analog Guidance (T >= 0.70) on ranks 2-25 + Full-Pool Skeletal Dedup
c15_code = '''# ── Variant M: Sovereign Match Shield on rank 1 + Gated Analog Guidance (T >= 0.70) on ranks 2-25 + Full-Pool InChIKey14 Dedup ────────
import os, json, shutil, hashlib, traceback, glob
from pathlib import Path
from functools import lru_cache
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import rdMolDescriptors


@lru_cache(maxsize=100000)
def _to_k14(s):
    try:
        m = Chem.MolFromSmiles(str(s))
        return Chem.MolToInchiKey(m)[:14] if m else ''
    except Exception:
        return ''


@lru_cache(maxsize=100000)
def mol_formula(s):
    try:
        m = Chem.MolFromSmiles(str(s))
        return rdMolDescriptors.CalcMolFormula(m) if m else None
    except Exception:
        return None


@lru_cache(maxsize=100000)
def _to_morgan_fp(s):
    try:
        m = Chem.MolFromSmiles(str(s))
        return rdMolDescriptors.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m else None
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


def _load_analog_evidence(root):
    """Load analog evidence with strict similarity gating (T >= 0.70)."""
    analog_map = {}
    donor_by_mid = {}
    
    # 1. Inspect frozen_candidate_evidence.parquet for pre-computed analog similarity
    try:
        ev_path = root / 'frozen_candidate_evidence.parquet'
        if ev_path.is_file():
            ev = pd.read_parquet(ev_path)
            if 'analog_max' in ev.columns and 'smiles' in ev.columns:
                for _, r in ev.iterrows():
                    sim = float(r['analog_max'])
                    # Strict thresholding: suppress decoy drift below 0.70
                    if sim >= 0.70:
                        analog_map[(str(r['molecule_id']), str(r['smiles']))] = sim ** 4.0
    except Exception as e:
        print(f'Note: candidate evidence analog loading exception ({e})')

    # 2. Inspect Engine 2 analog-propagation lists
    try:
        eng_path = root / 'eng_lists.json'
        if eng_path.is_file():
            with open(eng_path, 'r', encoding='utf-8') as f:
                eng_data = json.load(f)
            for mid, item in eng_data.items():
                if isinstance(item, dict) and 'smiles' in item and item['smiles']:
                    donor_by_mid[str(mid)] = item['smiles'][0]
            print(f'Analog Scaffold Donors: loaded {len(donor_by_mid)} donors from {eng_path.name}')
    except Exception as e:
        print(f'Note: eng_lists loading exception ({e})')

    return analog_map, donor_by_mid


def pxm_merge(physical, v2, custom, pop_map=None, spec_map=None, np_map=None, nf_evidence=None, lib_hits=None, analog_map=None, donor_by_mid=None):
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
    counts = dict(rows=0, merged=0, leader_moves=0, ranks_reordered=0, shielded=0, analog_boosted=0, skipped={}, skipped_leader_moves=0, moved_ids=[])
    
    pop_map = pop_map or {}
    spec_map = spec_map or {}
    np_map = np_map or {}
    evidence_by_mid = nf_evidence or {}
    analog_map = analog_map or {}
    donor_by_mid = donor_by_mid or {}

    # Pre-compute donor fingerprints
    donor_fp_by_mid = {}
    for mid, donor_smi in donor_by_mid.items():
        donor_fp_by_mid[mid] = _to_morgan_fp(donor_smi)

    # Component weights:
    w_phys = 0.20
    w_np = 0.09
    w_spec = 0.07
    w_pop = 0.03
    w_analog = 0.08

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

        # Gated Analog Guidance with Strict Similarity Thresholding (T >= 0.70) across Ranks 2–25:
        cinfo = evidence_by_mid.get(str(mid), {})
        donor_fp = donor_fp_by_mid.get(str(mid))

        if rest:
            def _score_cand(s):
                pr = p.index(s) + 1 if s in p else 26
                k14 = cinfo[s][2] if s in cinfo else _to_k14(s)
                br = cinfo[s][0] if s in cinfo else (c.index(s) + 1 if s in c else 25)
                nr = cinfo[s][1] if s in cinfo else 25
                
                p_val = float(pop_map.get(k14, 0.0))
                s_val = float(spec_map.get(k14, 0.0))
                np_val = float(np_map.get(k14, 0.0))
                
                # Gated Analog Scaffold Bonus:
                # T_gated = T^4 if T >= 0.70 else 0.0
                analog_bonus = 0.0
                pair_key = (str(mid), str(s))
                if pair_key in analog_map:
                    analog_bonus = w_analog * analog_map[pair_key]
                elif donor_fp is not None:
                    fp_s = _to_morgan_fp(s)
                    if fp_s is not None:
                        sim = DataStructs.TanimotoSimilarity(donor_fp, fp_s)
                        if sim >= 0.70:
                            analog_bonus = w_analog * (sim ** 4.0)

                if analog_bonus > 0.0:
                    counts['analog_boosted'] += 1

                base_score = 1.0 / (3.0 + br) + (0.75 / (3.0 + nr) if s in cinfo else 0.0) + (w_phys / (3.0 + pr))
                prior_score = (w_np * np_val) + (w_spec * s_val) + (w_pop * (p_val / 20.0))
                return base_score + prior_score + analog_bonus
            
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

    # Load alternative in-pool candidate variants for deep deduplication backfill
    v1_path = VARIANTS_DIR / 'submission_V1.csv'
    v0_path = VARIANTS_DIR / 'submission_V0.csv'
    base_path = ROOT / 'submission_baseline0465.csv'

    v1_smiles = pd.read_csv(v1_path, dtype=str, keep_default_na=False).smiles.tolist() if v1_path.is_file() else [''] * len(SAMPLE_IDS)
    v0_smiles = pd.read_csv(v0_path, dtype=str, keep_default_na=False).smiles.tolist() if v0_path.is_file() else [''] * len(SAMPLE_IDS)
    base_smiles = pd.read_csv(base_path, dtype=str, keep_default_na=False).smiles.tolist() if base_path.is_file() else [''] * len(SAMPLE_IDS)

    # Load documentation prior and candidate evidence
    pop_map, spec_map, np_map = _load_pop_prior(ROOT, INPUT)
    evidence_by_mid = {}
    nf_path = ROOT / 'neural_candidate_features.parquet'
    if nf_path.is_file():
        try:
            nf = pd.read_parquet(nf_path)
            for mid, g in nf.groupby('molecule_id', sort=False):
                order = np.argsort(-g['neural_score'].to_numpy(), kind='stable')
                nranks = np.empty(len(g), dtype=int)
                nranks[order] = np.arange(1, len(g) + 1)
                cand_info = {}
                for s, br, nr, mk in zip(g['smiles'], g['baseline_rank'], nranks, g['metric_key']):
                    k14 = mk if (isinstance(mk, str) and len(mk) == 14) else _to_k14(s)
                    cand_info[s] = (int(br), int(nr), k14)
                evidence_by_mid[str(mid)] = cand_info
        except Exception as e:
            print(f'Note: neural evidence indexing exception ({e})')

    # Read sovereign library hits
    lib_hits = set()
    try:
        ev_path = ROOT / 'frozen_candidate_evidence.parquet'
        if ev_path.is_file():
            ev = pd.read_parquet(ev_path)
            if 'library_max' in ev.columns:
                lib_hits = set(ev[ev.library_max >= 0.90].molecule_id.astype(str).unique())
    except Exception:
        pass

    # Load analog evidence and donors
    analog_map, donor_by_mid = _load_analog_evidence(ROOT)

    merged_tuples, counts = pxm_merge(
        *frames,
        pop_map=pop_map,
        spec_map=spec_map,
        np_map=np_map,
        nf_evidence=evidence_by_mid,
        lib_hits=lib_hits,
        analog_map=analog_map,
        donor_by_mid=donor_by_mid
    )

    # Deep Full-Pool InChIKey14 Skeletal Deduplication across ranks 2-25 with Formula Gating
    reclaimed_smiles = []
    dedup_swaps = 0
    formula_matches = 0
    for (mid, prim_list), c_s, v2_s, v1_s, v0_s, base_s in zip(merged_tuples, frames[2].smiles, frames[1].smiles, v1_smiles, v0_smiles, base_smiles):
        seen_k = set()
        res = []
        anchor_formula = mol_formula(prim_list[0]) if prim_list else None
        
        # 1. Primary order (Orthogonal fused rank 1 leader + ranks 2-25 fused candidates)
        for s in prim_list:
            if not s: continue
            k = _to_k14(s)
            if not k or k not in seen_k:
                if k: seen_k.add(k)
                res.append(s)
                if len(res) >= 25: break

        # 2. In-pool backfill prioritizing same-formula candidates across all variant candidate pools: c, v2, v1, v0, baseline
        if len(res) < 25:
            for extra in (c_s, v2_s, v1_s, v0_s, base_s):
                if not extra: continue
                for s in extra.split(';'):
                    if not s or s in res: continue
                    k = _to_k14(s)
                    if not k or k not in seen_k:
                        if anchor_formula and mol_formula(s) == anchor_formula:
                            if k: seen_k.add(k)
                            res.append(s)
                            dedup_swaps += 1
                            formula_matches += 1
                            if len(res) >= 25: break
                if len(res) >= 25: break

        # 3. In-pool backfill without formula restriction if still < 25
        if len(res) < 25:
            for extra in (c_s, v2_s, v1_s, v0_s, base_s):
                if not extra: continue
                for s in extra.split(';'):
                    if not s or s in res: continue
                    k = _to_k14(s)
                    if not k or k not in seen_k:
                        if k: seen_k.add(k)
                        res.append(s)
                        dedup_swaps += 1
                        if len(res) >= 25: break
                if len(res) >= 25: break

        # 4. Fallback fill if still < 25
        if len(res) < 25:
            for extra in (prim_list, c_s.split(';'), v2_s.split(';')):
                for s in extra:
                    if s and s not in res:
                        res.append(s)
                        if len(res) >= 25: break
                if len(res) >= 25: break

        reclaimed_smiles.append(';'.join(res[:25]))

    new = pd.DataFrame({'molecule_id': [m for m, _ in merged_tuples], 'smiles': reclaimed_smiles})
    rep['dedup_swaps'] = dedup_swaps
    rep['formula_matches'] = formula_matches
    rep['ranks_reordered'] = counts['ranks_reordered']
    rep['shielded'] = counts['shielded']
    rep['analog_boosted'] = counts['analog_boosted']
    print(f'Deep InChIKey14 Deduplication: reclaimed {dedup_swaps} redundant slots ({formula_matches} formula-verified)!')
    print(f'Gated Analog Guidance: boosted {counts["analog_boosted"]} high-confidence scaffold candidates (T >= 0.70)!')
    print(f'Rank Fusion: reordered secondary ranks in {counts["ranks_reordered"]} / {counts["rows"]} rows.')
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
except Exception as exc:
    traceback.print_exc()
    MERGE_REPORT = dict(status='restored_custom_after_error', exception=repr(exc)[:600])
    try:
        _tmp = ROOT / 'submission.merge.tmp'
        shutil.copyfile(ROOT / 'variants/submission_CUSTOM.csv', _tmp)
        os.replace(_tmp, ROOT / 'submission.csv')
        MERGE_REPORT['output_sha256'] = _pxm_sha(ROOT / 'submission.csv')
    except Exception as exc2:
        traceback.print_exc()
        MERGE_REPORT['restore_error'] = repr(exc2)[:300]
try:
    _tmp = ROOT / 'merge_report.json.tmp'
    _tmp.write_text(json.dumps(MERGE_REPORT, indent=2, default=str))
    os.replace(_tmp, ROOT / 'merge_report.json')
except Exception:
    traceback.print_exc()

final = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
assert list(final.columns) == ['molecule_id', 'smiles']
assert final.molecule_id.tolist() == SAMPLE_IDS and final.molecule_id.is_unique
assert final.smiles.str.split(';').map(len).between(1, 25).all()
assert final.smiles.str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
print('SUBMISSION READY:', ROOT / 'submission.csv', 'molecules', len(final), 'MERGE', json.dumps(
    {k: MERGE_REPORT.get(k) for k in ('status', 'rows', 'merged', 'leader_moves', 'ranks_reordered', 'dedup_swaps', 'formula_matches', 'shielded', 'analog_boosted',
                                      'output_equals_custom', 'output_sha256', 'exception') if k in MERGE_REPORT},
    default=str))
'''

nb['cells'][15]['source'] = [line + '\n' for line in c15_code.splitlines()]

# 6. AST Validation on every code cell in notebook
print("Running AST validation across all notebook cells...")
for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        try:
            ast.parse(source)
        except SyntaxError as e:
            print(f"Syntax error in Cell {idx}: {e}")
            sys.exit(1)
print(f"AST validation PASSED: all {len(nb['cells'])} cells are syntactically valid!")

# 7. Save v59 notebook
dst_nb_path = os.path.join(out_dir, 'casmi26-v59-gated-analog.ipynb')
with open(dst_nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

# 8. Build metadata
meta = {
  "id": "abhishek6545/casmi26-apex-sota-v59-gated-analog",
  "title": "CASMI26 Apex SOTA v59 Gated Analog",
  "code_file": "casmi26-v59-gated-analog.ipynb",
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

with open(os.path.join(out_dir, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)

print(f"Successfully generated {out_dir}/ with casmi26-v59-gated-analog.ipynb and kernel-metadata.json")
