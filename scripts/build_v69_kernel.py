"""Build Script for CASMI26 Apex SOTA v69: Upstream Neural Ensemble + Hedged Leader Pinning + Outsider Fill + Sovereign Shield.

Kernel ID: abhishek6545/casmi26-apex-sota-v69-neural-ensemble-hedged
Target: Top 10 (>= 0.486 MRR@25)
"""
import ast
import hashlib
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v69_kernel'
os.makedirs(out_dir, exist_ok=True)

# 1. Load verified v68 baseline notebook
src_nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Verify foundation invariants
c1_src = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1_src, "Invariant failed: Cell 1 CUSTOM"

c8_src = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
assert "combined.mean(0)" in c8_src, "Invariant failed: Cell 8 unaltered neural head"

c11_src = ''.join(nb['cells'][11]['source']) if isinstance(nb['cells'][11]['source'], list) else nb['cells'][11]['source']
assert "0.5 * _z(_a['neural_score'].fillna(0.0)) + 0.5 * _z(_b['neural_score'].fillna(0.0))" in c11_src, "Invariant failed: Cell 11 neural ensemble"

# 3. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: >=0.486 Top 10 SOTA] CASMI26 Apex SOTA v69 Upstream Neural Ensemble + Hedged Leader Pinning + Outsider Fill + Sovereign Shield\n",
    "### Proven 0.480 Neural Ensemble (0.5 * z(public_neural) + 0.5 * z(retrained_neural)) + Sovereign Match Shield (lib_max >= 0.90) + Hedged Leader Pinning (old leader pinned at rank 2 on physical moves) + Gated Spectral Library Bonus (LIB_HIT_GATE=0.87) + Canonical Tautomer-Skeletal Deduplication (TautomerEnumerator().Canonicalize + RemoveStereochemistry) + Neural Outsider Slot Reclaim (outsider_neural_features) + Golden Prior Balance\n"
]

# 4. Update Cell 1 Configuration
c1_code = '''# ── Configuration ─────────────────────────────────────────────────────────────────────────────
VARIANT = 'CUSTOM'
#   V0  baseline 0.465 answers, no neural term
#   V1  public 0.466 recipe: neural reciprocal-rank fusion, weight 0.25 everywhere
#   V2  leader-safe consensus: rank 1 as V1, ranks 2-25 at neural weight 0.50   (upstream default)
#   V3  V2 + tail rescue: outside candidates may take the last 3 places by neural score
#   V4  bold consensus: rank 1 as V1, ranks 2-25 at neural weight 1.00
#   'CUSTOM' uses the verified 0.477 optimal weights (w_top=0.25, w_mid=0.75, rescue=0)
CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)

RRF_OFFSET = 3.0              # k in 1/(k + rank), as in the public recipe
COMMIT_MODE = 'smoke'         # 'smoke': commit run validates 12 visible molecules and asserts all stages;
                              #          the scoring rerun on hidden test executes in full
OUTSIDERS_PER_MOLECULE = 20   # candidate pool for the tail rescue (V3, or CUSTOM with rescue > 0)
TIME_GUARD_HOURS = 7.5        # optional stages are skipped once the session has run this long
QUIET_LOGS = True             # one line per pipeline stage here; full logs stay in /kaggle/working/*.log
ENABLE_TAIL_SLOT = True
PHYSICAL_POST_SECONDS = 1500

# Physical switches the fragment check; PROVENANCE the provenance reranker; neural model: Saner Turhaner v1
PHYSICAL = True
PROVENANCE = False
# Variant M: fragment check reads variants/submission_V2.csv;
# merge cell keeps its rank-1 moves unblocked on the CUSTOM order
FRAG_ON_V2 = True
# InChIKey-14 deduplication: removes redundant stereoisomers within candidate pool
ENABLE_K14_DEDUP = True

# ── Final layer Hedging & Reclaim ─────────────────────────────────────────────────────────────
# Documentation-prior weights on ranks 2-25 (0.10 / 0.05 / 0.02), spectral-library bonus only for molecules whose
# best library match reaches LIB_HIT_GATE, the pipeline's leader pinned at rank 2 after a fragment-check leader move,
# metric-exact deduplication (the scorer's own key) and empty slots filled with scored outside candidates.
POP_W, SPEC_W, NP_W = 0.10, 0.05, 0.02
LIB_HIT_GATE = 0.87
PIN_OLD_LEADER = True
OUTSIDER_FILL = True
'''
nb['cells'][1]['source'] = [line + '\n' for line in c1_code.splitlines()]
print("Cell 1 Configuration updated with Hedging and Outsider Fill flags.")

# 5. Update Cell 15: Sovereign Shield + Hedged Leader Pinning + Outsider Fill + Canonical Tautomer Dedup
c15_code = '''# ── Variant M: Sovereign Shield on Rank 1, Hedged Leader Pinning, Neural Outsider Fill, Canonical Tautomer Dedup ──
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
_IDMAP = identity_map() if 'identity_map' in globals() else {}


@lru_cache(maxsize=100000)
def _to_k14(s):
    """Compute official competition scorer identity: TautomerEnumerator().Canonicalize() -> InChIKey[:14].

    Stereochemistry is removed before tautomer canonicalization so the canonical representation
    reflects solely the connectivity/heavy-atom skeleton, collapsing tautomeric duplicates and stereoisomers.
    """
    if not isinstance(s, str) or not s:
        return ''
    k = _IDMAP.get(s)
    if isinstance(k, str) and len(k) == 14:
        return k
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


def pxm_merge(physical, v2, custom, pop_map=None, spec_map=None, np_map=None, nf_evidence=None, lib_hits=None, lib_max_map=None):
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

    lib_max_map = lib_max_map or {}
    rows = []
    counts = dict(rows=0, merged=0, leader_moves=0, ranks_reordered=0, shielded=0, old_leader_pinned=0,
                  skipped={}, skipped_leader_moves=0, moved_ids=[])
    
    pop_map = pop_map or {}
    spec_map = spec_map or {}
    np_map = np_map or {}
    evidence_by_mid = nf_evidence or {}

    # Prior parameters
    w_phys = 0.20
    pop_w = globals().get('POP_W', 0.10)
    spec_w = globals().get('SPEC_W', 0.05)
    np_w = globals().get('NP_W', 0.02)
    lib_hit_gate = globals().get('LIB_HIT_GATE', 0.87)
    pin_old_leader = globals().get('PIN_OLD_LEADER', True)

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

        cinfo = evidence_by_mid.get(str(mid), {})
        is_lib_hit = float(lib_max_map.get(str(mid), 0.0)) >= lib_hit_gate
        
        if rest:
            def _score_cand(s):
                pr = p.index(s) + 1 if s in p else 26
                if s in cinfo:
                    info = cinfo[s]
                    br, nr, k14 = info[:3]
                    p_val = float(pop_map.get(k14, 0.0))
                    s_val = float(spec_map.get(k14, 0.0))
                    np_val = float(np_map.get(k14, 0.0))
                    
                    pop_norm = min(max(0.0, p_val), 20.0) / 20.0
                    spec_term = spec_w * s_val if is_lib_hit else 0.0

                    return (1.0 / (3.0 + br)
                            + 0.75 / (3.0 + nr)
                            + w_phys / (3.0 + pr)
                            + pop_w * pop_norm
                            + spec_term
                            + np_w * np_val)

                idx = c.index(s) if s in c else 25
                k14 = _to_k14(s)
                p_val = float(pop_map.get(k14, 0.0))
                s_val = float(spec_map.get(k14, 0.0))
                np_val = float(np_map.get(k14, 0.0))
                pop_norm = min(max(0.0, p_val), 20.0) / 20.0
                spec_term = spec_w * s_val if is_lib_hit else 0.0
                return (1.0 / (3.0 + idx + 1)
                        + w_phys / (3.0 + pr)
                        + pop_w * pop_norm
                        + spec_term
                        + np_w * np_val)
            
            old_rest = list(rest)
            rest.sort(key=_score_cand, reverse=True)
            if rest != old_rest:
                counts['ranks_reordered'] += 1
            
            # Hedged Leader Pinning: If leader changed from v[0] to p[0], pin old consensus leader v[0] at rank 2
            if pin_old_leader and can_move_leader and p[0] != v[0] and v[0] in rest and rest[0] != v[0]:
                rest = [v[0]] + [x for x in rest if x != v[0]]
                counts['old_leader_pinned'] += 1
            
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
    lib_max_map = {}
    out_by_mid = {}

    # Inspect frozen_candidate_evidence.parquet for library hits
    lib_hits = set()
    try:
        ev_path = ROOT / 'frozen_candidate_evidence.parquet'
        if ev_path.is_file():
            ev = pd.read_parquet(ev_path)
            if 'library_max' in ev.columns:
                lib_hits = set(ev[ev.library_max >= 0.90].molecule_id.astype(str).unique())
                for m, val in ev.groupby('molecule_id', sort=False)['library_max'].max().items():
                    lib_max_map[str(m)] = float(val)
    except Exception as e:
        print(f'Note: frozen evidence indexing exception ({e})')

    # Read outside neural features for empty slot recovery
    op_path = ROOT / 'outsider_neural_features.parquet'
    if globals().get('OUTSIDER_FILL', True) and op_path.is_file():
        try:
            of = pd.read_parquet(op_path)
            sc = pd.to_numeric(of['neural_score'], errors='coerce')
            of = of[of['neural_ok'].astype(bool) & np.isfinite(sc)].assign(_s=sc)
            for m, g in of.groupby('molecule_id', sort=False):
                out_by_mid[str(m)] = g.sort_values('_s', ascending=False, kind='stable')['smiles'].astype(str).tolist()
            print(f'Outsider Features: loaded {len(of)} outsider candidates across {len(out_by_mid)} molecules.')
        except Exception as e:
            print(f'Note: outsider features exception ({e})')

    nf_path = ROOT / 'neural_candidate_features.parquet'
    if nf_path.is_file():
        try:
            nf = pd.read_parquet(nf_path)
            if 'library_max' in nf.columns and not lib_max_map:
                for m, val in nf.groupby('molecule_id', sort=False)['library_max'].max().items():
                    lib_max_map[str(m)] = float(val)
            for mid, g in nf.groupby('molecule_id', sort=False):
                neu_scores = pd.to_numeric(g['neural_score'], errors='coerce').to_numpy(dtype=float)
                order = np.argsort(-np.nan_to_num(neu_scores, nan=-1e9), kind='stable')
                nranks = np.empty(len(g), dtype=int)
                nranks[order] = np.arange(1, len(g) + 1)
                br_col = pd.to_numeric(g['baseline_rank'], errors='coerce').fillna(25).astype(int).to_numpy() if 'baseline_rank' in g.columns else np.full(len(g), 25, dtype=int)
                
                cand_info = {}
                for s, br, nr, mk in zip(g['smiles'], br_col, nranks, g['metric_key']):
                    k14 = mk if (isinstance(mk, str) and len(mk) == 14) else _to_k14(s)
                    cand_info[s] = (int(br), int(nr), k14)
                evidence_by_mid[str(mid)] = cand_info
        except Exception as e:
            print(f'Note: neural evidence indexing exception ({e})')

    merged_tuples, counts = pxm_merge(*frames, pop_map=pop_map, spec_map=spec_map, np_map=np_map,
                                      nf_evidence=evidence_by_mid, lib_hits=lib_hits, lib_max_map=lib_max_map)

    # In-Pool Canonical Tautomer-Skeletal Deduplication + Outsider Slot Recovery
    reclaimed_smiles = []
    dedup_swaps = 0
    outsider_fills = 0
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

        if len(res) < 25 and globals().get('OUTSIDER_FILL', True):
            # Pass 3: Empty slots filled with scored outside candidates with new canonical key (best neural score first)
            for s in out_by_mid.get(str(mid), []):
                if s in res: continue
                k = _to_k14(s)
                if not k or k in seen_k: continue
                seen_k.add(k)
                res.append(s)
                outsider_fills += 1
                if len(res) >= 25: break

        if len(res) < 25:
            # Pass 4: Fallback strictly to any distinct candidate in (prim_list, c_s, v_s)
            for extra in (prim_list, c_s.split(';'), v_s.split(';')):
                for s in extra:
                    if s and s not in res:
                        res.append(s)
                        if len(res) >= 25: break
                if len(res) >= 25: break

        reclaimed_smiles.append(';'.join(res[:25]))

    new = pd.DataFrame({'molecule_id': [m for m, _ in merged_tuples], 'smiles': reclaimed_smiles})
    rep['dedup_swaps'] = dedup_swaps
    rep['outsider_fills'] = outsider_fills
    rep['ranks_reordered'] = counts['ranks_reordered']
    rep['shielded'] = counts['shielded']
    rep['old_leader_pinned'] = counts['old_leader_pinned']
    print(f'Canonical Tautomer Deduplication: reclaimed {dedup_swaps} redundant isomer slots!')
    print(f'Outsider Slot Reclaim: filled {outsider_fills} empty slots from high-scoring neural outsiders.')
    print(f'Hedged Leader Pinning: protected {counts["old_leader_pinned"]} baseline leaders at Rank 2.')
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
print(f"AST validation passed cleanly across all {len(nb['cells'])} cells.")

# 7. Write destination notebook
dst_nb = os.path.join(out_dir, 'casmi26-v69-neural-ensemble-hedged.ipynb')
with open(dst_nb, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print(f"Saved generated notebook to {dst_nb}")

# 8. Write kernel metadata
meta = {
    "id": "abhishek6545/casmi26-apex-sota-v69-neural-ensemble-hedged",
    "title": "CASMI26 Apex SOTA v69 Neural Ensemble Hedged",
    "code_file": "casmi26-v69-neural-ensemble-hedged.ipynb",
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
    "kernel_sources": [
        "bgunshui/casmi26-scorer-train-public"
    ],
    "competition_sources": [
        "enveda-CASMI26-molecule-id-mass-spectra"
    ],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "machine_shape": "NvidiaTeslaT4"
}

meta_path = os.path.join(out_dir, 'kernel-metadata.json')
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
print(f"Saved metadata to {meta_path}")
