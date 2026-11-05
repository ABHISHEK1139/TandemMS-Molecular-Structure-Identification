"""Test fragmentation peak intensity weighting and tolerances on timsTOF holdout."""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'artifacts', 'ref_datasets', 'v4b', 'code'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'artifacts', 'ref_datasets', 'glacier'))
import gl_fuse
from measure_timstoof_ordering import load_kernel, enable_local_fpnet, load_cached, blind_library
from casmi import frag

def compute_frag_scores_weighted(candidates, query_specs, power=1.0, tol_da=0.005, tol_ppm=10.0, hshift=2):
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
            frags = frag.fragments_for_smiles(smi, max_depth=2)
            if len(frags) == 0:
                scores[smi] = 0.0
                continue
            ints = []
            for mz, it, adduct in peaks:
                w = np.asarray(it, np.float64) ** power
                tot = w.sum()
                if tot <= 0: continue
                ok = np.zeros(len(mz), bool)
                for d in frag.ion_deltas(adduct):
                    ok |= frag.explain_peaks(frags, mz, w, d, hshift, tol_da, tol_ppm)
                ints.append(w[ok].sum() / tot)
            scores[smi] = float(np.mean(ints)) if ints else 0.0
        except Exception:
            scores[smi] = 0.0
    return scores

def main():
    K = load_kernel()
    enable_local_fpnet(K)
    K.load_neural_ensemble()
    pool, L, rep, rep_key, rep_nm = load_cached(K)
    CFG = K.CFG

    holdout = 'artifacts/timstoof_holdout'
    q = pd.read_parquet(f'{holdout}/queries.parquet')
    recs = [json.loads(l) for l in open(f'{holdout}/records.jsonl')]
    truth_by_mid = {r['key14']: r for r in recs}
    L, rep, rep_key, rep_nm = blind_library(L, rep, rep_key, rep_nm, [r['key14'] for r in recs])

    q['nm'] = K.neutral_mass(q['precursor_mz'].values.astype(np.float64), q['adduct'].values)
    mols = list(q.groupby('molecule_id'))[:50]

    cached = []
    print("Precomputing base scores for 50 molecules...", flush=True)
    for gi, (mid, sub) in enumerate(mols):
        rec = truth_by_mid.get(mid.rsplit('_', 1)[0])
        tk = rec['key14']
        nms = sub['nm'].values[np.isfinite(sub['nm'].values)]
        target_cal = float(np.median(nms)) * (1.0 - CFG.PPM_OFFSET / 1e6)
        specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]
        specs_dict = [dict(mz=r.ms2_mzs, it=r.ms2_normalized_intensities, adduct=r.adduct) for r in sub.itertuples()]

        lib_hits = K.search_library_direct(L, specs, target_cal)
        analog_hits = K.search_analogs_shifted(L, specs, target_cal, rep, rep_key, rep_nm)
        ids, sims_l = [], []
        for kk, ss in analog_hits:
            i = pool.k2i.get(kk, -1)
            if i >= 0:
                ids.append(i)
                sims_l.append(ss)
        afp = pool.fps(np.array(ids)) if ids else None
        sims = np.array(sims_l, np.float32)

        cand = pool.window(target_cal, CFG.PPM_WIN)
        if not len(cand):
            cand = pool.window(target_cal, CFG.PPM_FALLBACK)
        zlog = K.predict_model_logits(sub)
        cfp = pool.fps(cand)
        lv = np.array([lib_hits.get(pool.keys[c], 0.0) for c in cand], np.float32)
        mass_ch = (-np.abs(pool.mass[cand] - target_cal) / max(target_cal, 1e-9) * 1e6 / 100.0 + K.source_prior(pool.sources[cand]))
        fpnet_vec = K._fpnet_z_scores(cfp, zlog)
        d_max = float(lv.max()) if len(lv) else 0.0
        ap_vec = K._analog_max_similarity(cfp, afp, sims)
        base_score = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)

        base_order = np.argsort(-base_score, kind='mergesort')
        top_cand_idx = base_order[:40]
        cand_smis = [str(pool.smiles[cand][o]) for o in top_cand_idx]
        cand_keys = [str(pool.keys[cand][o]) for o in top_cand_idx]
        cand_scores = [float(base_score[o]) for o in top_cand_idx]
        forms = [rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else s for s in cand_smis]

        base_keys = [str(x) for x in pool.keys[cand][base_order]]
        base_rank = base_keys.index(tk) + 1 if tk in base_keys else -1

        cached.append({
            'tk': tk, 'smis': cand_smis, 'keys': cand_keys, 'scores': cand_scores,
            'forms': forms, 'specs_dict': specs_dict, 'base_rank': base_rank,
            'base_order': base_order, 'cand_indices': cand, 'd_max': d_max
        })

    base_ranks = [c['base_rank'] for c in cached]
    base_mrr = np.mean([1.0/r if 1 <= r <= 25 else 0.0 for r in base_ranks])
    print(f"Base MRR@25: {base_mrr:.4f} | R@1: {np.mean([1.0 if r==1 else 0.0 for r in base_ranks]):.4f}\n")

    # Test powers and tolerances
    experiments = [
        ('Linear (power=1.0, 10ppm)', 1.0, 10.0),
        ('Sqrt (power=0.5, 10ppm)', 0.5, 10.0),
        ('Power=0.75, 10ppm', 0.75, 10.0),
        ('Power=1.0, 5ppm tight', 1.0, 5.0),
        ('Power=1.0, 15ppm loose', 1.0, 15.0),
    ]

    for label, pwr, tol_ppm in experiments:
        t_exp = time.time()
        ranks = []
        rescues, damage = 0, 0
        for c in cached:
            frag_d = compute_frag_scores_weighted(c['smis'], c['specs_dict'], power=pwr, tol_ppm=tol_ppm)
            order = gl_fuse.rerank_multi(c['smis'], c['keys'], c['scores'], c['forms'], [frag_d], [0.40], top_n=len(c['smis']))
            
            top_keys = [c['keys'][i] for i in order]
            rem_keys = [str(pool.keys[c['cand_indices']][o]) for o in c['base_order'][40:]]
            all_keys = top_keys + rem_keys
            r = all_keys.index(c['tk']) + 1 if c['tk'] in all_keys else -1
            ranks.append(r)
            if c['base_rank'] > 1 and r == 1: rescues += 1
            elif c['base_rank'] == 1 and r > 1: damage += 1

        mrr = np.mean([1.0/r if 1 <= r <= 25 else 0.0 for r in ranks])
        r1 = np.mean([1.0 if r == 1 else 0.0 for r in ranks])
        print(f"{label:<30} | MRR@25: {mrr:.4f} | R@1: {r1:.4f} | Rescues: {rescues} | Damage: {damage} | Delta: {mrr-base_mrr:+.4f} | Time: {time.time()-t_exp:.1f}s")

if __name__ == '__main__':
    main()
