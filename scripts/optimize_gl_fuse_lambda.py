"""Optimize lambda_frag in gl_fuse.rerank_multi on timsTOF holdout."""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'artifacts', 'ref_datasets', 'v4b', 'code'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'artifacts', 'ref_datasets', 'glacier'))
import gl_fuse
from measure_timstoof_ordering import load_kernel, enable_local_fpnet, load_cached, blind_library
from evaluate_v10_v11_on_timstoof import compute_in_silico_frag_scores

def get_formula(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        return rdMolDescriptors.CalcMolFormula(m) if m else smi
    except Exception:
        return smi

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

    cached_queries = []
    print(f"Precomputing base channels and fragmentation for 50 molecules...", flush=True)
    t0 = time.time()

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
        cand_forms = [get_formula(s) for s in cand_smis]
        frag_dict = compute_in_silico_frag_scores(cand_smis, specs_dict)

        base_keys = [str(x) for x in pool.keys[cand][base_order]]
        base_rank = base_keys.index(tk) + 1 if tk in base_keys else -1

        cached_queries.append({
            'tk': tk,
            'cand_smis': cand_smis,
            'cand_keys': cand_keys,
            'cand_scores': cand_scores,
            'cand_forms': cand_forms,
            'frag_dict': frag_dict,
            'base_rank': base_rank,
            'base_order': base_order,
            'cand_indices': cand,
            'd_max': d_max,
        })

    print(f"Precomputed 50 queries in {time.time()-t0:.1f}s!\n", flush=True)

    base_ranks = [q['base_rank'] for q in cached_queries]
    base_mrr = np.mean([1.0/r if 1 <= r <= 25 else 0.0 for r in base_ranks])
    base_r1 = np.mean([1.0 if r == 1 else 0.0 for r in base_ranks])
    print(f"Base MRR@25: {base_mrr:.4f} | R@1: {base_r1:.4f}\n")

    # Sweep lambdas and test Sovereign Shields
    lambdas = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 1.00]
    results = []

    for lam in lambdas:
        for shield_type in ['none', 'lib_shield', 'margin_0.05', 'lib_or_margin_0.05']:
            ranks = []
            rescues, damage = 0, 0

            for q in cached_queries:
                tk = q['tk']
                smis = q['cand_smis']
                keys = q['cand_keys']
                scores = q['cand_scores']
                forms = q['cand_forms']
                frag = q['frag_dict']
                d_max = q['d_max']
                base_r = q['base_rank']

                # Compute margin between rank 1 and 2 in base scores
                margin = (scores[0] - scores[1]) if len(scores) > 1 else 1.0

                order = gl_fuse.rerank_multi(smis, keys, scores, forms, [frag], [lam], top_n=len(smis))

                shield_active = False
                if shield_type == 'lib_shield' and d_max >= 0.90:
                    shield_active = True
                elif shield_type == 'margin_0.05' and margin >= 0.05:
                    shield_active = True
                elif shield_type == 'lib_or_margin_0.05' and (d_max >= 0.90 or margin >= 0.05):
                    shield_active = True

                if shield_active and 0 in order and order[0] != 0:
                    order.remove(0)
                    order.insert(0, 0)

                top_keys = [keys[i] for i in order]
                rem_keys = [str(pool.keys[q['cand_indices']][o]) for o in q['base_order'][40:]]
                all_keys = top_keys + rem_keys
                r = all_keys.index(tk) + 1 if tk in all_keys else -1
                ranks.append(r)

                if base_r > 1 and r == 1:
                    rescues += 1
                elif base_r == 1 and r > 1:
                    damage += 1

            mrr = np.mean([1.0/r if 1 <= r <= 25 else 0.0 for r in ranks])
            r1 = np.mean([1.0 if r == 1 else 0.0 for r in ranks])
            results.append({
                'lam': lam,
                'shield': shield_type,
                'mrr': mrr,
                'r1': r1,
                'rescues': rescues,
                'damage': damage,
                'delta_mrr': mrr - base_mrr,
            })

    df = pd.DataFrame(results)
    df = df.sort_values('mrr', ascending=False)
    print("="*85)
    print("GRID SEARCH RESULTS (gl_fuse.rerank_multi within same-formula groups):")
    print("="*85)
    print(f"{'Lambda':<8} | {'Shield Type':<20} | {'MRR@25':<8} | {'R@1':<8} | {'Rescues':<8} | {'Damage':<8} | {'Delta MRR'}")
    print("-" * 85)
    for _, row in df.head(15).iterrows():
        print(f"{row['lam']:<8.2f} | {row['shield']:<20} | {row['mrr']:<8.4f} | {row['r1']:<8.4f} | {row['rescues']:<8} | {row['damage']:<8} | {row['delta_mrr']:+.4f}")

if __name__ == '__main__':
    main()
