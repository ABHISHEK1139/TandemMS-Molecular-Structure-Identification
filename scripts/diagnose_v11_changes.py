"""Diagnose detailed rank changes in v11 on timsTOF holdout."""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'artifacts', 'ref_datasets', 'v4b', 'code'))
from measure_timstoof_ordering import load_kernel, enable_local_fpnet, load_cached, blind_library
from evaluate_v10_v11_on_timstoof import compute_in_silico_frag_scores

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

    print(f"\nAnalyzing 50 holdout molecules for rank transitions...")
    results = []

    for gi, (mid, sub) in enumerate(mols):
        rec = truth_by_mid.get(mid.rsplit('_', 1)[0])
        tk = rec['key14']
        tsmi = rec.get('smiles', '')
        formula = rec.get('formula', '')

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
        base_keys = [str(x) for x in pool.keys[cand][base_order]]
        base_rank = base_keys.index(tk) + 1 if tk in base_keys else -1

        top_cand_idx = base_order[:40]
        cand_smis = [str(pool.smiles[cand][o]) for o in top_cand_idx]
        frag_scores = compute_in_silico_frag_scores(cand_smis, specs_dict)
        
        frag_vals = np.array([frag_scores.get(s, 0.0) for s in cand_smis], dtype=np.float32)
        f_std = float(np.std(frag_vals))
        f_mean = float(np.mean(frag_vals))
        frag_z = (frag_vals - f_mean) / max(f_std, 1e-6) if f_std > 1e-6 else np.zeros_like(frag_vals)

        base_margin = float(base_score[base_order[0]] - base_score[base_order[1]]) if len(base_order) > 1 else 1.0
        shield_rank1 = (base_margin >= 0.05)

        fused_score = base_score[top_cand_idx] + 0.30 * frag_z
        v11_order = list(np.argsort(-fused_score, kind='mergesort'))
        
        if shield_rank1 and 0 in v11_order and v11_order[0] != 0:
            v11_order.remove(0)
            v11_order.insert(0, 0)

        v11_top_keys = [str(pool.keys[cand][top_cand_idx[o]]) for o in v11_order]
        rem_keys = [str(pool.keys[cand][o]) for o in base_order[40:]]
        v11_all_keys = v11_top_keys + rem_keys
        v11_rank = v11_all_keys.index(tk) + 1 if tk in v11_all_keys else -1

        delta_rr = (1.0/v11_rank if 1 <= v11_rank <= 25 else 0.0) - (1.0/base_rank if 1 <= base_rank <= 25 else 0.0)

        results.append({
            'mid': mid,
            'formula': formula,
            'base_rank': base_rank,
            'v11_rank': v11_rank,
            'delta_rr': delta_rr,
            'base_margin': base_margin,
            'shield_rank1': shield_rank1,
            'truth_frag_score': frag_scores.get(tsmi, 0.0),
            'top1_base_frag_score': frag_vals[0] if len(frag_vals) > 0 else 0.0,
            'top1_smi': cand_smis[0] if len(cand_smis) > 0 else '',
            'truth_smi': tsmi
        })

    print(f"\n{'MID':<6} | {'Formula':<15} | {'BaseR':<5} -> {'v11R':<5} | {'Delta RR':<9} | {'Margin':<7} | {'Shield':<6} | {'TruthFrag':<9} | {'Top1Frag':<9}")
    print("-" * 85)
    for r in results:
        if r['base_rank'] != r['v11_rank']:
            print(f"{r['mid']:<6} | {r['formula']:<15} | {r['base_rank']:<5} -> {r['v11_rank']:<5} | {r['delta_rr']:<+9.4f} | {r['base_margin']:<7.4f} | {str(r['shield_rank1']):<6} | {r['truth_frag_score']:<9.4f} | {r['top1_base_frag_score']:<9.4f}")

if __name__ == '__main__':
    main()
