"""Diagnose all remaining unsolved cases (< Rank 1) on timsTOF holdout."""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, Descriptors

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

    unsolved = []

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

        if v11_rank != 1:
            top1_idx = top_cand_idx[v11_order[0]]
            top1_smi = str(pool.smiles[cand][top1_idx])
            top1_key = str(pool.keys[cand][top1_idx])
            top1_fscore = frag_scores.get(top1_smi, 0.0)
            truth_fscore = frag_scores.get(tsmi, 0.0)
            
            # Count shared vs unique atoms/bonds
            t_mol = Chem.MolFromSmiles(tsmi)
            d_mol = Chem.MolFromSmiles(top1_smi)
            t_form = rdMolDescriptors.CalcMolFormula(t_mol) if t_mol else ''
            d_form = rdMolDescriptors.CalcMolFormula(d_mol) if d_mol else ''

            unsolved.append({
                'mid': mid,
                'formula': formula,
                'v11_rank': v11_rank,
                'is_same_formula': (t_form == d_form),
                't_form': t_form,
                'd_form': d_form,
                'd_max': d_max,
                'truth_fscore': truth_fscore,
                'top1_fscore': top1_fscore,
                'truth_smi': tsmi,
                'top1_smi': top1_smi,
                'adducts': list(sub['adduct'].unique()),
            })

    print(f"\nTotal unsolved cases (< Rank 1) in n=50: {len(unsolved)} / 50")
    print(f"{'MID':<6} | {'Rank':<4} | {'Formula':<14} | {'SameF?':<6} | {'d_max':<5} | {'TruthFrag':<9} | {'Top1Frag':<9} | {'Adducts'}")
    print("-" * 80)
    for u in unsolved:
        print(f"{u['mid']:<6} | {u['v11_rank']:<4} | {u['formula']:<14} | {str(u['is_same_formula']):<6} | {u['d_max']:<5.2f} | {u['truth_fscore']:<9.4f} | {u['top1_fscore']:<9.4f} | {u['adducts']}")

    with open('artifacts/unsolved_cases_n50.json', 'w') as f:
        json.dump(unsolved, f, indent=2)

if __name__ == '__main__':
    main()
