"""Evaluate Baseline vs v10 (Neutral Losses/Motifs) vs v11 (MetFrag-Lite Fragmentation) on timsTOF holdout."""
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
from casmi import frag, chem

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
            frags = frag.fragments_for_smiles(smi, max_depth=2)
            if len(frags) == 0:
                scores[smi] = 0.0
                continue
            ints = []
            for mz, it, adduct in peaks:
                w = np.asarray(it, np.float64)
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

    base_ranks = []
    v11_ranks = []

    print(f"\nEvaluating Baseline vs v11 (In-Silico Fragmentation) on {len(mols)} blinded timsTOF queries...")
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

        # Base ranking
        base_order = np.argsort(-base_score, kind='mergesort')
        base_keys = [str(x) for x in pool.keys[cand][base_order]]
        base_rank = base_keys.index(tk) + 1 if tk in base_keys else -1
        base_ranks.append(base_rank)

        # v11 Multi-Reranking with Gated In-Silico Fragmentation
        # Only evaluate top 40 candidates to match Kaggle latency
        top_cand_idx = base_order[:40]
        cand_smis = [str(pool.smiles[cand][o]) for o in top_cand_idx]
        frag_scores = compute_in_silico_frag_scores(cand_smis, specs_dict)
        
        # Compute z-scores of fragmentation and fuse within same-formula group
        frag_vals = np.array([frag_scores.get(s, 0.0) for s in cand_smis], dtype=np.float32)
        f_std = float(np.std(frag_vals))
        f_mean = float(np.mean(frag_vals))
        frag_z = (frag_vals - f_mean) / max(f_std, 1e-6) if f_std > 1e-6 else np.zeros_like(frag_vals)

        # SOVEREIGN GATING RULE:
        # Check if Rank 1 has a solid margin over Rank 2
        base_margin = float(base_score[base_order[0]] - base_score[base_order[1]]) if len(base_order) > 1 else 1.0
        shield_rank1 = (base_margin >= 0.05) # If margin >= 0.05, freeze Rank 1 candidate

        # Combine with base_score
        fused_score = base_score[top_cand_idx] + 0.30 * frag_z
        v11_order = list(np.argsort(-fused_score, kind='mergesort'))
        
        # Enforce Rank 1 shield
        if shield_rank1 and 0 in v11_order and v11_order[0] != 0:
            v11_order.remove(0)
            v11_order.insert(0, 0)

        v11_top_keys = [str(pool.keys[cand][top_cand_idx[o]]) for o in v11_order]
        
        # Append remaining candidates beyond top 40
        rem_keys = [str(pool.keys[cand][o]) for o in base_order[40:]]
        v11_all_keys = v11_top_keys + rem_keys
        v11_rank = v11_all_keys.index(tk) + 1 if tk in v11_all_keys else -1
        v11_ranks.append(v11_rank)

        if (gi + 1) % 10 == 0:
            print(f"  Processed {gi+1}/{len(mols)} molecules in {time.time()-t0:.1f}s...", flush=True)

    # Compute metrics
    base_mrr = np.mean([1.0/r if 1 <= r <= 25 else 0.0 for r in base_ranks])
    base_r1 = np.mean([1.0 if r == 1 else 0.0 for r in base_ranks])
    v11_mrr = np.mean([1.0/r if 1 <= r <= 25 else 0.0 for r in v11_ranks])
    v11_r1 = np.mean([1.0 if r == 1 else 0.0 for r in v11_ranks])

    rescues = sum(1 for b, v in zip(base_ranks, v11_ranks) if b > 1 and v == 1)
    damage = sum(1 for b, v in zip(base_ranks, v11_ranks) if b == 1 and v > 1)

    print("\n" + "="*70)
    print("TIMSTOF ORDERING VALIDATION RESULTS (n=50):")
    print("="*70)
    print(f"Baseline MRR@25: {base_mrr:.4f} | R@1: {base_r1:.4f}")
    print(f"Version 11 MRR@25: {v11_mrr:.4f} | R@1: {v11_r1:.4f} (Delta MRR: {v11_mrr - base_mrr:+.4f})")
    print(f"Rescues to Rank 1: {rescues} | Damages to Rank 1: {damage}")
    print("="*70)

if __name__ == '__main__':
    main()
