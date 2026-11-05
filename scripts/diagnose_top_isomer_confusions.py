"""Diagnose why the true structure is beaten at Ranks 2-5 on the timsTOF holdout."""
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_timstoof_ordering import load_kernel, enable_local_fpnet, load_cached, blind_library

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

    # Load the ranks from previous experiment
    res = json.load(open('artifacts/validation/timstoof_ordering_experiments.json'))
    ranks = res['ranks']['base (V30)']

    print(f"\nAnalyzing molecules where truth is at Rank 2..5:")
    print("=" * 70)

    for gi, (mid, sub) in enumerate(mols):
        rk = ranks[gi]
        if rk not in (2, 3, 4, 5):
            continue

        rec = truth_by_mid.get(mid.rsplit('_', 1)[0])
        tk = rec['key14']
        truth_smi = rec['smiles']
        truth_form = rec['formula']

        nms = sub['nm'].values[np.isfinite(sub['nm'].values)]
        target_cal = float(np.median(nms)) * (1.0 - CFG.PPM_OFFSET / 1e6)
        specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]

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
        sc = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)

        order = np.argsort(-sc, kind='mergesort')
        sorted_keys = [str(x) for x in pool.keys[cand][order]]
        sorted_smis = [str(pool.smiles[cand][o]) for o in order]
        sorted_scores = sc[order]

        print(f"\nMolecule {gi} (ID: {mid}):")
        print(f"  Truth Key14: {tk} (Rank {rk}) | Formula: {truth_form}")
        print(f"  Truth SMILES: {truth_smi}")
        print(f"  Rank 1 Key14: {sorted_keys[0]} | Score: {sorted_scores[0]:.4f}")
        print(f"  Rank 1 SMILES: {sorted_smis[0]}")
        print(f"  Truth Score:  {sorted_scores[rk-1]:.4f} (Margin to Rank 1: {sorted_scores[0] - sorted_scores[rk-1]:.4f})")
        print(f"  Channel breakdown for Rank 1 vs Truth:")
        cand_keys = [str(x) for x in pool.keys[cand]]
        t_idx = cand_keys.index(tk)
        top_idx = cand_keys.index(sorted_keys[0])
        print(f"    FPNet z-score: Rank 1 = {fpnet_vec[top_idx]:.3f} vs Truth = {fpnet_vec[t_idx]:.3f}")
        print(f"    Analog sim:    Rank 1 = {ap_vec[top_idx]:.3f} vs Truth = {ap_vec[t_idx]:.3f}")
        print(f"    Mass / Prior:  Rank 1 = {mass_ch[top_idx]:.3f} vs Truth = {mass_ch[t_idx]:.3f}")

if __name__ == '__main__':
    main()
