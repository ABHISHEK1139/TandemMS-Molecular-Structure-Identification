"""Pre-flight dry-run of SOTA 25-Feature GBDT Meta-Ranker Pipeline (Kernel v24)."""
import sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
if str(ROOT / "kaggle_submission_kernel") not in sys.path: sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))

import pandas as pd
import pyarrow.parquet as pq
import numpy as np

from kaggle_submission_kernel import submission_script

def test_dry_run():
    print("=" * 85)
    print("  PRE-FLIGHT LOCAL DRY-RUN: KERNEL VERSION 24 (GBDT META-RANKER)")
    print("=" * 85, flush=True)

    submission_script.load_neural_ensemble()
    pool = submission_script.build_candidate_pool()
    L = submission_script.load_unified_library()
    rep, rep_key, rep_nm, rep_ces = submission_script.build_analog_reps(L)
    rankers = submission_script.fit_bagged_meta_rankers()

    test_path = submission_script.find_file('test.parquet')
    te = pq.read_table(test_path).to_pandas()
    te['nm'] = submission_script.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    mols = list(te.groupby('molecule_id'))[:5] # Test first 5 molecules

    print(f"\nEvaluating first {len(mols)} test molecules...", flush=True)
    frag_cache = {}
    rows = []

    for gi, (mid, sub) in enumerate(mols):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        smis = []
        if len(nms):
            target = float(np.median(nms))
            target_cal = target * (1.0 - submission_script.CFG.PPM_OFFSET / 1e6)
            ce_col = 'collision_energy_ev' if 'collision_energy_ev' in sub.columns else ('collision_energy' if 'collision_energy' in sub.columns else None)
            if ce_col and len(sub[ce_col].dropna()):
                try: ce_mean = float(np.mean([float(np.mean(np.atleast_1d(x))) for x in sub[ce_col].dropna().values]))
                except Exception: ce_mean = 25.0
            else:
                ce_mean = 25.0

            specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]

            lib_hits = submission_script.search_library_direct(L, specs, target_cal)
            analogs = submission_script.search_analogs_shifted(L, specs, target_cal, rep, rep_key, rep_nm, rep_ces, ce_mean)

            cand = pool.window(target_cal, submission_script.CFG.PPM_WIN)
            if len(cand) == 0:
                cand = pool.window(target_cal, submission_script.CFG.PPM_FALLBACK)

            if len(cand):
                nc = len(cand)
                c_mass = pool.mass[cand]
                c_keys = pool.keys[cand]
                c_srcs = pool.sources[cand]

                ppm_errs = np.abs(c_mass - target_cal) / target_cal * 1e6
                source_priors = np.where(c_srcs == 'TRAIN', 0.05, np.where(c_srcs == 'COCONUT', 0.02, 0.0)).astype(np.float32)
                score_mass = -ppm_errs / 100.0 + source_priors

                lv = np.array([lib_hits.get(k, 0.0) for k in c_keys], dtype=np.float32)

                ids, sims = [], []
                for k, s in analogs:
                    i = pool.k2i.get(k, -1)
                    if i >= 0:
                        ids.append(i)
                        sims.append(s)
                afp = pool.fps(np.array(ids)) if ids else None

                cfp = pool.fps(cand)
                zlog = submission_script.predict_model_logits(sub)
                raw_fpnet = cfp.astype(np.float32) @ zlog if zlog is not None else None

                r0 = next(sub.itertuples())
                adduct = getattr(r0, 'adduct', '[M+H]+')
                mz_merged, it_merged = submission_script._merge_peaks(sub)

                frag_scores = np.zeros(nc, dtype=np.float32)
                for i in range(nc):
                    s = pool.smiles[cand[i]]
                    if s not in frag_cache:
                        frag_cache[s] = submission_script.fragment_masses_single(s)
                    fm = frag_cache[s]
                    frag_scores[i] = submission_script.explain_score_adduct(fm, mz_merged, it_merged, adduct, tol=submission_script.CFG.MZ_TOL)

                X_cand = submission_script.extract_rank_features(cfp, lv, afp, sims, raw_fpnet, frag_scores)
                p_gbdt = np.mean([clf.predict_proba(X_cand)[:, 1] for clf in rankers], axis=0)

                score_total = p_gbdt + 0.05 * score_mass + submission_script.CFG.ALPHA_DIRECT * lv

                if float(lv.max()) >= submission_script.CFG.SHIELD_THRESH:
                    best_direct_idx = int(np.argmax(lv))
                    score_total[best_direct_idx] += 10.0

                order = np.argsort(-score_total)[:submission_script.CFG.TOPN]
                smis = [pool.smiles[cand[i]] for i in order]

        if not smis:
            lo_fb = max(0, int(np.searchsorted(pool.mass, target_cal)) - 12)
            hi_fb = min(len(pool.mass), lo_fb + 25)
            smis = list(pool.smiles[lo_fb:hi_fb])
            if not smis: smis = ['CCO']

        rows.append((mid, ';'.join(smis[:submission_script.CFG.TOPN])))
        print(f"  [Mol {gi+1}] {mid}: pool={len(cand)}, top_direct={float(lv.max()):.3f}, returned={len(smis)} SMILES: {smis[0][:25]}...")

    print(f"\n[PASSED] Pre-flight local dry-run verified with 0 errors!")

if __name__ == "__main__":
    test_dry_run()
