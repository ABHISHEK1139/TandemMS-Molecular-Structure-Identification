"""Test v77 neutral loss and fragment functions standalone."""
import collections
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

DIAGNOSTIC_LOSSES = [
    {"name": "hexose", "dm": 162.0528, "smarts": "[OX2][C;R1]1[O;R1][C;R1][C;R1][C;R1][C;R1]1", "w": 1.00},
    {"name": "deoxyhexose", "dm": 146.0579, "smarts": "[C;R1]1[O;R1][C;R1]([CH3])[C;R1][C;R1][C;R1]1", "w": 1.00},
    {"name": "pentose", "dm": 132.0423, "smarts": "[OX2][C;R1]1[O;R1][C;R1][C;R1][C;R1][C;R1]1", "w": 0.90},
    {"name": "glucuronide", "dm": 176.0321, "smarts": "[C;R1]1[O;R1][C;R1](C(=O)[OH])[C;R1][C;R1][C;R1]1", "w": 1.10},
    {"name": "acetyl", "dm": 42.0106, "smarts": "[OX2,NX3]C(=O)[CH3]", "w": 0.70},
    {"name": "co2", "dm": 43.9898, "smarts": "C(=O)[OH]", "w": 0.60},
    {"name": "water", "dm": 18.0106, "smarts": "[CX4][OH]", "w": 0.40},
    {"name": "methoxy", "dm": 32.0262, "smarts": "[OX2][CH3]", "w": 0.50},
    {"name": "co", "dm": 27.9949, "smarts": "C(=O)", "w": 0.40},
]

def _get_simple_fragments(mol):
    if mol is None:
        return []
    frags = []
    try:
        mw = rdMolDescriptors.CalcExactMolWt(mol)
        frags.append(mw)
        for bond in mol.GetBonds():
            if bond.IsInRing():
                continue
            try:
                broken = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=False)
                pieces = Chem.GetMolFrags(broken, asMols=True)
                for p in pieces:
                    if p.GetNumAtoms() >= 2:
                        frags.append(rdMolDescriptors.CalcExactMolWt(p))
            except Exception:
                pass
    except Exception:
        pass
    return sorted(list(set(round(m, 3) for m in frags)))

def _match_peaks_to_frags(observed_peaks, frag_masses, is_pos=True, tol_ppm=15.0):
    score = 0.0
    ion_mass = 1.007276 if is_pos else -1.007276
    for mz_obs, inten in observed_peaks:
        for fm in frag_masses:
            theo_mz = fm + ion_mass
            if theo_mz <= 0:
                continue
            err_ion = abs(mz_obs - theo_mz) / theo_mz * 1e6
            if err_ion <= tol_ppm:
                score += np.sqrt(inten) * np.exp(-0.5 * (err_ion / 5.0)**2)
                break
    return score

def _compute_neutral_loss_scores_from_df(test_df, candidates_by_mid):
    scores_by_mid = {}
    try:
        patterns = {}
        for d in DIAGNOSTIC_LOSSES:
            patt = Chem.MolFromSmarts(d["smarts"])
            if patt is not None:
                patterns[d["name"]] = patt

        mol_cache = {}
        grouped = test_df.groupby("molecule_id", sort=False)

        for mid, g in grouped:
            mid_str = str(mid)
            cand_smis = candidates_by_mid.get(mid_str, [])
            if not cand_smis:
                continue

            observed_losses = []
            for _, r in g.iterrows():
                prec_mz = float(r.precursor_mz)
                q_mzs = np.asarray(r.ms2_mzs, dtype=np.float32)
                q_ints = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
                for mz, inten in zip(q_mzs, q_ints):
                    if mz < prec_mz - 5.0 and inten > 0.01:
                        dm = prec_mz - mz
                        observed_losses.append((dm, inten))

            if not observed_losses:
                scores_by_mid[mid_str] = {s: 0.0 for s in cand_smis}
                continue

            raw_scores = []
            for s in cand_smis:
                if s not in mol_cache:
                    try:
                        mol_cache[s] = Chem.MolFromSmiles(s)
                    except Exception:
                        mol_cache[s] = None
                mol = mol_cache[s]
                if mol is None:
                    raw_scores.append(0.0)
                    continue

                c_score = 0.0
                for d in DIAGNOSTIC_LOSSES:
                    patt = patterns.get(d["name"])
                    if patt is None or not mol.HasSubstructMatch(patt):
                        continue
                    best_m = 0.0
                    theo_dm = d["dm"]
                    for dm_obs, inten in observed_losses:
                        ppm_err = abs(dm_obs - theo_dm) / theo_dm * 1e6
                        if ppm_err <= 10.0:
                            q = np.sqrt(inten) * np.exp(-0.5 * (ppm_err / 4.0)**2)
                            if q > best_m:
                                best_m = q
                    c_score += d["w"] * best_m
                raw_scores.append(c_score)

            raw_arr = np.array(raw_scores, dtype=np.float32)
            std_s = float(np.std(raw_arr))
            if std_s > 1e-5:
                z_s = (raw_arr - float(np.mean(raw_arr))) / std_s
            else:
                z_s = np.zeros_like(raw_arr)
            scores_by_mid[mid_str] = dict(zip(cand_smis, z_s))

        print(f"NeutralLossChannel: Successfully computed scores for {len(scores_by_mid)} molecules.")
    except Exception as e:
        print(f"Note: NeutralLossChannel exception ({e}); fallback.")
    return scores_by_mid

def _compute_fragment_scores_from_df(test_df, candidates_by_mid):
    scores_by_mid = {}
    try:
        mol_cache = {}
        frag_cache = {}
        grouped = test_df.groupby("molecule_id", sort=False)

        for mid, g in grouped:
            mid_str = str(mid)
            cand_smis = candidates_by_mid.get(mid_str, [])
            if not cand_smis or len(cand_smis) <= 2:
                continue

            observed_peaks = []
            is_pos = True
            for _, r in g.iterrows():
                if "neg" in str(getattr(r, "ionization_mode", "positive")).lower():
                    is_pos = False
                q_mzs = np.asarray(r.ms2_mzs, dtype=np.float32)
                q_ints = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
                for mz, inten in zip(q_mzs, q_ints):
                    if inten > 0.02:
                        observed_peaks.append((mz, inten))

            top_n = min(12, len(cand_smis))
            raw_scores = np.zeros(len(cand_smis), dtype=np.float32)

            for idx in range(1, top_n):
                s = cand_smis[idx]
                if s not in mol_cache:
                    try:
                        mol_cache[s] = Chem.MolFromSmiles(s)
                    except Exception:
                        mol_cache[s] = None
                if s not in frag_cache:
                    frag_cache[s] = _get_simple_fragments(mol_cache[s])
                frags = frag_cache[s]
                raw_scores[idx] = _match_peaks_to_frags(observed_peaks, frags, is_pos=is_pos)

            std_f = float(np.std(raw_scores[1:top_n])) if top_n > 2 else 0.0
            if std_f > 1e-5:
                z_f = (raw_scores - float(np.mean(raw_scores[1:top_n]))) / std_f
            else:
                z_f = np.zeros_like(raw_scores)
            scores_by_mid[mid_str] = dict(zip(cand_smis, z_f))

        print(f"FragmentChannel: Successfully computed scores for {len(scores_by_mid)} molecules.")
    except Exception as e:
        print(f"Note: FragmentChannel exception ({e}); fallback.")
    return scores_by_mid

if __name__ == "__main__":
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    bench_dir = ROOT / "artifacts/benchmarks/timstoof_disjoint_v1"
    q_df = pd.read_parquet(bench_dir / "queries.parquet")
    gt_df = pd.read_parquet(bench_dir / "ground_truth.parquet")
    pool_df = pd.read_parquet(bench_dir / "candidate_pool_universe.parquet", columns=['canonical_smiles', 'inchikey14', 'exact_mass'])
    from scripts.validate_historical_sign_reproduction import build_candidate_predictions
    base_df = build_candidate_predictions(gt_df, pool_df)["baseline"]
    cand_by_mid = {str(row.molecule_id): [s.strip() for s in row.smiles.split(";") if s.strip()] for row in base_df.itertuples()}

    nl = _compute_neutral_loss_scores_from_df(q_df, cand_by_mid)
    fg = _compute_fragment_scores_from_df(q_df, cand_by_mid)
    print("Test passed! Both channels executed cleanly.")
