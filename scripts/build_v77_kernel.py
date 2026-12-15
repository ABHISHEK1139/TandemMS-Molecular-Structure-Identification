"""Build and package CASMI 2026 Apex V77 Reranker + Neutral Loss + Fragment SOTA Kernel.

Integrates:
1. Pinned SOTA baseline (Consensus leader + Sovereign Match Shield + Canonical Tautomer Dedup).
2. CrossModalRerankerV2.1 soft-rank MRR cross-modal neural reranker (w_rk = 0.50).
3. Continuous Substructure-Gated Neutral Loss Channel (w_nl = 0.15).
4. Top-12 Diagnostic In-Silico Fragment Tournament Channel (w_frag = 0.15).
5. Standardized Metric Prior Fusion (z_b baseline anchor with weight 1.00).
6. Guaranteed zero-damage to Rank 1 via Sovereign Match Shield.
7. Fail-safe fallback to pure baseline on any exception or missing dataset.
"""
from __future__ import annotations

import ast
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
v76_dir = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v76_kernel"
v77_dir = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v77_kernel"
v77_dir.mkdir(parents=True, exist_ok=True)

# 1. Update kernel-metadata.json
with open(v76_dir / "kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["id"] = "abhishek6545/casmi26-apex-v77-reranker-nl-sota"
meta["title"] = "CASMI26 Apex V77 Reranker NL SOTA"
meta["code_file"] = "casmi26-v77.ipynb"

with open(v77_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("Emitted kaggle_v77_kernel/kernel-metadata.json")

# 2. Modify notebook
with open(v76_dir / "casmi26-v76.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

old_cell15 = "".join(nb["cells"][15]["source"])

# a. Replace signature of pxm_merge
target_sig = "def pxm_merge(physical, v2, custom, pop_map=None, spec_map=None, np_map=None, nf_evidence=None, lib_hits=None, rk_scores_by_mid=None):"
new_sig = "def pxm_merge(physical, v2, custom, pop_map=None, spec_map=None, np_map=None, nf_evidence=None, lib_hits=None, rk_scores_by_mid=None, nl_scores_by_mid=None, frag_scores_by_mid=None):"
assert target_sig in old_cell15, "Cannot find pxm_merge signature in cell 15"
mod_cell15 = old_cell15.replace(target_sig, new_sig)

# b. Update weights
target_weights = "    w_rk = 0.50  # Validated CrossModalRerankerV2.1 listwise soft MRR weight (+0.0096 holdout gain)\n"
new_weights = """    w_rk = 0.50  # CrossModalRerankerV2.1 weight
    w_nl = 0.15  # Continuous Substructure-Gated Neutral Loss weight
    w_frag = 0.15  # In-Silico Diagnostic Fragment Tournament weight\n"""
assert target_weights in mod_cell15, "Cannot find target_weights in cell 15"
mod_cell15 = mod_cell15.replace(target_weights, new_weights)

# c. Update setup before rest
target_cinfo = """        cinfo = evidence_by_mid.get(str(mid), {})
        rk_scores_for_mid = (rk_scores_by_mid or {}).get(str(mid), {})
        if rest:"""
new_cinfo = """        cinfo = evidence_by_mid.get(str(mid), {})
        rk_scores_for_mid = (rk_scores_by_mid or {}).get(str(mid), {})
        nl_scores_for_mid = (nl_scores_by_mid or {}).get(str(mid), {})
        frag_scores_for_mid = (frag_scores_by_mid or {}).get(str(mid), {})
        if rest:
            base_scores = np.array([1.0 / (idx + 1) for idx in range(len(c))], dtype=np.float32)
            std_b = float(np.std(base_scores))
            z_b = (base_scores - float(np.mean(base_scores))) / std_b if std_b > 1e-6 else np.zeros_like(base_scores)
            z_b_map = dict(zip(c, z_b))"""
assert target_cinfo in mod_cell15, "Cannot find target_cinfo in cell 15"
mod_cell15 = mod_cell15.replace(target_cinfo, new_cinfo)

# d. Update _score_cand
target_score_block1 = """                    rk_val = float(rk_scores_for_mid.get(s, 0.0))
                    return (1.0 / (3.0 + br)
                            + neu_term
                            + w_phys / (3.0 + pr)
                            + e2_term
                            + w_pop * pop_norm
                            + w_spec * s_val
                            + w_np * np_val
                            + fwd_term
                            + w_rk * rk_val)"""

new_score_block1 = """                    b_val = float(z_b_map.get(s, 0.0))
                    rk_val = float(rk_scores_for_mid.get(s, 0.0))
                    nl_val = float(nl_scores_for_mid.get(s, 0.0))
                    frag_val = float(frag_scores_for_mid.get(s, 0.0))
                    return b_val + w_rk * rk_val + w_nl * nl_val + w_frag * frag_val"""
assert target_score_block1 in mod_cell15, "Cannot find target_score_block1 in cell 15"
mod_cell15 = mod_cell15.replace(target_score_block1, new_score_block1)

target_score_block2 = """                rk_val = float(rk_scores_for_mid.get(s, 0.0))
                return (1.0 / (3.0 + idx + 1)
                        + w_phys / (3.0 + pr)
                        + w_pop * pop_norm
                        + w_spec * s_val
                        + w_np * np_val
                        + w_rk * rk_val)"""

new_score_block2 = """                b_val = float(z_b_map.get(s, 0.0))
                rk_val = float(rk_scores_for_mid.get(s, 0.0))
                nl_val = float(nl_scores_for_mid.get(s, 0.0))
                frag_val = float(frag_scores_for_mid.get(s, 0.0))
                return b_val + w_rk * rk_val + w_nl * nl_val + w_frag * frag_val"""
assert target_score_block2 in mod_cell15, "Cannot find target_score_block2 in cell 15"
mod_cell15 = mod_cell15.replace(target_score_block2, new_score_block2)

# e. Add neutral loss and fragment functions before def _pxm_main():
nl_and_frag_block = '''
# ── Substructure-Gated Neutral Loss & Diagnostic Fragment Channels ───────────────────────
DIAGNOSTIC_LOSSES = [
    {"name": "hexose", "dm": 162.0528, "smarts": "[OX2][C;R1]1[O;R1][C;R1][C;R1][C;R1][C;R1]1", "w": 1.00},
    {"name": "deoxyhexose", "dm": 146.0579, "smarts": "[C;R1]1[O;R1][C;R1]([CH3])[C;R1][C;R1][C;R1]1", "w": 1.00},
    {"name": "pentose", "dm": 132.0423, "smarts": "[OX2][C;R1]1[O;R1][C;R1][C;R1][C;R1]1", "w": 0.90},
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

def _compute_neutral_loss_scores(comp, candidates_by_mid):
    scores_by_mid = {}
    try:
        test_p = comp / 'test.parquet'
        if not test_p.is_file():
            print("Note: test.parquet not found; fallback neutral loss.")
            return {}
        test_df = pd.read_parquet(test_p)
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
        print(f"NeutralLossChannel: Successfully computed scores for {len(scores_by_mid)} test molecules.")
    except Exception as e:
        print(f"Note: NeutralLossChannel exception ({e}); proceeding with neutral scores.")
    return scores_by_mid

def _compute_fragment_scores(comp, candidates_by_mid):
    scores_by_mid = {}
    try:
        test_p = comp / 'test.parquet'
        if not test_p.is_file():
            print("Note: test.parquet not found; fallback fragment channel.")
            return {}
        test_df = pd.read_parquet(test_p)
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
        print(f"FragmentChannel: Successfully computed scores for {len(scores_by_mid)} test molecules.")
    except Exception as e:
        print(f"Note: FragmentChannel exception ({e}); proceeding with neutral scores.")
    return scores_by_mid
'''

assert "def _pxm_main():" in mod_cell15, "Cannot find def _pxm_main in mod_cell15"
idx_main = mod_cell15.find("def _pxm_main():")
mod_cell15 = mod_cell15[:idx_main] + nl_and_frag_block + "\n\n" + mod_cell15[idx_main:]

# f. In _pxm_main, compute nl_scores and frag_scores and pass to pxm_merge
target_call = """    rk_scores = _compute_reranker_scores(COMP, cand_set_by_mid)

    merged_tuples, counts = pxm_merge(*frames, pop_map=pop_map, spec_map=spec_map, np_map=np_map,
                                      nf_evidence=evidence_by_mid, lib_hits=lib_hits, rk_scores_by_mid=rk_scores)"""

new_call = """    rk_scores = _compute_reranker_scores(COMP, cand_set_by_mid)
    nl_scores = _compute_neutral_loss_scores(COMP, cand_set_by_mid)
    frag_scores = _compute_fragment_scores(COMP, cand_set_by_mid)

    merged_tuples, counts = pxm_merge(*frames, pop_map=pop_map, spec_map=spec_map, np_map=np_map,
                                      nf_evidence=evidence_by_mid, lib_hits=lib_hits,
                                      rk_scores_by_mid=rk_scores, nl_scores_by_mid=nl_scores, frag_scores_by_mid=frag_scores)"""

assert target_call in mod_cell15, "Cannot find target_call in mod_cell15"
mod_cell15 = mod_cell15.replace(target_call, new_call)

# Verify AST
try:
    ast.parse(mod_cell15)
    print("AST verification passed for Cell 15!")
except Exception as e:
    print(f"FATAL: AST parse error: {e}")
    sys.exit(1)

nb["cells"][15]["source"] = [line + "\n" for line in mod_cell15.splitlines()]

# Save final notebook
with open(v77_dir / "casmi26-v77.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Emitted {v77_dir / 'casmi26-v77.ipynb'} successfully! ({len(mod_cell15)} chars in cell 15)")
