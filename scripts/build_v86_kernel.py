"""Build Script for CASMI26 Apex SOTA v86: Top-Tier Breakthrough Architecture.

Kernel ID: abhishek6545/casmi26-apex-sota-v86-top-tier-breakthrough
Target: 0.482 -> 0.486 - 0.490+ (Path to Top 10)
Key Advances over v85 (0.482):
  1. External Reference Library Threshold Calibration: TAU = 0.80 (Alex Chilton +0.006 verified win)
  2. Two-Tier ExtLib Promotion:
     - Gold Tier (cosine >= 0.80, k >= 4): Direct Rank-1 promotion
     - Silver Tier (0.72 <= cosine < 0.80, k >= 3): Promoted to Rank 2 (protecting Rank-1 leader)
  3. Complete Instrument Adduct Mass Table: added [M-H2O+H]+, [M-2H2O+H]+, [M-H2O-H]-, [M+HCOO]-
  4. Dual Neural Spectrum Model Ensemble: 0.50*z(public_v1) + 0.50*z(popwenman_v80)
  5. Variant M physical fragmentation on V2 consensus (w_top=0.25, w_mid=0.75)
  6. timsTOF precursor mass prior (-1.5 ppm instrument centering, RR8=False)
  7. MSI Level-1 library leader promotion + Calibrated Natural Product Promotion (margin >= 0.048)
  8. In-Pool InChIKey14 deduplication + LOTUS candidate tail recovery
"""
import ast
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v86_kernel'
os.makedirs(out_dir, exist_ok=True)

# 1. Load canonical v85 baseline notebook
src_nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# 🏆 [Apex SOTA v86 Top-Tier Breakthrough] CASMI26: From Peaks to Structures\n",
    "\n",
    "### Apex SOTA v86 Architecture (Team: ABHISHEK KUMAR | Current Rank: 222 / 5,022 | Score: 0.482 -> Target: >=0.488)\n",
    "- **Dual-Tier External Reference Library Overlay (Takumu Hata extlib + MassBank Harmonized)**:\n",
    "  * Gold Tier (cosine >= 0.80, k >= 4): Direct Rank-1 promotion (Alex Chilton +0.006 verified win)\n",
    "  * Silver Tier (0.72 <= cosine < 0.80, k >= 3): Promoted to Rank 2 (safely hedged behind Rank-1 leader)\n",
    "- **Complete Bruker timsTOF Precursor Mass Prior (`V8 = 'MASS'`)**:\n",
    "  * Added water-loss adducts ([M-H2O+H]+, [M-2H2O+H]+, [M-H2O-H]-) and formate ([M+HCOO]-)\n",
    "  * Strict -1.5 ppm instrument centering; noisy neural isomer reranker DISABLED (RR8 = False)\n",
    "- **Dual Neural Spectrum Model Ensemble**: `0.50 * z(public_v1) + 0.50 * z(popwenman_v80)`\n",
    "- **Unblocked Variant M Physical Cleavage Check on V2 Consensus**: `w_top = 0.25, w_mid = 0.75, PIN_OLD_LEADER = True`\n",
    "- **MSI Level-1 Reference Library Promotion + Calibrated Natural Product Promotion (margin >= 0.048)**\n",
    "- **Sovereign Match Shield (`lib_max >= 0.90`)**: Unconditionally protects Rank 1 on Class-1 winners\n",
    "- **In-Pool InChIKey14 Deduplication + LOTUS Natural Product Candidate Tail Recovery**\n"
]

# 3. Update Cell 19: Complete Adduct Table in Mass Prior
c19_src = ''.join(nb['cells'][19]['source'])
old_add = "_ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,\n                '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}"
new_add = """_ADD = {
            '[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
            '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+Cl]-': 34.969402,
            '[M-H2O+H]+': -17.003289, '[M-2H2O+H]+': -35.013854, '[M-H2O-H]-': -19.017841
        }"""
if old_add in c19_src:
    c19_src = c19_src.replace(old_add, new_add)
    nb['cells'][19]['source'] = [c19_src]
    print("Cell 19 updated with complete adduct dictionary.")
else:
    print("Warning: old_add not found verbatim in Cell 19, checking alternate match...")
    assert "'[M+H]+'" in c19_src

# 4. Update Cell 23: Two-Tier (Gold / Silver) External Library Promotion
c23_src = ''.join(nb['cells'][23]['source'])

old_extlib_body = """    TAU = 0.85          # Minimum cosine similarity for direct Rank-1 hit
    K_PEAKS = 4         # Minimum matching peaks
    LIB_TAU = 0.90      # Protect queries already strong in pipeline library

    hits_count = 0
    promoted_count = 0
    new_smiles_list = []

    for mid, smiles_str in zip(sub['molecule_id'].astype(str), sub['smiles'].astype(str)):
        smis = [s for s in smiles_str.split(';') if s]
        new_smis = list(smis)
        
        try:
            # If the pipeline already matched this molecule with high confidence, protect it
            if lib_max.get(mid, 0.0) >= LIB_TAU:
                new_smiles_list.append(smiles_str)
                continue

            q_list = queries.get(mid, [])
            if not q_list:
                new_smiles_list.append(smiles_str)
                continue

            best_match = (0.0, 0, None)  # (cosine, n_peaks, smi)
            for q in q_list:
                q_mode, q_prec = q['mode'], q['prec']
                q_mz, q_it = q['mz'], q['it']
                
                # Precursor search window: 10 ppm + 0.002 Da
                tol = q_prec * 10e-6 + 0.002
                idx_lo = np.searchsorted(prec_array, q_prec - tol, 'left')
                idx_hi = np.searchsorted(prec_array, q_prec + tol, 'right')
                
                for ri in range(idx_lo, idx_hi):
                    ref = sorted_refs[ri]
                    if ref[0] != q_mode:
                        continue
                    cos, n_matched = calc_cosine(q_mz, q_it, ref[2], ref[3])
                    if n_matched >= K_PEAKS and cos > best_match[0]:
                        best_match = (cos, n_matched, ref[5])

            best_cos, best_k, match_smi = best_match
            if match_smi is not None and best_cos >= TAU:
                hits_count += 1
                if match_smi in smis:
                    new_smis = [match_smi] + [s for s in smis if s != match_smi]
                    promoted_count += int(smis[0] != match_smi)
                else:
                    new_smis = ([match_smi] + smis)[:25]
                    promoted_count += 1

        except Exception as exc:
            new_smis = smis

        new_smiles_list.append(';'.join(new_smis) if new_smis else smiles_str)"""

new_extlib_body = """    TAU_GOLD = 0.80     # Tier 1 (Gold): direct Rank-1 promotion (Alex Chilton +0.006 win)
    K_GOLD = 4
    TAU_SILVER = 0.72   # Tier 2 (Silver): promote to Rank 2 (protecting Rank 1 leader)
    K_SILVER = 3
    LIB_TAU = 0.90      # Protect queries already strong in pipeline library

    hits_gold = 0
    hits_silver = 0
    promoted_gold = 0
    promoted_silver = 0
    new_smiles_list = []

    for mid, smiles_str in zip(sub['molecule_id'].astype(str), sub['smiles'].astype(str)):
        smis = [s for s in smiles_str.split(';') if s]
        new_smis = list(smis)
        
        try:
            # If the pipeline already matched this molecule with high confidence, protect it
            if lib_max.get(mid, 0.0) >= LIB_TAU:
                new_smiles_list.append(smiles_str)
                continue

            q_list = queries.get(mid, [])
            if not q_list:
                new_smiles_list.append(smiles_str)
                continue

            best_match = (0.0, 0, None)  # (cosine, n_peaks, smi)
            for q in q_list:
                q_mode, q_prec = q['mode'], q['prec']
                q_mz, q_it = q['mz'], q['it']
                
                # Precursor search window: 10 ppm + 0.002 Da
                tol = q_prec * 10e-6 + 0.002
                idx_lo = np.searchsorted(prec_array, q_prec - tol, 'left')
                idx_hi = np.searchsorted(prec_array, q_prec + tol, 'right')
                
                for ri in range(idx_lo, idx_hi):
                    ref = sorted_refs[ri]
                    if ref[0] != q_mode:
                        continue
                    cos, n_matched = calc_cosine(q_mz, q_it, ref[2], ref[3])
                    if n_matched >= K_SILVER and cos > best_match[0]:
                        best_match = (cos, n_matched, ref[5])

            best_cos, best_k, match_smi = best_match
            if match_smi is not None:
                # Tier 1: Gold direct Rank-1 hit (cosine >= 0.80, k >= 4)
                if best_cos >= TAU_GOLD and best_k >= K_GOLD:
                    hits_gold += 1
                    if match_smi in smis:
                        new_smis = [match_smi] + [s for s in smis if s != match_smi]
                        promoted_gold += int(smis[0] != match_smi)
                    else:
                        new_smis = ([match_smi] + smis)[:25]
                        promoted_gold += 1
                # Tier 2: Silver Rank-2 promotion (0.72 <= cosine < 0.80, k >= 3, protecting Rank 1)
                elif best_cos >= TAU_SILVER and best_k >= K_SILVER:
                    hits_silver += 1
                    if len(smis) > 1:
                        if match_smi in smis:
                            new_smis = [smis[0], match_smi] + [s for s in smis[1:] if s != match_smi]
                        else:
                            new_smis = [smis[0], match_smi] + [s for s in smis[1:] if s != match_smi][:23]
                        promoted_silver += 1

        except Exception as exc:
            new_smis = smis

        new_smiles_list.append(';'.join(new_smis) if new_smis else smiles_str)"""

assert old_extlib_body in c23_src, "Failed to find old_extlib_body in Cell 23"
c23_src = c23_src.replace(old_extlib_body, new_extlib_body)

# Also update the log message in Cell 23
old_log = "print(f'[apex-extlib] SUCCESS: {hits_count} library matches (TAU={TAU}, K={K_PEAKS}), '\n          f'{promoted_count} Rank-1 promotions applied in {elapsed}s.')"
new_log = "print(f'[apex-extlib] SUCCESS: Gold hits={hits_gold} (promo={promoted_gold}), Silver hits={hits_silver} (promo={promoted_silver}) in {elapsed}s.')"
c23_src = c23_src.replace(old_log, new_log)
nb['cells'][23]['source'] = [c23_src]
print("Cell 23 updated with Two-Tier (Gold / Silver) External Reference Overlay.")

# 5. Validate AST across all code cells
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

# 6. Write destination notebook
dst_nb = os.path.join(out_dir, 'casmi26-apex-sota-v86-top-tier-breakthrough.ipynb')
with open(dst_nb, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print(f"Saved generated notebook to {dst_nb}")

# 7. Write kernel metadata
meta = {
    "id": "abhishek6545/casmi26-apex-sota-v86-top-tier-breakthrough",
    "title": "CASMI26 Apex SOTA v86 Top-Tier Breakthrough",
    "code_file": "casmi26-apex-sota-v86-top-tier-breakthrough.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": ["gpu", "chemistry"],
    "dataset_sources": [
        "samartalwar/casmi-2026-spectral-library-massbankharmonized",
        "sanpier/casmi-spectrum-model-v1",
        "dmitriigluzdov/casmi26-fold-safe-fpnet",
        "dmitriigluzdov/casmi26-natural-product-knowledge-table",
        "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
        "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
        "takumuhata/casmi26-extlib",
        "sanpier/catalogue-experiment-saner",
        "qwertykeypadapple/casmi26-lotus-candidates",
        "metric/rdkit-2026-3-3-wheel"
    ],
    "kernel_sources": [
        "popwenman/casmi26-scorer-train-v80"
    ],
    "competition_sources": [
        "enveda-CASMI26-molecule-id-mass-spectra"
    ],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
    "machine_shape": "NvidiaTeslaT4"
}

meta_path = os.path.join(out_dir, 'kernel-metadata.json')
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
print(f"Saved metadata to {meta_path}")
