"""Comprehensive Independent Reviewer & Adversarial Audit for Milestone M4 (Kernels v62-v65)."""
import ast
import hashlib
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

print("=" * 80)
print("INDEPENDENT AUDIT: Milestone M4 Gate Review (v62, v63, v64, v65)")
print("=" * 80)

kernels = [
    {
        'version': 'v62',
        'dir': 'kernels/04_strong_private_0.355_to_0.359/kaggle_v62_kernel',
        'notebooks': ['casmi26-v62-neutral-loss.ipynb', 'casmi26-v62-continuous-neutral-loss.ipynb'],
        'meta_id': 'abhishek6545/casmi26-apex-sota-v62-continuous-neutral-loss',
        'meta_code': 'casmi26-v62-neutral-loss.ipynb',
        'expected_cells': 22,
    },
    {
        'version': 'v63',
        'dir': 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v63_kernel',
        'notebooks': ['casmi26-v63-vendor-suppression.ipynb'],
        'meta_id': 'abhishek6545/casmi26-apex-sota-v63-vendor-suppression',
        'meta_code': 'casmi26-v63-vendor-suppression.ipynb',
        'expected_cells': 22,
    },
    {
        'version': 'v64',
        'dir': 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v64_kernel',
        'notebooks': ['casmi26-v64-donor-analog-fix.ipynb'],
        'meta_id': 'abhishek6545/casmi26-apex-sota-v64-donor-analog-fix',
        'meta_code': 'casmi26-v64-donor-analog-fix.ipynb',
        'expected_cells': 22,
    },
    {
        'version': 'v65',
        'dir': 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v65_kernel',
        'notebooks': ['casmi26-v65-depth3-continuous-fusion.ipynb'],
        'meta_id': 'abhishek6545/casmi26-apex-sota-v65-depth3-continuous-fusion',
        'meta_code': 'casmi26-v65-depth3-continuous-fusion.ipynb',
        'expected_cells': 22,
    },
]

overall_failures = []

for k in kernels:
    v = k['version']
    print(f"\n>>> Auditing Kernel {v} in {k['dir']} ...")
    
    # 1. Metadata Check
    meta_path = os.path.join(k['dir'], 'kernel-metadata.json')
    if not os.path.isfile(meta_path):
        overall_failures.append(f"{v}: Missing {meta_path}")
    else:
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('id') != k['meta_id']:
            overall_failures.append(f"{v}: Meta ID mismatch: {meta.get('id')} != {k['meta_id']}")
        if meta.get('code_file') != k['meta_code']:
            overall_failures.append(f"{v}: Meta code_file mismatch: {meta.get('code_file')} != {k['meta_code']}")
        # GPU enable check: could be True or "true"
        gpu_val = meta.get('enable_gpu')
        if gpu_val not in (True, 'true', 'True'):
            overall_failures.append(f"{v}: enable_gpu is not True: {gpu_val}")
        net_val = meta.get('enable_internet')
        if net_val not in (False, 'false', 'False'):
            overall_failures.append(f"{v}: enable_internet is not False: {net_val}")
        print(f"  [OK] Metadata: ID={meta.get('id')}, GPU={gpu_val}, Internet={net_val}")

    # 2. Notebook Checks
    for nb_file in k['notebooks']:
        nb_path = os.path.join(k['dir'], nb_file)
        if not os.path.isfile(nb_path):
            overall_failures.append(f"{v}: Missing notebook {nb_path}")
            continue
        with open(nb_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        
        cells = nb.get('cells', [])
        if len(cells) != k['expected_cells']:
            overall_failures.append(f"{v}/{nb_file}: Expected {k['expected_cells']} cells, got {len(cells)}")
        
        # AST Validation on all code cells
        code_cells = 0
        ast_errors = []
        for idx, cell in enumerate(cells):
            if cell.get('cell_type') == 'code':
                code_cells += 1
                src = ''.join(cell.get('source', [])) if isinstance(cell.get('source'), list) else cell.get('source', '')
                try:
                    ast.parse(src)
                except SyntaxError as e:
                    ast_errors.append(f"cell {idx}: {e}")
        
        if ast_errors:
            overall_failures.append(f"{v}/{nb_file}: AST Syntax Errors: {ast_errors}")
        else:
            print(f"  [OK] AST Validation: {nb_file} parsed cleanly across {code_cells} code cells ({len(cells)} total).")
        
        # 3. Golden Invariants
        # Cell 1: CUSTOM settings
        c1_src = ''.join(cells[1].get('source', []))
        if 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' not in c1_src:
            overall_failures.append(f"{v}/{nb_file}: Cell 1 missing CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)")
        else:
            print(f"  [OK] Invariant 1 (Cell 1): CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)")
            
        # Cell 8: Neural scan pooling
        c8_src = ''.join(cells[8].get('source', []))
        if 'combined.mean(0)' not in c8_src:
            overall_failures.append(f"{v}/{nb_file}: Cell 8 missing combined.mean(0)")
        else:
            print(f"  [OK] Invariant 2 (Cell 8): combined.mean(0) unaltered neural scan pooling")
            
        # Cell 10: Depth-3 physical cleavage & conservative clamp
        c10_src = ''.join(cells[10].get('source', []))
        has_depth3 = 'max_breaks=3' in c10_src and ('w3=0.3' in c10_src or 'w3=0.30' in c10_src)
        has_margin = 'margin<.095' in c10_src or 'margin < .095' in c10_src or 'margin < 0.095' in c10_src
        has_oldmargin = 'oldmargin<.028' in c10_src or 'oldmargin < .028' in c10_src or 'oldmargin < 0.028' in c10_src
        has_votes = 'votes<.70' in c10_src or 'votes < .70' in c10_src or 'votes < 0.70' in c10_src or 'votes>=.70' in c10_src
        
        if not (has_depth3 and has_margin and has_oldmargin and has_votes):
            overall_failures.append(f"{v}/{nb_file}: Cell 10 invariant check failed (depth3={has_depth3}, margin={has_margin}, oldmargin={has_oldmargin}, votes={has_votes})")
        else:
            print(f"  [OK] Invariant 3 (Cell 10): Depth-3 physical cleavage & conservative clamp")
            
        # Cell 10 SHA256 integrity
        try:
            loc = {}
            exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10_src.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
            exec(exec_code, loc)
            act_sha_phys = hashlib.sha256(loc['_physical'].encode('utf-8')).hexdigest()
            act_sha_post = hashlib.sha256(loc['_post'].encode('utf-8')).hexdigest()
            if act_sha_phys not in c10_src or act_sha_post not in c10_src:
                overall_failures.append(f"{v}/{nb_file}: Cell 10 SHA256 mismatch: phys={act_sha_phys}, post={act_sha_post}")
            else:
                print(f"  [OK] Invariant 3b (Cell 10 SHA256): Embedded hashes match code exactly.")
        except Exception as e:
            overall_failures.append(f"{v}/{nb_file}: Cell 10 SHA execution failed: {e}")

        # Cell 15: Sovereign shield, baseline weights, deduplication
        c15_src = ''.join(cells[15].get('source', []))
        has_shield = 'library_max >= 0.90' in c15_src and 'sovereign_library_shield' in c15_src
        has_weights = ('w_phys = 0.20' in c15_src or 'w_phys = 0.2' in c15_src) and \
                      'w_pop = 0.14' in c15_src and 'w_spec = 0.05' in c15_src and 'w_np = 0.02' in c15_src
        has_strict_dedup = ('for extra in (c_s, v_s):' in c15_src or 'for extra in (c, v):' in c15_src or 'for extra in (c_s, v_s)' in c15_src) and \
                           '_to_k14' in c15_src and 'seen_k' in c15_src
        no_stale = ('submission_V1.csv' not in c15_src) and ('submission_V0.csv' not in c15_src) and \
                   ('submission_baseline0465.csv' not in c15_src) and ('v1_s' not in c15_src)
        
        if not has_shield:
            overall_failures.append(f"{v}/{nb_file}: Cell 15 missing Sovereign Match Shield (lib_max >= 0.90)")
        if not has_weights:
            overall_failures.append(f"{v}/{nb_file}: Cell 15 baseline weights missing or incorrect")
        if not has_strict_dedup:
            overall_failures.append(f"{v}/{nb_file}: Cell 15 deduplication backfill not strictly restricted to (c_s, v_s)")
        if not no_stale:
            overall_failures.append(f"{v}/{nb_file}: Cell 15 references stale models/submissions")
        if has_shield and has_weights and has_strict_dedup and no_stale:
            print(f"  [OK] Invariant 4 (Cell 15): Sovereign Shield, Baseline weights, Strict (c_s, v_s) Dedup, No Stale Models")

        # 4. Kernel Specific Zero-Discontinuity Rule Validations
        if v == 'v62':
            # Continuous neutral loss
            has_gauss = 'k_weights = np.exp(-0.5 * (diffs / sigma) ** 2)' in c15_src
            has_it = 'it_weights = its / (0.04 + its)' in c15_src
            has_hinge = 'cur_max - 0.15' in c15_src
            has_cap = 'min(0.035, raw_nl)' in c15_src
            no_step = 'nl_score -= 0.20' not in c15_src and 'nl_score -= 0.05' not in c15_src
            has_comp = 'cand_compatibility' in c15_src and 'check_substruct_soft' in c15_src
            if not (has_gauss and has_it and has_hinge and has_cap and no_step and has_comp):
                overall_failures.append(f"v62/{nb_file}: Zero-discontinuity neutral loss checks failed")
            else:
                print(f"  [OK] Zero-Discontinuity (v62): Continuous Gaussian kernel, smooth intensity weighting, soft hinge, bounded 0.035 cap, no step penalties.")

        elif v == 'v63':
            # Vendor catalog suppression
            has_vendor_w = 'w_vendor = 0.04' in c15_src
            has_vendor_density = ('z = max(0.0, sub_val - 2.0)' in c15_src) and ('(z * z) / (z * z + 16.0)' in c15_src)
            has_np_prop = 'np_prop_series = np.minimum(1.0, 0.5 * np_counts.astype(float) + spec_series)' in c15_src
            has_atten = 'attenuation = 1.0 - (w_vendor * psi_vendor * (1.0 - np_shield))' in c15_src and 'base_score * attenuation' in c15_src
            if not (has_vendor_w and has_vendor_density and has_np_prop and has_atten):
                overall_failures.append(f"v63/{nb_file}: Zero-discontinuity vendor suppression checks failed")
            else:
                print(f"  [OK] Zero-Discontinuity (v63): Continuous algebraic sigmoid density, continuous NP propensity shield, multiplicative bounded attenuation (w_vendor=0.04).")

        elif v == 'v64':
            # Authentic donor analog retrieval fix
            has_analog_w = 'w_analog = 0.06' in c15_src
            has_smooth_sim = 'sim > 0.50' in c15_src and ('(sim - 0.50) ** 2.0' in c15_src or '(sim - 0.50) ** 2' in c15_src or '(sim - 0.50)**2' in c15_src)
            has_authentic = 'def _retrieve_authentic_donors' in c15_src and 'in_spec_lib' in c15_src
            has_anti_self = 'k14 != donor_k14' in c15_src
            no_echo = 'donor_by_mid[str(mid)] = item[\'smiles\'][0]' not in c15_src and 'eng_data' not in c15_src
            if not (has_analog_w and has_smooth_sim and has_authentic and has_anti_self and no_echo):
                overall_failures.append(f"v64/{nb_file}: Authentic donor analog retrieval checks failed")
            else:
                print(f"  [OK] Zero-Discontinuity (v64): Authentic donor retrieval (spec_map>0), anti-echo chamber, anti-self-referential, smooth (sim-0.5)^2 activation.")

        elif v == 'v65':
            # Continuous fusion refinement
            has_fwd = 'w_fwd = 0.03' in c15_src and 'fwd_term = w_fwd * fwd_score' in c15_src and ('0.5 * (ice_vals + gl_vals)' in c15_src or '0.5 * (ice_col + gl_col)' in c15_src)
            has_nz = 'w_nz = 0.02' in c15_src and 'tanh' in c15_src and 'neu_term = 0.75 / (3.0 + nr) + w_nz * tz' in c15_src
            has_e2 = 'w_e2 = 0.08' in c15_src and 'e2_term = w_e2 / (3.0 + e2r)' in c15_src
            has_pop = 'pop_norm = min(max(0.0, p_val), 20.0) / 20.0' in c15_src
            if not (has_fwd and has_nz and has_e2 and has_pop):
                overall_failures.append(f"v65/{nb_file}: Continuous fusion terms checks failed")
            else:
                print(f"  [OK] Zero-Discontinuity (v65): Continuous forward physics w_fwd=0.03, tanh neural confidence w_nz=0.02, continuous E2 RRF w_e2=0.08, saturated pop.")

print("\n" + "=" * 80)
if overall_failures:
    print(f"FAILURES DETECTED ({len(overall_failures)}):")
    for f in overall_failures:
        print(f"  - {f}")
    sys.exit(1)
else:
    print("ALL KERNELS (v62, v63, v64, v65) PASSED 100% OF INDEPENDENT AUDIT CHECKS!")
print("=" * 80)
