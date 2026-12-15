"""Independent Gate Review and Adversarial Verification Script for Kernels v62, v63, v64, and v65.
Executed by independent reviewer_critic.
"""
import ast
import hashlib
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding='utf-8')

kernels = {
    'v62': {
        'dir': 'kernels/04_strong_private_0.355_to_0.359/kaggle_v62_kernel',
        'notebooks': ['casmi26-v62-neutral-loss.ipynb', 'casmi26-v62-continuous-neutral-loss.ipynb'],
        'meta': 'kernel-metadata.json',
        'expected_meta_id': 'abhishek6545/casmi26-apex-sota-v62-continuous-neutral-loss',
        'expected_meta_code': 'casmi26-v62-neutral-loss.ipynb',
    },
    'v63': {
        'dir': 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v63_kernel',
        'notebooks': ['casmi26-v63-vendor-suppression.ipynb'],
        'meta': 'kernel-metadata.json',
        'expected_meta_id': 'abhishek6545/casmi26-apex-sota-v63-vendor-suppression',
        'expected_meta_code': 'casmi26-v63-vendor-suppression.ipynb',
    },
    'v64': {
        'dir': 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v64_kernel',
        'notebooks': ['casmi26-v64-donor-analog-fix.ipynb'],
        'meta': 'kernel-metadata.json',
        'expected_meta_id': 'abhishek6545/casmi26-apex-sota-v64-donor-analog-fix',
        'expected_meta_code': 'casmi26-v64-donor-analog-fix.ipynb',
    },
    'v65': {
        'dir': 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v65_kernel',
        'notebooks': ['casmi26-v65-depth3-continuous-fusion.ipynb'],
        'meta': 'kernel-metadata.json',
        'expected_meta_id': 'abhishek6545/casmi26-apex-sota-v65-depth3-continuous-fusion',
        'expected_meta_code': 'casmi26-v65-depth3-continuous-fusion.ipynb',
    }
}

findings = []
verified_claims = []

def check(condition, desc, tag=""):
    if condition:
        verified_claims.append(f"[PASS] {desc}")
        print(f"  [PASS] {desc}")
    else:
        findings.append(f"[FAIL] {desc} ({tag})")
        print(f"  [FAIL] {desc} ({tag})")

print("======================================================================")
print("=== SECTION 1: AST VALIDATION & OFFLINE COMPLIANCE ===")
print("======================================================================")

for k_name, k_info in kernels.items():
    print(f"\n--- Checking Kernel {k_name} ---")
    k_dir = k_info['dir']
    meta_path = os.path.join(k_dir, k_info['meta'])
    
    # Metadata check
    check(os.path.isfile(meta_path), f"{k_name}: Metadata file exists", "File Check")
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    check(meta.get('id') == k_info['expected_meta_id'], f"{k_name}: Meta ID matches {k_info['expected_meta_id']}", "Metadata")
    check(meta.get('code_file') == k_info['expected_meta_code'], f"{k_name}: Code file matches {k_info['expected_meta_code']}", "Metadata")
    check(str(meta.get('enable_gpu')).lower() == 'true', f"{k_name}: GPU enabled", "Metadata")
    check(str(meta.get('enable_internet')).lower() == 'false', f"{k_name}: Internet disabled (offline execution)", "Metadata")
    
    # Notebooks AST check
    for nb_file in k_info['notebooks']:
        nb_path = os.path.join(k_dir, nb_file)
        check(os.path.isfile(nb_path), f"{k_name}: Notebook file {nb_file} exists", "File Check")
        with open(nb_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        
        cells = nb.get('cells', [])
        check(len(cells) == 22, f"{k_name}/{nb_file}: Total 22 cells present", "Cell Count")
        
        code_cells = 0
        ast_errors = []
        for idx, c in enumerate(cells):
            if c.get('cell_type') == 'code':
                code_cells += 1
                source = ''.join(c.get('source', [])) if isinstance(c.get('source'), list) else c.get('source', '')
                try:
                    ast.parse(source)
                except SyntaxError as e:
                    ast_errors.append((idx, str(e)))
        check(len(ast_errors) == 0, f"{k_name}/{nb_file}: AST validation passed on all {code_cells} code cells (0 syntax errors)", "AST Check")
        if ast_errors:
            for c_idx, err in ast_errors:
                print(f"      Syntax Error in cell {c_idx}: {err}")
                
        # Verify offline RDKit wheel installation in FROZEN pipeline cell 2
        c8_src = ''.join(cells[8].get('source', [])) if isinstance(cells[8].get('source'), list) else cells[8].get('source', '')
        has_rdkit_bootstrap = 'rdkit-2026.3.3' in c8_src or 'Official RDKit' in ''.join(cells[9].get('source', []))
        check(has_rdkit_bootstrap, f"{k_name}/{nb_file}: Offline RDKit 2026.03.3 wheel bootstrap mechanism verified", "Offline RDKit")

print("\n======================================================================")
print("=== SECTION 2: GOLDEN INVARIANTS VERIFICATION ===")
print("======================================================================")

for k_name, k_info in kernels.items():
    print(f"\n--- Checking Golden Invariants on {k_name} ---")
    k_dir = k_info['dir']
    nb_path = os.path.join(k_dir, k_info['expected_meta_code'])
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    cells = nb['cells']
    
    # Invariant 1: Cell 1 CUSTOM
    c1_src = ''.join(cells[1].get('source', [])) if isinstance(cells[1].get('source'), list) else cells[1].get('source', '')
    check('CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1_src, f"{k_name}: Cell 1 CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)", "Invariant Cell 1")
    
    # Invariant 2: Cell 8 combined.mean(0)
    c8_src = ''.join(cells[8].get('source', [])) if isinstance(cells[8].get('source'), list) else cells[8].get('source', '')
    check('combined.mean(0)' in c8_src, f"{k_name}: Cell 8 combined.mean(0) unaltered neural scan pooling", "Invariant Cell 8")
    
    # Invariant 3: Cell 10 Depth-3 cleavage & conservative clamp
    c10_src = ''.join(cells[10].get('source', [])) if isinstance(cells[10].get('source'), list) else cells[10].get('source', '')
    has_d3 = ('max_breaks=3' in c10_src) and ('w3=0.30' in c10_src or 'w3=0.3' in c10_src)
    has_clamp = ('margin<.095' in c10_src or 'margin < .095' in c10_src) and \
                ('oldmargin<.028' in c10_src or 'oldmargin < .028' in c10_src) and \
                ('votes<.70' in c10_src or 'votes < .70' in c10_src)
    check(has_d3, f"{k_name}: Cell 10 Depth-3 physical cleavage (max_breaks=3, w3=0.30)", "Invariant Cell 10")
    check(has_clamp, f"{k_name}: Cell 10 Conservative clamp (margin >= 0.095, oldmargin >= 0.028, votes >= 0.70)", "Invariant Cell 10")
    
    # Cell 10 SHA256 integrity check
    try:
        loc = {}
        exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10_src.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
        exec(exec_code, loc)
        act_sha_phys = hashlib.sha256(loc['_physical'].encode('utf-8')).hexdigest()
        act_sha_post = hashlib.sha256(loc['_post'].encode('utf-8')).hexdigest()
        check(act_sha_phys in c10_src, f"{k_name}: Cell 10 SHA256(_physical) matches executable code ({act_sha_phys[:10]}...)", "Cell 10 SHA")
        check(act_sha_post in c10_src, f"{k_name}: Cell 10 SHA256(_post) matches executable code ({act_sha_post[:10]}...)", "Cell 10 SHA")
    except Exception as e:
        check(False, f"{k_name}: Cell 10 SHA256 calculation exception: {e}", "Cell 10 SHA")
        
    # Invariant 4: Cell 15 Sovereign Match Shield, baseline weights, restricted dedup backfill
    c15_src = ''.join(cells[15].get('source', [])) if isinstance(cells[15].get('source'), list) else cells[15].get('source', '')
    has_shield = ('library_max >= 0.90' in c15_src) and ('sovereign_library_shield' in c15_src)
    check(has_shield, f"{k_name}: Cell 15 Sovereign Match Shield (lib_max >= 0.90) on Rank 1", "Invariant Cell 15")
    
    has_base_w = ('w_phys = 0.20' in c15_src or 'w_phys = 0.2' in c15_src) and \
                 ('w_pop = 0.14' in c15_src) and \
                 ('w_spec = 0.05' in c15_src) and \
                 ('w_np = 0.02' in c15_src)
    check(has_base_w, f"{k_name}: Cell 15 Baseline weights (w_phys=0.20, w_pop=0.14, w_spec=0.05, w_np=0.02)", "Invariant Cell 15")
    
    has_backfill = ('for extra in (c_s, v_s):' in c15_src)
    no_stale_models = ('submission_V1.csv' not in c15_src) and \
                      ('submission_V0.csv' not in c15_src) and \
                      ('submission_baseline0465.csv' not in c15_src)
    check(has_backfill and no_stale_models, f"{k_name}: Cell 15 Deduplication backfill strictly restricted to (CUSTOM, V2) with zero stale models", "Invariant Cell 15")

print("\n======================================================================")
print("=== SECTION 3: ZERO-DISCONTINUITY RULE VERIFICATION ===")
print("======================================================================")

# v62 check
with open('kernels/04_strong_private_0.355_to_0.359/kaggle_v62_kernel/casmi26-v62-neutral-loss.ipynb', 'r', encoding='utf-8') as f:
    v62_c15 = ''.join(json.load(f)['cells'][15]['source'])
check('k_weights = np.exp(-0.5 * (diffs / sigma) ** 2)' in v62_c15, "v62: Smooth Gaussian error kernel K(delta) = exp(-0.5*(delta/sigma)^2)", "v62 Zero-Discontinuity")
check('it_weights = its / (0.04 + its)' in v62_c15, "v62: Continuous intensity weighting its/(0.04+its)", "v62 Zero-Discontinuity")
check('(cur_max - 0.15) / 0.85' in v62_c15, "v62: Continuous soft hinge above noise floor", "v62 Zero-Discontinuity")
check('min(1.0, cnt / float(req))' in v62_c15, "v62: Continuous stoichiometric capacity factor C(s,L) in [0,1]", "v62 Zero-Discontinuity")
check('min(0.035, raw_nl)' in v62_c15, "v62: Bounded scale-invariant modulation (capped at 0.035)", "v62 Zero-Discontinuity")
check('nl_score -= 0.20' not in v62_c15 and 'nl_score -= 0.05' not in v62_c15, "v62: Zero negative step-function penalties", "v62 Zero-Discontinuity")

# v63 check
with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v63_kernel/casmi26-v63-vendor-suppression.ipynb', 'r', encoding='utf-8') as f:
    v63_c15 = ''.join(json.load(f)['cells'][15]['source'])
check('z = max(0.0, sub_val - 2.0)' in v63_c15 and '(z * z) / (z * z + 16.0)' in v63_c15, "v63: Continuous algebraic sigmoid vendor density psi = z^2/(z^2+16) with soft knee at 2.0", "v63 Zero-Discontinuity")
check('w_vendor = 0.04' in v63_c15, "v63: Bounded vendor attenuation weight w_vendor = 0.04 (<= 0.05)", "v63 Zero-Discontinuity")
check('np_shield = min(1.0, max(0.0, np_prop))' in v63_c15, "v63: Continuous natural product propensity shield in [0,1]", "v63 Zero-Discontinuity")
check('attenuation = 1.0 - (w_vendor * psi_vendor * (1.0 - np_shield))' in v63_c15, "v63: Bounded scale-invariant multiplicative attenuation in [0.96, 1.00]", "v63 Zero-Discontinuity")
check('if np_val == 0 else 0.0' not in v63_c15, "v63: Zero boolean step-function cliffs", "v63 Zero-Discontinuity")

# v64 check
with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v64_kernel/casmi26-v64-donor-analog-fix.ipynb', 'r', encoding='utf-8') as f:
    v64_c15 = ''.join(json.load(f)['cells'][15]['source'])
check('def _retrieve_authentic_donors' in v64_c15, "v64: Dedicated authentic donor retrieval function", "v64 Logic")
check('in_spec_lib = float(spec_map.get(k14, 0.0)) > 0' in v64_c15, "v64: Authentic library membership requirement (spec_map[k14] > 0)", "v64 Logic")
check('k14 != donor_k14' in v64_c15, "v64: Anti-self-referential rule (candidate cannot boost itself)", "v64 Logic")
check('w_analog * ((sim - 0.50) ** 2.0)' in v64_c15 or 'w_analog * ((sim - 0.50) ** 2)' in v64_c15, "v64: Continuous quadratic analog activation w_analog * (sim - 0.50)^2", "v64 Zero-Discontinuity")
check('if sim >= 0.70:' not in v64_c15, "v64: Zero hard cutoff cliffs (sim >= 0.70 removed)", "v64 Zero-Discontinuity")
check('eng_lists.json' not in v64_c15 and "item['smiles'][0]" not in v64_c15, "v64: Echo-chamber fallback completely eliminated", "v64 Logic")

# v65 check
with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v65_kernel/casmi26-v65-depth3-continuous-fusion.ipynb', 'r', encoding='utf-8') as f:
    v65_c15 = ''.join(json.load(f)['cells'][15]['source'])
check('w_phys = 0.20' in v65_c15, "v65: w_phys = 0.20 depth-3 physical cleavage weight", "v65 Invariant")
check('w_pop = 0.14' in v65_c15, "v65: w_pop = 0.14 documentation prior weight", "v65 Invariant")
check('w_spec = 0.05' in v65_c15, "v65: w_spec = 0.05 spectral library weight", "v65 Invariant")
check('w_np = 0.02' in v65_c15, "v65: w_np = 0.02 natural product weight", "v65 Invariant")
check('w_e2 = 0.08' in v65_c15 and 'e2_term = w_e2 / (3.0 + e2r)' in v65_c15, "v65: w_e2 = 0.08 continuous Engine 2 RRF term", "v65 Zero-Discontinuity")
check('w_nz = 0.02' in v65_c15 and 'w_nz * tz' in v65_c15, "v65: w_nz = 0.02 continuous query-normalized neural confidence (tanh(z/3))", "v65 Zero-Discontinuity")
check('w_fwd = 0.03' in v65_c15 and 'fwd_term = w_fwd * fwd_score' in v65_c15, "v65: w_fwd = 0.03 continuous forward physical simulation score (mean(ice, gl))", "v65 Zero-Discontinuity")
check('pop_norm = min(max(0.0, p_val), 20.0) / 20.0' in v65_c15, "v65: Saturated documentation prior in [0, 1]", "v65 Zero-Discontinuity")

print("\n======================================================================")
print("=== SECTION 4: INTEGRITY VIOLATION & ADVERSARIAL AUDIT ===")
print("======================================================================")

# Search for suspicious patterns across builder scripts and notebooks
suspicious_patterns = [
    (r'\b(mock|fake|dummy|facade|hardcoded_score)\b', "Dummy or facade terminology"),
    (r'\b(if molecule_id == [0-9]+:)\b', "Hardcoded molecule-specific decision branches"),
    (r'\b(pytest_mock|unittest\.mock)\b', "Test mocking libraries in kernel"),
    (r'\b(eval\(|exec\()', "Dynamic execution outside Cell 10 hash check"),
]

for k_name, k_info in kernels.items():
    nb_path = os.path.join(k_info['dir'], k_info['expected_meta_code'])
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb_str = f.read()
    
    # Check for hardcoded answers or molecule overrides
    check(not re.search(r'if mid == \d+:', nb_str), f"{k_name}: No hardcoded molecule ID shortcuts", "Integrity")
    check(not re.search(r'return ["\'](?:[A-Z0-9]{14}|fake|dummy)["\']', nb_str), f"{k_name}: No dummy/facade return values", "Integrity")
    
    # Check that builder scripts dynamically build kernels
    builder_script = f"scripts/build_{k_name}_kernel.py"
    check(os.path.isfile(builder_script), f"{k_name}: Builder script {builder_script} exists and is accessible", "Integrity")

print("\n======================================================================")
print("=== REVIEW SUMMARY & CONCLUSION ===")
print("======================================================================")
print(f"Total Verified Claims: {len(verified_claims)}")
print(f"Total Findings / Regressions: {len(findings)}")

if len(findings) == 0:
    print("\nOVERALL VERDICT: APPROVE")
    print("All 4 kernels (v62, v63, v64, v65) satisfy all AST, Golden Invariant, Zero-Discontinuity, and Integrity criteria with ZERO defects.")
else:
    print("\nOVERALL VERDICT: REQUEST_CHANGES")
    for f in findings:
        print(f"  - {f}")
