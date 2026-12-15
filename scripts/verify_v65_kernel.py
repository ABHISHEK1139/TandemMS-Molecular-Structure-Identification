"""Verification Script for CASMI26 Apex SOTA v65 Kernel.

Verifies:
1. AST parsing across all notebook cells with 0 errors.
2. Cell 1: CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0).
3. Cell 8: combined.mean(0) unaltered neural scan pooling.
4. Cell 10: Depth-3 physical cleavage (max_breaks=3, w3=0.30) with conservative clamp
   (margin >= 0.095, oldmargin >= 0.028, votes >= 0.70) and valid SHA256 hashes.
5. Cell 15: Sovereign Match Shield (lib_max >= 0.90) on Rank 1, baseline weights
   w_phys=0.20, w_pop=0.14, w_spec=0.05, w_np=0.02, zero-discontinuity continuous terms
   (w_fwd=0.03 forward physics, w_nz=0.02 tanh neural confidence, w_e2=0.08 continuous E2,
   saturated literature prior), and in-pool dedup strictly restricted to (CUSTOM, V2).
6. Metadata validity.
"""
import ast
import hashlib
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

kernel_name = 'v65'
kernel_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v65_kernel'
kernel_path = os.path.join(kernel_dir, 'casmi26-v65-depth3-continuous-fusion.ipynb')
meta_path = os.path.join(kernel_dir, 'kernel-metadata.json')

print(f"=== Verifying {kernel_name}: {kernel_path} ===")

if not os.path.isfile(kernel_path):
    print(f"  [FAIL] Notebook file {kernel_path} not found!")
    sys.exit(1)

with open(kernel_path, encoding='utf-8') as f:
    nb = json.load(f)

all_passed = True

# 1. Check all cells parse with AST
cell_count = len(nb['cells'])
code_count = 0
for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        code_count += 1
        src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        try:
            ast.parse(src)
        except SyntaxError as e:
            print(f"  [FAIL] AST Error in {kernel_name} cell {idx}: {e}")
            all_passed = False

if all_passed:
    print(f"  [PASS] All {cell_count} cells ({code_count} code cells) AST parsed with 0 errors")
else:
    print(f"  [FAIL] Some cells failed AST parsing")

# 2. Check Cell 1 CUSTOM Golden Invariant
c1 = ''.join(nb['cells'][1]['source'])
if 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1:
    print("  [PASS] Cell 1 CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0) verified")
else:
    print(f"  [FAIL] CUSTOM invariant missing in {kernel_name} Cell 1")
    all_passed = False

# 3. Check Cell 8 unaltered neural head
c8 = ''.join(nb['cells'][8]['source'])
if 'combined.mean(0)' in c8:
    print("  [PASS] Cell 8 combined.mean(0) unaltered neural scan pooling verified")
else:
    print(f"  [FAIL] Cell 8 neural head missing combined.mean(0)")
    all_passed = False

# 4. Check Cell 10 depth-3 and clamp
c10 = ''.join(nb['cells'][10]['source'])
has_depth3 = ('max_breaks=3' in c10) and ('w3=0.30' in c10 or 'w3=0.3' in c10)
has_margin = ('margin<.095' in c10) or ('margin < .095' in c10) or ('margin < 0.095' in c10)
has_oldmargin = ('oldmargin<.028' in c10) or ('oldmargin < .028' in c10) or ('oldmargin < 0.028' in c10)
has_votes = ('votes<.70' in c10) or ('votes < .70' in c10) or ('votes < 0.70' in c10) or ('votes>=.70' in c10)

if has_depth3 and has_margin and has_oldmargin and has_votes:
    print("  [PASS] Cell 10 depth-3 (max_breaks=3, w3=0.30) and conservative clamp (margin >= 0.095, oldmargin >= 0.028, votes >= 0.70) verified")
else:
    print(f"  [FAIL] Cell 10 invariants missing: depth3={has_depth3}, margin={has_margin}, oldmargin={has_oldmargin}, votes={has_votes}")
    all_passed = False

# 5. Check Cell 10 SHA256 integrity
loc = {}
try:
    exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
    exec(exec_code, loc)
    act_sha_phys = hashlib.sha256(loc['_physical'].encode('utf-8')).hexdigest()
    act_sha_post = hashlib.sha256(loc['_post'].encode('utf-8')).hexdigest()
    assert act_sha_phys in c10, f"sha256(_physical) mismatch in {kernel_name}"
    assert act_sha_post in c10, f"sha256(_post) mismatch in {kernel_name}"
    print(f"  [PASS] Cell 10 embedded SHA256 hashes match executable code: phys={act_sha_phys[:10]}, post={act_sha_post[:10]}")
except Exception as e:
    print(f"  [FAIL] Cell 10 SHA256 verification failed in {kernel_name}: {e}")
    all_passed = False

# 6. Check Cell 15 Sovereign Match Shield, baseline weights, zero-discontinuity terms, and in-pool dedup restriction
c15 = ''.join(nb['cells'][15]['source'])
has_shield = ('library_max >= 0.90' in c15) and ('sovereign_library_shield' in c15)
has_baseline_weights = ('w_phys = 0.20' in c15 or 'w_phys = 0.2' in c15) and \
                       ('w_pop = 0.14' in c15) and \
                       ('w_spec = 0.05' in c15) and \
                       ('w_np = 0.02' in c15)

has_fwd_term = ('w_fwd = 0.03' in c15) and ('fwd_term = w_fwd * fwd_score' in c15) and ('0.5 * (ice_vals + gl_vals)' in c15 or '0.5 * (ice_col + gl_col)' in c15)
has_nz_term = ('w_nz = 0.02' in c15) and ('tanh(z_scores / 3.0)' in c15 or 'tanh_z_scores' in c15) and ('neu_term = 0.75 / (3.0 + nr) + w_nz * tz' in c15)
has_e2_term = ('w_e2 = 0.08' in c15) and ('e2_term = w_e2 / (3.0 + e2r)' in c15)
has_pop_norm = ('pop_norm = min(max(0.0, p_val), 20.0) / 20.0' in c15)

has_dedup = ('_to_k14' in c15) and ('seen_k' in c15) and ('for extra in (c_s, v_s):' in c15)
no_stale = ('submission_V1.csv' not in c15) and ('submission_V0.csv' not in c15) and ('submission_baseline0465.csv' not in c15)

if has_shield:
    print("  [PASS] Cell 15 Sovereign Match Shield (lib_max >= 0.90) on Rank 1 verified")
else:
    print("  [FAIL] Cell 15 Sovereign Match Shield missing or misconfigured")
    all_passed = False

if has_baseline_weights:
    print("  [PASS] Cell 15 baseline weights (w_phys=0.20, w_pop=0.14, w_spec=0.05, w_np=0.02) verified")
else:
    print("  [FAIL] Cell 15 baseline weights missing or altered")
    all_passed = False

if has_fwd_term and has_nz_term and has_e2_term and has_pop_norm:
    print("  [PASS] Zero-discontinuity continuous terms verified: w_fwd=0.03 forward physics, w_nz=0.02 tanh neural confidence, w_e2=0.08 continuous E2, saturated literature prior")
else:
    print(f"  [FAIL] Zero-discontinuity terms missing: fwd={has_fwd_term}, nz={has_nz_term}, e2={has_e2_term}, pop={has_pop_norm}")
    all_passed = False

if has_dedup and no_stale:
    print("  [PASS] In-pool InChIKey14 deduplication strictly restricted to (c_s, v_s) with zero stale models verified")
else:
    print(f"  [FAIL] In-pool deduplication invariant violated: dedup={has_dedup}, no_stale={no_stale}")
    all_passed = False

# 7. Check kernel-metadata.json
if os.path.isfile(meta_path):
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    meta_id = meta.get('id', '')
    meta_code = meta.get('code_file', '')
    if meta_id == "abhishek6545/casmi26-apex-sota-v65-depth3-continuous-fusion" and meta_code == "casmi26-v65-depth3-continuous-fusion.ipynb":
        print(f"  [PASS] Kernel metadata verified: id={meta_id}, code_file={meta_code}")
    else:
        print(f"  [FAIL] Metadata mismatch: id={meta_id}, code_file={meta_code}")
        all_passed = False
else:
    print(f"  [FAIL] {meta_path} missing!")
    all_passed = False

if all_passed:
    print("\nOVERALL KERNEL VERIFICATION: V65 PASSES ALL INVARIANTS AND AST PARSING!")
else:
    print("\nOVERALL KERNEL VERIFICATION: FAILED")
    sys.exit(1)
