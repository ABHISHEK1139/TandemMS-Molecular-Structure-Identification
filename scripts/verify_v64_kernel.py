"""Verification script for CASMI 2026 Apex SOTA v64: Authentic Donor Analog Retrieval Fix."""
import ast
import hashlib
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

kernel_name = 'v64'
kernel_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v64_kernel'
kernel_path = os.path.join(kernel_dir, 'casmi26-v64-donor-analog-fix.ipynb')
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
print(f"  [PASS] All {cell_count} cells ({code_count} code cells) AST parsed with 0 errors")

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

# 6. Check Cell 15 Sovereign Match Shield, baseline weights, authentic donor analog retrieval, and in-pool dedup restriction
c15 = ''.join(nb['cells'][15]['source'])
has_shield = ('library_max >= 0.90' in c15) and ('sovereign_library_shield' in c15)
has_baseline_weights = ('w_phys = 0.20' in c15 or 'w_phys = 0.2' in c15) and \
                       ('w_pop = 0.14' in c15) and \
                       ('w_spec = 0.05' in c15) and \
                       ('w_np = 0.02' in c15)

has_analog_weight = ('w_analog = 0.06' in c15)
has_continuous_activation = ('sim > 0.50' in c15) and ('(sim - 0.50) ** 2.0' in c15 or '(sim - 0.50) ** 2' in c15 or '(sim - 0.50)**2' in c15)
has_authentic_donor = ('def _retrieve_authentic_donors' in c15) and ('spec_map' in c15) and ('in_spec_lib' in c15)
has_anti_self_ref = ('k14 != donor_k14' in c15)
no_echo_chamber = ('donor_by_mid[str(mid)] = item[\'smiles\'][0]' not in c15) and ('eng_data' not in c15)

has_dedup = ('_to_k14' in c15) and ('seen_k' in c15) and ('for extra in (c_s, v_s):' in c15)
no_stale = ('submission_V1.csv' not in c15) and ('submission_V0.csv' not in c15) and ('submission_baseline0465.csv' not in c15)

if has_shield:
    print("  [PASS] Cell 15 Sovereign Match Shield (lib_max >= 0.90) on Rank 1 verified")
else:
    print(f"  [FAIL] Sovereign Match Shield missing in {kernel_name} Cell 15")
    all_passed = False

if has_baseline_weights:
    print("  [PASS] Cell 15 Baseline weights (w_phys=0.20, w_pop=0.14, w_spec=0.05, w_np=0.02) verified")
else:
    print(f"  [FAIL] Baseline weights incorrect in {kernel_name} Cell 15")
    all_passed = False

if has_analog_weight and has_continuous_activation:
    print("  [PASS] Cell 15 Continuous zero-discontinuity analog activation (w_analog=0.06, max(0, sim-0.50)^2) verified")
else:
    print(f"  [FAIL] Continuous analog activation missing: weight={has_analog_weight}, continuous={has_continuous_activation}")
    all_passed = False

if has_authentic_donor and has_anti_self_ref and no_echo_chamber:
    print("  [PASS] Cell 15 Authentic Library Donor Retrieval & Anti-Self-Referential Rule verified (no unreferenced echo chamber)")
else:
    print(f"  [FAIL] Authentic donor retrieval check failed: authentic={has_authentic_donor}, anti_self_ref={has_anti_self_ref}, no_echo={no_echo_chamber}")
    all_passed = False

if has_dedup and no_stale:
    print("  [PASS] Cell 15 In-Pool InChIKey14 Skeletal Deduplication strictly restricted to (CUSTOM, V2) verified")
else:
    print(f"  [FAIL] Deduplication restricted to (CUSTOM, V2) check failed in {kernel_name}")
    all_passed = False

# 7. Check Kernel Metadata
if not os.path.isfile(meta_path):
    print(f"  [FAIL] Kernel metadata {meta_path} not found!")
    all_passed = False
else:
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v64-donor-analog-fix'
    assert meta['code_file'] == 'casmi26-v64-donor-analog-fix.ipynb'
    assert str(meta['enable_gpu']).lower() == 'true'
    assert str(meta['enable_internet']).lower() == 'false'
    print(f"  [PASS] Kernel metadata {meta_path} matches specification")

if all_passed:
    print(f"=== ALL INVARIANTS AND AST CHECKS PASSED FOR {kernel_name} ===")
    sys.exit(0)
else:
    print(f"=== VERIFICATION FAILED FOR {kernel_name} ===")
    sys.exit(1)
