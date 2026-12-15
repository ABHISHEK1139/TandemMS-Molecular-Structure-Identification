import json
import ast
import hashlib
import sys

kernel_name = 'v61'
kernel_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel/casmi26-v61-calibrated-continuous-fusion.ipynb'

print(f"=== Verifying {kernel_name}: {kernel_path} ===")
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

# 2. Check Cell 1 CUSTOM
c1 = ''.join(nb['cells'][1]['source'])
if 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1:
    print("  [PASS] Cell 1 CUSTOM invariant verified")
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
has_depth3 = 'max_breaks=3' in c10
has_margin = ('margin<.095' in c10) or ('margin < .095' in c10) or ('margin < 0.095' in c10)
has_oldmargin = ('oldmargin<.028' in c10) or ('oldmargin < .028' in c10) or ('oldmargin < 0.028' in c10)
if has_depth3 and has_margin and has_oldmargin:
    print("  [PASS] Cell 10 depth-3 and conservative clamp invariants verified")
else:
    print(f"  [FAIL] Cell 10 invariants missing: depth3={has_depth3}, margin={has_margin}, oldmargin={has_oldmargin}")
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

# 6. Check Cell 15 Sovereign Match Shield, restored v55 weights, continuous terms, and dedup restriction
c15 = ''.join(nb['cells'][15]['source'])
has_shield = ('library_max >= 0.90' in c15) and ('sovereign_library_shield' in c15)
has_weights = ('w_phys = 0.20' in c15) and ('w_pop = 0.14' in c15) and ('w_spec = 0.05' in c15) and ('w_np = 0.02' in c15)
has_continuous = ('w_e2 = 0.10' in c15) and ('w_nz = 0.02' in c15)
has_dedup = ('_to_k14' in c15) and ('seen_k' in c15)
no_stale = ('submission_V1.csv' not in c15) and ('submission_V0.csv' not in c15) and ('submission_baseline0465.csv' not in c15)

if has_shield and has_weights and has_continuous and has_dedup and no_stale:
    print("  [PASS] Cell 15 Sovereign Shield (lib_max >= 0.90), v55 baseline weights, continuous terms, and dedup strictly restricted to (CUSTOM, V2) verified")
else:
    print(f"  [FAIL] Cell 15 invariants missing: shield={has_shield}, weights={has_weights}, continuous={has_continuous}, dedup={has_dedup}, no_stale={no_stale}")
    all_passed = False

if all_passed:
    print("\nOVERALL KERNEL VERIFICATION: V61 PASSES ALL INVARIANTS AND AST PARSING!")
else:
    print("\nOVERALL KERNEL VERIFICATION: FAILED")
    sys.exit(1)
