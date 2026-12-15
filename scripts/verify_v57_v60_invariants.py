import json
import ast
import hashlib
import sys

kernels = [
    ('v57', 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v57_kernel/casmi26-v57-np-vendor-suppression.ipynb'),
    ('v58', 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v58_kernel/casmi26-v58-formula-pregating.ipynb'),
    ('v59', 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v59_kernel/casmi26-v59-gated-analog.ipynb'),
    ('v60', 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v60_kernel/casmi26-v60-neutral-loss-alignment.ipynb')
]

all_passed = True

for name, path in kernels:
    print(f"=== Checking {name}: {path} ===")
    with open(path, encoding='utf-8') as f:
        nb = json.load(f)
    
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
                print(f"  [FAIL] AST Error in {name} cell {idx}: {e}")
                all_passed = False
    print(f"  [PASS] All {cell_count} cells ({code_count} code cells) AST parsed with 0 errors")
    
    # 2. Check Cell 1 CUSTOM
    c1 = ''.join(nb['cells'][1]['source'])
    if 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1:
        print("  [PASS] Cell 1 CUSTOM invariant verified")
    else:
        print(f"  [FAIL] CUSTOM invariant missing in {name} Cell 1")
        all_passed = False

    # 3. Check Cell 10 depth-3 and clamp
    c10 = ''.join(nb['cells'][10]['source'])
    has_depth3 = 'max_breaks=3' in c10
    has_margin = ('margin<.095' in c10) or ('margin < .095' in c10) or ('margin < 0.095' in c10)
    has_oldmargin = ('oldmargin<.028' in c10) or ('oldmargin < .028' in c10) or ('oldmargin < 0.028' in c10)
    if has_depth3 and has_margin and has_oldmargin:
        print("  [PASS] Cell 10 depth-3 and conservative clamp invariants verified")
    else:
        print(f"  [FAIL] Cell 10 invariants missing: depth3={has_depth3}, margin={has_margin}, oldmargin={has_oldmargin}")
        all_passed = False

    # 4. Check Cell 10 SHA256 integrity
    loc = {}
    try:
        exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
        exec(exec_code, loc)
        act_sha_phys = hashlib.sha256(loc['_physical'].encode('utf-8')).hexdigest()
        act_sha_post = hashlib.sha256(loc['_post'].encode('utf-8')).hexdigest()
        assert act_sha_phys in c10, f"sha256(_physical) mismatch in {name}"
        assert act_sha_post in c10, f"sha256(_post) mismatch in {name}"
        print(f"  [PASS] Cell 10 embedded SHA256 hashes match executable code: phys={act_sha_phys[:10]}, post={act_sha_post[:10]}")
    except Exception as e:
        print(f"  [FAIL] Cell 10 SHA256 verification failed in {name}: {e}")
        all_passed = False

    # 5. Check Cell 15 Sovereign Match Shield and InChIKey14 dedup
    c15 = ''.join(nb['cells'][15]['source'])
    has_shield = ('library_max >= 0.90' in c15) and ('sovereign_library_shield' in c15)
    has_dedup = ('_to_k14' in c15) and ('seen_k' in c15)
    if has_shield and has_dedup:
        print("  [PASS] Cell 15 Sovereign Shield (lib_max >= 0.90) and InChIKey14 full-pool dedup verified")
    else:
        print(f"  [FAIL] Cell 15 invariants missing: shield={has_shield}, dedup={has_dedup}")
        all_passed = False

if all_passed:
    print("\nOVERALL KERNEL VERIFICATION: ALL 4 KERNELS PASS ALL INVARIANTS AND AST PARSING!")
else:
    print("\nOVERALL KERNEL VERIFICATION: FAILED")
    sys.exit(1)
