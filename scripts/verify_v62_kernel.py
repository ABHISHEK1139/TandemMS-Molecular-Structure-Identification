"""Independent verification suite for CASMI 2026 Apex SOTA v62 Kernel."""
import json
import ast
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

kernel_dir = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v62_kernel'
primary_nb_path = os.path.join(kernel_dir, 'casmi26-v62-neutral-loss.ipynb')
alt_nb_path = os.path.join(kernel_dir, 'casmi26-v62-continuous-neutral-loss.ipynb')
meta_path = os.path.join(kernel_dir, 'kernel-metadata.json')

print("=== [1] Verifying File Existence & Integrity ===")
assert os.path.isfile(primary_nb_path), f"Missing {primary_nb_path}"
assert os.path.isfile(alt_nb_path), f"Missing {alt_nb_path}"
assert os.path.isfile(meta_path), f"Missing {meta_path}"

with open(meta_path, 'r', encoding='utf-8') as f:
    meta = json.load(f)
assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v62-continuous-neutral-loss'
assert meta['code_file'] == 'casmi26-v62-neutral-loss.ipynb'
assert meta['enable_gpu'] is True
assert meta['enable_internet'] is False
print("Kernel metadata verified successfully!")

print("\n=== [2] Validating AST on Notebooks ===")
for nb_path in [primary_nb_path, alt_nb_path]:
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    assert len(nb['cells']) == 22, f"Expected 22 cells, found {len(nb['cells'])} in {nb_path}"
    code_cell_count = 0
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            code_cell_count += 1
            src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            try:
                ast.parse(src)
            except SyntaxError as e:
                raise AssertionError(f"Syntax error in {nb_path} cell {idx}: {e}")
    print(f"AST valid on {nb_path}: {code_cell_count} code cells, 22 total cells.")

print("\n=== [3] Verifying Golden Invariants ===")
with open(primary_nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Cell 1: CUSTOM settings
c1_src = ''.join(nb['cells'][1]['source'])
assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1_src, "Invariant 1 Failed: Cell 1 CUSTOM"
print("✓ Invariant 1 (Cell 1): CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0) verified")

# Cell 8: Neural scan aggregation
c8_src = ''.join(nb['cells'][8]['source'])
assert 'combined.mean(0)' in c8_src, "Invariant 2 Failed: Cell 8 combined.mean(0)"
print("✓ Invariant 2 (Cell 8): combined.mean(0) unaltered neural scan aggregation verified")

# Cell 10: Depth-3 physical cleavage & conservative clamp
c10_src = ''.join(nb['cells'][10]['source'])
assert 'max_breaks=3' in c10_src, "Invariant 3 Failed: max_breaks=3"
assert 'w3=0.3' in c10_src or 'w3=0.30' in c10_src, "Invariant 3 Failed: w3=0.3"
assert 'margin<.095' in c10_src, "Invariant 3 Failed: margin<.095"
assert 'oldmargin<.028' in c10_src, "Invariant 3 Failed: oldmargin<.028"
assert 'votes<.70' in c10_src, "Invariant 3 Failed: votes<.70"
print("✓ Invariant 3 (Cell 10): Depth-3 physical cleavage & conservative clamp verified")

# Cell 15: Sovereign shield, baseline weights, deduplication backfill
c15_src = ''.join(nb['cells'][15]['source'])
assert 'library_max >= 0.90' in c15_src and 'sovereign_library_shield' in c15_src, "Invariant 4 Failed: Sovereign Shield"
assert 'w_phys = 0.20' in c15_src, "Invariant 4 Failed: w_phys"
assert 'w_pop = 0.14' in c15_src, "Invariant 4 Failed: w_pop"
assert 'w_spec = 0.05' in c15_src, "Invariant 4 Failed: w_spec"
assert 'w_np = 0.02' in c15_src, "Invariant 4 Failed: w_np"
# Backfill check
assert '(c_s, v_s)' in c15_src or 'for extra in (c_s, v_s):' in c15_src, "Invariant 4 Failed: backfill must be (c_s, v_s)"
assert 'v1_s' not in c15_src and 'v0_s' not in c15_src
assert 'for extra in (c_s, v_s):' in c15_src, "Invariant 4 Failed: backfill must loop strictly over (c_s, v_s)"
print("✓ Invariant 4 (Cell 15): Sovereign shield, baseline weights, strictly restricted backfill verified")

# Zero-discontinuity checks
assert 'k_weights = np.exp(-0.5 * (diffs / sigma) ** 2)' in c15_src, "Zero-discontinuity: Gaussian kernel missing"
assert 'it_weights = its / (0.04 + its)' in c15_src, "Zero-discontinuity: intensity weighting missing"
assert 'cur_max - 0.15' in c15_src, "Zero-discontinuity: soft hinge missing"
assert 'min(0.035, raw_nl)' in c15_src, "Zero-discontinuity: bounded scale-invariant cap missing"
assert 'nl_score -= 0.20' not in c15_src and 'nl_score -= 0.05' not in c15_src, "Zero-discontinuity: discrete penalty found"
print("✓ Invariant 5 (Cell 15): Zero-discontinuity continuous neutral loss formulation verified")

print("\nALL VERIFICATIONS PASSED 100%!")
