import json, os, sys
sys.stdout.reconfigure(encoding='utf-8')

nb85 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb', encoding='utf-8'))
nb86 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v86_kernel/casmi26-apex-sota-v86-top-tier-breakthrough.ipynb', encoding='utf-8'))
nb87 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v87_kernel/casmi26-apex-sota-v87-deep-extlib-sota.ipynb', encoding='utf-8'))

print("=== CELL COUNT ===")
print(f"v85: {len(nb85['cells'])}, v86: {len(nb86['cells'])}, v87: {len(nb87['cells'])}")

print("\n=== CELL-BY-CELL DIFFS (v85 vs v86) ===")
for i in range(min(len(nb85['cells']), len(nb86['cells']))):
    c85 = ''.join(nb85['cells'][i]['source'])
    c86 = ''.join(nb86['cells'][i]['source'])
    if c85 != c86:
        print(f"Cell {i} differed ({nb85['cells'][i]['cell_type']}):")
        lines85 = c85.split('\n')
        lines86 = c86.split('\n')
        diff_lines = []
        for l86 in lines86:
            if l86 not in c85 and l86.strip() and not l86.strip().startswith('#'):
                diff_lines.append(l86.strip())
        print(f"  New in v86: {diff_lines[:6]}")

print("\n=== CELL-BY-CELL DIFFS (v86 vs v87) ===")
for i in range(min(len(nb86['cells']), len(nb87['cells']))):
    c86 = ''.join(nb86['cells'][i]['source'])
    c87 = ''.join(nb87['cells'][i]['source'])
    if c86 != c87:
        print(f"Cell {i} differed ({nb86['cells'][i]['cell_type']}):")
        lines86 = c86.split('\n')
        lines87 = c87.split('\n')
        diff_lines = []
        for l87 in lines87:
            if l87 not in c86 and l87.strip() and not l87.strip().startswith('#'):
                diff_lines.append(l87.strip())
        print(f"  New in v87: {diff_lines[:6]}")
