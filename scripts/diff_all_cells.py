import json, sys, difflib
sys.stdout.reconfigure(encoding='utf-8')

def get_text(cell):
    src = cell['source']
    if isinstance(src, list):
        return "".join(src)
    return str(src)

nb85 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb', encoding='utf-8'))
nb86 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v86_kernel/casmi26-apex-sota-v86-top-tier-breakthrough.ipynb', encoding='utf-8'))
nb87 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v87_kernel/casmi26-apex-sota-v87-deep-extlib-sota.ipynb', encoding='utf-8'))

print("=== ALL CELLS DIFF: v85 vs v86 ===")
for i in range(len(nb85['cells'])):
    t85 = get_text(nb85['cells'][i]).splitlines(keepends=True)
    t86 = get_text(nb86['cells'][i]).splitlines(keepends=True)
    d = list(difflib.unified_diff(t85, t86, fromfile=f'v85_cell_{i}', tofile=f'v86_cell_{i}'))
    if d:
        print(f"--- Cell {i} ({nb85['cells'][i]['cell_type']}) differs ---")
        print("".join(d))

print("=== ALL CELLS DIFF: v86 vs v87 ===")
for i in range(len(nb86['cells'])):
    t86 = get_text(nb86['cells'][i]).splitlines(keepends=True)
    t87 = get_text(nb87['cells'][i]).splitlines(keepends=True)
    d = list(difflib.unified_diff(t86, t87, fromfile=f'v86_cell_{i}', tofile=f'v87_cell_{i}'))
    if d:
        print(f"--- Cell {i} ({nb86['cells'][i]['cell_type']}) differs ---")
        print("".join(d))
