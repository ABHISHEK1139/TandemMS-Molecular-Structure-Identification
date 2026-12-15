import json, sys
sys.stdout.reconfigure(encoding='utf-8')

def get_text(cell):
    src = cell['source']
    if isinstance(src, list):
        return "".join(src)
    return str(src)

nb85 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb', encoding='utf-8'))
nb86 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v86_kernel/casmi26-apex-sota-v86-top-tier-breakthrough.ipynb', encoding='utf-8'))
nb87 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v87_kernel/casmi26-apex-sota-v87-deep-extlib-sota.ipynb', encoding='utf-8'))

t85 = get_text(nb85['cells'][23]).splitlines(keepends=True)
t86 = get_text(nb86['cells'][23]).splitlines(keepends=True)
t87 = get_text(nb87['cells'][23]).splitlines(keepends=True)

import difflib
print("=== EXACT DIFF v85 vs v86 ===")
print("".join(difflib.unified_diff(t85, t86, fromfile='v85', tofile='v86')))

print("=== EXACT DIFF v86 vs v87 ===")
print("".join(difflib.unified_diff(t86, t87, fromfile='v86', tofile='v87')))
