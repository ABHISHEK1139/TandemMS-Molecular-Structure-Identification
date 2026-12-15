import json, sys, difflib
sys.stdout.reconfigure(encoding='utf-8')

nb85 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb', encoding='utf-8'))
nb86 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v86_kernel/casmi26-apex-sota-v86-top-tier-breakthrough.ipynb', encoding='utf-8'))
nb87 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v87_kernel/casmi26-apex-sota-v87-deep-extlib-sota.ipynb', encoding='utf-8'))

c85 = nb85['cells'][23]['source']
c86 = nb86['cells'][23]['source']
c87 = nb87['cells'][23]['source']

print("=== DIFF v85 vs v86 ===")
print("".join(difflib.unified_diff(c85, c86, fromfile='v85_c23', tofile='v86_c23')))

print("=== DIFF v86 vs v87 ===")
print("".join(difflib.unified_diff(c86, c87, fromfile='v86_c23', tofile='v87_c23')))
