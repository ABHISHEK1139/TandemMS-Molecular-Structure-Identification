import json, sys
sys.stdout.reconfigure(encoding='utf-8')

for ver, path in [
    ('v85', 'kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb'),
    ('v86', 'kernels/04_strong_private_0.355_to_0.359/kaggle_v86_kernel/casmi26-apex-sota-v86-top-tier-breakthrough.ipynb'),
    ('v87', 'kernels/04_strong_private_0.355_to_0.359/kaggle_v87_kernel/casmi26-apex-sota-v87-deep-extlib-sota.ipynb')
]:
    nb = json.load(open(path, encoding='utf-8'))
    print(f"==================== {ver} Cell 23 ====================")
    print("".join(nb['cells'][23]['source']))
    print()
