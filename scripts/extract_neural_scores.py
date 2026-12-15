import sys, json
sys.stdout.reconfigure(encoding='utf-8')
with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v45_kernel/casmi26-v45-grand-sovereign.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

src = ''.join(nb['cells'][8]['source'])
key = "MODULES['neural_scores.py'] = "
idx = src.find(key)
if idx != -1:
    end = src.find("\nMODULES['", idx + len(key))
    block = src[idx:end]
    print(block)
