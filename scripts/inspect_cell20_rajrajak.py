import json, os, sys
sys.stdout.reconfigure(encoding='utf-8')

path = 'artifacts/ref_kernels/rajrajak99_casmi26-apex-v2240-deep-extlib-v5-487'
nb_file = os.path.join(path, 'casmi26-apex-v2240-deep-extlib-v5-487.ipynb')
with open(nb_file, encoding='utf-8') as f:
    nb = json.load(f)

c20 = ''.join(nb['cells'][20]['source'])
print("CELL 20 LENGTH:", len(c20))
print(c20[:2500])
