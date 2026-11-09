import json, os, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/guhongbin_casmi26-v589-alex0484-extlib/casmi26-v589-alex0484-extlib.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

print("CELL 0:")
print(''.join(nb['cells'][0]['source']))

print("\nCELL 4 (Config):")
print(''.join(nb['cells'][4]['source']))

for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    if 'TAU' in src or 'extlib' in src or '0.8' in src:
        if c['cell_type'] == 'code' and ('def calc_cosine' in src or 'extlib' in src or 'TAU' in src):
            print(f"\n--- Code Cell {i} ---")
            print(src[:1200])
