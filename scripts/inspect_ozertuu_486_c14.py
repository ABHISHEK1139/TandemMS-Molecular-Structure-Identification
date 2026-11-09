import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/ozertuu_casmi26-apex-gold-486/casmi26-apex-gold-486.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

for idx, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    if '_swap_to_ours' in src:
        print(f'Cell {idx} has _swap_to_ours:')
        print(src[:1000])
        break
