import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/kozykappa_0468/lb-0-468-balanced-acquisition-evidence.ipynb', encoding='utf-8'))
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    if 'TAIL_POLICY_SOURCE' in src:
        print(f'Cell {i} TAIL_POLICY_SOURCE:')
        print(src[:2000])
