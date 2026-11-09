import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

for c_idx in [19, 20, 21, 22, 23, 24]:
    print('='*70)
    print(f'CELL {c_idx} ({nb["cells"][c_idx]["cell_type"]})')
    src = ''.join(nb['cells'][c_idx]['source'])
    print(src[:2000])
    if len(src) > 2000:
        print(f'... [TRUNCATED, total length {len(src)}] ...')
