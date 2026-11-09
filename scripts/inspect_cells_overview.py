import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

for fld in ['ozertuu_0-485-sota-casmi26-from-peaks-to-structures', 'roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota']:
    p = os.path.join('artifacts', 'ref_kernels', fld)
    nb_files = [f for f in os.listdir(p) if f.endswith('.ipynb')]
    nb_path = os.path.join(p, nb_files[0])
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)
    print('='*70)
    print('NOTEBOOK:', fld)
    for idx, c in enumerate(nb['cells']):
        src = ''.join(c['source']).strip()
        first_line = src.split('\n')[0] if src else ''
        print(f"Cell {idx:2d} ({c['cell_type']:8s}, len {len(src):6d}): {first_line[:90]}")
