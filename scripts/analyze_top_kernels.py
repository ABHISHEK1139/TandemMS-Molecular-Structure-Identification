import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

folders = [
    'ozertuu_0-485-sota-casmi26-from-peaks-to-structures',
    'roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota',
    'ozertuu_casmi26-apex-gold-486',
    'heliosli_casmi26-0-482',
    'alexchilton_casmi26-lb-0-481-gold-apex-v22-mass-prior',
    'romanrozen_0-482-casmi-from-peaks-to-structures'
]

for fld in folders:
    p = os.path.join('artifacts', 'ref_kernels', fld)
    if not os.path.isdir(p):
        continue
    nb_files = [f for f in os.listdir(p) if f.endswith('.ipynb')]
    if not nb_files:
        continue
    nb_path = os.path.join(p, nb_files[0])
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)
    print('=' * 70)
    print(f'NOTEBOOK: {fld} ({len(nb["cells"])} cells)')
    for idx, c in enumerate(nb['cells'][:4]):
        src = ''.join(c['source']).strip()
        if c['cell_type'] == 'markdown':
            print(f'Cell {idx} [MD]: {src[:250].replace(chr(10), " ")}')
        elif c['cell_type'] == 'code' and idx < 3:
            print(f'Cell {idx} [CODE]: {src[:250].replace(chr(10), " ")}')
    meta = nb.get('metadata', {})
    if 'casmi' in meta:
        print('CASMI METADATA:', json.dumps(meta['casmi'], indent=2))
