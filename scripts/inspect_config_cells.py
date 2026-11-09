import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

for name, path in [
    ('ozertuu_0485', 'artifacts/ref_kernels/ozertuu_0-485-sota-casmi26-from-peaks-to-structures/0-485-sota-casmi26-from-peaks-to-structures.ipynb'),
    ('roshanrobinc_0486', 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb')
]:
    with open(path, encoding='utf-8') as f:
        nb = json.load(f)
    print('='*70)
    print('CONFIG CELL (Cell 4) OF', name)
    print(''.join(nb['cells'][4]['source']))
