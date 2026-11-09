import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereign-zenith-v34/casmi26-sovereign-zenith-v34.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

print('='*70)
print('ROSHANROBINC V34:')
print(''.join(nb['cells'][0]['source']))
for idx, c in enumerate(nb['cells'][:10]):
    src = ''.join(c['source']).strip()
    if 'CONFIG' in src.upper() or 'VARIANT =' in src:
        print(f'Config at Cell {idx}:')
        print(src[:1000])
