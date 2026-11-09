import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

c20_src = ''.join(nb['cells'][20]['source'])
lines = c20_src.split('\n')
for idx, line in enumerate(lines):
    if '_np_margin' in line:
        start = max(0, idx - 15)
        end = min(len(lines), idx + 25)
        print('\n'.join(lines[start:end]))
        break
