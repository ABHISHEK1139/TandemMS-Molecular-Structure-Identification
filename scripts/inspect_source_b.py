import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

c23_src = ''.join(nb['cells'][23]['source'])
for idx, line in enumerate(c23_src.split('\n')):
    if 'Source B' in line or 'massbank' in line.lower():
        start = max(0, idx - 10)
        end = min(len(c23_src.split('\n')), idx + 35)
        print('\n'.join(c23_src.split('\n')[start:end]))
        break
