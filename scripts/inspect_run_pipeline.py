import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

c12_src = ''.join(nb['cells'][12]['source'])
lines = c12_src.split('\n')
start = 0
for i, line in enumerate(lines):
    if 'def run_public_pipeline' in line:
        start = i
        break
print('\n'.join(lines[start:start+75]))
