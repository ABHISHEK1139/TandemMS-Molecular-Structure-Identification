import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

c23_src = ''.join(nb['cells'][23]['source'])
lines = c23_src.split('\n')
for idx, line in enumerate(lines):
    if 'Source B' in line or 'samartalwar' in line.lower() or 'massbank' in line.lower():
        start = max(0, idx - 5)
        end = min(len(lines), idx + 20)
        print('='*50)
        print(f'Match around line {idx}:')
        print('\n'.join(lines[start:end]))
