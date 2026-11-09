import json
import sys
import difflib

sys.stdout.reconfigure(encoding='utf-8')

nb32_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
nb34_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereign-zenith-v34/casmi26-sovereign-zenith-v34.ipynb'

with open(nb32_path, encoding='utf-8') as f:
    nb32 = json.load(f)
with open(nb34_path, encoding='utf-8') as f:
    nb34 = json.load(f)

print(f'v32 has {len(nb32["cells"])} cells, v34 has {len(nb34["cells"])} cells')

code32 = [(''.join(c['source']), idx) for idx, c in enumerate(nb32['cells']) if c['cell_type'] == 'code']
code34 = [(''.join(c['source']), idx) for idx, c in enumerate(nb34['cells']) if c['cell_type'] == 'code']

print(f'v32 has {len(code32)} code cells, v34 has {len(code34)} code cells')

for i in range(min(len(code32), len(code34))):
    src1, idx1 = code32[i]
    src2, idx2 = code34[i]
    if src1 != src2:
        print('='*70)
        print(f'DIFF at code cell {i} (v32 cell {idx1} vs v34 cell {idx2}):')
        diff = difflib.unified_diff(src1.splitlines(keepends=True), src2.splitlines(keepends=True), fromfile='v32', tofile='v34', n=2)
        print(''.join(list(diff)[:35]))
