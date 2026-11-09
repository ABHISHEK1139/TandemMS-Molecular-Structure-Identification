import json
import sys
import difflib

sys.stdout.reconfigure(encoding='utf-8')

nb1_path = 'artifacts/ref_kernels/ozertuu_0-485-sota-casmi26-from-peaks-to-structures/0-485-sota-casmi26-from-peaks-to-structures.ipynb'
nb2_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'

with open(nb1_path, encoding='utf-8') as f:
    nb1 = json.load(f)
with open(nb2_path, encoding='utf-8') as f:
    nb2 = json.load(f)

print(f'nb1 has {len(nb1["cells"])} cells, nb2 has {len(nb2["cells"])} cells')

# Compare code cells
code1 = [(''.join(c['source']), idx) for idx, c in enumerate(nb1['cells']) if c['cell_type'] == 'code']
code2 = [(''.join(c['source']), idx) for idx, c in enumerate(nb2['cells']) if c['cell_type'] == 'code']

print(f'nb1 has {len(code1)} code cells, nb2 has {len(code2)} code cells')

for i in range(min(len(code1), len(code2))):
    src1, idx1 = code1[i]
    src2, idx2 = code2[i]
    if src1 != src2:
        print('='*70)
        print(f'DIFF at code cell {i} (nb1 cell {idx1} vs nb2 cell {idx2}):')
        diff = difflib.unified_diff(src1.splitlines(keepends=True), src2.splitlines(keepends=True), fromfile='ozertuu', tofile='roshanrobinc', n=2)
        print(''.join(list(diff)[:35]))
