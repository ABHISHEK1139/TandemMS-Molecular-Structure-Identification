import json
import difflib

nb1_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb'
nb2_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'

with open(nb1_path, encoding='utf-8') as f:
    nb1 = json.load(f)
with open(nb2_path, encoding='utf-8') as f:
    nb2 = json.load(f)

for idx in range(min(len(nb1['cells']), len(nb2['cells']))):
    c1 = nb1['cells'][idx]
    c2 = nb2['cells'][idx]
    s1 = ''.join(c1['source'])
    s2 = ''.join(c2['source'])
    if s1 != s2:
        print(f"Diff in cell {idx} ({c1['cell_type']}):")
        diff = difflib.unified_diff(s1.splitlines(keepends=True), s2.splitlines(keepends=True), fromfile='v85', tofile='roshan32', n=1)
        print(''.join(list(diff)[:20]))
        print('='*50)
