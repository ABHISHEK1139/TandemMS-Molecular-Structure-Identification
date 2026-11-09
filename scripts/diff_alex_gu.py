import json
import difflib

nb1_path = 'artifacts/ref_kernels/alexchilton_casmi26-lb-0-484-peaks-to-structures-extlib/casmi26-lb-0-484-peaks-to-structures-extlib.ipynb'
nb2_path = 'artifacts/ref_kernels/guhongbin_casmi26-v589-alex0484-extlib/casmi26-v589-alex0484-extlib.ipynb'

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
        diff = difflib.unified_diff(s1.splitlines(keepends=True), s2.splitlines(keepends=True), fromfile='alex0484', tofile='guhongbin', n=2)
        print(''.join(list(diff)[:30]))
        print('='*50)
