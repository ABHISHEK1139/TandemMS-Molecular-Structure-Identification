import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/pjmathematician_0477/casmi26-e303-pub477-gpu.ipynb', encoding='utf-8'))
print('Total cells:', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    print(f'Cell {i} [{c["cell_type"]}]: {src[:200].replace(chr(10), " ")}')
