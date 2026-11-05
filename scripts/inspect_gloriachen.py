import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/gloriachen/trust-the-fly-audit-the-start.ipynb', encoding='utf-8'))
print('Total cells in gloriachen:', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    if c['cell_type'] == 'markdown' or any(k in src.lower() for k in ['score', '0.48', '0.47', 'top', 'rank']):
        print(f'Cell {i} [{c["cell_type"]}]: {src[:200].replace(chr(10), " ")}')
