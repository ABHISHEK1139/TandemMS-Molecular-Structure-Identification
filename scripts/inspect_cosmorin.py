import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/cosmorin_gap/why-1-is-1-enveda-casmi26-gap-analysis.ipynb', encoding='utf-8'))
print('Total cells in cosmorin gap analysis:', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    if c['cell_type'] == 'markdown' or any(k in src.lower() for k in ['gap', 'leader', '0.49', '0.50', '0.51', 'why', 'difference']):
        print(f'Cell {i} [{c["cell_type"]}]:')
        print(src[:600].replace('\n', ' '))
        print('-' * 60)
