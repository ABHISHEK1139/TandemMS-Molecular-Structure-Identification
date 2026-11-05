import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/flexonafft_gap/casmi26-closing-the-evidence-gap.ipynb', encoding='utf-8'))
print('Total cells in flexonafft:', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    print(f'Cell {i} [{c["cell_type"]}]: {src[:200].replace(chr(10), " ")}')
