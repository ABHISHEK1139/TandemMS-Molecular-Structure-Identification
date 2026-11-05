import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/cosmorin_gap/why-1-is-1-enveda-casmi26-gap-analysis.ipynb', encoding='utf-8'))
for i in [3, 4, 5]:
    print(f'=== CELL {i} ===')
    print(''.join(nb['cells'][i]['source']))
