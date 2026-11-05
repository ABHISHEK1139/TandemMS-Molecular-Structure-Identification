import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/pjmathematician_0477/casmi26-e303-pub477-gpu.ipynb', encoding='utf-8'))
for i in [0, 1, 10, 15, 20]:
    print(f'=== CELL {i} ===')
    print(''.join(nb['cells'][i]['source']))
