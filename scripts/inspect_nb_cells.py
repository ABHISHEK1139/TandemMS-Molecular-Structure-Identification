import sys
import json

sys.stdout.reconfigure(encoding='utf-8')
with open('kernels/04_strong_private_0.355_to_0.359/kaggle_v86_kernel/casmi26-apex-sota-v86-top-tier-breakthrough.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    ctype = cell.get('cell_type', '')[0].upper()
    src = ''.join(cell.get('source', []))
    first_line = src.split('\n')[0] if src else ''
    print(f"Cell {i:02d} [{ctype}]: {first_line[:90]}")
