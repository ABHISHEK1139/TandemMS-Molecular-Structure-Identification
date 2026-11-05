import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('kaggle_v44_kernel/casmi26-v44-pub477-shield.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
    first_lines = [l.strip() for l in src.splitlines()[:2] if l.strip()]
    c_type = cell.get('cell_type')
    print(f'Cell {i} ({c_type}): {first_lines}')
