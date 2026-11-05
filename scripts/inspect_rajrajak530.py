import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('temp_meta/rajrajak_v530/casmi26-apex-v530-sovereign-grand-consensus.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell['source'])
    ct = cell['cell_type']
    first_line = src.strip().split('\n')[0] if src.strip() else ''
    matches = [k for k in ['gm', 'backfill', 'grand', 'e2r2', 'shield', '10ppm', 'runner_up'] if k in src.lower()]
    if matches:
        print(f"Cell {i} ({ct}) [Matched: {matches}]: {first_line[:100]}")
