import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('temp_meta/rajrajak_v530/casmi26-apex-v530-sovereign-grand-consensus.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

for i in range(20, min(36, len(nb['cells']))):
    c = nb['cells'][i]
    src = ''.join(c['source']).strip()
    first = src.splitlines()[0] if src else ''
    ct = c.get('cell_type')
    n = len(src.splitlines())
    print(f"Cell {i} ({ct}) [lines {n}]: {first[:80]}")
