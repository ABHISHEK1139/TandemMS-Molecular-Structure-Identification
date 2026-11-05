import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('temp_meta/omniverse/omniverse-enveda-casmi-molecule-id-sota.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source']).strip()
    first_line = src.splitlines()[0] if src else ''
    print(f"Cell {i:02d} ({c['cell_type']}): {first_line[:90]}")
