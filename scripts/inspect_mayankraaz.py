import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('temp_meta/mayankraaz/0-458-sota-spectraforge-apex-synthesis.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    first_line = src.strip().split('\n')[0] if src.strip() else ''
    if c['cell_type'] == 'markdown':
        print(f"Cell {i} (MD): {first_line[:90]}")
    elif any(k in src.lower() for k in ['rel >', 'alpha', 'e2r2', 'shield', 'spectraforge', 'consensus', 'bagging', '0.458']):
        print(f"Cell {i} (Code): {first_line[:90]}")
