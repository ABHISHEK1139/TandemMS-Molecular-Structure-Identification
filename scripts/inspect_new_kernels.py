import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

for name, path in [
    ('ahmedberatozer_v13', 'temp_meta/ahmedberatozer_v13/casmi26-v13-chebi-lmsd.ipynb'),
    ('omniverse', 'temp_meta/omniverse/omniverse-enveda-casmi-molecule-id-sota.ipynb'),
]:
    print('=' * 60)
    print(name)
    with open(path, encoding='utf-8') as f:
        nb = json.load(f)
    print(f"Total cells: {len(nb['cells'])}")
    for i, c in enumerate(nb['cells'][:6]):
        if c['cell_type'] == 'markdown':
            src = ''.join(c['source']).strip()
            print(f"Cell {i} (MD): {src[:200]}")
    # Also check if there are any special cells at the end
    for i in range(max(0, len(nb['cells']) - 5), len(nb['cells'])):
        c = nb['cells'][i]
        src = ''.join(c['source']).strip()
        first_line = src.splitlines()[0] if src else ''
        print(f"Cell {i} ({c['cell_type']}): {first_line[:80]}")
