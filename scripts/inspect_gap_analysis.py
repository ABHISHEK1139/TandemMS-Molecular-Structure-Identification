import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/cosmorin_why-1-is-1-enveda-casmi26-gap-analysis/why-1-is-1-enveda-casmi26-gap-analysis.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
for idx, c in enumerate(nb['cells']):
    src = ''.join(c['source']).strip()
    if c['cell_type'] == 'markdown':
        print(f"\n--- CELL {idx} [MD] ---")
        print(src[:1500])
    elif 'def ' in src or 'import ' in src and len(src) < 1000:
        print(f"\n--- CELL {idx} [CODE] ---")
        print(src[:600])
