import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/kozykappa_gold-apex-v22-mass-prior-domain-evidence-layer/gold-apex-v22-mass-prior-domain-evidence-layer.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

print(f"Kozykappa total cells: {len(nb['cells'])}")
print("MD Cell 0:")
print(''.join(nb['cells'][0]['source'])[:1000])

for idx, c in enumerate(nb['cells'][:8]):
    src = ''.join(c['source'])
    if 'VARIANT =' in src or 'DOMAIN' in src.upper() or 'EVIDENCE' in src.upper():
        print(f"Cell {idx}:")
        print(src[:800])
