import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/alexchilton_casmi26-lb-0-481-gold-apex-v22-mass-prior/casmi26-lb-0-481-gold-apex-v22-mass-prior.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

print('='*70)
print('ALEXCHILTON (0.481):')
for idx, c in enumerate(nb['cells']):
    src = ''.join(c['source']).strip()
    first_line = src.split('\n')[0] if src else ''
    print(f"Cell {idx:2d} ({c['cell_type']:8s}, len {len(src):6d}): {first_line[:90]}")
