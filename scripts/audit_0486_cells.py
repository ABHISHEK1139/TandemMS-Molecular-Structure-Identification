import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

print(f'Checking all {len(nb["cells"])} cells in v32 0.486:')
for idx, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    print(f'Cell {idx:2d} ({c["cell_type"]:8s}, len {len(src):6d})')
    # Check for hardcoded paths or anomalies
    for term in ['/kaggle/input', 'popwenman', 'takumuhata', 'samartalwar', 'rdkit']:
        if term in src:
            count = src.count(term)
            print(f'   -> found {term} x {count}')
