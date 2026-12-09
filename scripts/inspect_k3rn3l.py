import json
from pathlib import Path

p = Path('artifacts/ref_kernels/k3rn3l_apex498/casmi26-v606-apex498.ipynb')
with open(p, encoding='utf-8') as f:
    nb = json.load(f)

print('Cells in k3rn3l:', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    lines = [l.strip() for l in src.split('\n') if l.strip()]
    if c['cell_type'] == 'markdown':
        for l in lines:
            if any(w in l.lower() for w in ['498', 'lotus', 'natural', 'promotion', 'score', 'mrr']):
                print(f'MD[{i}]: {l[:110]}')
    elif c['cell_type'] == 'code':
        if any(w in src.lower() for w in ['lotus', 'promote', 'natural_product', 'rank1', 'v606', 'apex']):
            print(f'CODE[{i}]: {lines[0][:110] if lines else ""}')
