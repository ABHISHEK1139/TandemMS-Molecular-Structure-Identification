import json
from pathlib import Path

kernels = [
    'artifacts/ref_kernels/kchuang_casmi26-e276-smax045-noguard',
    'artifacts/ref_kernels/kchuang_casmi26-e270b-smax3-rerank',
    'artifacts/ref_kernels/cheek2005_g496-receipt',
    'artifacts/ref_kernels/jnliang_casmi-e063-follow-0498'
]

for k in kernels:
    ipynbs = list(Path(k).glob('*.ipynb'))
    if not ipynbs:
        continue
    nb_path = ipynbs[0]
    print(f"\n=================== {nb_path.name} ===================")
    nb = json.load(open(nb_path, encoding='utf-8'))
    for c in nb.get('cells', []):
        if c.get('cell_type') == 'markdown':
            text = ''.join(c.get('source', []))
            if any(term in text.lower() for term in ['lb', '0.4', '0.5', 'score', 'what this is', 'smax', 'guard', 'receipt']):
                lines = [l for l in text.splitlines() if l.strip()]
                print("\n".join(lines[:12]))
                print("---")
