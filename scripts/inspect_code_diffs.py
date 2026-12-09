import json
from pathlib import Path

for name in ['kchuang_casmi26-e276-smax045-noguard', 'kchuang_casmi26-e270b-smax3-rerank', 'cheek2005_g496-receipt', 'jnliang_casmi-e063-follow-0498']:
    p = Path('artifacts/ref_kernels') / name
    ipynbs = list(p.glob('*.ipynb'))
    if not ipynbs:
        continue
    nb = json.load(open(ipynbs[0], encoding='utf-8'))
    print(f"\n=================== {name} ===================")
    for i, c in enumerate(nb.get('cells', [])):
        src = "".join(c.get('source', []))
        if any(w in src.lower() for w in ['smax', 'receipt', 'noguard', 'e276', 'e270', '0.496', '0.498', '0.500']):
            print(f"Cell {i} ({c.get('cell_type')}):")
            lines = [l for l in src.splitlines() if l.strip()]
            for l in lines[:10]:
                print("  ", l)
