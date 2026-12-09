import json
from pathlib import Path

for name in ['kchuang_casmi26-e276-smax045-noguard', 'kchuang_casmi26-e270b-smax3-rerank']:
    p = Path('artifacts/ref_kernels') / name
    ipynbs = list(p.glob('*.ipynb'))
    if not ipynbs: continue
    nb = json.load(open(ipynbs[0], encoding='utf-8'))
    print(f"\n=================== {name} ===================")
    for i, c in enumerate(nb.get('cells', [])):
        src = "".join(c.get('source', []))
        if 'smax' in src.lower():
            print(f"Cell {i} ({c.get('cell_type')}):")
            for l in src.splitlines():
                if 'smax' in l.lower() or 'def ' in l or 'return ' in l:
                    print("  ", l)
