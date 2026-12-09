import json
from pathlib import Path

p = Path('artifacts/ref_kernels/kozykappa_casmi26-lb-0-505')
ipynbs = list(p.glob('*.ipynb'))
if ipynbs:
    nb = json.load(open(ipynbs[0], encoding='utf-8'))
    print(f"\n=================== {ipynbs[0].name} ===================")
    for i, c in enumerate(nb.get('cells', [])):
        text = "".join(c.get('source', []))
        if any(w in text.lower() for w in ['npx', 'e180x', '0.505', 'kozykappa', 'what changed', 'credits']):
            print(f"Cell {i} ({c.get('cell_type')}):")
            lines = [l for l in text.splitlines() if l.strip()]
            for l in lines[:10]:
                print("  ", l)
