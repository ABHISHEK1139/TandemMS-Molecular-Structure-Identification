import json
from pathlib import Path

for name in ['cheek2005_g496-receipt', 'jnliang_casmi-e063-follow-0498']:
    p = Path('artifacts/ref_kernels') / name
    ipynbs = list(p.glob('*.ipynb'))
    if not ipynbs: continue
    nb = json.load(open(ipynbs[0], encoding='utf-8'))
    print(f"\n=================== {name} ===================")
    for i, c in enumerate(nb.get('cells', [])):
        if c.get('cell_type') == 'markdown':
            text = "".join(c.get('source', []))
            lines = [l for l in text.splitlines() if l.strip()]
            if lines:
                print(f"MD Cell {i}:", lines[0][:80])
        elif c.get('cell_type') == 'code':
            src = "".join(c.get('source', []))
            lines = [l for l in src.splitlines() if l.strip()]
            if lines and any(k in lines[0].lower() for k in ['e063', 'g496', 'receipt', 'smax', 'tau', 'ours']):
                print(f"Code Cell {i}:", lines[0][:80])
