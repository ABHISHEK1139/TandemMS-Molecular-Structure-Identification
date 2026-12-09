import json
from pathlib import Path

for name in [
    'alexchilton_casmi26-0-509-what-moved-the-board-71-arms',
    'ozertuu_0-509-casmi26-gold-baseline-analog-ranker',
    'goodpjw2008_enveda-casmi-virtual-np-e180x-1-1-lb-0-509'
]:
    p = Path('artifacts/ref_kernels') / name
    nb = json.load(open(list(p.glob('*.ipynb'))[0], encoding='utf-8'))
    print(f"\n==================== {name} ====================")
    meta = json.load(open(p / 'kernel-metadata.json', encoding='utf-8'))
    print("Title:", meta.get('title'))
    print("Datasets:", meta.get('dataset_sources'))
    for i, c in enumerate(nb['cells']):
        src = "".join(c.get('source', []))
        ctype = c.get('cell_type', '')
        if ctype == 'markdown' or i < 3 or 'VT_RULE' in src or 'APRIOR' in src:
            if any(w in src.lower() for w in ['0.5', 'arm', 'score', 'lb', 'conclusion', 'worked', 'vt_rule', 'what changed', 'summary', 'pipeline', 'table', 'adduct', 'e180x', 'aprior', '71']):
                print(f"--- Cell {i} ({ctype}) ---")
                print(src[:2500])
                if len(src) > 2500:
                    print("... [TRUNCATED] ...")
