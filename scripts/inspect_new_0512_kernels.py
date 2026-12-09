import json
from pathlib import Path

targets = [
    'adityaraj0612_casmi26-exp332-sovereign-0512-vt-apex',
    'ozertuu_0-509-casmi26-dual-neural-physical-isomer',
    'kozykappa_casmi-0509-vt-plus-npf-c1-125',
    'xinghe0124_casmi26-509-plus-ours',
    'mathleteutd_casmi26-47-7m-virtual-nps-adduct-gated-rank-1',
    'wangmingye0829_v111-ozr512'
]

for t in targets:
    p = Path('artifacts/ref_kernels') / t
    print(f"\n==================== {t} ====================")
    meta_f = p / 'kernel-metadata.json'
    if meta_f.exists():
        meta = json.load(open(meta_f, encoding='utf-8'))
        print("Title:", meta.get('title'))
        print("Datasets:", meta.get('dataset_sources'))
        print("Kernels:", meta.get('kernel_sources'))
    nbs = list(p.glob('*.ipynb'))
    if nbs:
        nb = json.load(open(nbs[0], encoding='utf-8'))
        cells = nb.get('cells', [])
        print(f"Cells: {len(cells)}")
        for i, c in enumerate(cells):
            src = "".join(c.get('source', []))
            lines = [l for l in src.splitlines() if l.strip()]
            first = lines[0][:85] if lines else "<empty>"
            if i >= len(cells) - 10 or any(kw in src.lower() for kw in ['vt_', 'npf', 'adduct', '0.512', '512', 'c1', 'gate', 'ozr', 'dual-neural', 'isomer', 'rank1']):
                print(f"  Cell {i:02d} ({c.get('cell_type'):4s}): {first}")
