import json
from pathlib import Path

def dump(nb_rel, cells, title):
    nb = json.load(open(Path('artifacts/ref_kernels') / nb_rel, encoding='utf-8'))
    print(f"\n================ {title} ================")
    for c in cells:
        if c < len(nb['cells']):
            print(f"--- Cell {c} ---")
            print("".join(nb['cells'][c].get('source', [])))

dump('kozykappa_casmi-0509-vt-plus-npf-c1-125/casmi-0509-vt-plus-npf-c1-125.ipynb', [43], 'KOZYKAPPA NPF (Cell 43)')
dump('adityaraj0612_casmi26-exp332-sovereign-0512-vt-apex/casmi26-exp332-sovereign-0512-vt-apex.ipynb', [23, 25, 37, 38], 'ADITYARAJ CELLS 23,25,37,38')
dump('mathleteutd_casmi26-47-7m-virtual-nps-adduct-gated-rank-1/casmi26-47-7m-virtual-nps-adduct-gated-rank-1.ipynb', [35], 'MATHLETEUTD CELL 35')
