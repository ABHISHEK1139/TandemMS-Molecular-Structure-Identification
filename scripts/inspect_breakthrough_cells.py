import json
from pathlib import Path

def dump_cells(nb_rel, cell_indices, label):
    nb = json.load(open(Path('artifacts/ref_kernels') / nb_rel, encoding='utf-8'))
    print(f"\n================ {label} ================")
    for idx in cell_indices:
        if idx < len(nb['cells']):
            src = "".join(nb['cells'][idx].get('source', []))
            print(f"--- Cell {idx} ({nb['cells'][idx]['cell_type']}) ---")
            print(src[:2500])
            if len(src) > 2500:
                print("... [TRUNCATED] ...")

dump_cells('kozykappa_casmi-0509-vt-plus-npf-c1-125/casmi-0509-vt-plus-npf-c1-125.ipynb', [42, 43, 45, 46], 'KOZYKAPPA NPF & VT')
dump_cells('mathleteutd_casmi26-47-7m-virtual-nps-adduct-gated-rank-1/casmi26-47-7m-virtual-nps-adduct-gated-rank-1.ipynb', [34, 35, 36], 'MATHLETEUTD ADDUCT-GATED')
dump_cells('xinghe0124_casmi26-509-plus-ours/casmi26-509-plus-ours.ipynb', [50], 'XINGHE FORMULA')
dump_cells('adityaraj0612_casmi26-exp332-sovereign-0512-vt-apex/casmi26-exp332-sovereign-0512-vt-apex.ipynb', [0, 1, 50], 'ADITYARAJ 0512 APEX')
