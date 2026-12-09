import json
nb = json.load(open('artifacts/ref_kernels/kchuang_casmi26-e276-smax045-noguard/casmi26-e276-smax045-noguard.ipynb', encoding='utf-8'))
for i in range(34, len(nb['cells'])):
    c = nb['cells'][i]
    src = c.get('source', [])
    text = "".join(src)[:100].replace("\n", " -- ")
    print(f"Cell {i} ({c.get('cell_type')}): {text}")
