import json

nb = json.load(open('artifacts/ref_kernels/kozykappa_casmi26-lb-0-505/casmi26-lb-0-505.ipynb', encoding='utf-8'))
for i in [21, 22, 23]:
    cell = nb['cells'][i]
    src = "".join(cell.get('source', []))
    with open(f'scripts/kozy_cell_{i}.py', 'w', encoding='utf-8') as f:
        f.write(src)
    print(f"Extracted cell {i} ({cell.get('cell_type')}): {len(src)} chars, {len(src.splitlines())} lines")
