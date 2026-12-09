import json

nb = json.load(open('artifacts/ref_kernels/ishankarnick_casmi26-lb-0-509-47-7m-virtual-natural-products/casmi26-lb-0-509-47-7m-virtual-natural-products.ipynb', encoding='utf-8'))
print(f"Total cells: {len(nb['cells'])}")
for i, c in enumerate(nb['cells']):
    src = "".join(c.get('source', []))
    lines = [l for l in src.splitlines() if l.strip()]
    first = lines[0][:75] if lines else ""
    print(f"Cell {i:02d} ({c.get('cell_type')}): {first}")
