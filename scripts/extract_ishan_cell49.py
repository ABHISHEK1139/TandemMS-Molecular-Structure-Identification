import json

nb = json.load(open('artifacts/ref_kernels/ishankarnick_casmi26-lb-0-509-47-7m-virtual-natural-products/casmi26-lb-0-509-47-7m-virtual-natural-products.ipynb', encoding='utf-8'))
cell49 = "".join(nb['cells'][49]['source'])

with open('scripts/extracted_ishan_cell49.py', 'w', encoding='utf-8') as f:
    f.write(cell49)

print(f"Cell 49 extracted ({len(cell49)} chars, {len(cell49.splitlines())} lines).")
