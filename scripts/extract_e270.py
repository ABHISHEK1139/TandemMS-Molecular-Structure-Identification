import json

nb = json.load(open('artifacts/ref_kernels/kchuang_casmi26-e276-smax045-noguard/casmi26-e276-smax045-noguard.ipynb', encoding='utf-8'))
cell39 = "".join(nb['cells'][39]['source'])

with open('scripts/extracted_e270_cell.py', 'w', encoding='utf-8') as f:
    f.write(cell39)

print(f"Cell 39 extracted ({len(cell39)} chars, {len(cell39.splitlines())} lines).")
