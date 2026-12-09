import json

for path in ['artifacts/ref_kernels/kchuang_casmi26-e276-smax045-noguard/casmi26-e276-smax045-noguard.ipynb',
             'artifacts/ref_kernels/goodpjw2008_enveda-casmi-stack-aprior-uniq-lb-0-498/enveda-casmi-stack-aprior-uniq-lb-0-498.ipynb']:
    nb = json.load(open(path, encoding='utf-8'))
    print(f"\nSearching in {path}:")
    for i, c in enumerate(nb['cells']):
        src = "".join(c.get('source', []))
        if 'aprior' in src.lower() or 'uniq' in src.lower():
            print(f"  Cell {i} ({c.get('cell_type')}): {src[:80].strip()}...")
