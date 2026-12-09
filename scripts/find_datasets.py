import json
import re

for name, path in [('kozy', 'artifacts/ref_kernels/kozykappa_casmi26-lb-0-505/casmi26-lb-0-505.ipynb'),
                   ('ishan', 'artifacts/ref_kernels/ishankarnick_casmi26-lb-0-509-47-7m-virtual-natural-products/casmi26-lb-0-509-47-7m-virtual-natural-products.ipynb')]:
    nb = json.load(open(path, encoding='utf-8'))
    print(f"\n=== Datasets in {name} ===")
    text = "".join("".join(c.get('source', [])) for c in nb.get('cells', []))
    matches = set(re.findall(r'[\'\"/](?:kaggle/input|datasets)/([a-zA-Z0-9_\-]+/[a-zA-Z0-9_\-]+)', text))
    for m in sorted(matches):
        print(" ", m)
    
    # Also look for any parquet filenames
    pqs = set(re.findall(r'([a-zA-Z0-9_\-]+\.parquet)', text))
    print(" Parquet files:", sorted(pqs))
