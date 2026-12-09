import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb = json.load(open('artifacts/ref_kernels/rajrajak99_casmi26-apex-v2240-deep-extlib-v5-487/casmi26-apex-v2240-deep-extlib-v5-487.ipynb', encoding='utf-8'))
for idx in [18, 19, 20]:
    c = nb['cells'][idx]
    src = "".join(c['source']) if isinstance(c['source'], list) else str(c['source'])
    if '_ADD' in src or 'MASS_PEN' in src:
        print(f"Cell {idx} has _ADD / MASS_PEN:")
        for line in src.splitlines():
            if '_ADD' in line or 'H2O' in line:
                print(f"   {line.strip()}")
