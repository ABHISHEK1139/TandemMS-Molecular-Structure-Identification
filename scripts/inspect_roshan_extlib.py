import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb = json.load(open('artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb', encoding='utf-8'))
for idx, c in enumerate(nb['cells']):
    src = "".join(c['source']) if isinstance(c['source'], list) else str(c['source'])
    if 'calc_cosine' in src:
        print(f"Cell {idx} ({c['cell_type']}):")
        for line in src.splitlines():
            if any(k in line for k in ['TAU', 'K_PEAKS', 'K_GOLD', 'K_SILVER', 'LIB_TAU', 'hits', 'promot']):
                print(f"   {line.strip()}")
