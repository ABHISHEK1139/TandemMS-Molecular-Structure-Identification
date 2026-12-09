import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb = json.load(open('artifacts/ref_kernels/rajrajak99_casmi26-apex-v2240-deep-extlib-v5-487/casmi26-apex-v2240-deep-extlib-v5-487.ipynb', encoding='utf-8'))
for idx, c in enumerate(nb['cells']):
    src = "".join(c['source']) if isinstance(c['source'], list) else str(c['source'])
    if 'calc_cosine' in src or 'extlib' in src or 'TAU' in src:
        print(f"Cell {idx} ({c['cell_type']}):")
        for line in src.splitlines():
            if any(k in line for k in ['TAU', 'K_PEAKS', 'K_GOLD', 'K_SILVER', 'LIB_TAU', 'hits', 'promot', 'def _apex_extlib_overlay']):
                print(f"   {line.strip()}")
