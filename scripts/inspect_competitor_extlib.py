import json, sys, glob
sys.stdout.reconfigure(encoding='utf-8')

for path in [
    'artifacts/ref_kernels/alexchilton_casmi26-lb-0-484-peaks-to-structures-extlib/casmi26-lb-0-484-peaks-to-structures-extlib.ipynb',
    'artifacts/ref_kernels/guhongbin_casmi26-v589-alex0484-extlib/casmi26-v589-alex0484-extlib.ipynb',
    'artifacts/ref_kernels/rajrajak99_casmi26-apex-v2240-deep-extlib-0-487/casmi26-apex-v2240-deep-extlib-0-487.ipynb'
]:
    try:
        nb = json.load(open(path, encoding='utf-8'))
        print(f"=== {path} ===")
        for idx, c in enumerate(nb['cells']):
            src = "".join(c['source']) if isinstance(c['source'], list) else str(c['source'])
            if 'calc_cosine' in src or 'extlib' in src or 'TAU' in src:
                print(f"Cell {idx} has match:")
                for line in src.splitlines():
                    if any(k in line for k in ['TAU', 'K_PEAKS', 'K_GOLD', 'K_SILVER', 'LIB_TAU', 'hits', 'promot']):
                        print(f"   {line.strip()}")
    except Exception as e:
        print(f"Error {path}: {e}")
