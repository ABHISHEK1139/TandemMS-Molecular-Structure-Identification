import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

for name, p in [
    ('alexchilton_0484', 'artifacts/ref_kernels/alexchilton_casmi26-lb-0-484-peaks-to-structures-extlib/casmi26-lb-0-484-peaks-to-structures-extlib.ipynb'),
    ('guhongbin_0487', 'artifacts/ref_kernels/guhongbin_casmi26-v589-alex0484-extlib/casmi26-v589-alex0484-extlib.ipynb')
]:
    with open(p, encoding='utf-8') as f:
        nb = json.load(f)
    print('='*70)
    print(name, f"({len(nb['cells'])} cells)")
    print("MD Cell 0:")
    print(''.join(nb['cells'][0]['source'])[:500])
    # Find config cell
    for idx, c in enumerate(nb['cells'][:6]):
        src = ''.join(c['source'])
        if 'VARIANT =' in src:
            print(f"Config Cell {idx}:")
            print(src[:1000])
