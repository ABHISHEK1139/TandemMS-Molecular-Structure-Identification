import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/alexchilton_casmi26-lb-0-484-peaks-to-structures-extlib/casmi26-lb-0-484-peaks-to-structures-extlib.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

for idx, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    if 'TAU =' in src or '_apex_extlib_overlay' in src:
        print(f"Cell {idx} has TAU:")
        for line in src.split('\n'):
            if any(k in line for k in ['TAU', 'K_PEAKS', 'LIB_TAU', 'def _apex']):
                print(line)
