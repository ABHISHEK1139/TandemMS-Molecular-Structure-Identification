import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/alexchilton_casmi26-lb-0-484-peaks-to-structures-extlib/casmi26-lb-0-484-peaks-to-structures-extlib.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

print(''.join(nb['cells'][0]['source']))
