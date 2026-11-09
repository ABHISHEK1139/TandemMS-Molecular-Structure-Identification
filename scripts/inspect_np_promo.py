import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

c20_src = ''.join(nb['cells'][20]['source'])
for line in c20_src.split('\n'):
    if 'NP_PROMO' in line or 'np_map' in line or 'pop_map' in line or 'MASS_PEN' in line:
        print(line)
