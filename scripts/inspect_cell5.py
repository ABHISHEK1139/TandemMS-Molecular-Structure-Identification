import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

c5_src = ''.join(nb['cells'][5]['source'])
for line in c5_src.split('\n'):
    if 'RUN_PIPELINE' in line or 'IS_RERUN' in line or 'MODE' in line or 'COMMIT_MODE' in line:
        print(line)
