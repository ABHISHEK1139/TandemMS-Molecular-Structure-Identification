import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

c12_src = ''.join(nb['cells'][12]['source'])
for line in c12_src.split('\n'):
    if 'def run_public_pipeline' in line or 'COMMIT_MODE' in line or 'IS_RERUN' in line or 'smoke' in line:
        print(line)
