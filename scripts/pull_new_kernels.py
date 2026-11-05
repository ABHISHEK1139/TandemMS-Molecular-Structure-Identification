import os
import subprocess

os.makedirs('artifacts/ref_kernels/new_discoveries', exist_ok=True)
kernels = [
    'omerfarukmerey/casmi26-v7c-cc-by-chebi-engine-2-rank-2',
    'guhongbin/casmi26-v445-chebi-ccby',
    'seyitkaangunes/casmi26-e006-pubchem-promo-rel-150-lb-0-446',
    'rajrajak99/casmi26-apex-v470-sovereign-sota-synthesis',
    'kingdamon/casmi26-apex-sota-precision-ensemble-v5',
    'aryanawasthiteykik/casmi26-gpu-fingerprint-fragmentation-ranker',
    'prvsiyan/analog-propagation-casmi-2026-baseline'
]

for k in kernels:
    author = k.split('/')[0]
    dest = os.path.join('artifacts/ref_kernels/new_discoveries', author)
    os.makedirs(dest, exist_ok=True)
    cmd = f'kaggle kernels pull {k} -p "{dest}"'
    print(f'Pulling {k}...')
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print('STDOUT:', res.stdout.strip())
    if res.stderr.strip():
        print('STDERR:', res.stderr.strip())
