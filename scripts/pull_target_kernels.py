import os, sys
sys.stdout.reconfigure(encoding='utf-8')
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

target_kernels = [
    'ozertuu/0-485-sota-casmi26-from-peaks-to-structures',
    'zz3t3rn41/casmi26-peaks-to-structures-v2',
    'rajrajak99/casmi26-apex-v2240-deep-extlib-v5-487',
    'mohitnehete2005/casmi26-apex-500-sota-dual-neural-dual-mode',
]

dest_root = 'artifacts/ref_kernels'
os.makedirs(dest_root, exist_ok=True)

for slug in target_kernels:
    k_dir = os.path.join(dest_root, slug.replace('/', '_'))
    os.makedirs(k_dir, exist_ok=True)
    print(f"Pulling {slug} into {k_dir}...")
    try:
        api.kernels_pull(slug, path=k_dir)
        print(f"Successfully pulled {slug}")
    except Exception as e:
        print(f"Failed to pull {slug}: {e}")
