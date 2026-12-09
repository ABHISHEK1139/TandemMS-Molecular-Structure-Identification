from kaggle.api.kaggle_api_extended import KaggleApi
from pathlib import Path

api = KaggleApi()
api.authenticate()

targets = [
    'kchuang/casmi26-e276-smax045-noguard',
    'kchuang/casmi26-e270b-smax3-rerank',
    'arsen123/casmi26-v4-trainret-public',
    'cheek2005/g496-receipt',
    'jnliang/casmi-e063-follow-0498'
]

for ref in targets:
    try:
        dest = Path('artifacts/ref_kernels') / ref.replace('/', '_')
        dest.mkdir(parents=True, exist_ok=True)
        api.kernels_pull(ref, str(dest))
        print(f'Pulled {ref} -> {dest}')
    except Exception as e:
        print(f'Error pulling {ref}: {e}')
