from kaggle.api.kaggle_api_extended import KaggleApi
from pathlib import Path

api = KaggleApi()
api.authenticate()

targets = [
    'voidhydra/casmi26-v31-v2450',
    'voidhydra/casmi26-v31-v2430',
    'junlaii/casmi26-v30-void2450',
    'xinghe0124/casmi26-npf53-k4',
    'jiyuhao1213/casmi26-v157'
]

for ref in targets:
    try:
        dest = Path('artifacts/ref_kernels') / ref.replace('/', '_')
        dest.mkdir(parents=True, exist_ok=True)
        api.kernels_pull(ref, str(dest))
        print(f'Pulled {ref} -> {dest}')
    except Exception as e:
        print(f'Error pulling {ref}: {e}')

# Also search for public kernels with high score or votes in recent 5 days
nbs = api.kernels_list(competition='enveda-CASMI26-molecule-id-mass-spectra', sort_by='voteCount', page_size=15)
print('\n=== TOP VOTED NOTEBOOKS ===')
for nb in nbs:
    print(f'{nb.ref} (votes: {nb.total_votes}) - {nb.title}')
