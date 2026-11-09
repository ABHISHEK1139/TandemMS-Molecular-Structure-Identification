import sys
sys.stdout.reconfigure(encoding='utf-8')
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

top_users = ['shehab', 'democat', 'savko', 'takumu', 'zeng', 'takano', 'guhongbin', 'hongbin', 'borysenko', 'biernat', 'mass']
for u in top_users:
    try:
        ks = api.kernels_list(search=u, competition='enveda-CASMI26-molecule-id-mass-spectra')
        if ks:
            print(f'=== KERNELS MATCHING "{u}" ===')
            for k in ks[:5]:
                tv = getattr(k, 'total_votes', '?')
                print(f'{k.ref}: {k.title} (votes: {tv})')
    except Exception as e:
        print(f"Error on {u}: {e}")
