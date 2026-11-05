import sys
from kaggle.api.kaggle_api_extended import KaggleApi
sys.stdout.reconfigure(encoding='utf-8')
api = KaggleApi()
api.authenticate()

queries = ['0.48', '0.479', '0.482', '0.484', '0.478', 'parallax', 'energy']
for q in queries:
    print(f"=== Search: {q} ===")
    try:
        nbs = api.kernels_list(search=q)
        for nb in nbs[:8]:
            ref_low = nb.ref.lower()
            title_low = nb.title.lower()
            if any(k in ref_low or k in title_low for k in ['casmi', 'spectra', 'peak', 'enveda', 'molecule']):
                sc = getattr(nb, 'bestPublicScore', 'none')
                votes = getattr(nb, 'totalVotes', '?')
                print(f"{nb.ref:<45} | Score: {sc} | Votes: {votes} | {nb.title}")
    except Exception as e:
        print('Error:', e)
