import sys
from kaggle.api.kaggle_api_extended import KaggleApi
sys.stdout.reconfigure(encoding='utf-8')
api = KaggleApi()
api.authenticate()

print('Checking rajrajak99 notebooks:')
try:
    nbs = api.kernels_list(user='rajrajak99')
    for nb in nbs:
        sc = getattr(nb, 'bestPublicScore', 'none')
        v = getattr(nb, 'totalVotes', '?')
        print(f"{nb.ref:<55} | Score: {sc} | Votes: {v}")
except Exception as e:
    print('Error:', e)
