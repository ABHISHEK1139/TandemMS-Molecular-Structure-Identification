import sys
from kaggle.api.kaggle_api_extended import KaggleApi

sys.stdout.reconfigure(encoding='utf-8')
api = KaggleApi()
api.authenticate()
lb = api.competition_leaderboard_view('enveda-CASMI26-molecule-id-mass-spectra')
print('Row attrs:', [a for a in dir(lb[0]) if not a.startswith('_')])
for i, row in enumerate(lb[:25], 1):
    tname = getattr(row, 'teamName', getattr(row, 'team_name', ''))
    score = getattr(row, 'score', '')
    print(f'{i:2d}. {tname:<35s} {score}')
