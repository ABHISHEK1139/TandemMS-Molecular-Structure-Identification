import sys
sys.stdout.reconfigure(encoding='utf-8')
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

comp = 'enveda-CASMI26-molecule-id-mass-spectra'
print("=== LEADERBOARD TOP 30 ===")
lb = api.competition_leaderboard_view(comp)
for i, row in enumerate(lb[:30]):
    print(f"{i+1:2d}. {row.team_name[:35]:35s} | Score: {row.score}")

print("\n=== TOP PUBLIC NOTEBOOKS BY VOTES ===")
nbs = api.kernels_list(competition=comp, sort_by='voteCount', page_size=12)
for nb in nbs:
    print(f"{nb.ref:50s} | Votes: {nb.total_votes} | Title: {nb.title}")

print("\n=== RECENT PUBLIC NOTEBOOKS ===")
nbs_recent = api.kernels_list(competition=comp, sort_by='dateRun', page_size=12)
for nb in nbs_recent:
    print(f"{nb.ref:50s} | Votes: {nb.total_votes} | Title: {nb.title}")
