import sys
import kaggle

sys.stdout.reconfigure(encoding='utf-8')

api = kaggle.KaggleApi()
api.authenticate()

nbs = api.kernels_list(competition='enveda-CASMI26-molecule-id-mass-spectra', sort_by='dateRun', page_size=20)
print('Latest kernels run on CASMI26:')
for nb in nbs:
    votes = getattr(nb, 'total_votes', getattr(nb, 'totalVotes', 0))
    runtime = getattr(nb, 'last_run_time', getattr(nb, 'lastRunTime', ''))
    title = getattr(nb, 'title', '')
    ref = getattr(nb, 'ref', '')
    print(f'{ref} | votes: {votes} | date: {runtime} | title: {title}')
