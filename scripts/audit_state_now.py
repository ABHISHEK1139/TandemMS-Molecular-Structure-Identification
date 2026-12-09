from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

print('=== RECENT SUBMISSIONS ===')
subs = api.competition_submissions('enveda-CASMI26-molecule-id-mass-spectra')
for s in subs[:12]:
    print(f'Ref: {s.ref} | Date: {s.date} | Status: {s.status} | Score: {s.public_score} | Desc: {s.description}')

print('\n=== LEADERBOARD TOP 15 ===')
lb = api.competition_leaderboard_view('enveda-CASMI26-molecule-id-mass-spectra', page_size=15)
for i, t in enumerate(lb[:15]):
    print(f'Rank {i+1}: {t.team_name} - Score: {t.score}')

print('\n=== KERNEL STATUS v131-v135 ===')
slugs = [
    ('v131', 'abhishek6545/casmi26-apex-sota-v131-aprior-uniq-smax045'),
    ('v132', 'abhishek6545/casmi26-apex-sota-v132-aprior-smax045-uniq'),
    ('v133', 'abhishek6545/casmi26-apex-sota-v133-aprior-uniq-smax050'),
    ('v134', 'abhishek6545/casmi26-apex-sota-v134-aprior-uniq-smax040'),
    ('v135', 'abhishek6545/casmi26-apex-sota-v135-zenith-500-apex')
]
for vid, slug in slugs:
    try:
        st = api.kernels_status(slug)
        status_val = getattr(st, 'status', None)
        fail_msg = getattr(st, 'failureMessage', None)
        print(f'{vid} ({slug}): {status_val} (fail: {fail_msg})')
    except Exception as e:
        print(f'{vid} error: {e}')

print('\n=== HOTTEST NEW NOTEBOOKS (dateRun) ===')
nbs = api.kernels_list(competition='enveda-CASMI26-molecule-id-mass-spectra', sort_by='dateRun', page_size=10)
for nb in nbs:
    print(f'{nb.ref} (votes: {nb.total_votes}) - {nb.title}')
