import sys
from kaggle.api.kaggle_api_extended import KaggleApi
sys.stdout.reconfigure(encoding='utf-8')
api = KaggleApi()
api.authenticate()

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
print('=== TOP / HOTTEST NOTEBOOKS ===')
try:
    nbs = api.kernels_list(competition=COMP, sort_by='hotness', page_size=15)
    for nb in nbs:
        v = getattr(nb, 'totalVotes', '?')
        score = getattr(nb, 'bestPublicScore', 'none')
        print(f"{nb.ref:<50} | Score: {score} | Votes: {v} | {nb.title}")
except Exception as e:
    print('Error listing kernels:', e)

print('\n=== RECENTLY UPDATED NOTEBOOKS ===')
try:
    nbs = api.kernels_list(competition=COMP, sort_by='dateRun', page_size=15)
    for nb in nbs:
        v = getattr(nb, 'totalVotes', '?')
        score = getattr(nb, 'bestPublicScore', 'none')
        print(f"{nb.ref:<50} | Score: {score} | Votes: {v} | {nb.title}")
except Exception as e:
    print('Error listing kernels by dateRun:', e)

print('\n=== FORUM TOPICS ===')
try:
    # get forum id
    comp = api.competition_view(COMP)
    forum_id = getattr(comp, 'forumId', getattr(comp, 'forum_id', None))
    print(f"Competition Forum ID: {forum_id}")
    if forum_id:
        topics = api.forum_topics_list(forum_id=forum_id, sort_by='hot', page_size=15)
        for t in topics:
            title = getattr(t, 'title', '')
            votes = getattr(t, 'voteScore', getattr(t, 'score', ''))
            print(f"Topic {getattr(t, 'id', '')} | Votes: {votes} | {title}")
except Exception as e:
    print('Error listing topics:', e)
