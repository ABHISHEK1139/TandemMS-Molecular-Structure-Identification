import sys
import kaggle

sys.stdout.reconfigure(encoding='utf-8')

api = kaggle.KaggleApi()
api.authenticate()

try:
    topics = api.competition_list_topics('enveda-CASMI26-molecule-id-mass-spectra')
    print(f'Total topics fetched: {len(topics)}')
    for t in topics[:20]:
        title = getattr(t, 'title', '')
        score = getattr(t, 'score', getattr(t, 'total_votes', 0))
        num_replies = getattr(t, 'num_replies', getattr(t, 'total_messages', 0))
        print(f'[{score} votes, {num_replies} msgs] {title}')
except Exception as e:
    print('Error fetching forum topics:', e)
