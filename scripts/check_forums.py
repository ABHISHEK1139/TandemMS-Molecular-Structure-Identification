import kaggle

api = kaggle.KaggleApi()
api.authenticate()
try:
    comp = api.competition_view('enveda-CASMI26-molecule-id-mass-spectra')
    print('Competition forum id:', comp.forum_id)
    topics = api.forum_topics_list(comp.forum_id)
    print(f'Total topics: {len(topics)}')
    for t in topics[:20]:
        print(f"[{t.id}] {t.title} (Score: {t.score}, Replies: {t.total_replies})")
except Exception as e:
    import traceback
    traceback.print_exc()
