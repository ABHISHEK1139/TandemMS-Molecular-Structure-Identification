import sys
sys.stdout.reconfigure(encoding='utf-8')
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

res = api.competition_list_topics('enveda-CASMI26-molecule-id-mass-spectra')
for t in getattr(res, 'topics', [])[:25]:
    title = getattr(t, 'title', '')
    tid = getattr(t, 'id', '')
    author = getattr(t, 'author', '')
    print(f"ID: {tid} | Title: {title} | Author: {author}")
