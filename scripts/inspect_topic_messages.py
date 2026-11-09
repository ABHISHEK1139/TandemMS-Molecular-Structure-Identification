import sys
sys.stdout.reconfigure(encoding='utf-8')
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

for tid in [756741, 755965]:
    try:
        res = api.competition_list_topic_messages('enveda-CASMI26-molecule-id-mass-spectra', tid)
        print(f"\n{'='*70}\nTOPIC {tid}:")
        for m in getattr(res, 'messages', [])[:3]:
            content = getattr(m, 'content', '')
            author = getattr(m, 'author', '')
            print(f"--- Message by {author} ---")
            print(content[:1500])
    except Exception as e:
        print(f"Error on topic {tid}: {e}")
