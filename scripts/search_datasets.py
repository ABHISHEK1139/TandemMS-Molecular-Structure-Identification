import sys
from kaggle.api.kaggle_api_extended import KaggleApi
sys.stdout.reconfigure(encoding='utf-8')
api = KaggleApi()
api.authenticate()

print('Searching datasets by heliosli...')
try:
    ds = api.dataset_list(user='heliosli')
    for d in ds:
        print(f"{d.ref:<40} | {d.title}")
except Exception as e:
    print('Error:', e)

print('\nSearching datasets matching casmi26 sort by updated...')
try:
    ds = api.dataset_list(search='casmi26', sort_by='updated')
    for d in ds[:15]:
        sz = getattr(d, 'totalBytes', '?')
        print(f"{d.ref:<45} | Size: {sz} | {d.title}")
except Exception as e:
    print('Error:', e)

print('\nSearching datasets matching casmi sort by votes...')
try:
    ds = api.dataset_list(search='casmi', sort_by='votes')
    for d in ds[:15]:
        sz = getattr(d, 'totalBytes', '?')
        print(f"{d.ref:<45} | Size: {sz} | {d.title}")
except Exception as e:
    print('Error:', e)
