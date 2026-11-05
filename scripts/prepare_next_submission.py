import kaggle
import sys
import os

sys.stdout.reconfigure(encoding='utf-8')
api = kaggle.KaggleApi()
api.authenticate()

print("Submissions in last 24h:")
subs = api.competition_submissions('enveda-CASMI26-molecule-id-mass-spectra')
for s in subs[:5]:
    print(f"Ref: {s.ref} | Date: {s.date} | Status: {s.status} | Score: {s.public_score} | Desc: {s.description[:60]}")
