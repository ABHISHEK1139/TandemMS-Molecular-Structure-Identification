import sys
import os

sys.stdout.reconfigure(encoding='utf-8')
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

print("--- KERNEL STATUS ---")
kernels = [
    'abhishek6545/casmi26-apex-sota-v56-np-calibrated-rank-fusion',
    'abhishek6545/casmi26-apex-sota-v57-np-vendor-suppression',
    'abhishek6545/casmi26-apex-sota-v58-formula-pre-gating',
    'abhishek6545/casmi26-apex-sota-v59-gated-analog',
    'abhishek6545/casmi26-apex-sota-v60-neutral-loss-alignment'
]
for k in kernels:
    try:
        st = api.kernels_status(k)
        status_val = getattr(st, 'status', None)
        msg = getattr(st, 'failureMessage', None)
        print(f"{k}: status={status_val}, failureMessage={msg}")
    except Exception as e:
        print(f"{k}: error {e}")

print("\n--- RECENT SUBMISSIONS STATUS ---")
subs = api.competition_submissions('enveda-CASMI26-molecule-id-mass-spectra')
for s in subs[:8]:
    score = getattr(s, 'publicScore', None)
    if score is None:
        score = getattr(s, 'public_score', None)
    print(f"Ref: {s.ref} | Date: {s.date} | Status: {s.status} | PublicScore: {score} | Description: {s.description[:75]}...")
