"""Dedicated Monitor & Submitter for v103 & v104, plus real-time scoring monitor for all 5."""
import os, sys, time, datetime, json
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'

TARGETS = [
    {
        'id': 'v103',
        'slug': 'abhishek6545/casmi26-apex-sota-v103-extlib-reranker-v22',
        'message': 'Apex SOTA v103: Grand ExtLib + Pure-PyTorch Reranker v2.2 (Ranks 2-25 lam=0.25, Rank 1 100% Frozen Immutable)',
        'submitted': False,
        'ref': None
    },
    {
        'id': 'v104',
        'slug': 'abhishek6545/casmi26-apex-sota-v104-extlib-timstof-centered',
        'message': 'Apex SOTA v104: Grand ExtLib Balanced (TAU=0.825, K=4, -1.4 ppm timsTOF Precursor Centering, Tautomer Dedup)',
        'submitted': False,
        'ref': None
    }
]

def log(m):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

def main():
    api = KaggleApi()
    api.authenticate()
    
    log("Started monitoring v103 & v104 GPU runs and all 5 competition submissions...")
    
    # 1. Monitor v103 & v104 kernel execution
    while any(not t['submitted'] for t in TARGETS):
        for t in TARGETS:
            if t['submitted']:
                continue
            try:
                st = api.kernels_status(t['slug'])
                raw = str(getattr(st, '_status', None) or getattr(st, 'status', None)).upper()
                log(f"Kernel {t['id']} status: {raw}")
                if 'COMPLETE' in raw:
                    log(f"Kernel {t['id']} completed! Submitting to {COMPETITION}...")
                    api.competition_submit_code(
                        file_name='submission.csv',
                        competition=COMPETITION,
                        kernel=t['slug'],
                        kernel_version=1,
                        message=t['message']
                    )
                    time.sleep(10)
                    subs = api.competition_submissions(COMPETITION)
                    matched = [s for s in subs if s.description == t['message']]
                    if matched:
                        t['ref'] = matched[0].ref
                        t['submitted'] = True
                        log(f">>> Official Submission Registered for {t['id']}: Ref {t['ref']} <<<")
                    else:
                        t['submitted'] = True
                        log(f">>> Submission dispatched for {t['id']} <<<")
            except Exception as e:
                log(f"Status check error for {t['id']}: {e}")
        time.sleep(45)

    log("Both v103 and v104 submitted! All 5 submissions are now in scoring queue.")

if __name__ == '__main__':
    main()
