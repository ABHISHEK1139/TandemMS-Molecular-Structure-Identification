"""Real-time Leaderboard Poller for today's 5 submissions."""
import os, sys, time, datetime, json
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
REFS = [58315304, 58315398, 58315530, 58317340, 58317370]

def log(m):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

def main():
    api = KaggleApi()
    api.authenticate()
    log("Polling started for all 5 submissions...")
    
    scored = set()
    for iteration in range(120): # up to 2 hours
        try:
            subs = api.competition_submissions(COMPETITION)
            for s in subs:
                if s.ref in REFS:
                    st = str(s.status)
                    score = getattr(s, 'public_score', None)
                    if score is not None and str(score).strip() != '' and s.ref not in scored:
                        scored.add(s.ref)
                        log(f"*** NEW SCORE POSTED: Ref {s.ref} -> SCORE = {score} ({s.description[:60]}) ***")
            if len(scored) == len(REFS):
                log("ALL 5 SUBMISSIONS HAVE SCORED!")
                break
        except Exception as e:
            log(f"Polling error: {e}")
        time.sleep(45)

if __name__ == '__main__':
    main()
