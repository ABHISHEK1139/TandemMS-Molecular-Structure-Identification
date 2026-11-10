"""Monitors evaluation for today's 2 submissions (Ref 58193305 and 58193376).
Logs score progression and downloads the updated leaderboard once evaluation finishes.
"""
import datetime
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

comp = 'enveda-CASMI26-molecule-id-mass-spectra'
target_refs = [58193305, 58193376]
results = {}

print("=" * 80)
print(f"MONITORING EVALUATION FOR TODAY'S 2 SUBMISSIONS: {target_refs}")
print("=" * 80)

t0 = time.time()
while len(results) < len(target_refs):
    try:
        subs = api.competition_submissions(comp)
        for s in subs:
            if s.ref in target_refs and s.ref not in results:
                st = str(s.status)
                sc = s.public_score
                elapsed_m = round((time.time() - t0) / 60.0, 1)
                print(f"[{elapsed_m}m] Ref {s.ref} ({s.description[:40]}...): Status={st} | Score={sc}", flush=True)
                
                # Check if score has landed or status is complete/error
                if ('COMPLETE' in st and sc is not None and str(sc).strip() != '') or (sc is not None and str(sc).strip() != ''):
                    print(f"\n🎉 SCORE LANDED: Ref {s.ref} Scored {sc} (MRR@25)! 🎉\n")
                    results[s.ref] = {
                        "ref": s.ref,
                        "score": sc,
                        "status": st,
                        "desc": s.description,
                        "date": str(s.date)
                    }
                elif any(x in st for x in ('ERROR', 'FAILED')):
                    print(f"\n❌ Ref {s.ref} Evaluation Error: {s.error_description}\n")
                    results[s.ref] = {
                        "ref": s.ref,
                        "score": None,
                        "status": st,
                        "error": s.error_description,
                        "desc": s.description
                    }
    except Exception as e:
        print(f"Notice during polling: {e}")
        
    if len(results) < len(target_refs):
        time.sleep(45)

out_file = 'artifacts/validation/20261110_today_results.json'
os.makedirs(os.path.dirname(out_file), exist_ok=True)
with open(out_file, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 80)
print("FINAL SCORES CAPTURED FOR BOTH SUBMISSIONS:")
for ref, d in results.items():
    print(f"Ref {ref}: Score={d.get('score')} | {d.get('desc')}")
print("=" * 80)
