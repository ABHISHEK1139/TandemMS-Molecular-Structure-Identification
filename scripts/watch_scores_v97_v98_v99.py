import datetime
import json
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
ROOT = Path(__file__).resolve().parent.parent

TARGET_REFS = {
    58281049: {"version": "v97", "name": "Apex SOTA v97 Dual-Gated Frag25", "score": None, "status": "PENDING"},
    58281184: {"version": "v98", "name": "Apex SOTA v98 Pure R2-25 Frag25", "score": None, "status": "PENDING"},
    58281186: {"version": "v99", "name": "Apex SOTA v99 Max-Gain Frag25 Apex", "score": None, "status": "PENDING"},
}

api = KaggleApi()
api.authenticate()

print("Watching Kaggle scoring for refs: 58281049, 58281184, 58281186...", flush=True)

start = time.time()
while time.time() - start < 5400:  # 90 minutes
    try:
        subs = api.competition_submissions(COMPETITION)
        all_scored = True
        for s in subs:
            if s.ref in TARGET_REFS:
                rec = TARGET_REFS[s.ref]
                rec["status"] = str(s.status)
                if s.public_score is not None:
                    try:
                        sc = float(s.public_score)
                        rec["score"] = sc
                        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {rec['version'].upper()} (Ref {s.ref}) SCORED: LB {sc:.4f}!", flush=True)
                    except (ValueError, TypeError):
                        pass
                if rec["score"] is None:
                    all_scored = False

        out_path = ROOT / "artifacts" / "validation" / "daily_trio_v97_v98_v99_final_scores.json"
        out_path.write_text(json.dumps(TARGET_REFS, indent=2), encoding="utf-8")

        if all_scored:
            print("All 3 submissions have been scored!", flush=True)
            break
    except Exception as e:
        print(f"Error querying submissions: {e}", flush=True)

    time.sleep(30)
