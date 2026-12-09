import json
import time
from kaggle.api.kaggle_api_extended import KaggleApi
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATUS_FILE = ROOT / "artifacts" / "validation" / "daily_submissions_status.json"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

TARGET_REFS = [58536938, 58536967, 58537164, 58537439, 58537524]

api = KaggleApi()
api.authenticate()

print("Monitoring 5 daily submissions...")
start_time = time.time()

while time.time() - start_time < 28800:  # 8 hours
    subs = api.competition_submissions(COMPETITION)
    status_dict = {}
    all_scored = True

    for ref in TARGET_REFS:
        matched = [s for s in subs if str(s.ref) == str(ref)]
        if matched:
            s = matched[0]
            score = float(s.public_score) if s.public_score is not None and str(s.public_score).strip() != "" else None
            status_dict[str(ref)] = {
                "ref": ref,
                "status": str(s.status),
                "score": score,
                "description": s.description,
                "date": str(s.date)
            }
            if score is None:
                all_scored = False
        else:
            status_dict[str(ref)] = {"ref": ref, "status": "NOT_FOUND", "score": None}
            all_scored = False

    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(status_dict, f, indent=2)

    scored_count = len([v for v in status_dict.values() if v.get("score") is not None])
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Scored: {scored_count}/5 | Submissions: {list(status_dict.keys())}", flush=True)

    if all_scored:
        print("All 5 submissions have posted public scores!")
        break

    time.sleep(60)
