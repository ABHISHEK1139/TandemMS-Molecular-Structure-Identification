"""Continuous monitor for Ref 58461916."""
import datetime
import json
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
SUB_REF = 58461916
RECORD_FILE = Path(__file__).resolve().parent.parent / "artifacts" / "validation" / "v116_result.json"

def log(msg: str):
    t_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{t_str}] {msg}", flush=True)

def main():
    api = KaggleApi()
    api.authenticate()
    log(f"Starting continuous watcher for Ref {SUB_REF}...")

    t0 = time.time()
    max_wait = 36000  # 10 hours

    while time.time() - t0 < max_wait:
        try:
            subs = api.competition_submissions(COMPETITION)
            matched = [s for s in subs if str(s.ref) == str(SUB_REF)]
            if matched:
                sub = matched[0]
                status_str = str(sub.status)
                score = getattr(sub, "public_score", None)
                log(f"Ref {SUB_REF}: Status={status_str}, Score={score}")

                if RECORD_FILE.exists():
                    with open(RECORD_FILE, "r") as f:
                        rec = json.load(f)
                else:
                    rec = {}

                rec["submission_status"] = status_str
                if score is not None and str(score).strip() != "":
                    rec["public_score"] = float(score)
                    with open(RECORD_FILE, "w") as f:
                        json.dump(rec, f, indent=2)
                    log(f"🎉🎉🎉 OFFICIAL LEADERBOARD SCORE RECORDED: {score} 🎉🎉🎉")
                    break
                else:
                    with open(RECORD_FILE, "w") as f:
                        json.dump(rec, f, indent=2)

                if "COMPLETE" in status_str and (score is None or str(score).strip() == ""):
                    log("Submission is marked COMPLETE but score is empty. Checking again in 30s...")
                elif "ERROR" in status_str or "FAILED" in status_str:
                    log(f"Submission status failed: {status_str}")
                    break
        except Exception as e:
            log(f"Polling error: {e}")
        time.sleep(90)

if __name__ == "__main__":
    main()
