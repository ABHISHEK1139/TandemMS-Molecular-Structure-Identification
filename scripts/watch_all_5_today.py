"""Monitor and record scores for all 5 submissions made on 2026-11-20 UTC."""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import time
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent.parent
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
RECORD_PATH = ROOT / "artifacts" / "validation" / "today_submissions_20261120.json"

FLEET = [
    {"id": "v118b", "ref": "58590016", "name": "Apex SOTA v118b: RR3 Graph-Transformer Isomer Reranker", "status": "PENDING", "score": None},
    {"id": "v122",  "ref": "58590927", "name": "Apex SOTA v122: 20 Train Anchors Spectral Network", "status": "PENDING", "score": None},
    {"id": "v123",  "ref": "58590952", "name": "Apex SOTA v123: FR 3-25 Learned Fragment Re-Ranker", "status": "PENDING", "score": None},
    {"id": "v124",  "ref": "58591117", "name": "Apex SOTA v124: UNIQ Test-Set Dispute Resolution Overlay", "status": "PENDING", "score": None},
    {"id": "v125",  "ref": "58591145", "name": "Apex SOTA v125: Grand SOTA Zenith (20 Anchors + FR 3-25 + UNIQ + Calibrated MEGx)", "status": "PENDING", "score": None},
]

def log(msg: str):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    print(f"[{now} UTC] {msg}", flush=True)

def save(data: dict):
    RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RECORD_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

def main():
    api = KaggleApi()
    api.authenticate()
    log("Monitoring all 5 submissions of 2026-11-20 UTC...")

    state = {
        "date": "2026-11-20",
        "competition": COMPETITION,
        "fleet": FLEET,
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat()
    }
    save(state)

    while True:
        try:
            subs = api.competition_submissions(COMPETITION)
            sub_map = {str(s.ref): s for s in subs[:20]}

            for item in FLEET:
                ref = item["ref"]
                if ref in sub_map:
                    s = sub_map[ref]
                    item["status"] = str(s.status)
                    if s.public_score is not None and str(s.public_score).strip():
                        old = item["score"]
                        item["score"] = float(s.public_score)
                        if old != item["score"]:
                            log(f"🔔 {item['id']} (Ref {ref}) SCORED: {item['score']}! ({item['name']})")

            state["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            save(state)

            all_done = all(item["score"] is not None or "COMPLETE" in str(item["status"]) or "FAILED" in str(item["status"]) for item in FLEET)
            if all_done:
                log("All 5 submissions have completed! Summary:")
                for item in FLEET:
                    log(f"  {item['id']} (Ref {item['ref']}): Status={item['status']}, Score={item['score']}")
                break

        except Exception as e:
            log(f"Poll error: {e}")

        time.sleep(60)

if __name__ == "__main__":
    main()
