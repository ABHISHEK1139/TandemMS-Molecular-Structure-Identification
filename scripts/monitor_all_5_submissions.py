"""Monitor all 5 official CASMI 2026 submissions until scored."""
from __future__ import annotations

import datetime
import json
import os
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "artifacts" / "validation" / "v105_to_v110_results.json"

TARGET_SUBS = {
    "v105": {
        "ref": 58394695,
        "name": "Apex SOTA v105 Frontier Network 0.492 Base",
        "slug": "abhishek6545/casmi26-apex-sota-v105-frontier-network-0492"
    },
    "v106": {
        "ref": 58394753,
        "name": "Apex SOTA v106 Network Sovereign Match Shield",
        "slug": "abhishek6545/casmi26-apex-sota-v106-network-sovereign-shield"
    },
    "v107": {
        "ref": 58394806,
        "name": "Apex SOTA v107 Network + Rehearsal Logistic Reranker",
        "slug": "abhishek6545/casmi26-apex-sota-v107-network-learned-reranker"
    },
    "v108": {
        "ref": 58394907,
        "name": "Apex SOTA v108 Network Calibrated LAM 0.32",
        "slug": "abhishek6545/casmi26-apex-sota-v108-network-calibrated"
    },
    "v110": {
        "ref": 58398600,
        "name": "Apex SOTA v110 Triple Synergy (Network + Gate-0.78 + Mass Filter)",
        "slug": "abhishek6545/casmi26-apex-sota-v110-triple-synergy"
    }
}


def log(msg: str) -> None:
    t_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{t_str}] {msg}", flush=True)


def main():
    api = KaggleApi()
    api.authenticate()

    log("Starting comprehensive monitor for all 5 daily submissions...")
    results = dict(TARGET_SUBS)
    for v_id in results:
        results[v_id]["status"] = "PENDING"
        results[v_id]["score"] = None

    start_t = time.time()
    # Poll for up to 3 hours
    while time.time() - start_t < 10800:
        all_done = True
        try:
            subs = api.competition_submissions(COMPETITION)
            for v_id, meta in results.items():
                ref = meta["ref"]
                matched = [s for s in subs if str(getattr(s, "ref", None)) == str(ref)]
                if matched:
                    sub = matched[0]
                    meta["status"] = str(sub.status)
                    score = getattr(sub, "public_score", None)
                    if score is not None and str(score).strip() != "":
                        meta["score"] = float(score)
                        log(f"*** NEW SCORE POSTED: [{v_id}] {meta['name']} -> Ref {ref} | SCORE = {score} ***")
                    else:
                        all_done = False
                else:
                    all_done = False
        except Exception as e:
            log(f"Polling exception: {e}")
            all_done = False

        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        scored_count = sum(1 for m in results.values() if m.get("score") is not None)
        log(f"Status: {scored_count}/5 scored. Detailed: " + " | ".join(f"{k}: {v.get('score', v.get('status'))}" for k, v in results.items()))

        if all_done:
            log("ALL 5 SUBMISSIONS HAVE FINISHED SCORING!")
            break

        time.sleep(60)

    log("=" * 70)
    log("FINAL SCOREBOARD SUMMARY:")
    for v_id, m in results.items():
        log(f"  [{v_id}] Ref {m['ref']} | Score: {m.get('score')} | Name: {m['name']}")
    log("=" * 70)


if __name__ == "__main__":
    main()
