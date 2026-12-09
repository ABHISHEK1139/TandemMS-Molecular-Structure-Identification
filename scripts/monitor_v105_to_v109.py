"""Autonomous Submissions Completer and Scorer for CASMI 2026: v105 to v109."""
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
RESULTS_FILE = ROOT / "artifacts" / "validation" / "v105_to_v109_results.json"


def log(msg: str) -> None:
    t_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{t_str}] {msg}", flush=True)


def submit_kernel(api: KaggleApi, slug: str, message: str, version: int = 1):
    log(f"Submitting {slug} (version {version}) to {COMPETITION}...")
    for attempt in range(5):
        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                competition=COMPETITION,
                kernel=slug,
                kernel_version=version,
                message=message,
            )
            log(f"Submission response: {res}")
            ref = getattr(res, "ref", None) or getattr(res, "_ref", None)
            if not ref and isinstance(res, dict):
                ref = res.get("ref")
            time.sleep(8)
            subs = api.competition_submissions(COMPETITION)
            for s in subs:
                if str(getattr(s, "ref", None)) == str(ref):
                    log(f">>> Official Submission Registered: Ref {s.ref} | Status {s.status} <<<")
                    return int(ref), str(s.status), str(getattr(s, "date", ""))
            return int(ref) if ref else None, "PENDING", ""
        except Exception as exc:
            log(f"Attempt {attempt+1} submission failed: {exc}")
            time.sleep(10)
    return None, "FAILED", ""


def main():
    api = KaggleApi()
    api.authenticate()

    # Load existing results
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Correct v108 slug
    records["v108"]["slug"] = "abhishek6545/casmi26-apex-sota-v108-network-calibrated"

    # Step 1: Submit v108 if not already submitted
    if not records["v108"].get("submission_ref"):
        log("Checking v108 kernel status...")
        st108 = api.kernels_status("abhishek6545/casmi26-apex-sota-v108-network-calibrated")
        raw108 = str(getattr(st108, "_status", None) or getattr(st108, "status", None)).upper()
        log(f"v108 kernel status: {raw108}")
        if "COMPLETE" in raw108:
            records["v108"]["kernel_status"] = "COMPLETE"
            ref, status, date = submit_kernel(
                api,
                "abhishek6545/casmi26-apex-sota-v108-network-calibrated",
                records["v108"]["message"],
                version=1,
            )
            records["v108"]["submission_ref"] = ref
            records["v108"]["submission_status"] = status
            records["v108"]["submission_date"] = date
            with open(RESULTS_FILE, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)

    # Step 2: Poll v109 until complete, then submit
    if not records["v109"].get("submission_ref"):
        log("Monitoring v109 kernel...")
        for _ in range(120): # up to 60 minutes
            try:
                st109 = api.kernels_status("abhishek6545/casmi26-apex-sota-v109-network-reranker-v22")
                raw109 = str(getattr(st109, "_status", None) or getattr(st109, "status", None)).upper()
                records["v109"]["kernel_status"] = raw109
                log(f"v109 status: {raw109}")
                if "COMPLETE" in raw109:
                    ref, status, date = submit_kernel(
                        api,
                        "abhishek6545/casmi26-apex-sota-v109-network-reranker-v22",
                        records["v109"]["message"],
                        version=1,
                    )
                    records["v109"]["submission_ref"] = ref
                    records["v109"]["submission_status"] = status
                    records["v109"]["submission_date"] = date
                    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
                        json.dump(records, f, indent=2)
                    break
                elif "ERROR" in raw109 or "FAILED" in raw109:
                    log(f"v109 failed: {st109}")
                    break
            except Exception as e:
                log(f"Error checking v109: {e}")
            time.sleep(25)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    # Step 3: Monitor all submissions for public score
    log("=" * 70)
    log("All submissions dispatched. Monitoring public scores...")
    log("=" * 70)

    score_start = time.time()
    while time.time() - score_start < 5400:
        all_scored = True
        try:
            subs = api.competition_submissions(COMPETITION)
            for v_id, rec in records.items():
                ref = rec.get("submission_ref")
                if not ref:
                    continue
                matched = [s for s in subs if str(s.ref) == str(ref)]
                if matched:
                    sub = matched[0]
                    rec["submission_status"] = str(sub.status)
                    score = getattr(sub, "public_score", None)
                    if score is not None and str(score).strip() != "":
                        rec["public_score"] = float(score)
                        log(f"*** SCORED: {v_id} ({rec['slug']}) Ref {ref} -> SCORE = {score} ***")
                    else:
                        all_scored = False
        except Exception as e:
            log(f"Score check error: {e}")
            all_scored = False

        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        valid_subs = [r for r in records.values() if r.get("submission_ref")]
        scored_subs = [r for r in records.values() if r.get("public_score") is not None]
        log(f"Scoring Progress: {len(scored_subs)}/{len(valid_subs)} scored.")

        if all_scored and len(valid_subs) == 5:
            log("ALL 5 SUBMISSIONS HAVE SCORED ON LEADERBOARD!")
            break

        time.sleep(60)

    log("=" * 70)
    log("DEPLOYMENT COMPLETE. SUMMARY:")
    for v_id, rec in records.items():
        log(f"  [{v_id}] {rec['slug']} | Ref: {rec.get('submission_ref')} | Status: {rec.get('submission_status')} | Score: {rec.get('public_score')}")
    log("=" * 70)


if __name__ == "__main__":
    main()
