"""Deployment and Submission Monitor for CASMI 2026 Apex SOTA v93 & v94."""
import datetime
import json
import os
import sys
import time

from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

VARIATIONS = [
    {
        "id": "v93",
        "name": "Apex SOTA v93 ExtLib Rescue",
        "slug": "abhishek6545/casmi26-apex-sota-v93-extlib-rescue",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v93_kernel",
        "message": "Apex SOTA v93: High-Precision ExtLib Rank-1 Rescue (TAU 0.78, K 10, LIB_TAU 0.825, Clean 7 Adducts, Tautomer Dedup)",
        "json_path": "artifacts/validation/v93_submission.json",
    },
    {
        "id": "v94",
        "name": "Apex SOTA v94 Frontier Apex",
        "slug": "abhishek6545/casmi26-apex-sota-v94-frontier-apex",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v94_kernel",
        "message": "Apex SOTA v94: Grand Sovereign Frontier Apex (-1.5 ppm timsTOF Centering, Multi-CE Boost, TAU 0.78, K 10, Tautomer Dedup)",
        "json_path": "artifacts/validation/v94_submission.json",
    },
]

def log(msg):
    t_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{t_str}] {msg}", flush=True)

def submit_kernel_to_competition(api, kernel_slug, message, version=1):
    log(f"Dispatching competition submission: {kernel_slug} (version {version}) -> {COMPETITION}")
    for attempt in range(5):
        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                competition=COMPETITION,
                kernel=kernel_slug,
                kernel_version=version,
                message=message,
            )
            log(f"competition_submit_code response: {res}")
            break
        except Exception as e:
            log(f"competition_submit_code attempt {attempt+1} error: {e}")
            time.sleep(10)

    time.sleep(8)
    subs = api.competition_submissions(COMPETITION)
    matched = [s for s in subs if s.description == message]
    if matched:
        sub = matched[0]
        ref = sub.ref
        status = str(sub.status)
        date = str(sub.date)
        log(f">>> Official Submission Registered: Ref {ref} | Status {status} | Date {date} <<<")
        return ref, status, date
    return None, "FAILED_MATCH", None

def main():
    api = KaggleApi()
    api.authenticate()
    os.makedirs("artifacts/validation", exist_ok=True)

    records = {}
    for var in VARIATIONS:
        v_id = var["id"]
        records[v_id] = {
            "id": v_id,
            "kernel_slug": var["slug"],
            "kernel_completed": False,
            "submission_ref": None,
            "submission_status": None,
            "public_score": None,
        }

    log("Monitoring v93 & v94 kernel execution on Kaggle GPU...")
    start_time = time.time()
    while time.time() - start_time < 900:  # 15 minutes timeout
        all_done = True
        for var in VARIATIONS:
            v_id = var["id"]
            rec = records[v_id]
            slug = var["slug"]

            if not rec["kernel_completed"]:
                st_obj = api.kernels_status(slug)
                st = str(getattr(st_obj, "status", getattr(st_obj, "_status", ""))).upper()
                fail_msg = getattr(st_obj, "failure_message", "")
                log(f"Kernel {v_id.upper()} status: {st}")

                if "COMPLETE" in st:
                    log(f">>> Kernel {v_id.upper()} is COMPLETE! Submitting to competition... <<<")
                    rec["kernel_completed"] = True
                    rec["kernel_completed_timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    ref, sub_st, sub_date = submit_kernel_to_competition(api, slug, var["message"], version=1)
                    rec["submission_ref"] = ref
                    rec["submission_status"] = sub_st
                    rec["submission_date"] = sub_date
                    with open(var["json_path"], "w", encoding="utf-8") as f:
                        json.dump(rec, f, indent=2)
                elif any(x in st for x in ("ERROR", "FAIL", "CANCEL")):
                    log(f"Kernel {v_id.upper()} failed: {fail_msg}")
                    rec["error"] = fail_msg
                    all_done = False
                else:
                    all_done = False

        if all(records[v["id"]].get("submission_ref") is not None for v in VARIATIONS):
            log("All submissions registered successfully!")
            break

        time.sleep(20)

    log(f"Finished monitoring. Records:\n{json.dumps(records, indent=2)}")

if __name__ == "__main__":
    main()
