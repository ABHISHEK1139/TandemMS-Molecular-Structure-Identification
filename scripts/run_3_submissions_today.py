"""Multi-Submission Deployment & Execution Monitor for CASMI 2026 (2026-11-10 UTC).
Executes the remaining 3 submissions today for enveda-CASMI26-molecule-id-mass-spectra:
- Variation 1 (v90): abhishek6545/casmi26-apex-sota-v90-sovereign-shield
- Variation 2 (v91): abhishek6545/casmi26-apex-sota-v91-spectral-coherence
- Variation 3 (v92): abhishek6545/casmi26-apex-sota-v92-frontier-consensus
"""
import datetime
import json
import os
import subprocess
import sys
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

VARIATIONS = [
    {
        "id": "v90",
        "name": "Apex SOTA v90 Sovereign Shield",
        "slug": "abhishek6545/casmi26-apex-sota-v90-sovereign-shield",
        "dir": "kernels/04_strong_private_0.355_to_0.359/kaggle_v90_kernel",
        "message": "Apex SOTA v90: Conservative Sovereign Shield (TAU 0.85, K 4, LIB_TAU 0.825, Clean 7 Adducts, Zero Silver Tier)",
        "json_path": "artifacts/validation/v90_submission.json",
    },
    {
        "id": "v91",
        "name": "Apex SOTA v91 Spectral Coherence",
        "slug": "abhishek6545/casmi26-apex-sota-v91-spectral-coherence",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v91_kernel",
        "message": "Apex SOTA v91: Multi-Spectrum Coherence (-1.5 ppm timsTOF Centering, Multi-CE Diagnostic Boost, TAU 0.825, Dual Outsider 0.65/0.35)",
        "json_path": "artifacts/validation/v91_submission.json",
    },
    {
        "id": "v92",
        "name": "Apex SOTA v92 Frontier Consensus",
        "slug": "abhishek6545/casmi26-apex-sota-v92-frontier-consensus",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v92_kernel",
        "message": "Apex SOTA v92: Frontier Consensus Apex (Sovereign Apex Lock, Multi-Track RRF, RDKit 2026.03.3 Tautomer Canonical Deduplication)",
        "json_path": "artifacts/validation/v92_submission.json",
    },
]

def log(msg):
    t_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{t_str}] {msg}", flush=True)

def update_worker_heartbeat(status_text):
    hb_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ".agents", "teamwork", "teamwork_worker_m4_1", "progress.md"
    )
    try:
        t_str = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with open(hb_path, "w", encoding="utf-8") as f:
            f.write(f"# Progress Heartbeat - Worker M4\n\nLast visited: {t_str}\nCurrent status: {status_text}\n")
    except Exception as e:
        log(f"Notice updating heartbeat: {e}")

def get_submission_limits(api):
    lim = api.competition_get_submission_limits(COMPETITION)
    allowed_now = getattr(lim, "num_allowed_now", getattr(lim, "_num_allowed_now", None))
    num_today = getattr(lim, "num_today", getattr(lim, "_num_today", None))
    num_total = getattr(lim, "num_total", getattr(lim, "_num_total", None))
    return {
        "num_allowed_now": allowed_now,
        "num_today": num_today,
        "num_total": num_total,
    }

def push_kernel(api, kernel_dir, kernel_slug):
    log(f"Pushing kernel from {kernel_dir} to {kernel_slug}...")
    abs_dir = os.path.abspath(kernel_dir)
    res = api.kernels_push(abs_dir)
    log(f"Push response: {res}")
    return res

def get_kernel_status_str(api, kernel_slug):
    try:
        st = api.kernels_status(kernel_slug)
        if isinstance(st, dict):
            return str(st.get("status", "")).upper(), st.get("failureMessage")
        s = getattr(st, "status", getattr(st, "_status", str(st)))
        msg = getattr(st, "failure_message", getattr(st, "failureMessage", None))
        return str(s).upper(), msg
    except Exception as e:
        return "ERROR_CHECKING", str(e)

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
        log(f"Registered Competition Submission Ref: {ref} | Status: {status} | Date: {date}")
        return ref, status, date
    elif subs:
        latest = subs[0]
        log(f"Latest Competition Submission Ref: {latest.ref} | Desc: {latest.description} | Status: {latest.status}")
        return latest.ref, str(latest.status), str(latest.date)
    return None, "UNKNOWN", None

def main():
    log("=" * 80)
    log("CASMI 2026: 3-SUBMISSION CAMPAIGN (v90, v91, v92)")
    log("=" * 80)

    api = KaggleApi()
    api.authenticate()
    user = api.get_config_value("username")
    log(f"Authenticated as Kaggle user: {user}")

    limits = get_submission_limits(api)
    log(f"Current limits: {limits}")
    if limits["num_allowed_now"] is not None and limits["num_allowed_now"] < 3:
        log(f"WARNING: Remaining allowed submissions ({limits['num_allowed_now']}) < 3!")
    else:
        log(f"Confirmed {limits['num_allowed_now']} submissions allowed today. Proceeding with 3 variations.")

    os.makedirs("artifacts/validation", exist_ok=True)

    # Initialize records
    records = {}
    for var in VARIATIONS:
        v_id = var["id"]
        json_path = var["json_path"]
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                records[v_id] = json.load(f)
        else:
            records[v_id] = {
                "variation_id": v_id,
                "name": var["name"],
                "kernel_slug": var["slug"],
                "kernel_dir": var["dir"],
                "message": var["message"],
                "pushed": False,
                "push_timestamp": None,
                "kernel_status": "PENDING",
                "kernel_completed": False,
                "kernel_completed_timestamp": None,
                "submission_ref": None,
                "submission_status": None,
                "submission_date": None,
                "public_score": None,
                "logs": [],
            }

    # Step 1: Push all three kernels
    for var in VARIATIONS:
        v_id = var["id"]
        rec = records[v_id]
        if not rec.get("pushed"):
            log(f"\n--- [PUSH] Variation {v_id.upper()}: {var['name']} ---")
            update_worker_heartbeat(f"Pushing kernel {v_id} ({var['slug']})")
            push_res = push_kernel(api, var["dir"], var["slug"])
            rec["pushed"] = True
            rec["push_timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            rec["push_response"] = str(push_res)
            with open(var["json_path"], "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=2)
            time.sleep(5)
        else:
            log(f"Kernel {v_id} was already pushed at {rec.get('push_timestamp')}")

    log("\nAll 3 kernels pushed to Kaggle. Commencing concurrent execution monitoring...\n")
    update_worker_heartbeat("All 3 kernels pushed. Monitoring execution on Kaggle GPU.")

    # Step 2: Monitoring loop
    max_monitoring_seconds = 7200  # 2 hours
    t0 = time.time()
    poll_interval = 40  # seconds

    while time.time() - t0 < max_monitoring_seconds:
        all_submitted = True
        elapsed_min = round((time.time() - t0) / 60.0, 1)

        for var in VARIATIONS:
            v_id = var["id"]
            rec = records[v_id]
            slug = var["slug"]

            # If not yet completed, check kernel status
            if not rec.get("kernel_completed"):
                all_submitted = False
                status_str, fail_msg = get_kernel_status_str(api, slug)
                rec["kernel_status"] = status_str
                log_entry = f"[{elapsed_min}m] {v_id.upper()} ({slug.split('/')[-1]}): status={status_str}"
                if fail_msg:
                    log_entry += f" (err: {fail_msg})"
                log(log_entry)

                if "COMPLETE" in status_str:
                    log(f">>> VICTORY: Kernel {v_id.upper()} completed execution! <<<")
                    rec["kernel_completed"] = True
                    rec["kernel_completed_timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    with open(var["json_path"], "w", encoding="utf-8") as f:
                        json.dump(rec, f, indent=2)

                    # Dispatch competition submission immediately
                    log(f"Submitting {v_id.upper()} to competition {COMPETITION}...")
                    ref, sub_st, sub_date = submit_kernel_to_competition(api, slug, var["message"], version=1)
                    rec["submission_ref"] = ref
                    rec["submission_status"] = sub_st
                    rec["submission_date"] = sub_date
                    with open(var["json_path"], "w", encoding="utf-8") as f:
                        json.dump(rec, f, indent=2)
                    update_worker_heartbeat(f"Kernel {v_id} completed and submitted (Ref: {ref})")

                elif any(x in status_str for x in ("ERROR", "FAIL", "CANCEL")):
                    log(f"!!! Kernel {v_id.upper()} failed execution: {fail_msg} !!!")
                    rec["kernel_completed"] = False
                    rec["error"] = fail_msg
                    with open(var["json_path"], "w", encoding="utf-8") as f:
                        json.dump(rec, f, indent=2)

            else:
                # Kernel is already completed; ensure submission is registered and check score
                if not rec.get("submission_ref"):
                    all_submitted = False
                    log(f"Attempting to submit completed {v_id.upper()}...")
                    ref, sub_st, sub_date = submit_kernel_to_competition(api, slug, var["message"], version=1)
                    rec["submission_ref"] = ref
                    rec["submission_status"] = sub_st
                    rec["submission_date"] = sub_date
                    with open(var["json_path"], "w", encoding="utf-8") as f:
                        json.dump(rec, f, indent=2)
                else:
                    # Check score if not yet scored
                    if rec.get("public_score") is None:
                        try:
                            subs = api.competition_submissions(COMPETITION)
                            for s in subs:
                                if s.ref == rec["submission_ref"]:
                                    sc = getattr(s, "publicScore", getattr(s, "public_score", None))
                                    st = str(s.status)
                                    rec["submission_status"] = st
                                    if sc is not None and str(sc).strip() != "":
                                        rec["public_score"] = float(sc) if isinstance(sc, (int, float)) or str(sc).replace('.', '', 1).isdigit() else sc
                                        log(f"*** {v_id.upper()} SCORED: {rec['public_score']} (Ref {s.ref}) ***")
                                    with open(var["json_path"], "w", encoding="utf-8") as f:
                                        json.dump(rec, f, indent=2)
                                    break
                        except Exception as e:
                            log(f"Notice checking score for {v_id}: {e}")

        # If all 3 have submission_ref and either scored or submitted, update progress
        all_refs_present = all(records[v["id"]].get("submission_ref") is not None for v in VARIATIONS)
        if all_refs_present:
            log("All 3 variations have registered competition submissions!")
            all_scored = all(records[v["id"]].get("public_score") is not None for v in VARIATIONS)
            if all_scored:
                log("ALL 3 SUBMISSIONS ARE COMPLETE AND SCORED!")
                break
            else:
                log("Submissions registered, polling for scores (every 60s)...")
                time.sleep(60)
                continue

        time.sleep(poll_interval)

    log("\nExecution / Monitoring cycle finished.")
    log(f"Final records summary:\n{json.dumps(records, indent=2)}")

if __name__ == "__main__":
    main()
