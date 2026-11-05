"""Monitor Kaggle Kernel v16, dispatch competition submission when quota allows, and poll official leaderboard score."""
import time
import sys
import datetime
from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    api = KaggleApi()
    api.authenticate()
    kernel_slug = "abhishek6545/casmi26-apex-sovereign-titan-v16"
    comp_slug = "enveda-CASMI26-molecule-id-mass-spectra"
    version_num = 1

    print(f"Monitoring Kaggle Kernel: {kernel_slug} (Target Version: {version_num})...", flush=True)
    start_time = time.time()
    last_status = None
    last_ping_time = time.time()

    # Step 1: Wait for Kernel to Complete
    while True:
        try:
            status_info = api.kernels_status(kernel_slug)
            status = status_info.get("status") if isinstance(status_info, dict) else getattr(status_info, "status", str(status_info))
            status_str = str(status).upper()
            elapsed_m = (time.time() - start_time) / 60.0

            if status_str != last_status or (time.time() - last_ping_time >= 1200):
                print(f"[{elapsed_m:.1f}m] Kernel status: {status_str} (previous: {last_status})", flush=True)
                last_status = status_str
                last_ping_time = time.time()

            if "COMPLETE" in status_str:
                print(f"\n[SUCCESS] Kernel run completed in {elapsed_m:.1f} minutes!", flush=True)
                break
            elif "ERROR" in status_str or "CANCELLED" in status_str:
                print(f"\n[FAILURE] Kernel terminated with status: {status_str}", flush=True)
                return

        except Exception as e:
            print(f"[POLL ERROR] {e}", flush=True)

        time.sleep(30)

    # Step 2: Attempt submission, waiting for quota reset if daily limit reached
    message = (
        "Apex Sovereign Titan v16: Purged _diversify + Restored PoolPop 0.15 + 4-Seed Engine 2 "
        "+ 16-Adduct Reconciliation + Adaptive Class-2 Alpha + MassBank 15ppm + DreaMS Tail Completion + Sovereign Shields"
    )
    
    sub_ref = None
    print("\nChecking submission quota before dispatching...", flush=True)
    while True:
        try:
            lim = api.competition_get_submission_limits(comp_slug)
            allowed = lim.get("numAllowedNow", 0) if isinstance(lim, dict) else getattr(lim, "numAllowedNow", 0)
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            print(f"[{now_utc.strftime('%H:%M:%S')} UTC] Submission limits: allowed={allowed}, lim={lim}", flush=True)

            if allowed > 0:
                print(f"Submitting version {version_num} of {kernel_slug} to {comp_slug}...", flush=True)
                res = api.competition_submit_code(
                    file_name="submission.csv",
                    message=message,
                    competition=comp_slug,
                    kernel=kernel_slug,
                    kernel_version=version_num,
                )
                print(f"[SUBMIT SUCCESS] Response: {res}", flush=True)
                # Find submission ref
                time.sleep(5)
                subs = api.competition_submissions(comp_slug)
                if subs:
                    sub_ref = subs[0].ref
                    print(f"[SUBMIT] Registered submission ref: {sub_ref}", flush=True)
                break
            else:
                # Check status of v15 submission 57117000 while waiting
                try:
                    for s in api.competition_submissions(comp_slug)[:3]:
                        if str(s.ref) == "57117000":
                            print(f"  [v15 Monitor] Ref 57117000 status: {s.status} | score: {s.public_score}", flush=True)
                except Exception:
                    pass

                print("Daily quota exhausted. Waiting for quota reset (00:00:00 UTC)... sleeping 60s.", flush=True)
                time.sleep(60)

        except Exception as e:
            print(f"[SUBMIT CHECK ERROR] {e}", flush=True)
            time.sleep(60)

    # Step 3: Wait for Competition Score Evaluation
    if sub_ref:
        print(f"\nWaiting for competition score evaluation on Ref {sub_ref} (polling every 60s)...", flush=True)
        sub_start = time.time()
        last_sub_ping = time.time()
        while True:
            time.sleep(60)
            try:
                subs = api.competition_submissions(comp_slug)
                target_sub = None
                for s in subs:
                    if s.ref == sub_ref:
                        target_sub = s
                        break
                if target_sub:
                    score = target_sub.public_score
                    st = str(target_sub.status).upper()
                    if time.time() - last_sub_ping >= 300 or "COMPLETE" in st or "ERROR" in st:
                        print(f"  Submission Status: {st} | Public Score: {score} | Ref: {sub_ref}", flush=True)
                        last_sub_ping = time.time()
                    if "COMPLETE" in st:
                        print(f"\n[FINAL SCORE] Official Public Score for v16: {score} (Ref: {sub_ref})", flush=True)
                        return
                    elif "ERROR" in st:
                        print(f"\n[SUBMISSION ERROR] Submission failed with status: {st} | desc: {target_sub.error_description}", flush=True)
                        return
            except Exception as e:
                print(f"[SCORE POLL ERROR] {e}", flush=True)

if __name__ == "__main__":
    main()
