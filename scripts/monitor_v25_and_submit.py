"""Monitor Kaggle Kernel v25, dispatch competition submission immediately upon completion, and poll official leaderboard score."""
import time
import sys
import datetime
from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    api = KaggleApi()
    api.authenticate()
    kernel_slug = "abhishek6545/casmi26-apex-sovereign-titan-v25"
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

            if status_str != last_status or (time.time() - last_ping_time >= 300):
                print(f"[{elapsed_m:.1f}m] Kernel status: {status_str} (previous: {last_status})", flush=True)
                last_status = status_str
                last_ping_time = time.time()

            if "COMPLETE" in status_str:
                print(f"\n[SUCCESS] Kernel run completed in {elapsed_m:.1f} minutes!", flush=True)
                time.sleep(5)
                break
            elif "ERROR" in status_str or "CANCELLED" in status_str:
                print(f"\n[FAILURE] Kernel terminated with status: {status_str}", flush=True)
                return

        except Exception as e:
            print(f"[POLL ERROR] {e}", flush=True)

        time.sleep(30)

    # Step 2: Directly submit to competition (retries if needed)
    message = (
        "Apex Sovereign Titan v25 (Night Run): Verified 0.442 PB Bedrock (v22, 6-Model FPNet v6) "
        "+ E008 [M+NH4]+ & [M-H2O+H]+ Unshifted GLACIER Forward Simulation Routing + Safe-Tail Decoy Protection (SLOTS_GENTLE=[18,20,22,24]) + Sovereign Shields"
    )
    sub_ref = None
    while True:
        try:
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            print(f"[{now_utc.strftime('%H:%M:%S')} UTC] Submitting version {version_num} of {kernel_slug} to {comp_slug}...", flush=True)
            res = api.competition_submit_code(
                file_name="submission.csv",
                message=message,
                competition=comp_slug,
                kernel=kernel_slug,
                kernel_version=version_num,
            )
            print(f"[SUBMIT SUCCESS] Response: {res}", flush=True)
            time.sleep(5)
            subs = api.competition_submissions(comp_slug)
            if subs:
                sub_ref = subs[0].ref
                print(f"[SUBMIT] Registered submission ref: {sub_ref}", flush=True)
            break
        except Exception as e:
            print(f"[SUBMIT RETRY] {e} ... retrying in 60s", flush=True)
            time.sleep(60)

    # Step 3: Poll official leaderboard score
    if sub_ref:
        print(f"\nWaiting for competition score evaluation on Ref {sub_ref} (polling every 60s)...", flush=True)
        last_sub_ping = time.time()
        while True:
            time.sleep(60)
            try:
                subs = api.competition_submissions(comp_slug)
                target_sub = next((s for s in subs if s.ref == sub_ref), None)
                if target_sub:
                    score = target_sub.public_score
                    st = str(target_sub.status).upper()
                    if time.time() - last_sub_ping >= 300 or "COMPLETE" in st or "ERROR" in st:
                        print(f"  Submission Status: {st} | Public Score: {score} | Ref: {sub_ref}", flush=True)
                        last_sub_ping = time.time()
                    if "COMPLETE" in st:
                        print(f"\n[FINAL SCORE] Official Public Score for v25: {score} (Ref: {sub_ref})", flush=True)
                        return
                    elif "ERROR" in st:
                        print(f"\n[SUBMISSION ERROR] Submission failed with status: {st} | desc: {target_sub.error_description}", flush=True)
                        return
            except Exception as e:
                print(f"[SCORE POLL ERROR] {e}", flush=True)

if __name__ == "__main__":
    main()
