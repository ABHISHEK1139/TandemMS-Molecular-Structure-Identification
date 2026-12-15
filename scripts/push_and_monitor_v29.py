"""Push and monitor CASMI26 Apex Sovereign Titan v29 on Kaggle GPU.
Integrates THEOBROMA 475k NP Safe-Tail Backfill + 4-Seed GBDT Bagging on top of v28.
Dispatches Quota 2/5 today upon completion.
"""
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    print("=" * 85)
    print("  CASMI 2026: DISPATCHING KERNEL v29 (THEOBROMA NP SAFE-TAIL + 4-SEED GBDT)")
    print("=" * 85, flush=True)

    api = KaggleApi()
    api.authenticate()

    kernel_dir = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v29_kernel"
    kernel_slug = "abhishek6545/casmi26-apex-sovereign-titan-v29"
    competition = "enveda-CASMI26-molecule-id-mass-spectra"
    version_num = 1

    print(f"Pushing kernel from {kernel_dir} to {kernel_slug}...", flush=True)
    res = api.kernels_push(str(kernel_dir))
    print(f"Kernel push response: {res}", flush=True)

    t_start = time.time()
    last_status = ""
    print("Monitoring kernel execution (polling every 30s)...", flush=True)

    last_print = time.time()
    for attempt in range(150):  # Poll up to 75 minutes
        time.sleep(30)
        try:
            k_status = api.kernels_status(kernel_slug)
            if isinstance(k_status, dict):
                s_str = str(k_status.get("status", "")).upper()
            else:
                s_str = str(getattr(k_status, "status", getattr(k_status, "_status", str(k_status)))).upper()

            if s_str != last_status or (time.time() - last_print >= 180):
                print(f"  [{int(time.time() - t_start)}s] Kernel Status: {s_str}", flush=True)
                last_status = s_str
                last_print = time.time()

            if "COMPLETE" in s_str:
                print(f"\n[SUCCESS] Kernel v29 completed in {int(time.time() - t_start)}s!", flush=True)
                break
            elif "ERROR" in s_str or "FAIL" in s_str or "CANCEL" in s_str:
                print(f"\n[ERROR] Kernel failed with status: {s_str}")
                return
        except Exception as e:
            print(f"  Notice during poll: {e}", flush=True)

    # Step 2: Submit to competition
    message = (
        "Apex Sovereign Titan v29: Verified v28 Base (Dynamic Alpha) "
        "+ THEOBROMA 475k Natural Products Safe-Tail Backfill (Cell 22) "
        "+ 4-Seed GBDT Bagging (Cell 6) + Sovereign Shields"
    )
    print(f"\nDispatching submission to {competition} (Quota 2/5 today)...", flush=True)
    sub_ref = None
    for sub_attempt in range(5):
        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                message=message,
                competition=competition,
                kernel=kernel_slug,
                kernel_version=version_num,
            )
            print(f"Submit response: {res}")
            sub_ref = getattr(res, "ref", None) or getattr(res, "id", None) or str(res)
            print(f"[SUCCESS] Dispatched submission ref: {sub_ref}")
            break
        except Exception as e:
            print(f"Submit attempt {sub_attempt+1} failed: {e}")
            time.sleep(15)

    if not sub_ref:
        print("[ERROR] Failed to obtain submission ref. Checking recent submissions...")
        subs = api.competition_submissions(competition)
        if subs:
            sub_ref = subs[0].ref
            print(f"Found latest submission ref: {sub_ref}")
        else:
            print("No submissions found.")
            return

    # Step 3: Monitor submission scoring
    print("\n" + "=" * 85)
    print(f"  MONITORING SUBMISSION SCORING: Ref {sub_ref}")
    print("=" * 85, flush=True)

    t_sub_start = time.time()
    last_sub_status = ""
    for sub_poll in range(120):  # Poll up to 60 minutes
        time.sleep(30)
        try:
            subs = api.competition_submissions(competition)
            target_sub = None
            for s in subs:
                if str(s.ref) == str(sub_ref):
                    target_sub = s
                    break

            if target_sub:
                status_val = str(getattr(target_sub, "status", "")).upper()
                score_val = getattr(target_sub, "public_score", None) or getattr(target_sub, "publicScore", None)

                if status_val != last_sub_status or (sub_poll % 4 == 0):
                    print(f"  [{int(time.time() - t_sub_start)}s] Sub {sub_ref} Status: {status_val} | Score: {score_val}", flush=True)
                    last_sub_status = status_val

                if "COMPLETE" in status_val:
                    print("\n" + "#" * 85)
                    print(f"  SUBMISSION COMPLETE! OFFICIAL SCORE: {score_val}")
                    print("#" * 85, flush=True)
                    break
                elif "ERROR" in status_val or "FAIL" in status_val:
                    print(f"\n[ERROR] Submission scoring failed with status: {status_val}")
                    error_desc = getattr(target_sub, "error_description", "No details")
                    print(f"Error details: {error_desc}")
                    break
        except Exception as e:
            print(f"  Notice during scoring poll: {e}", flush=True)

    print(f"\nTotal elapsed time: {int(time.time() - t_start)}s. Pipeline complete.")

if __name__ == "__main__":
    main()
