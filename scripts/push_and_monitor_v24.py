"""Push Kernel Version 24 (25-Feature GBDT Meta-Ranker) to Kaggle and dispatch Submission 17."""
import sys, time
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
    print("  CASMI 2026: DISPATCHING KERNEL VERSION 24 (SOTA 25-FEATURE DUAL GBDT)")
    print("=" * 85, flush=True)

    api = KaggleApi()
    api.authenticate()

    kernel_dir = ROOT / "kaggle_submission_kernel"
    kernel_slug = "abhishek6545/casmi26-sota-meta-ranker"
    competition = "enveda-CASMI26-molecule-id-mass-spectra"

    print(f"Pushing kernel from {kernel_dir} to {kernel_slug}...", flush=True)
    res = api.kernels_push(str(kernel_dir))
    print(f"Kernel push response: {res}", flush=True)

    t_start = time.time()
    last_status = ""
    print(f"Monitoring kernel execution...", flush=True)

    for attempt in range(240):  # Poll up to 120 minutes
        time.sleep(30)
        try:
            k_status = api.kernels_status(kernel_slug)
            if isinstance(k_status, dict):
                s_str = str(k_status.get("status", "")).upper()
            else:
                s_str = str(getattr(k_status, "status", getattr(k_status, "_status", str(k_status)))).upper()

            if s_str != last_status:
                print(f"  [{int(time.time() - t_start)}s] Kernel Status: {s_str}", flush=True)
                last_status = s_str

            if s_str == "COMPLETE":
                print(f"\n[SUCCESS] Kernel Version 24 completed in {int(time.time() - t_start)}s!", flush=True)
                break
            elif "ERROR" in s_str or "FAIL" in s_str or "CANCEL" in s_str:
                print(f"\n[ERROR] Kernel failed with status: {s_str}")
                return
        except Exception as e:
            print(f"  Notice during poll: {e}", flush=True)

    # Dispatch Submission 17
    message = "Submission 17: Frontier 25-Feature Dual GBDT Meta-Ranker + Dual-Shield (v24)"
    print(f"\nDispatching submission to {competition}...", flush=True)
    try:
        sub_res = api.competition_submit_code(
            file_name="submission.csv",
            message=message,
            competition=competition,
            kernel=kernel_slug,
            kernel_version=24
        )
        print("Submission dispatched successfully! Response:", sub_res, flush=True)
    except Exception as e:
        print("Notice during competition_submit_code:", e, flush=True)

    # Poll submission scoring
    print("Monitoring submission evaluation on Kaggle...", flush=True)
    for sub_attempt in range(40):
        time.sleep(15)
        try:
            subs = api.competition_submissions(competition)
            if subs:
                latest = subs[0]
                status = str(getattr(latest, "status", "")).upper()
                score = getattr(latest, "public_score", None)
                print(f"  Submission Status: {status} | Score: {score}", flush=True)
                if "COMPLETE" in status and score is not None:
                    print(f"\n{'='*85}\n  OFFICIAL PUBLIC SCORE: {score}\n{'='*85}\n", flush=True)
                    break
        except Exception as e:
            print(f"  Notice during submission poll: {e}", flush=True)

if __name__ == "__main__":
    main()
