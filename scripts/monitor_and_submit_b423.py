"""Monitor casmi26-sota-two-engine-fusion on Kaggle and submit upon completion."""
import time
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "abhishek6545/casmi26-sota-two-engine-fusion"
COMP = "enveda-CASMI26-molecule-id-mass-spectra"

def main():
    api = KaggleApi()
    api.authenticate()

    print(f"Monitoring kernel: {KERNEL}...")
    t0 = time.time()
    while True:
        status_resp = api.kernels_status(KERNEL)
        status_str = str(getattr(status_resp, 'status', status_resp))
        elapsed = time.time() - t0
        print(f"[{elapsed:.0f}s] Kernel status: {status_str}", flush=True)

        if "complete" in status_str.lower():
            print("Kernel run complete! Submitting to competition...", flush=True)
            res = api.competition_submit_code(
                file_name="submission.csv",
                message="CASMI26 SOTA Two-Engine Fusion (v4b + W088 + GLACIER [M+H]+)",
                competition=COMP,
                kernel=KERNEL,
                kernel_version=1,
            )
            print("Submission result:", res, flush=True)
            ref = getattr(res, 'ref', None) or getattr(res, 'id', None)
            print(f"Submission ref: {ref}", flush=True)
            break
        elif "error" in status_str.lower() or "failed" in status_str.lower() or "cancel" in status_str.lower():
            print(f"Kernel terminated with failure status: {status_str}", flush=True)
            sys.exit(1)

        time.sleep(20)

if __name__ == "__main__":
    main()
