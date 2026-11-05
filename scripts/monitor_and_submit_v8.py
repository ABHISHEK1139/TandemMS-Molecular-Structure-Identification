"""Monitor casmi26-apex-sovereign-titan-v8 on Kaggle and submit upon completion."""
import time
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "abhishek6545/casmi26-apex-sovereign-titan-v8"
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
MESSAGE = "v8: Proven SOTA Base (0.438) + Dual-Band MassBank Harmonized Promotion Channel (Tier 1 & 2) + Sovereign Shields"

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
            print("Kernel run complete! Submitting version 2 to competition...", flush=True)
            res = api.competition_submit_code(
                file_name="submission.csv",
                message=MESSAGE,
                competition=COMP,
                kernel=KERNEL,
                kernel_version=2,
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
