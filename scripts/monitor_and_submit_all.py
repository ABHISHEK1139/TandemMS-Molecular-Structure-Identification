"""Monitor both v8 and v9 on Kaggle and submit each upon completion."""
import time
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "enveda-CASMI26-molecule-id-mass-spectra"

TARGETS = [
    {
        "kernel": "abhishek6545/casmi26-apex-sovereign-titan-v8",
        "version": 2,
        "message": "v8: Proven SOTA Base (0.438) + Dual-Band MassBank Harmonized Promotion Channel (Tier 1 & 2) + Sovereign Shields",
        "submitted": False
    },
    {
        "kernel": "abhishek6545/casmi26-apex-sovereign-titan-v9",
        "version": 1,
        "message": "v9: Proven SOTA Base (0.438) + Tri-Band MassBank Harmonized Promotion Channel (Tier 1, 2 & 3) + Sovereign Shields",
        "submitted": False
    }
]

def main():
    api = KaggleApi()
    api.authenticate()

    print("Active Dual Monitor running for v8 and v9...")
    t0 = time.time()
    
    while True:
        all_done = True
        elapsed = time.time() - t0
        
        for item in TARGETS:
            if item["submitted"]:
                continue
            
            all_done = False
            k = item["kernel"]
            try:
                status_resp = api.kernels_status(k)
                status_str = str(getattr(status_resp, 'status', status_resp))
                print(f"[{elapsed:.0f}s] {k.split('/')[-1]}: {status_str}", flush=True)

                if "complete" in status_str.lower():
                    print(f"Kernel {k} complete! Submitting version {item['version']}...", flush=True)
                    res = api.competition_submit_code(
                        file_name="submission.csv",
                        message=item["message"],
                        competition=COMP,
                        kernel=k,
                        kernel_version=item["version"],
                    )
                    print(f"Submission result for {k}:", res, flush=True)
                    ref = getattr(res, 'ref', None) or getattr(res, 'id', None)
                    print(f"Submission ref: {ref}", flush=True)
                    item["submitted"] = True
                elif "error" in status_str.lower() or "failed" in status_str.lower():
                    print(f"Kernel {k} failed: {status_str}", flush=True)
                    item["submitted"] = True # Mark done to avoid infinite loop
            except Exception as e:
                print(f"Status check exception for {k}: {e}", flush=True)
                
        if all_done:
            print("All target kernels have finished and been processed!", flush=True)
            break
            
        time.sleep(25)

if __name__ == "__main__":
    main()
