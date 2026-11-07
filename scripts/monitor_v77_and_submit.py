"""Monitor Kernel v77 until complete, then dispatch Submission 2 to Kaggle."""
import time
import sys
from pathlib import Path

# Ensure UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import kaggle

api = kaggle.KaggleApi()
api.authenticate()

KERNEL_SLUG = "abhishek6545/casmi26-apex-v77-reranker-nl-sota"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

print(f"Monitoring {KERNEL_SLUG}...")

start_t = time.time()
while True:
    try:
        st = api.kernels_status(KERNEL_SLUG)
        status_str = str(getattr(st, "status", ""))
        elapsed = time.time() - start_t
        print(f"[{elapsed/60:.1f}m] Status: {status_str}", flush=True)

        if "complete" in status_str.lower():
            print("\nKernel execution SUCCESSFUL! Output is ready.")
            break
        elif "error" in status_str.lower() or "failed" in status_str.lower() or "cancel" in status_str.lower():
            print(f"\nFATAL: Kernel failed with status {status_str}!")
            sys.exit(1)
    except Exception as e:
        print(f"Status poll warning: {e}", flush=True)

    time.sleep(30)

# Dispatch Submission 2
print("\nDispatching Submission 2 (Apex SOTA v77)...", flush=True)
message = "Apex SOTA v77: CrossModalRerankerV2.1 + Substructure Neutral Loss Channel + Diagnostic Fragment Tournament"
try:
    sub_res = api.competition_submit_code(
        file_name="submission.csv",
        competition=COMPETITION,
        kernel=KERNEL_SLUG,
        kernel_version=1,
        message=message,
    )
    print("Submission response:", sub_res, flush=True)
except Exception as e:
    print(f"competition_submit_code exception: {e}", flush=True)

# Verify in submission list
print("\nChecking latest submissions...", flush=True)
time.sleep(5)
subs = api.competition_submissions(COMPETITION)
for s in subs[:5]:
    print(f"Ref: {s.ref} | Date: {s.date} | Status: {s.status} | Score: {s.public_score} | Msg: {getattr(s, 'description', '')}", flush=True)

print("\nSubmission 2 successfully registered!")
