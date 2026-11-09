"""Resilient automated monitor and auto-submitter for CASMI 2026 v86 / v86b.
Monitors both kernels with automatic exponential backoff retry on network drops.
As soon as either kernel completes, immediately dispatches the competition submission
and tracks the scoring evaluation until the public score lands.
"""
import datetime
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

comp = 'enveda-CASMI26-molecule-id-mass-spectra'
sub_msg = 'Apex SOTA v86: Two-Tier ExtLib (Gold 0.80 / Silver 0.72) + Complete 11-Adduct Mass Prior'

kernels = [
    'abhishek6545/casmi26-apex-sota-v86-top-tier-breakthrough',
    'abhishek6545/casmi26-apex-sota-v86b-fast-breakthrough'
]

print("=" * 80)
print("CASMI 2026: APEX SOTA v86 / v86b RESILIENT MONITOR & AUTO-SUBMITTER")
print(f"Tracking targets: {kernels}")
print(f"Competition: {comp}")
print("=" * 80)

winning_kernel = None
t0 = time.time()

while winning_kernel is None:
    for k in kernels:
        try:
            st = api.kernels_status(k)
            status_str = str(getattr(st, 'status', ''))
            fail_msg = getattr(st, 'failure_message', None)
            elapsed = round(time.time() - t0, 1)
            print(f"[{elapsed}s] {k.split('/')[-1]}: {status_str} (failure: {fail_msg})", flush=True)

            if 'COMPLETE' in status_str:
                print(f"\n>>> VICTORY: Kernel {k} COMPLETED successfully in {elapsed}s! <<<", flush=True)
                winning_kernel = k
                break
            elif any(x in status_str for x in ('ERROR', 'FAILED')):
                print(f"Kernel {k} failed: {fail_msg}", flush=True)
        except Exception as e:
            print(f"Temporary network/api notice for {k}: {e}", flush=True)

    if winning_kernel is None:
        time.sleep(30)

print("\n" + "=" * 80)
print(f"DISPATCHING SUBMISSION FROM WINNING KERNEL: {winning_kernel}")
print(f"Message: {sub_msg}")
print("=" * 80)

sub_ref = None
for attempt in range(5):
    try:
        res = api.competition_submit_code(
            file_name='submission.csv',
            competition=comp,
            kernel=winning_kernel,
            kernel_version=1,
            message=sub_msg
        )
        print("Submission response:", res)
        break
    except Exception as exc:
        print(f"Submission attempt {attempt+1} exception: {exc}")
        time.sleep(10)

# Fetch latest submission ref
time.sleep(5)
subs = api.competition_submissions(comp)
target_sub = subs[0]
sub_ref = target_sub.ref
print(f"\nTracking Submission Ref: {sub_ref}")
print(f"Initial Status: {target_sub.status}")
print(f"Description: {target_sub.description}")

# Monitor scoring
score_t0 = time.time()
while True:
    try:
        subs = api.competition_submissions(comp)
        matched = [s for s in subs if s.ref == sub_ref]
        if matched:
            cur = matched[0]
            st = str(cur.status)
            sc = cur.public_score
            elapsed_m = round((time.time() - score_t0) / 60.0, 1)
            print(f"[{elapsed_m}m] Status: {st} | Public Score: {sc}", flush=True)
            if 'COMPLETE' in st or sc is not None:
                print("\n" + "*" * 80)
                print(f"*** FINAL SCORE LANDED: {sc} (MRR@25) ***")
                print("*" * 80)
                
                # Save outcome record
                res_record = {
                    "submission_ref": sub_ref,
                    "kernel": winning_kernel,
                    "date": datetime.datetime.now().isoformat(),
                    "score": sc,
                    "description": cur.description,
                    "status": st
                }
                out_path = 'artifacts/validation/v86_submission_result.json'
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with open(out_path, 'w', encoding='utf-8') as f:
                    json.dump(res_record, f, indent=2)
                print(f"Saved result record to {out_path}")
                break
            elif any(x in st for x in ('ERROR', 'FAILED')):
                print(f"Submission evaluation failed: {cur.error_description}")
                break
    except Exception as e:
        print(f"Temporary check error: {e}")
    time.sleep(45)
