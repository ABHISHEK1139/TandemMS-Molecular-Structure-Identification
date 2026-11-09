"""Polls v85 kernel until COMPLETE, verifies execution, and dispatches the ONE submission for today.
"""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

kernel = 'abhishek6545/casmi26-apex-sota-v85-frontier-sota'
comp = 'enveda-CASMI26-molecule-id-mass-spectra'
sub_msg = (
    'Apex SOTA v85: Frontier SOTA Architecture (Dual Neural Ensemble + timsTOF Mass Prior + '
    'MSI-1 Library Promo + NP Promo + Takumu Hata extlib + MassBank Dual-Band Overlay)'
)

print(f"Monitoring kernel {kernel}...")
t0 = time.time()
while True:
    status_obj = api.kernels_status(kernel)
    status_str = str(getattr(status_obj, 'status', ''))
    failure_msg = getattr(status_obj, 'failure_message', None)
    elapsed = round(time.time() - t0, 1)
    print(f"[{elapsed}s] Kernel status: {status_str} (failure: {failure_msg})", flush=True)
    
    if 'COMPLETE' in status_str:
        print(f"Kernel completed successfully in {elapsed}s!", flush=True)
        break
    elif any(x in status_str for x in ('ERROR', 'FAILED', 'CANCELLED')):
        print(f"Kernel terminated with failure: {failure_msg}", flush=True)
        sys.exit(1)
        
    time.sleep(20)

# Submit to competition
print("\n" + "="*70)
print(f"Submitting kernel {kernel} version 1 to {comp}...")
print(f"Message: {sub_msg}")
print("="*70)

sub_res = api.competition_submit_code(
    file_name='submission.csv',
    competition=comp,
    kernel=kernel,
    kernel_version=1,
    message=sub_msg
)
print("Submission response:", sub_res)

# Poll submission until evaluation starts or completes
print("\nChecking recent submissions...")
subs = api.competition_submissions(comp)
for s in subs[:5]:
    print(f"Ref: {s.ref}, Status: {s.status}, Score: {s.public_score}, Desc: {s.description}")
