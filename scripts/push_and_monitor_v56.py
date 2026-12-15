import os
import sys
import time
import json
import socket
import subprocess

socket.setdefaulttimeout(30)
sys.stdout.reconfigure(encoding='utf-8')

KERNEL_DIR = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v56_kernel'
KERNEL_SLUG = 'abhishek6545/casmi26-apex-sota-v56-np-calibrated-rank-fusion'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
MESSAGE = (
    'Apex SOTA v56: 0.478 Base + NP-Calibrated Multi-Channel Rank Fusion (w_np=0.09, w_pop=0.03, w_spec=0.07) '
    '+ Full-Pool InChIKey14 Skeletal Dedup (Formula-Gated Slot Reclaim) '
    '+ Depth-3 Bond Cleavage (max_breaks=3, w3=0.30) '
    '+ Conservative Promotion Clamp (margin >= 0.095, oldmargin >= 0.028) '
    '+ Sovereign Match Shield (lib_max >= 0.90)'
)

def run_cmd(cmd):
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env)
    return res.returncode, res.stdout.strip(), res.stderr.strip()

print(f"=== [v56 PUSH & MONITOR] Starting pipeline for {KERNEL_SLUG} ===", flush=True)

# 1. Push kernel
print(f"Pushing kernel from {KERNEL_DIR}...", flush=True)
code, out, err = run_cmd(f"kaggle kernels push -p {KERNEL_DIR}")
print(f"Push output: {out}\n{err}", flush=True)
if code != 0:
    print(f"ERROR: Failed to push kernel. Exiting.", flush=True)
    sys.exit(1)

# 2. Monitor Kernel Execution
print("Kernel pushed successfully. Monitoring remote GPU execution...", flush=True)
start_time = time.time()
while True:
    code, out, err = run_cmd(f"kaggle kernels status {KERNEL_SLUG}")
    elapsed = time.time() - start_time
    print(f"[{elapsed/60:.1f}m] Kernel status: {out}", flush=True)
    
    if "KernelWorkerStatus.COMPLETE" in out or "complete" in out.lower():
        print("Kernel execution COMPLETED!", flush=True)
        break
    elif "KernelWorkerStatus.FAILED" in out or "error" in out.lower() or "failed" in out.lower():
        print(f"ERROR: Kernel failed! Output: {out} {err}", flush=True)
        sys.exit(1)
    elif "cancel" in out.lower():
        print(f"ERROR: Kernel cancelled! Output: {out} {err}", flush=True)
        sys.exit(1)
        
    time.sleep(45)

# 3. Submit to competition
print("Submitting submission.csv to competition...", flush=True)
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()

# Submit
sub_res = api.competition_submit_code(
    file_name='submission.csv',
    competition=COMP,
    kernel=KERNEL_SLUG,
    kernel_version=1,
    message=MESSAGE
)
print(f"Submission response: {sub_res}", flush=True)

# 4. Find submission ref
print("Locating submission ref...", flush=True)
time.sleep(10)
subs = api.competition_submissions(COMP)
target_sub = None
for s in subs:
    if s.description == MESSAGE or (hasattr(s, 'description') and 'v56' in s.description):
        target_sub = s
        break

if not target_sub:
    target_sub = subs[0]

sub_ref = str(target_sub.ref)
print(f"Found submission ref: {sub_ref} (Date: {target_sub.date})", flush=True)

# 5. Monitor submission scoring
print(f"Monitoring evaluation score for ref {sub_ref}...", flush=True)
score_start = time.time()
while True:
    try:
        subs = api.competition_submissions(COMP)
        curr = None
        for s in subs:
            if str(s.ref) == sub_ref:
                curr = s
                break
        if curr:
            status = str(curr.status)
            score = curr.public_score
            elapsed = time.time() - score_start
            print(f"[{elapsed/60:.1f}m] Ref {sub_ref} status: {status} | public_score: {score}", flush=True)
            
            if "COMPLETE" in status or status == "SubmissionStatus.COMPLETE":
                print(f"🎉 EVALUATION COMPLETE! Public Score: {score}", flush=True)
                
                # Write record
                rec = {
                    "experiment_id": "EXP-V56-NP-CALIBRATED-RANK-FUSION",
                    "version": "v56",
                    "title": "v56: NP-Calibrated Multi-Channel Rank Fusion & Full-Pool Dedup",
                    "kernel": KERNEL_SLUG,
                    "submission_ref": sub_ref,
                    "submitted_at_utc": str(curr.date),
                    "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "message": MESSAGE,
                    "status": status,
                    "public_score": float(score) if score is not None else None,
                    "baseline_lb": 0.478,
                    "delta_vs_baseline": (float(score) - 0.478) if score is not None else None,
                    "rank_10_threshold": 0.484,
                    "top_10_reached": (float(score) >= 0.484) if score is not None else False,
                    "target_regime": "NP-Calibrated Prior (w_np=0.09, w_pop=0.03, w_spec=0.07) + Full-Pool Dedup",
                    "features": {
                        "foundation": "0.478 Base (v55 Orthogonal Rank Fusion)",
                        "np_calibrated_prior": "w_np=0.09 (COCONUT/LOTUS/NPAtlas), w_pop=0.03 (damped synthetic prior), w_spec=0.07 (GNPS/MoNA/MassBank)",
                        "full_pool_dedup": "cascading InChIKey14 deduplication across (CUSTOM, V2, V1, V0, Baseline) with formula gating",
                        "depth3_physical_engine": "max_breaks=3, w3=0.30 fragment simulation",
                        "promotion_clamp": "conservative clamp (margin >= 0.095, oldmargin >= 0.028)",
                        "sovereign_match_shield": "lib_max >= 0.90 authentic reference match protection"
                    }
                }
                out_path = "artifacts/validation/v56_submission.json"
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(rec, f, indent=2)
                print(f"Saved evaluation record to {out_path}", flush=True)
                break
            elif "ERROR" in status or "FAILED" in status:
                print(f"ERROR: Submission evaluation failed with status: {status}", flush=True)
                break
    except Exception as e:
        print(f"Warning: polling exception: {e}", flush=True)
        
    time.sleep(30)
