"""Monitor casmi26-apex-sovereign-titan-v11 kernel and submit upon completion."""
import os
import sys
import time
import json
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

KERNEL = "abhishek6545/casmi26-apex-sovereign-titan-v11"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
OUT_DIR = "artifacts/kernel_out_v11"

def main():
    api = KaggleApi()
    api.authenticate()
    print(f"Monitoring kernel: {KERNEL}...", flush=True)
    t0 = time.time()
    
    while True:
        try:
            status_obj = api.kernels_status(KERNEL)
            if isinstance(status_obj, dict):
                status = str(status_obj.get('status', ''))
            else:
                status = str(getattr(status_obj, 'status', ''))
            elapsed = time.time() - t0
            print(f"[{elapsed:.0f}s] Kernel status: {status}", flush=True)
            
            if "complete" in status.lower():
                print(f"\nKernel execution completed in {elapsed:.0f}s! Downloading output...", flush=True)
                os.makedirs(OUT_DIR, exist_ok=True)
                api.kernels_output(KERNEL, path=OUT_DIR)
                sub_file = os.path.join(OUT_DIR, 'submission.csv')
                
                if not os.path.exists(sub_file):
                    print(f"ERROR: {sub_file} not found in output!", flush=True)
                    sys.exit(1)
                
                # Verify submission format
                df = pd.read_csv(sub_file)
                print(f"Submission verified: {len(df)} rows, columns: {list(df.columns)}")
                assert len(df) == 400, f"Expected 400 rows, got {len(df)}"
                assert 'molecule_id' in df.columns and 'smiles' in df.columns
                assert df['smiles'].notna().all(), "Null SMILES found"
                
                audit_file = os.path.join(OUT_DIR, 'experiment_audit.json')
                if os.path.exists(audit_file):
                    audit = json.load(open(audit_file))
                    print(f"Experiment Audit: {json.dumps(audit, indent=2)}")
                
                # Submit to Kaggle competition
                msg = "v11: SOTA Base (0.439) + In-Silico MetFrag-Lite Bond-Cleavage Intensity Engine (FRAG_LAM=0.40) + Diagnostic Neutral Losses/Motifs + Precursor Calibration + Sovereign Shields"
                print(f"Submitting {sub_file} to {COMPETITION}...", flush=True)
                res = api.competition_submit(file_name=sub_file, message=msg, competition=COMPETITION)
                print(f"Submission response: {res}")
                
                # Get the latest submission ref
                time.sleep(5)
                subs = api.competition_submissions(COMPETITION)
                hit = subs[0] if len(subs) else None
                ref = getattr(hit, '_ref', None) or getattr(hit, 'ref', None) or getattr(hit, 'id', None)
                print(f"Submitted successfully! Submission Ref: {ref}")
                
                # Poll for completion
                print(f"Polling submission ref {ref}...", flush=True)
                t_sub = time.time()
                while True:
                    try:
                        subs = api.competition_submissions(COMPETITION)
                        s0 = subs[0]
                        s_status = str(getattr(s0, '_status', '') or getattr(s0, 'status', ''))
                        score = getattr(s0, '_public_score', None) or getattr(s0, 'publicScore', None)
                        s_elapsed = time.time() - t_sub
                        print(f"[{s_elapsed:.0f}s] Submission Status: {s_status}, Score: {score}", flush=True)
                        if "complete" in s_status.lower() and score is not None:
                            print(f"\n=======================================================", flush=True)
                            print(f"FINAL VERSION 11 PUBLIC SCORE: {score}", flush=True)
                            print(f"=======================================================\n", flush=True)
                            break
                        elif "error" in s_status.lower() or "failed" in s_status.lower():
                            err = getattr(s0, '_error_description', None)
                            print(f"Submission failed: {err}", flush=True)
                            break
                    except Exception as ex:
                        print(f"Poll check error: {ex}", flush=True)
                    time.sleep(30)
                break
                
            elif "error" in status.lower() or "failed" in status.lower() or "cancel" in status.lower():
                print(f"Kernel failed with status: {status}", flush=True)
                # Fetch logs
                try:
                    import subprocess
                    r = subprocess.run(["kaggle", "kernels", "logs", KERNEL], capture_output=True, text=True)
                    print(f"Kernel logs:\n{r.stdout[-2000:]}")
                except Exception as ex:
                    print(f"Failed to fetch logs: {ex}")
                sys.exit(1)
                
        except Exception as e:
            print(f"Error checking kernel status: {e}", flush=True)
            
        time.sleep(30)

if __name__ == '__main__':
    main()
