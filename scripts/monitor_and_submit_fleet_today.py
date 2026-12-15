"""Automated monitor, submission dispatcher, and scoring tracker for today's CASMI 2026 fleet."""
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# UTF-8 stdout
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

FLEET = {
    "v80": {
        "slug": "abhishek6545/casmi26-apex-v80-reranker-sovereign-sota",
        "desc": "Apex SOTA v80: Pure CrossModalRerankerV2.1 + Complete Base Prior + Sovereign Match Shield (Rank 1 Locked)",
        "submitted": False,
        "ref": None,
        "kernel_dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v80_kernel",
    },
    "v81": {
        "slug": "abhishek6545/casmi26-apex-v81-gated-leader-promotion",
        "desc": "Apex SOTA v81: Gated Neural Leader Promotion (lib_max < 0.90, rk_margin >= 1.50 std) + Sovereign Match Shield",
        "submitted": False,
        "ref": None,
        "kernel_dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v81_kernel",
    },
}

def get_kernel_status(slug):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True, text=True, encoding="utf-8", env=env)
    out = p.stdout.strip()
    if "KernelWorkerStatus.COMPLETE" in out:
        return "COMPLETE"
    elif "KernelWorkerStatus.RUNNING" in out:
        return "RUNNING"
    elif "KernelWorkerStatus.QUEUED" in out:
        return "QUEUED"
    elif "ERROR" in out or "FAILED" in out:
        return "ERROR"
    return out

def main():
    import kaggle
    api = kaggle.KaggleApi()
    api.authenticate()

    print("=" * 75, flush=True)
    print("  FLEET MONITOR & SUBMISSION DISPATCHER (APEX SOTA V80 & V81)", flush=True)
    print(f"  Target: {COMPETITION}", flush=True)
    print(f"  Start: {datetime.now(timezone.utc).isoformat()}", flush=True)
    print("=" * 75, flush=True)

    start_time = time.time()
    max_wait = 60 * 60  # 60 minutes

    while time.time() - start_time < max_wait:
        all_submitted = True
        elapsed_min = (time.time() - start_time) / 60.0

        for key, info in FLEET.items():
            if info["submitted"]:
                continue
            all_submitted = False
            slug = info["slug"]
            status = get_kernel_status(slug)
            print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] [{elapsed_min:4.1f}m] {key} ({slug}): {status}", flush=True)

            if status == "COMPLETE":
                print(f"\n>>> Kernel {key} COMPLETED! Dispatching competition submission... <<<", flush=True)
                try:
                    sub_res = api.competition_submit_code(
                        file_name="submission.csv",
                        competition=COMPETITION,
                        kernel=slug,
                        kernel_version=1,
                        message=info["desc"],
                    )
                    sub_ref = getattr(sub_res, "ref", None) or getattr(sub_res, "submission_id", None)
                    print(f"SUCCESS: Submitted {key} to competition! Ref: {sub_ref}", flush=True)
                    info["submitted"] = True
                    info["ref"] = sub_ref
                    info["submit_time"] = datetime.now(timezone.utc).isoformat()
                except Exception as e:
                    print(f"Warning/Error submitting {key}: {e}", flush=True)
                    # Check recent submissions to confirm
                    try:
                        subs = api.competition_submissions(COMPETITION)
                        for s in subs[:3]:
                            if key.upper() in s.description:
                                info["submitted"] = True
                                info["ref"] = s.ref
                                print(f"Confirmed submission from recent list: ref {s.ref}", flush=True)
                                break
                    except Exception:
                        pass
            elif status == "ERROR":
                print(f"FATAL: Kernel {key} failed execution!", flush=True)
                info["submitted"] = True
                info["ref"] = "FAILED"

        if all_submitted:
            print("\nAll target kernels have finished and been submitted to Kaggle!", flush=True)
            break

        time.sleep(30)

    # Save tracking json
    audit_file = ROOT / "artifacts/validation/today_fleet_v80_v81_status.json"
    audit_file.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_file, "w", encoding="utf-8") as f:
        json.dump(FLEET, f, indent=2)
    print(f"\nSaved fleet status record to {audit_file}", flush=True)

if __name__ == "__main__":
    main()
