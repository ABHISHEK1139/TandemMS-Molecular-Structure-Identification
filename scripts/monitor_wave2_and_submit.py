"""Monitor Wave 2 (v82, v83), submit upon completion, and push v84 when GPU slot frees up."""
import json
import os
import subprocess
import sys
import time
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

WAVE2 = {
    "v82": {
        "slug": "abhishek6545/casmi26-apex-v82-same-formula-tournament",
        "desc": "Apex SOTA v82: Same-Formula Isomer Tournament Reranker (verified identical formula + rk_margin >= 1.20 std) + Sovereign Shield",
        "submitted": False,
        "ref": None,
    },
    "v83": {
        "slug": "abhishek6545/casmi26-apex-v83-frontier-quad-synergy-sota",
        "desc": "Apex SOTA v83: Frontier Quad Synergy SOTA (Base Prior + Reranker + Neutral Loss + Cleavage Fragments) + Sovereign Shield",
        "submitted": False,
        "ref": None,
    },
}

V84 = {
    "slug": "abhishek6545/casmi26-apex-v84-grand-sovereign-consensus",
    "desc": "Apex SOTA v84: Grand Sovereign Consensus (Gated Promotion + Quad Synergy + Tautomer Deduplication)",
    "pushed": False,
    "submitted": False,
    "ref": None,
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

def try_push_v84():
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run(["kaggle", "kernels", "push", "-p", "kernels/05_baseline_private_0.290_to_0.354/kaggle_v84_kernel"], capture_output=True, text=True, encoding="utf-8", env=env)
    out = p.stdout.strip()
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] Attempted v84 push: {out}", flush=True)
    if "successfully pushed" in out:
        V84["pushed"] = True
        return True
    return False

def main():
    import kaggle
    api = kaggle.KaggleApi()
    api.authenticate()

    print("=" * 75, flush=True)
    print("  MONITORING WAVE 2 (V82, V83) & STAGING V84", flush=True)
    print(f"  Start: {datetime.now(timezone.utc).isoformat()}", flush=True)
    print("=" * 75, flush=True)

    start_time = time.time()
    max_wait = 90 * 60  # 90 minutes max wait

    while time.time() - start_time < max_wait:
        all_done = True
        elapsed_min = (time.time() - start_time) / 60.0

        for key, info in WAVE2.items():
            if info["submitted"]:
                continue
            all_done = False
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
                    # Try pushing v84 as a GPU slot just opened!
                    if not V84["pushed"]:
                        print("GPU slot freed up! Attempting to push v84...", flush=True)
                        try_push_v84()
                except Exception as e:
                    print(f"Submission exception for {key}: {e}", flush=True)

        # Check v84 if pushed
        if V84["pushed"] and not V84["submitted"]:
            all_done = False
            v84_status = get_kernel_status(V84["slug"])
            print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] [{elapsed_min:4.1f}m] v84 ({V84['slug']}): {v84_status}", flush=True)
            if v84_status == "COMPLETE":
                print("\n>>> Kernel v84 COMPLETED! Dispatching competition submission... <<<", flush=True)
                try:
                    sub_res = api.competition_submit_code(
                        file_name="submission.csv",
                        competition=COMPETITION,
                        kernel=V84["slug"],
                        kernel_version=1,
                        message=V84["desc"],
                    )
                    sub_ref = getattr(sub_res, "ref", None) or getattr(sub_res, "submission_id", None)
                    print(f"SUCCESS: Submitted v84 to competition! Ref: {sub_ref}", flush=True)
                    V84["submitted"] = True
                    V84["ref"] = sub_ref
                except Exception as e:
                    print(f"Submission exception for v84: {e}", flush=True)

        if all_done and (not V84["pushed"] or V84["submitted"]):
            print("\nWave 2 execution and submission cycle completed!", flush=True)
            break

        time.sleep(30)

    # Save summary
    audit_file = ROOT / "artifacts/validation/wave2_v82_v83_v84_status.json"
    audit_file.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_file, "w", encoding="utf-8") as f:
        json.dump({"wave2": WAVE2, "v84": V84}, f, indent=2)
    print(f"\nSaved status record to {audit_file}", flush=True)

if __name__ == "__main__":
    main()
