"""Monitor execution of Apex V78 and V79 kernels and dispatch competition submissions upon completion."""
import json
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

KERNELS = {
    "v78": {
        "slug": "abhishek6545/casmi26-apex-v78-reranker-v2-1-sota",
        "desc": "Apex SOTA v78: Authentic CrossModalRerankerV2.1 + Soft-Rank MRR + Sovereign Match Shield + Canonical Tautomer Dedup",
        "submitted": False,
        "ref": None,
    },
    "v79": {
        "slug": "abhishek6545/casmi26-apex-v79-frontier-synergy-sota",
        "desc": "Apex SOTA v79: Frontier Three-Way Synergy (CrossModalRerankerV2.1 + Substructure Neutral Loss + Diagnostic Fragment Tournament)",
        "submitted": False,
        "ref": None,
    },
}

def main():
    import kaggle
    api = kaggle.KaggleApi()
    api.authenticate()

    print("=" * 80, flush=True)
    print("  MONITORING APEX SOTA V78 & V79 KERNELS AND AUTOMATING SUBMISSIONS", flush=True)
    print(f"  Target: {COMPETITION}", flush=True)
    print(f"  Start Time: {datetime.now(timezone.utc).isoformat()}", flush=True)
    print("=" * 80, flush=True)

    start_time = time.time()
    max_wait_seconds = 45 * 60  # 45 minutes

    while time.time() - start_time < max_wait_seconds:
        all_done = True
        elapsed_min = (time.time() - start_time) / 60.0

        for key, info in KERNELS.items():
            if info["submitted"]:
                continue
            all_done = False
            slug = info["slug"]
            try:
                status_obj = api.kernels_status(slug)
                status = str(status_obj.status)
                fail_msg = getattr(status_obj, "failure_message", None)
            except Exception as e:
                print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {key} status check error: {e}")
                continue

            print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] [{elapsed_min:.1f}m] {key} ({slug}): {status}", flush=True)

            if "COMPLETE" in status:
                print(f"\n>>> Kernel {key} COMPLETED! Dispatching competition submission... <<<", flush=True)
                try:
                    sub_res = api.competition_submit_code(
                        file_name="submission.csv",
                        competition=COMPETITION,
                        kernel=slug,
                        kernel_version=2,
                        message=info["desc"],
                    )
                    sub_ref = getattr(sub_res, "ref", None) or getattr(sub_res, "submission_id", None)
                    print(f"SUCCESS: Submitted {key} to competition! Ref: {sub_ref}", flush=True)
                    info["submitted"] = True
                    info["ref"] = sub_ref
                    info["status"] = "SUBMITTED"
                except Exception as e:
                    print(f"FATAL: Error submitting {key}: {e}", flush=True)
                    # Check recent submissions to see if it landed
                    try:
                        subs = api.competition_submissions(COMPETITION)
                        for s in subs[:3]:
                            if key.upper() in s.description:
                                info["submitted"] = True
                                info["ref"] = s.ref
                                print(f"Confirmed submission from recent list: {s.ref}", flush=True)
                                break
                    except Exception:
                        pass
            elif "ERROR" in status or "FAILED" in status:
                print(f"FATAL: Kernel {key} failed! Failure message: {fail_msg}", flush=True)
                info["submitted"] = True
                info["status"] = "FAILED"

        if all_done:
            print("\nAll target kernels have finished and been processed!")
            break

        time.sleep(30)

    # Save record
    out_record = ROOT / "artifacts" / "validation" / "apex_sota_v78_v79_deployment.json"
    with open(out_record, "w", encoding="utf-8") as f:
        json.dump(KERNELS, f, indent=2)
    print(f"\nSaved deployment audit to {out_record}")

if __name__ == "__main__":
    main()
