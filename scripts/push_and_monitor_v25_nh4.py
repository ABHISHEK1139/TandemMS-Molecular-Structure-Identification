"""Push and monitor CASMI26 Apex Sovereign Titan v25 (NH4 Routing) on Kaggle GPU.
Dispatches Quota 4/5 upon kernel completion and polls official leaderboard score.
"""
import sys
import time
import datetime
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    print("=" * 85)
    print("  CASMI 2026: DISPATCHING KERNEL v25 (ISOLATED NH4 ADDUCT ROUTING)")
    print("=" * 85, flush=True)

    api = KaggleApi()
    api.authenticate()

    kernel_dir = ROOT / "kernels/03_frontier_private_0.360_to_0.364/kaggle_v25_nh4_kernel"
    kernel_slug = "abhishek6545/casmi26-apex-sovereign-titan-v25-nh4-routing"
    competition = "enveda-CASMI26-molecule-id-mass-spectra"
    version_num = 1

    try:
        cur_st = api.kernels_status(kernel_slug)
        print(f"Kernel already exists with status: {cur_st}", flush=True)
    except Exception:
        print(f"Pushing kernel from {kernel_dir} to {kernel_slug}...", flush=True)
        res = api.kernels_push(str(kernel_dir))
        print(f"Kernel push response: {res}", flush=True)

    t_start = time.time()
    last_status = ""
    print("Monitoring kernel execution (polling every 30s)...", flush=True)

    for attempt in range(240):  # Poll up to 120 minutes
        time.sleep(30)
        try:
            k_status = api.kernels_status(kernel_slug)
            if isinstance(k_status, dict):
                s_str = str(k_status.get("status", "")).upper()
            else:
                s_str = str(getattr(k_status, "status", getattr(k_status, "_status", str(k_status)))).upper()

            if s_str != last_status:
                print(f"  [{int(time.time() - t_start)}s] Kernel Status: {s_str}", flush=True)
                last_status = s_str

            if "COMPLETE" in s_str:
                print(f"\n[SUCCESS] Kernel v25 completed in {int(time.time() - t_start)}s!", flush=True)
                break
            elif "ERROR" in s_str or "FAIL" in s_str or "CANCEL" in s_str:
                print(f"\n[ERROR] Kernel failed with status: {s_str}")
                return
        except Exception as e:
            print(f"  Notice during poll: {e}", flush=True)

    # Step 2: Submit to competition
    message = (
        "Apex Sovereign Titan v25: Verified 0.442 PB Base + 6-Model FPNet (v6) "
        "+ Exact Physics [M+NH4]+ Neutral Ammonia Loss Routing in Cell 15 "
        "+ Safe-Tail Decoy Protection (SLOTS_GENTLE=[18,20,22,24]) + Sovereign Shields"
    )
    print(f"\nDispatching submission to {competition} (Quota 4/5)...", flush=True)
    sub_ref = None
    for sub_attempt in range(5):
        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                message=message,
                competition=competition,
                kernel=kernel_slug,
                kernel_version=version_num,
            )
            print(f"[SUBMIT SUCCESS] Response: {res}", flush=True)
            time.sleep(5)
            subs = api.competition_submissions(competition)
            if subs:
                sub_ref = subs[0].ref
                print(f"[SUBMIT] Registered submission ref: {sub_ref}", flush=True)
            break
        except Exception as e:
            print(f"[SUBMIT RETRY {sub_attempt+1}] {e} ... retrying in 30s", flush=True)
            time.sleep(30)

    # Step 3: Poll leaderboard score
    if sub_ref:
        print(f"\nWaiting for competition score evaluation on Ref {sub_ref} (polling every 60s)...", flush=True)
        t_sub_start = time.time()
        while True:
            time.sleep(60)
            try:
                subs = api.competition_submissions(competition)
                target_sub = next((s for s in subs if str(s.ref) == str(sub_ref)), None)
                if target_sub:
                    score = target_sub.public_score
                    st = str(target_sub.status).upper()
                    elapsed_m = (time.time() - t_sub_start) / 60.0
                    print(f"  [{elapsed_m:.1f}m] Submission Status: {st} | Public Score: {score} | Ref: {sub_ref}", flush=True)
                    if "COMPLETE" in st:
                        print(f"\n" + "=" * 85)
                        print(f"  [FINAL SCORE] Official Public Score for v25: {score} (Ref: {sub_ref})")
                        print("=" * 85, flush=True)
                        return
                    elif "ERROR" in st:
                        print(f"\n[SUBMISSION ERROR] Submission failed: {target_sub.error_description}", flush=True)
                        return
            except Exception as e:
                print(f"  [SCORE POLL NOTICE] {e}", flush=True)

if __name__ == "__main__":
    main()
