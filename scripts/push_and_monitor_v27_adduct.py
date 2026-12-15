"""Push and monitor CASMI26 Apex Sovereign Titan v27 (Adduct-Aware Fragmentation) on Kaggle GPU.
Dispatches Quota 1/5 upon kernel completion and polls official leaderboard score.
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
    print("  CASMI 2026: DISPATCHING KERNEL v27 (ADDUCT-AWARE FRAGMENTATION RECOVERY)")
    print("=" * 85, flush=True)

    api = KaggleApi()
    api.authenticate()

    kernel_dir = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v27_kernel"
    kernel_slug = "abhishek6545/casmi26-apex-sovereign-titan-v27-adduct-frag"
    competition = "enveda-CASMI26-molecule-id-mass-spectra"
    version_num = 1

    print(f"Pushing kernel from {kernel_dir} to {kernel_slug}...", flush=True)
    res = api.kernels_push(str(kernel_dir))
    print(f"Kernel push response: {res}", flush=True)

    t_start = time.time()
    last_status = ""
    print("Monitoring kernel execution (polling every 60s)...", flush=True)

    last_print = time.time()
    for attempt in range(120):  # Poll up to 120 minutes
        time.sleep(60)
        try:
            k_status = api.kernels_status(kernel_slug)
            if isinstance(k_status, dict):
                s_str = str(k_status.get("status", "")).upper()
            else:
                s_str = str(getattr(k_status, "status", getattr(k_status, "_status", str(k_status)))).upper()

            if s_str != last_status or (time.time() - last_print >= 180):
                print(f"  [{int(time.time() - t_start)}s] Kernel Status: {s_str}", flush=True)
                last_status = s_str
                last_print = time.time()

            if "COMPLETE" in s_str:
                print(f"\n[SUCCESS] Kernel v27 completed in {int(time.time() - t_start)}s!", flush=True)
                break
            elif "ERROR" in s_str or "FAIL" in s_str or "CANCEL" in s_str:
                print(f"\n[ERROR] Kernel failed with status: {s_str}")
                return
        except Exception as e:
            print(f"  Notice during poll: {e}", flush=True)

    # Step 2: Submit to competition
    message = (
        "Apex Sovereign Titan v27: Verified 0.442 PB Base + 6-Model FPNet (v6) "
        "+ Adduct-Aware MetFrag Fragmentation in Cell 6 (np.maximum(F1,F2)) "
        "+ Safe-Tail Decoy Protection (SLOTS_GENTLE=[18,20,22,24]) + Sovereign Shields"
    )
    print(f"\nDispatching submission to {competition} (Quota 1/5 today)...", flush=True)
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
            print(f"Submit response: {res}")
            sub_ref = getattr(res, "ref", None) or getattr(res, "id", None) or str(res)
            print(f"[SUCCESS] Dispatched submission ref: {sub_ref}")
            break
        except Exception as e:
            print(f"Submit attempt {sub_attempt+1} failed: {e}")
            time.sleep(15)

    if not sub_ref:
        print("[ERROR] Failed to obtain submission ref. Checking recent submissions...")
        subs = api.competition_submissions(competition)
        if subs:
            sub_ref = subs[0].ref
            print(f"Found latest submission ref: {sub_ref}")
        else:
            print("No submissions found.")
            return

    # Step 3: Monitor submission scoring
    print("\n" + "=" * 85)
    print(f"  MONITORING SUBMISSION {sub_ref} (POLLING EVERY 120s)")
    print("=" * 85, flush=True)

    t_sub_start = time.time()
    last_sub_status = ""
    for attempt in range(120):  # 4 hours max
        time.sleep(120)
        try:
            subs = api.competition_submissions(competition)
            matched = [s for s in subs if str(getattr(s, "ref", "")) == str(sub_ref)]
            if not matched:
                matched = [subs[0]] if subs else []

            if matched:
                target_sub = matched[0]
                status = getattr(target_sub, "status", "UNKNOWN")
                public_score = getattr(target_sub, "publicScore", None)

                if status != last_sub_status or (time.time() - t_sub_start) % 600 < 120:
                    print(f"  [{int(time.time() - t_sub_start)}s] Ref: {sub_ref} | Status: {status} | Score: {public_score}", flush=True)
                    last_sub_status = status

                if status == "complete":
                    print("\n" + "=" * 85)
                    print(f"  [EVALUATION COMPLETE] v27 PUBLIC LB SCORE: {public_score}")
                    print("=" * 85)
                    try:
                        score_val = float(public_score)
                        delta = score_val - 0.442
                        print(f"  Delta vs 0.442 PB: {delta:+.4f}")
                        if delta > 0:
                            print(f"  >>> NEW PERSONAL BEST: {score_val:.4f} (PROMOTED) <<<")
                        elif delta == 0:
                            print(f"  >>> TIES PERSONAL BEST: {score_val:.4f} <<<")
                        else:
                            print(f"  >>> REGRESSION: {score_val:.4f} (REJECTED) <<<")
                    except Exception:
                        pass
                    return
                elif status in ["error", "failed", "canceled"]:
                    print(f"\n[ERROR] Submission {sub_ref} failed with status: {status}")
                    return
        except Exception as e:
            print(f"  Notice during scoring poll: {e}", flush=True)

if __name__ == "__main__":
    main()
