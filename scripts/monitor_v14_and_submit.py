"""Monitor Kaggle Kernel v14, dispatch competition submission, and poll official leaderboard score."""
import time
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    api = KaggleApi()
    api.authenticate()
    kernel_slug = "abhishek6545/casmi26-apex-sovereign-titan-v14"
    comp_slug = "enveda-CASMI26-molecule-id-mass-spectra"
    version_num = 1

    print(f"Monitoring Kaggle Kernel: {kernel_slug} (Target Version: {version_num})...", flush=True)
    start_time = time.time()
    last_status = None
    last_ping_time = time.time()

    while True:
        try:
            status_info = api.kernels_status(kernel_slug)
            status = status_info.get("status") if isinstance(status_info, dict) else getattr(status_info, "status", str(status_info))
            status_str = str(status).upper()
            elapsed_m = (time.time() - start_time) / 60.0

            # State transition or periodic 20-min ping
            if status_str != last_status or (time.time() - last_ping_time >= 1200):
                print(f"[{elapsed_m:.1f}m] Kernel status: {status_str} (previous: {last_status})", flush=True)
                last_status = status_str
                last_ping_time = time.time()

            if "COMPLETE" in status_str:
                print(f"\n[SUCCESS] Kernel run completed in {elapsed_m:.1f} minutes!", flush=True)
                time.sleep(5)

                # Submit to competition
                message = f"Apex Sovereign Titan v14: 4-Seed Engine 2 + Adduct Reconciliation + PoolPop 0.25 + Formula Diversification + MassBank 15ppm + Sovereign Shields (v{version_num})"
                print(f"Submitting version {version_num} to competition: {comp_slug}...", flush=True)
                try:
                    res = api.competition_submit_code(
                        file_name="submission.csv",
                        message=message,
                        competition=comp_slug,
                        kernel=kernel_slug,
                        kernel_version=version_num,
                    )
                    print(f"[SUBMIT] Submission dispatched successfully: {res}", flush=True)
                except Exception as e:
                    print(f"[SUBMIT ERROR] {e}", flush=True)

                print("Waiting for competition score evaluation (polling every 60s)...", flush=True)
                sub_start = time.time()
                last_sub_ping = time.time()
                while time.time() - sub_start < 5400: # 90 min max
                    time.sleep(30)
                    subs = api.competition_submissions(comp_slug)
                    if subs:
                        latest = subs[0]
                        score = latest.public_score
                        st = str(latest.status).upper()
                        if time.time() - last_sub_ping >= 300 or "COMPLETE" in st or "ERROR" in st:
                            print(f"  Submission Status: {st} | Public Score: {score} | Ref: {latest.ref}", flush=True)
                            last_sub_ping = time.time()
                        if "COMPLETE" in st:
                            print(f"\n[FINAL SCORE] Official Public Score for v{version_num}: {score} (Ref: {latest.ref})", flush=True)
                            return
                        elif "ERROR" in st:
                            print(f"\n[SUBMISSION ERROR] Submission failed with status: {st}", flush=True)
                            return
                return

            elif "ERROR" in status_str or "CANCELLED" in status_str:
                print(f"\n[FAILURE] Kernel terminated with status: {status_str}", flush=True)
                return

        except Exception as e:
            print(f"[POLL ERROR] {e}", flush=True)

        time.sleep(30)

if __name__ == "__main__":
    main()
