"""Poll both v28 (57258190) and v29 (57259365) until both are scored and print leaderboard updates.
"""
import sys
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    api = KaggleApi()
    api.authenticate()

    targets = {"57258190": "v28 (Dynamic Alpha)", "57259365": "v29 (THEOBROMA + 4-Seed)"}
    completed = {}

    print("=" * 80)
    print("  POLLING SUBMISSIONS v28 & v29 ON KAGGLE")
    print("=" * 80, flush=True)

    for i in range(120):  # Poll up to 60 minutes
        try:
            subs = api.competition_submissions("enveda-CASMI26-molecule-id-mass-spectra")
            for s in subs:
                ref = str(s.ref)
                if ref in targets:
                    status = str(getattr(s, "status", "")).upper()
                    score = getattr(s, "public_score", None) or getattr(s, "publicScore", None)
                    name = targets[ref]

                    if "COMPLETE" in status and ref not in completed:
                        completed[ref] = score
                        print(f"\n[SCORED!] {name} (Ref {ref}) -> OFFICIAL SCORE: {score}", flush=True)
                    elif ref not in completed and (i % 4 == 0):
                        print(f"  [{i*30}s] {name} (Ref {ref}) Status: {status} | Score: {score}", flush=True)

            if len(completed) == len(targets):
                print("\nAll target submissions scored!", flush=True)
                break
        except Exception as e:
            print(f"  Notice: {e}", flush=True)

        time.sleep(30)

    print("\nFinal Results Summary:")
    for ref, score in completed.items():
        print(f"  - {targets[ref]} (Ref {ref}): Score = {score}")

if __name__ == "__main__":
    main()
