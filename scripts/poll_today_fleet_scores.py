"""Poll all 5 submissions of today until evaluation completes and log leaderboard standings."""
import io
import json
import os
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

TODAY_REFS = {
    58114042: "Apex SOTA v81 (Gated Neural Leader Promotion)",
    58114064: "Apex SOTA v80 (Pure Reranker + Base Prior + Sovereign Shield)",
    58114604: "Apex SOTA v83 (Frontier Quad Synergy SOTA)",
    58114702: "Apex SOTA v82 (Same-Formula Isomer Tournament)",
    58115248: "Apex SOTA v84 (Grand Sovereign Consensus)",
}

def main():
    import kaggle
    api = kaggle.KaggleApi()
    api.authenticate()

    print("=" * 80, flush=True)
    print("  POLLING TODAY'S 5 CASMI 2026 SUBMISSIONS UNTIL SCORING COMPLETION", flush=True)
    print(f"  Target: {COMPETITION}", flush=True)
    print(f"  Start: {datetime.now(timezone.utc).isoformat()}", flush=True)
    print("=" * 80, flush=True)

    results = {}
    start_time = time.time()
    max_wait = 90 * 60  # 90 minutes

    while time.time() - start_time < max_wait:
        try:
            subs = api.competition_submissions(COMPETITION)
            sub_map = {s.ref: s for s in subs}
            all_done = True
            elapsed_min = (time.time() - start_time) / 60.0

            for ref, name in TODAY_REFS.items():
                s = sub_map.get(ref)
                if not s:
                    continue

                status_str = str(s.status)
                score_str = str(s.public_score) if s.public_score is not None else "PENDING"
                
                if "PENDING" in status_str:
                    all_done = False
                elif ref not in results:
                    print(f"\n>>> [{datetime.now(timezone.utc).strftime('%H:%M:%S')}] SUBMISSION SCORED: {name} (Ref {ref}) -> PUBLIC SCORE: {score_str} <<<", flush=True)
                    results[ref] = {
                        "name": name,
                        "status": status_str,
                        "public_score": s.public_score,
                        "description": s.description,
                        "date": str(s.date),
                    }

            pending_count = len(TODAY_REFS) - len(results)
            print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] [{elapsed_min:4.1f}m] Progress: {len(results)}/5 complete ({pending_count} evaluating)...", flush=True)

            if all_done and len(results) == len(TODAY_REFS):
                print(f"\n[{datetime.now(timezone.utc).isoformat()}] ALL 5 SUBMISSIONS COMPLETED EVALUATION!", flush=True)
                break

        except Exception as e:
            print(f"Warning: polling exception: {e}", flush=True)

        time.sleep(30)

    # Fetch updated leaderboard
    lb_rank, lb_score = "UNKNOWN", "UNKNOWN"
    try:
        os.makedirs(ROOT / "scratch", exist_ok=True)
        api.competition_leaderboard_download(COMPETITION, str(ROOT / "scratch"))
        zip_path = ROOT / "scratch" / f"{COMPETITION}.zip"
        if zip_path.is_file():
            with zipfile.ZipFile(zip_path) as z:
                first_file = z.namelist()[0]
                with z.open(first_file) as f:
                    import csv
                    reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
                    header = next(reader)
                    for row in reader:
                        if "ABHISHEK" in str(row).upper():
                            lb_rank = row[0]
                            lb_score = row[4]
                            break
    except Exception as e:
        print(f"Warning: leaderboard fetch exception: {e}", flush=True)

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "competition": COMPETITION,
        "team_name": "ABHISHEK KUMAR",
        "leaderboard_rank": lb_rank,
        "leaderboard_score": lb_score,
        "submissions": results,
    }

    out_file = ROOT / "artifacts/validation/today_5_submissions_final_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80, flush=True)
    print("  TODAY'S 5-SUBMISSION FINAL CAMPAIGN RESULTS", flush=True)
    print("=" * 80, flush=True)
    for ref, res in results.items():
        print(f"  {res['name']} (Ref {ref}): Public Score = {res['public_score']}")
    print(f"  Final Leaderboard Standing: Rank {lb_rank} (Score: {lb_score})")
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()
