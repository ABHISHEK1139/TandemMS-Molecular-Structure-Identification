"""Poll Kaggle submissions 58088887 (v78) and 58089242 (v79) until completion and record final scores."""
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
REFS = {
    58088887: "v78 (CrossModalRerankerV2.1 SOTA)",
    58089242: "v79 (Frontier Three-Way Synergy SOTA)",
}

def main():
    import kaggle
    api = kaggle.KaggleApi()
    api.authenticate()

    print(f"[{datetime.now(timezone.utc).isoformat()}] Starting submission polling for refs: {list(REFS.keys())}", flush=True)

    results = {}
    start_time = time.time()
    max_wait = 70 * 60  # 70 minutes max wait

    while time.time() - start_time < max_wait:
        try:
            subs = api.competition_submissions(COMPETITION)
            sub_map = {s.ref: s for s in subs}
            all_done = True

            for ref, name in REFS.items():
                s = sub_map.get(ref)
                if not s:
                    print(f"Ref {ref} ({name}) not found in recent submissions list!", flush=True)
                    continue

                status_str = str(s.status)
                score_str = str(s.public_score) if s.public_score is not None else "N/A"
                print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {name} (ref {ref}): {status_str} | Score: {score_str}", flush=True)

                if "PENDING" in status_str:
                    all_done = False
                else:
                    results[ref] = {
                        "name": name,
                        "status": status_str,
                        "public_score": s.public_score,
                        "description": s.description,
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                    }

            if all_done and len(results) == len(REFS):
                print(f"\n[{datetime.now(timezone.utc).isoformat()}] ALL SUBMISSIONS COMPLETED EVALUATION!", flush=True)
                break

        except Exception as e:
            print(f"Warning: polling exception: {e}", flush=True)

        time.sleep(30)

    # Fetch new leaderboard rank
    lb_rank = "UNKNOWN"
    lb_score = "UNKNOWN"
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
                            print(f"Leaderboard Standing: Rank {lb_rank}, Score {lb_score}", flush=True)
                            break
    except Exception as e:
        print(f"Warning: could not fetch leaderboard: {e}", flush=True)

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "competition": COMPETITION,
        "team_name": "ABHISHEK KUMAR",
        "leaderboard_rank": lb_rank,
        "leaderboard_score": lb_score,
        "submissions": results,
    }

    out_file = ROOT / "artifacts" / "validation" / "today_submissions_v78_v79.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved submission results summary to {out_file}", flush=True)
    print("=" * 60, flush=True)
    for ref, res in results.items():
        print(f"  {res['name']} (Ref {ref}): Public Score = {res['public_score']} ({res['status']})")
    print(f"  Leaderboard: Rank {lb_rank} (Score: {lb_score})")
    print("=" * 60, flush=True)

if __name__ == "__main__":
    main()
