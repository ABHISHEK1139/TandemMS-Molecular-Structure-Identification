from kaggle.api.kaggle_api_extended import KaggleApi
from pathlib import Path
import zipfile
import csv

api = KaggleApi()
api.authenticate()
out_dir = Path("artifacts/lb_now")
out_dir.mkdir(parents=True, exist_ok=True)
api.competition_leaderboard_download("enveda-CASMI26-molecule-id-mass-spectra", str(out_dir))

zips = list(out_dir.glob("*.zip"))
if zips:
    with zipfile.ZipFile(zips[0]) as zf:
        zf.extractall(out_dir)

csvs = list(out_dir.glob("*.csv"))
if csvs:
    with open(csvs[0], encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        print(f"Total teams on leaderboard: {len(reader)}")
        for i, r in enumerate(reader):
            if "ABHISHEK" in r.get("TeamName", "").upper():
                print(f"FOUND: Rank {i+1} (or {r.get('Rank')}): Team '{r.get('TeamName')}', Score: {r.get('Score')}")

with open(csvs[0], encoding="utf-8") as f:
    reader = list(csv.DictReader(f))
    scores = [float(r["Score"]) for r in reader if r.get("Score")]
    rank_499 = sum(s > 0.499 for s in scores) + 1
    rank_498 = sum(s > 0.498 for s in scores) + 1
    print(f"\n--- LEADERBOARD BRACKETS ---")
    print(f"Score > 0.499 ranks: Rank {rank_499} (Top {rank_499/len(scores)*100:.2f}%)")
    print(f"Score > 0.498 ranks: Rank {rank_498} (Top {rank_498/len(scores)*100:.2f}%)")
