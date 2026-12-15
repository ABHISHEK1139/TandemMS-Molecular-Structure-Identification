import json
import pathlib
import pickle

root = pathlib.Path(".")
with open(root / "artifacts/timstoof_holdout/cand_top50_cache.pkl", "rb") as f:
    c = pickle.load(f)
print("cand_top50 len:", len(c))
r0 = c[0]
for k, v in r0.items():
    print(" ", k, type(v).__name__, len(v) if hasattr(v, "__len__") else v)

tail_res = json.loads((root / "artifacts/iter17_tail_20261214/full/result.json").read_text(encoding="utf-8"))
print("tail_res mapping len:", len(tail_res["mapping"]), "recorded len:", len(tail_res["recorded"]))
print("tail_res channels:", list(next(iter(tail_res["recorded"].values()))["channels"].keys()))

four_orig = json.loads((root / "artifacts/iter17_local_20261214/scores.json").read_text(encoding="utf-8"))
four_ext = json.loads((root / "artifacts/iter17_local_20261214/tail_extension.json").read_text(encoding="utf-8"))
print("four_orig mapping:", len(four_orig["mapping"]), "four_ext mapping:", len(four_ext["mapping"]))

feas = json.loads((root / "artifacts/validation/timstof_training_feasibility_20261212.json").read_text(encoding="utf-8"))
print("feas keys:", list(feas.keys()))
for k, v in feas.items():
    if k != "np_exclusion":
        print(" ", k, ":", str(v)[:300])
