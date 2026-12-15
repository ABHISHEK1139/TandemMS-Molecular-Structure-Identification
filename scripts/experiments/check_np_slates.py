import json
from collections import Counter
from pathlib import Path

root = Path(".")
rows = json.loads((root / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_text(encoding="utf-8"))["rows"]
specs = json.loads((root / "artifacts/mist_np_gate_20261212/primary_queries.json").read_text(encoding="utf-8"))["rows"]
tail_res = json.loads((root / "artifacts/iter17_tail_20261214/full/result.json").read_text(encoding="utf-8"))
four_orig = json.loads((root / "artifacts/iter17_local_20261214/scores.json").read_text(encoding="utf-8"))
four_ext = json.loads((root / "artifacts/iter17_local_20261214/tail_extension.json").read_text(encoding="utf-8"))

uniq_top25 = {}
uniq_full = {}
all_top25_smis = set()
all_full_smis = set()
for r in rows:
    qk = r["mid"].rsplit("_", 1)[0]
    t25 = (qk, tuple(r["ordered_smiles"][:25]))
    tfull = (qk, tuple(r["ordered_smiles"]))
    uniq_top25.setdefault(t25, len(uniq_top25))
    uniq_full.setdefault(tfull, len(uniq_full))
    all_top25_smis.update(r["ordered_smiles"][:25])
    all_full_smis.update(r["ordered_smiles"])

print("Total rows:", len(rows))
print("Unique top25 slates:", len(uniq_top25), "Unique top25 SMILES:", len(all_top25_smis))
print("Unique full slates:", len(uniq_full), "Unique full SMILES:", len(all_full_smis))

# Check coverage of tail_res, four_orig, four_ext across tiers and d_max
for t in ("DC", "D1", "D2"):
    sub = [r for r in rows if r["tier"] == t]
    n_tail = sum(r["mid"] in tail_res["mapping"] for r in sub)
    n_f4 = sum((r["mid"] in four_orig["mapping"] or r["mid"] in four_ext["mapping"]) for r in sub)
    n_d_lt80 = sum(r["d_max"] < 0.80 for r in sub)
    n_d_80_825 = sum(0.80 <= r["d_max"] < 0.825 for r in sub)
    n_d_ge825 = sum(r["d_max"] >= 0.825 for r in sub)
    print(f"{t}: tail_res={n_tail}, four={n_f4}, d<0.80={n_d_lt80}, 0.80<=d<0.825={n_d_80_825}, d>=0.825={n_d_ge825}")

# Check adducts in primary_queries
adducts = Counter()
pols = Counter()
for sp in specs:
    if sp["included_in_primary_metrics"]:
        for s in sp["spectra"]:
            adducts[s["adduct"]] += 1
            pols["pos" if s["adduct"].endswith("+") else "neg"] += 1
print("Spectrum adducts:", adducts.most_common())
print("Spectrum pols:", pols)
