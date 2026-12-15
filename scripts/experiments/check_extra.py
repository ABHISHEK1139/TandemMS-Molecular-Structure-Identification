import json
from pathlib import Path

# 1. Check pulled notebooks
for sub in ["youdian1s_adduct_unlock", "dennis6886_nb", "kozykappa_527"]:
    d = Path("artifacts/scratch/kaggle_pulls") / sub
    for p in d.glob("*.ipynb"):
        nb = json.loads(p.read_text(encoding="utf-8"))
        print(f"=== {p} ({len(nb['cells'])} cells) ===")
        print("MD0:", "".join(nb["cells"][0]["source"])[:500])
        for i in range(max(0, len(nb["cells"]) - 6), len(nb["cells"])):
            src = "".join(nb["cells"][i]["source"])
            first = src.splitlines()[0][:100] if src else ""
            print(f"  [{i:02d}] ({nb['cells'][i]['cell_type']}, {len(src.splitlines())}L): {first}")

# 2. Check existing validation JSONs for v100-v163, fp_scorer_benchmark, etc.
print("\n=== RELEVANT VALIDATION ARTIFACTS ===")
for p in sorted(Path("artifacts/validation").glob("*.json")):
    nm = p.name
    if any(k in nm for k in ["fp_scorer", "extlib", "v15", "v14", "v13", "v10", "v16", "dreams", "x1full", "vt", "oracle", "coverage"]):
        print(" ", nm, f"({p.stat().st_size} bytes)")
