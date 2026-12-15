import json
from pathlib import Path

# 1. Unpack cell_07.py MODULES and FROZEN_B64
c7_path = Path("artifacts/scratch/nb_0532_cells/cell_07.py")
ns = {}
exec(c7_path.read_text(encoding="utf-8"), ns)
c7_dir = Path("artifacts/scratch/nb_0532_cells/cell_07_files")
c7_dir.mkdir(exist_ok=True)
for k, v in ns.get("MODULES", {}).items():
    (c7_dir / k).write_text(v, encoding="utf-8")
    print(f"cell_07 MODULE: {k} ({len(v)} chars, {len(v.splitlines())} lines)")
if "FROZEN_B64" in ns:
    import base64
    fb = base64.b64decode(ns["FROZEN_B64"]).decode("utf-8")
    (c7_dir / "frozen_notebook.ipynb").write_text(fb, encoding="utf-8")
    fnb = json.loads(fb)
    print(f"cell_07 FROZEN_B64: {len(fnb['cells'])} cells")
    for idx, c in enumerate(fnb["cells"]):
        src = "".join(c.get("source", []))
        first = src.splitlines()[0][:80] if src.splitlines() else ""
        print(f"  frozen cell {idx:02d} ({c.get('cell_type')}, {len(src.splitlines())}L): {first}")

# 2. Check dataset usage across ALL cells 0..42 + unpacked subfiles
meta = json.loads(Path("artifacts/kaggle_v163_kernel/kernel-metadata.json").read_text(encoding="utf-8"))
ds_list = meta["dataset_sources"] + meta.get("kernel_sources", [])
all_texts = {}
for p in sorted(Path("artifacts/scratch/nb_0532_cells").rglob("*")):
    if p.is_file():
        all_texts[str(p.relative_to("artifacts/scratch/nb_0532_cells"))] = p.read_text(encoding="utf-8", errors="ignore")

print("\n=== DATASET USAGE MAP ===")
for ds in ds_list:
    slug = ds.split("/")[-1]
    hits = [name for name, txt in all_texts.items() if slug in txt]
    print(f"  {ds:55s} -> {hits}")
