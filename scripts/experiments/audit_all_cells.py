import json, re
from pathlib import Path

files = []
for p in sorted(Path("artifacts/scratch/nb_0532_cells").rglob("*")):
    if p.is_file() and p.name != "cell_07.py":
        files.append((str(p.relative_to("artifacts/scratch/nb_0532_cells")), p.read_text(encoding="utf-8", errors="ignore")))

# Also add frozen notebook cells individually
fnb = json.loads(Path("artifacts/scratch/nb_0532_cells/cell_07_files/frozen_notebook.ipynb").read_text(encoding="utf-8"))
for i, c in enumerate(fnb["cells"]):
    src = "".join(c.get("source", []))
    files.append((f"frozen_cell_{i:02d}", src))

print("=== ALL INPUT PATTERNS ===")
for name, txt in files:
    if name == "cell_07_files\\frozen_notebook.ipynb":
        continue
    hits = []
    for pat in [
        r"(?:glob|rglob|find|_vt_find|_find_dir|_find_file)\(([^)]+)\)",
        r"/kaggle/input/[^\s\'\"\)]+",
        r"['\"]([^'\"]*(?:parquet|pt|npy|npz|json|pkl|txt|whl|csv|tsv)[^'\"]*)['\"]",
    ]:
        for m in re.finditer(pat, txt):
            s = m.group(0)
            if any(k in s for k in ["casmi", "vt_", "extlib", "fr3", "dreams", "iceberg", "glacier", "v10", "v11", "v9", "v7", "v2", "x1full", "neon", "massbank", "catalogue", "pubchem", "natural-product", "fold-safe", "v80", "v4g", "lotus", "fam_"]):
                hits.append(s[:120])
    if hits:
        print(f"[{name}]")
        for h in sorted(set(hits))[:30]:
            print("  ", h)
