from pathlib import Path
import json, re

# Check frozen_26..53 and cell_02..41 for every toggle, weight, cap, and dataset
c02 = Path("artifacts/scratch/nb_0532_cells/cell_02.py").read_text(encoding="utf-8")
print("=== CELL 02 KEY FLAGS ===")
for ln in c02.splitlines():
    s = ln.strip()
    if s and not s.startswith("#") and "=" in s:
        print(" ", s[:120])

# Check cell_12 (PROVENANCE)
c12 = Path("artifacts/scratch/nb_0532_cells/cell_12.py").read_text(encoding="utf-8")
print(f"\n=== CELL 12 (PROVENANCE, {len(c12.splitlines())}L) ===")
print(c12[:600])

# Check cell_17 (Dual-Mode Mass Sync)
c17 = Path("artifacts/scratch/nb_0532_cells/cell_17.py").read_text(encoding="utf-8")
print(f"\n=== CELL 17 (Dual-Mode Mass Sync, {len(c17.splitlines())}L) ===")
print(c17[:600])

# Check cell_34_files/vt_runner.py & vt_core.py for disabled VT features
vt_c = Path("artifacts/scratch/nb_0532_cells/cell_34_files/vt_core.py").read_text(encoding="utf-8")
print(f"\n=== VT_CORE config keys ===")
for pat in ["ERR_LO", "ERR_HI", "W_TF", "W_NP", "K =", "SKIP_PC", "NB", "TAX", "PS", "EXTRA", "LP_PATH", "NPL", "NFP", "NO_BASE"]:
    hits = [ln.strip() for ln in vt_c.splitlines() if pat in ln]
    if hits:
        print(f"  {pat}: {hits[0][:110]}")

# Check which datasets in kernel-metadata.json are used by which cell and what parts are unused
# Specifically check: casmi26-dreamsfp-d2, casmi26-scorer-v2-model, casmi-scorer-x1full, casmi26-vt0, casmi26-vtlp, casmi26-vtpid,
# casmi26-natural-product-knowledge-table, casmi26-pubchem-popularity-prior, casmi26-extlib-gnps-full,
# casmi-2026-spectral-library-massbankharmonized, casmi26-fr3to25-clean, casmi26-fold-safe-fpnet,
# casmi26-scorer-train-v80, casmi-spectrum-model-v1, catalogue-experiment-saner, casmi26-neon-3neural-scorers,
# casmi26-scorer-v7-xinst, casmi26-scorer-v7-crossphys, casmi26-scorer-v9-fwdfrag, casmi26-scorer-v10-fwdfrag,
# casmi26-scorer-v11-isomercross, casmi26-iceberg, casmi26-glacier, casmi26-natural-product-panel-benchmark,
# casmi26-attributed-v4g-reproduction-assets
print("\n=== CHECKING SPECIFIC FILES IN FROZEN NOTEBOOK FOR catalogue-experiment-saner & fold-safe-fpnet & dreams ===")
fnb = json.loads(Path("artifacts/scratch/nb_0532_cells/cell_07_files/frozen_notebook.ipynb").read_text(encoding="utf-8"))
for idx, c in enumerate(fnb["cells"]):
    src = "".join(c.get("source", []))
    for kw in ["catalogue", "saner", "fpnet_fold0", "dreams", "v80", "v2-model", "v2_model", "x1full", "fpnet_full1", "chebi", "pubchemlite"]:
        if kw in src.lower():
            print(f"  frozen[{idx:02d}] ({c['cell_type']}) has {kw!r}")
