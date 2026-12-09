import json
from pathlib import Path

p = Path("artifacts/ref_kernels/casmi-fox-analog-propagation/casmi-fox-analog-propagation.ipynb")
with open(p, "r", encoding="utf-8") as f:
    nb = json.load(f)

for i, cell in enumerate(nb.get("cells", [])):
    src = "".join(cell.get("source", []))
    if "MASS_LEAD_OFF" in src or "_RR8_OVERLAY" in src or "v8 isomer reranker" in src.lower():
        print(f"=== Cell {i} ({cell.get('cell_type')}) ===")
        for line in src.splitlines()[:60]:
            print(line)
        print("\n" + "="*50 + "\n")
