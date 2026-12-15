"""Verification script to confirm that v19 differs from v17 ONLY in Cell 0 and Cell 25."""

import json

with open("kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel/casmi26-v17.ipynb", "r", encoding="utf-8") as f:
    nb17 = json.load(f)

with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v19_kernel/casmi26-v19.ipynb", "r", encoding="utf-8") as f:
    nb19 = json.load(f)

assert len(nb17["cells"]) == len(nb19["cells"]), f"Cell count mismatch: {len(nb17['cells'])} vs {len(nb19['cells'])}"

changed_cells = []
for i in range(len(nb17["cells"])):
    c17 = nb17["cells"][i]
    c19 = nb19["cells"][i]
    s17 = "".join(c17.get("source", []))
    s19 = "".join(c19.get("source", []))
    if s17 != s19:
        changed_cells.append(i)
        print(f"Cell {i} changed ({c17.get('cell_type')}) | v17 len: {len(s17)} | v19 len: {len(s19)}")
    else:
        print(f"Cell {i} byte-identical ({c17.get('cell_type')})")

print(f"\nTotal changed cells: {changed_cells}")
assert changed_cells == [0, 25], f"Expected ONLY cells [0, 25] to change, but got {changed_cells}"
print("VERIFICATION SUCCEEDED: 100% byte-for-byte fidelity with v17 across cells 1-24!")
