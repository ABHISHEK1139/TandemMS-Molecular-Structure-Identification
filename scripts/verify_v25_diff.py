"""Verify that kaggle_v25_kernel/casmi26-v25.ipynb differs from v22 ONLY in Cells [0, 17], and all other 24 cells are 100% byte-for-byte identical."""
import json
import sys

nb22 = json.load(open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb", encoding="utf-8"))
nb25 = json.load(open("kernels/07_pending_and_unsubmitted/kaggle_v25_kernel/casmi26-v25.ipynb", encoding="utf-8"))

assert len(nb22["cells"]) == len(nb25["cells"]), f"Cell count mismatch: {len(nb22['cells'])} vs {len(nb25['cells'])}"

changed = []
for i, (c22, c25) in enumerate(zip(nb22["cells"], nb25["cells"])):
    s22 = "".join(c22["source"])
    s25 = "".join(c25["source"])
    if s22 != s25:
        changed.append(i)
        print(f"Cell {i:02d} changed ({c25['cell_type']}) | v22 len: {len(s22)} | v25 len: {len(s25)}")
    else:
        print(f"Cell {i:02d} byte-identical ({c25['cell_type']})")

print(f"\nTotal changed cells: {changed}")
assert changed == [0, 17], f"Expected only cells [0, 17] changed, but got {changed}!"
print("VERIFICATION SUCCEEDED: 100% byte-for-byte fidelity with v22 across all other 24 cells!")
