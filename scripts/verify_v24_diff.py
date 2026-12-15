"""Verify cell-by-cell diff between v22 and v24 notebooks."""
import json

with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb", "r", encoding="utf-8") as f:
    v22 = json.load(f)

with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v24_kernel/casmi26-v24.ipynb", "r", encoding="utf-8") as f:
    v24 = json.load(f)

assert len(v22["cells"]) == len(v24["cells"]), "Cell count mismatch!"

diff_cells = []
for i, (c22, c24) in enumerate(zip(v22["cells"], v24["cells"])):
    s22 = "".join(c22.get("source", []))
    s24 = "".join(c24.get("source", []))
    if s22 != s24:
        diff_cells.append(i)
        print(f"Cell {i} changed ({c22.get('cell_type')}) | v22 len: {len(s22)} | v24 len: {len(s24)}")
    else:
        print(f"Cell {i} byte-identical ({c22.get('cell_type')})")

print(f"\nTotal changed cells: {diff_cells}")
assert diff_cells == [0, 15], f"Unexpected changed cells: {diff_cells}"
print("VERIFICATION SUCCEEDED: 100% byte-for-byte fidelity with v22 across all other 24 cells!")
