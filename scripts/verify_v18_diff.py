import json
import sys
sys.stdout.reconfigure(encoding="utf-8")

with open("kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel/casmi26-v17.ipynb", "r", encoding="utf-8") as f:
    nb17 = json.load(f)

with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v18_kernel/casmi26-v18.ipynb", "r", encoding="utf-8") as f:
    nb18 = json.load(f)

assert len(nb17["cells"]) == len(nb18["cells"]), f"Cell count mismatch: {len(nb17['cells'])} vs {len(nb18['cells'])}"

print(f"Comparing {len(nb17['cells'])} cells:")
diff_cells = []
for i in range(len(nb17["cells"])):
    s17 = "".join(nb17["cells"][i]["source"])
    s18 = "".join(nb18["cells"][i]["source"])
    if s17 != s18:
        diff_cells.append(i)
        print(f"  Cell {i:02d} [{nb18['cells'][i]['cell_type']}]: CHANGED ({len(s17)} -> {len(s18)} chars)")
    else:
        print(f"  Cell {i:02d} [{nb18['cells'][i]['cell_type']}]: IDENTICAL ({len(s17)} chars)")

print(f"\nTotal changed cells: {diff_cells}")
assert diff_cells == [0, 19, 23, 24], f"Unexpected changed cells: {diff_cells}"
print("VERIFICATION SUCCESSFUL: Exactly the 4 intended cells were modified (Cell 0 header, Cell 19 fusion, Cell 23 metric fusion, Cell 24 consensus backfill). Cell 6 is preserved in-distribution.")
