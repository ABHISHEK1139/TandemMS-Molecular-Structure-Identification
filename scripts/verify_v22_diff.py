"""Verification script to confirm that v22 differs from v20 ONLY in Cell 0 and Cell 6."""

import json

with open("kernels/04_strong_private_0.355_to_0.359/kaggle_v20_kernel/casmi26-v20.ipynb", "r", encoding="utf-8") as f:
    nb20 = json.load(f)

with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb", "r", encoding="utf-8") as f:
    nb22 = json.load(f)

assert len(nb20["cells"]) == len(nb22["cells"]), f"Cell count mismatch: {len(nb20['cells'])} vs {len(nb22['cells'])}"

changed_cells = []
for i in range(len(nb20["cells"])):
    c20 = nb20["cells"][i]
    c22 = nb22["cells"][i]
    s20 = "".join(c20.get("source", []))
    s22 = "".join(c22.get("source", []))
    if s20 != s22:
        changed_cells.append(i)
        print(f"Cell {i} changed ({c20.get('cell_type')}) | v20 len: {len(s20)} | v22 len: {len(s22)}")
    else:
        print(f"Cell {i} byte-identical ({c20.get('cell_type')})")

print(f"\nTotal changed cells: {changed_cells}")
assert changed_cells == [0, 6], f"Expected ONLY cells [0, 6] to change, but got {changed_cells}"
print("VERIFICATION SUCCEEDED: 100% byte-for-byte fidelity with v20 across cells 1-5 and 7-25!")

# Verify metadata diff
with open("kernels/04_strong_private_0.355_to_0.359/kaggle_v20_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    m20 = json.load(f)
with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    m22 = json.load(f)

print("\nVerifying dataset sources in metadata:")
print("v20 datasets:", m20["dataset_sources"])
print("v22 datasets:", m22["dataset_sources"])
assert "prvsiyan/casmi26-fp-models-v6" in m22["dataset_sources"]
assert "prvsiyan/casmi26-fp-models-v2" not in m22["dataset_sources"]
print("Metadata dataset source verified: prvsiyan/casmi26-fp-models-v6 attached, v2 detached.")
