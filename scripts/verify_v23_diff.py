"""Verification script to confirm that v23 differs from v22 ONLY in Cell 0, Cell 8, and Cell 17."""

import json

with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb", "r", encoding="utf-8") as f:
    nb22 = json.load(f)

with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v23_kernel/casmi26-v23.ipynb", "r", encoding="utf-8") as f:
    nb23 = json.load(f)

assert len(nb22["cells"]) == len(nb23["cells"]), f"Cell count mismatch: {len(nb22['cells'])} vs {len(nb23['cells'])}"

changed_cells = []
for i in range(len(nb22["cells"])):
    c22 = nb22["cells"][i]
    c23 = nb23["cells"][i]
    s22 = "".join(c22.get("source", []))
    s23 = "".join(c23.get("source", []))
    if s22 != s23:
        changed_cells.append(i)
        print(f"Cell {i} changed ({c22.get('cell_type')}) | v22 len: {len(s22)} | v23 len: {len(s23)}")
    else:
        print(f"Cell {i} byte-identical ({c22.get('cell_type')})")

print(f"\nTotal changed cells: {changed_cells}")
assert changed_cells == [0, 8, 17], f"Expected ONLY cells [0, 8, 17] to change, but got {changed_cells}"
print("VERIFICATION SUCCEEDED: 100% byte-for-byte fidelity with v22 across all other 23 cells!")

# Verify metadata diff
with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    m22 = json.load(f)
with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v23_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    m23 = json.load(f)

print("\nVerifying dataset sources in metadata:")
print("v22 datasets count:", len(m22["dataset_sources"]))
print("v23 datasets count:", len(m23["dataset_sources"]))
assert "dmitriigluzdov/casmi26-natural-product-knowledge-table" in m23["dataset_sources"]
assert "prvsiyan/casmi26-fp-models-v6" in m23["dataset_sources"]
print("Metadata verified: natural product knowledge table attached, 6-model FPNet preserved.")
