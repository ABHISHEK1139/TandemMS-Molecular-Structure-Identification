import json

with open("kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel/casmi26-v17.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

import sys
sys.stdout.reconfigure(encoding="utf-8")

for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    lines = src.splitlines()
    header = lines[0] if lines else "EMPTY"
    ct = c["cell_type"]
    print(f"Cell {i:02d} [{ct:4s}]: {len(lines):4d} lines | {header[:90]}")
