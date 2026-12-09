import json
from pathlib import Path

def inspect_cell_code(nb_path, cell_indices):
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    cells = nb.get("cells", [])
    for idx in cell_indices:
        if idx < len(cells):
            src = "".join(cells[idx].get("source", []))
            print(f"--- {nb_path.name} | Cell {idx} ---")
            for line in src.splitlines()[:50]:
                print(line)
            print("\n")

inspect_cell_code(
    Path("artifacts/ref_kernels/casmi-fox-analog-propagation/casmi-fox-analog-propagation.ipynb"),
    [3, 16, 17, 22, 23]
)
