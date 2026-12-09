import json
from pathlib import Path

def print_nb_summary(name):
    p = Path("artifacts/ref_kernels") / name / f"{name}.ipynb"
    if not p.exists():
        return
    with open(p, "r", encoding="utf-8") as f:
        nb = json.load(f)
    print(f"=== {name} ===")
    cells = nb.get("cells", [])
    for i, c in enumerate(cells):
        src = "".join(c.get("source", []))
        if any(w in src.lower() for w in ["rerank_gate", "formula", "gate", "lambda", "lam ="]):
            print(f"Cell {i} ({c.get('cell_type')}):")
            for line in src.splitlines()[:25]:
                print("  ", line)

print_nb_summary("casmi26-0488-rr-gate078")
