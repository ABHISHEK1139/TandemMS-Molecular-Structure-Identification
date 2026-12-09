import json
from pathlib import Path

def analyze_nb(path: Path):
    print("=" * 70)
    print(f"ANALYSIS: {path.name}")
    print("=" * 70)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    cells = nb.get("cells", [])
    print(f"Total cells: {len(cells)}")
    for i, c in enumerate(cells):
        src = "".join(c.get("source", []))
        cell_type = c.get("cell_type", "")
        if cell_type == "markdown":
            lines = [line.strip() for line in src.splitlines() if line.strip()]
            for l in lines[:4]:
                print(f"  [MD c{i}] {l}")
        elif cell_type == "code":
            # Search for interesting variables / functions
            keywords = ["rerank", "network", "gate", "shield", "fox", "neural", "extlib", "score", "lambda", "lam"]
            lower_src = src.lower()
            found = [kw for kw in keywords if kw in lower_src]
            if len(found) >= 3:
                lines = [l for l in src.splitlines() if any(k in l.lower() for k in keywords)]
                print(f"  [CODE c{i}] Keywords: {found[:4]}")
                for l in lines[:5]:
                    print(f"    {l.strip()[:100]}")

for name in ['casmi-fox-analog-propagation.ipynb', 'casmi26-apex-500-sota-dual-neural-dual-mode-v5.ipynb', 'casmi26-0488-rr-gate078.ipynb']:
    p = Path('artifacts/ref_kernels') / name.replace('.ipynb', '') / name
    if p.exists():
        analyze_nb(p)
