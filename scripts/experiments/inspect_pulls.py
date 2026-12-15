import json
from pathlib import Path

for p in sorted(Path("artifacts/scratch/kaggle_pulls").glob("*/*")):
    if p.suffix == ".ipynb":
        nb = json.loads(p.read_text(encoding="utf-8"))
        print(f"=== {p} ({len(nb['cells'])} cells) ===")
        meta = p.parent / "kernel-metadata.json"
        if meta.is_file():
            m = json.loads(meta.read_text(encoding="utf-8"))
            print("  datasets:", len(m.get("dataset_sources", [])), m.get("dataset_sources", []))
        for i, c in enumerate(nb["cells"]):
            src = "".join(c.get("source", []))
            lines = src.splitlines()
            first = lines[0][:100] if lines else ""
            if c.get("cell_type") == "markdown":
                if i < 4 or "0.5" in src or "LB" in src:
                    print(f"  [MD {i:02d}] ({len(lines)}L) {first}")
            else:
                if any(k in src for k in ["def ", "LB", "0.5", "dreams", "iceberg", "glacier", "vt_", "rank", "swap"]):
                    print(f"  [{i:02d}] ({len(lines)}L) {first}")
