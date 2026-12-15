import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PULL_DIR = ROOT / "artifacts" / "ref_kernels" / "swarm_frontier_20261214"
S = ROOT / "artifacts" / "scratch"

for name in ("banany338_0532", "guiwuer_535", "raunakdey07_msr"):
    sub = PULL_DIR / name
    meta = json.loads((sub / "kernel-metadata.json").read_text(encoding="utf-8"))
    print(f"\n*** {name}: {meta.get('id')} | {meta.get('title')} ***")
    print("  sources:", len(meta.get("dataset_sources", [])), meta.get("dataset_sources", []))
    for ip in sorted(sub.glob("*.ipynb")):
        nb = json.loads(ip.read_text(encoding="utf-8"))
        out_dir = S / f"nb_{name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"  notebook {ip.name}: {len(nb['cells'])} cells")
        for i, c in enumerate(nb["cells"]):
            src = "".join(c.get("source", []))
            ctype = c.get("cell_type")
            (out_dir / f"cell_{i:02d}.{'py' if ctype=='code' else 'md'}").write_text(src, encoding="utf-8")
            first = src.splitlines()[0][:100] if src.splitlines() else ""
            # Print markdown or last 12 cells or anything mentioning new ideas
            if ctype == "markdown" or i >= len(nb["cells"]) - 12 or any(k in src for k in ("fiora", "FIORA", "extlib2", "EXTLIB2", "nlrrf", "NLRRF", "535", "532", "adjudic", "x1full")):
                print(f"    [{i:02d}] {ctype:8s} ({len(src):6d} ch) | {first}")

# Check swx7ppj_541 cell_31.py format
c31 = (S / "nb_swx7ppj_541" / "cell_31.py").read_text(encoding="utf-8")
print("\n=== swx7ppj cell_31.py preview ===")
print(c31[:600])
print("contains e1_frozen:", "e1_frozen" in c31, "contains spectrum:", "spectrum" in c31)
