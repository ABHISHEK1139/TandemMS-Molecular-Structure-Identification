import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PULL_DIR = ROOT / "artifacts" / "ref_kernels" / "swarm_frontier_20261214"
BASE_NB = ROOT / "artifacts" / "ref_kernels" / "casmi_20261214" / "3" / "how-to-reach-silver-casmi26-0-532-reproduction.ipynb"

def summarize_nb(nb_path: Path, out_dir: Path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = nb.get("cells", [])
    print(f"\n=== {nb_path.name}: {len(cells)} cells ===")
    for i, c in enumerate(cells):
        src = "".join(c.get("source", []))
        ctype = c.get("cell_type")
        lines = src.splitlines()
        first = lines[0][:100] if lines else ""
        (out_dir / f"cell_{i:02d}.{'py' if ctype=='code' else 'md'}").write_text(src, encoding="utf-8")
        print(f"  [{i:02d}] {ctype:8s} ({len(src):6d} chars, {len(lines):4d} lines) | {first}")

for sub in sorted(PULL_DIR.iterdir()):
    if sub.is_dir():
        meta = sub / "kernel-metadata.json"
        if meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            print(f"\n*** KERNEL {sub.name} ***")
            print("  id:", m.get("id"), "title:", m.get("title"))
            print("  sources:", len(m.get("dataset_sources", [])), m.get("dataset_sources", []))
            print("  kernel_sources:", m.get("kernel_sources", []))
        for ipynb in sorted(sub.glob("*.ipynb")):
            summarize_nb(ipynb, ROOT / "artifacts" / "scratch" / f"nb_{sub.name}")
