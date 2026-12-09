import json
from pathlib import Path

def inspect_kernel(folder_path):
    p = Path(folder_path)
    print(f"\n=================== INSPECTING {p.name} ===================")
    ipynbs = list(p.glob("*.ipynb"))
    if not ipynbs:
        print("No .ipynb found!")
        return
    nb_file = ipynbs[0]
    print(f"Notebook: {nb_file.name}")
    nb = json.load(open(nb_file, encoding="utf-8"))
    print(f"Total cells: {len(nb.get('cells', []))}")
    for i, c in enumerate(nb.get("cells", [])):
        src = "".join(c.get("source", []))
        lines = [l for l in src.splitlines() if l.strip()]
        first = lines[0][:85] if lines else "<empty>"
        print(f"Cell {i:02d} ({c.get('cell_type'):4s}): {first}")
        
    metas = list(p.glob("*meta*.json"))
    if metas:
        print("\nMetadata:")
        meta = json.load(open(metas[0], encoding="utf-8"))
        print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    inspect_kernel("artifacts/ref_kernels/kozykappa_casmi26-lb-0-505")
    inspect_kernel("artifacts/ref_kernels/ishankarnick_casmi26-lb-0-509-47-7m-virtual-natural-products")
