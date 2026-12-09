import json
from pathlib import Path

def inspect_notebook(dir_name, nb_name):
    p = Path("artifacts/ref_kernels") / dir_name / nb_name
    if not p.exists():
        print(f"File not found: {p}")
        return
    with open(p, encoding="utf-8") as f:
        nb = json.load(f)
    print("=" * 70)
    print(f"KERNEL: {dir_name} ({len(nb.get('cells', []))} cells)")
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if c.get("cell_type") == "markdown":
            for line in src.split("\n"):
                if any(k in line.lower() for k in ["0.498", "0.495", "0.50", "aprior", "uniq", "lotus", "step", "gain"]):
                    print(f"  MD[{i}]: {line[:120]}")
        elif c.get("cell_type") == "code":
            if any(k in src for k in ["APRIOR", "_aprior_", "LOTUS", "_lotus_", "SMAX", "_smax_"]):
                lines = [l.strip() for l in src.split("\n") if l.strip()]
                print(f"  CODE[{i}]: {lines[0][:110] if lines else ''}")

if __name__ == "__main__":
    inspect_notebook("goodpjw2008_enveda-casmi-stack-aprior-uniq-lb-0-498", "enveda-casmi-stack-aprior-uniq-lb-0-498.ipynb")
    inspect_notebook("alexchilton_casmi26-0-498-what-moved-the-board-66-arms", "casmi26-0-498-what-moved-the-board-66-arms.ipynb")
    inspect_notebook("ozertuu_0-498-casmi26-dual-neural-physical-isomer", "0-498-casmi26-dual-neural-physical-isomer.ipynb")
    inspect_notebook("hananfish_casmi26-0498-lotus-verify", "casmi26-0498-lotus-verify.ipynb")
