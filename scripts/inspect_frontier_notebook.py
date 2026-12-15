"""Extract notebook code for static audit without executing any notebook cells."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import lzma
from pathlib import Path


def extract_source(source: str) -> str:
    if "_v66ag_body =" not in source:
        return source
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "b85decode" and len(node.args) == 1:
                packed = ast.literal_eval(node.args[0])
                return lzma.decompress(base64.b85decode(packed)).decode("utf-8")
    raise ValueError("Packed notebook cell has no literal base85 payload")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    nb = json.loads(args.notebook.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        raw = cell["source"]
        source = raw if isinstance(raw, str) else "".join(raw)
        source = extract_source(source)
        path = args.output / f"cell_{index:02d}.py"
        path.write_text(source, encoding="utf-8")
        manifest.append({"index": index, "path": str(path), "lines": len(source.splitlines()),
                         "sha256": hashlib.sha256(source.encode()).hexdigest(),
                         "first_line": source.splitlines()[0] if source else ""})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
