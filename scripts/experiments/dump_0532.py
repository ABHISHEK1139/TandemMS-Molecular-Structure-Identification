import base64
import json
import lzma
import re
import zlib
from pathlib import Path

nb_path = Path("artifacts/ref_kernels/casmi_20261214/3/how-to-reach-silver-casmi26-0-532-reproduction.ipynb")
nb = json.loads(nb_path.read_text(encoding="utf-8"))

out_dir = Path("artifacts/scratch/nb_0532_cells")
out_dir.mkdir(parents=True, exist_ok=True)

summary = []
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    ct = cell.get("cell_type")
    decoded = src
    is_compressed = False
    if "b85decode" in src and "lzma" in src:
        # Check if it's the single-payload wrapper
        m = re.search(r"b85decode\('([^']+)'\)", src)
        if m and "_v66ag_public_analog_input" not in src:
            try:
                raw = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8")
                decoded = raw
                is_compressed = True
            except Exception as e:
                decoded = f"# DECODE ERROR: {e}\n" + src
        elif "_v66ag_public_analog_input" in src:
            # Extract dict of embedded files
            embed_dir = out_dir / f"cell_{i:02d}_files"
            embed_dir.mkdir(exist_ok=True)
            matches = re.findall(r"'([^']+)':\s*\('([0-9a-f]{64})',\s*'([^']+)'\)", src)
            extracted = []
            for fname, sha, b85 in matches:
                try:
                    raw = lzma.decompress(base64.b85decode(b85)).decode("utf-8")
                    (embed_dir / fname).write_text(raw, encoding="utf-8")
                    extracted.append(f"{fname} ({len(raw)} chars, {len(raw.splitlines())} lines)")
                except Exception as e:
                    extracted.append(f"{fname} ERROR: {e}")
            decoded = "# Embedded files in cell_32_files/:\n# " + "\n# ".join(extracted)
            is_compressed = True
    elif "zlib.decompress" in src or "b64decode" in src:
        m = re.search(r"['\"]([A-Za-z0-9+/=]{100,})['\"]", src)
        if m:
            try:
                raw = zlib.decompress(base64.b64decode(m.group(1))).decode("utf-8")
                decoded = raw
                is_compressed = True
            except Exception as e:
                decoded = f"# DECODE ERROR: {e}\n" + src

    ext = "md" if ct == "markdown" else "py"
    (out_dir / f"cell_{i:02d}.{ext}").write_text(decoded, encoding="utf-8")
    lines = decoded.splitlines()
    first = lines[0][:90] if lines else ""
    summary.append((i, ct, is_compressed, len(lines), len(decoded), first))

for row in summary:
    print(f"Cell {row[0]:02d} | {row[1]:8s} | comp={str(row[2]):5s} | {row[3]:4d} lines | {row[4]:6d} chars | {row[5]}")
