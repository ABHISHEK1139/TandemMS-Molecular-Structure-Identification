import base64, json, re, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "artifacts" / "scratch"

def unpack_all(d: Path):
    hits = {}
    for p in sorted(d.glob("cell_*.py")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        texts = [("raw:" + p.name, txt)]
        # Decode zlib+b64 blobs
        for k, b in enumerate(re.findall(r"['\"]([A-Za-z0-9+/=]{200,})['\"]", txt)):
            try:
                dec = zlib.decompress(base64.b64decode(b)).decode("utf-8", errors="replace")
                texts.append((f"dec:{p.name}:{k}", dec))
            except Exception:
                pass
        for tag, content in texts:
            for tok in ("e1_frozen_spectra", "e1_outsider_spectra", "e1_pool", "adjudicate(", "covered_only", "FUSE_KEEP1", "_c2_swap", "_C2_E160_STATE", "E1_MULTISPEC"):
                if tok in content:
                    hits.setdefault(tok, []).append(tag)
    return hits

for name in ("nb_0532_cells", "nb_swx7ppj_541", "nb_youdian1s_adduct_unlock"):
    print(f"\n=== {name} token locations ===")
    h = unpack_all(S / name)
    for k, v in sorted(h.items()):
        print(f"  {k}: {v}")

# Also inspect swx7ppj cell_31/32/34/35/38/39 titles/headings and key sections
print("\n--- swx7ppj cell_38 & cell_39 ---")
for c in ("cell_35.py", "cell_38.py", "cell_39.py"):
    print(f"*** swx7ppj {c} ***")
    print((S / "nb_swx7ppj_541" / c).read_text(encoding="utf-8")[:1500])

print("\n--- youdian1s cell_31, cell_35, cell_38 ---")
for c in ("cell_35.py", "cell_38.py"):
    print(f"*** youdian1s {c} ***")
    print((S / "nb_youdian1s_adduct_unlock" / c).read_text(encoding="utf-8")[:1500])
