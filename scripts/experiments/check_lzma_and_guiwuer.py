import base64, lzma, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "artifacts" / "scratch"

# 1. Compare all raw cells (02..34) between nb_0532_cells and nb_swx7ppj_541 / nb_youdian1s_adduct_unlock, and check lzma payloads for e1_frozen
for nb in ("nb_swx7ppj_541", "nb_youdian1s_adduct_unlock"):
    print(f"\n=== Check e1_frozen / lzma payloads in {nb} ===")
    for p in sorted((S / nb).glob("cell_*.py")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        # Look for lzma payloads in cell_06, cell_08, cell_11, cell_31, cell_33, etc.
        import re
        for k, b in enumerate(re.findall(r"['\"]([A-Za-z0-9+/=]{200,})['\"]", txt)):
            try:
                raw = lzma.decompress(base64.b64decode(b)).decode("utf-8", errors="replace")
                if "e1_frozen" in raw or "e1_outsider" in raw or "spectrum_id" in raw:
                    print(f"  LZMA match in {p.name}[{k}]: e1_frozen={'e1_frozen' in raw}, e1_outsider={'e1_outsider' in raw}, spectrum_id={'spectrum_id' in raw}")
            except Exception:
                pass
        # Also check base85 (cell_31 uses b85decode? notice '{Wp48S^xk9...')
        for k, b in enumerate(re.findall(r"'([^']{200,})'", txt)):
            if b.startswith("{Wp"):
                try:
                    raw = lzma.decompress(base64.b85decode(b)).decode("utf-8", errors="replace")
                    if "e1_frozen" in raw or "e1_outsider" in raw:
                        print(f"  B85+LZMA match in {p.name}[{k}]: e1_frozen={'e1_frozen' in raw}")
                except Exception:
                    pass

# 2. Inspect nb_guiwuer_535 cells
print("\n=== nb_guiwuer_535 summary ===")
g = S / "nb_guiwuer_535"
for i in range(53):
    for ext in ("md", "py"):
        fp = g / f"cell_{i:02d}.{ext}"
        if fp.exists():
            t = fp.read_text(encoding="utf-8")
            first = t.splitlines()[0][:100] if t.splitlines() else ""
            if ext == "md" or i >= 45 or any(k in t for k in ("nlrrf", "lotus", "quantum", "535", "FORMULA", "FIDDLE", "EXTLIB2", "FIORA")):
                print(f"  [{i:02d}.{ext}] ({len(t):6d} ch) | {first}")
