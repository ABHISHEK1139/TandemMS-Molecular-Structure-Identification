import base64, json, re, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def unpack_embedded_b64(src: str):
    # Find compressed blobs like zlib.decompress(base64.b64decode('...')) or ('...')
    blobs = re.findall(r"['\"]([A-Za-z0-9+/=]{200,})['\"]", src)
    out = []
    for b in blobs:
        try:
            raw = base64.b64decode(b)
            dec = zlib.decompress(raw).decode("utf-8", errors="replace")
            out.append(dec)
        except Exception:
            pass
    return out

for name in ("swx7ppj_541", "youdian1s_adduct_unlock"):
    d = ROOT / "artifacts" / "scratch" / f"nb_{name}"
    print(f"\n================ {name} ================")
    for p in sorted(d.glob("cell_*.py")):
        txt = p.read_text(encoding="utf-8")
        decs = unpack_embedded_b64(txt)
        if decs:
            for k, dec in enumerate(decs):
                outp = d / f"{p.stem}_dec_{k}.py"
                outp.write_text(dec, encoding="utf-8")
                if any(tok in dec for tok in ("e1_frozen", "e1_outsider", "COV", "covered_only", "FUSE_KEEP1", "adjudicate", "A1+B2", "_c2_")):
                    print(f"  {outp.name}: {len(dec)} chars (matches key tokens)")
                else:
                    print(f"  {outp.name}: {len(dec)} chars")
        # Also search raw text
        for tok in ("e1_frozen", "e1_outsider", "covered_only", "FUSE_KEEP1", "A1+B2", "E1_MULTISPEC", "C2_", "STRAT", "_weak_group"):
            if tok in txt:
                print(f"  {p.name} contains {tok}")
