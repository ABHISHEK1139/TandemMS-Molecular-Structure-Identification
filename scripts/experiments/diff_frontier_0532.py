import difflib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "artifacts" / "scratch"

for p in sorted((S / "nb_0532_cells").glob("cell_*")):
    if not p.is_file():
        continue
    txt = p.read_text(encoding="utf-8", errors="replace")
    if any(k in txt for k in ("_E160_CELL35_Z", "e1_frozen", "e1_outsider", "covered_only", "FUSE_KEEP1", "C2_")):
        print("nb_0532 match:", p.name)

for p in sorted((S / "nb_0532_cells").rglob("*")):
    if p.is_file():
        txt = p.read_text(encoding="utf-8", errors="replace")
        if "e1_frozen" in txt or "e1_outsider" in txt:
            print("nb_0532 rglob e1_* match:", p.relative_to(S))

for nb in ("swx7ppj_541", "youdian1s_adduct_unlock"):
    for p in sorted((S / f"nb_{nb}").glob("cell_*.py")):
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if "e1_frozen" in txt or "e1_outsider" in txt:
            print(f"{nb} e1_* match:", p.name)

a = (S / "nb_swx7ppj_541" / "cell_36_dec_0.py").read_text(encoding="utf-8").splitlines()
b = (S / "nb_youdian1s_adduct_unlock" / "cell_37_dec_0.py").read_text(encoding="utf-8").splitlines()
diff = list(difflib.unified_diff(a, b, fromfile="swx7ppj_c36", tofile="youdian1s_c37", n=2))
print(f"\n=== Diff swx7ppj cell_36_dec_0 vs youdian1s cell_37_dec_0 ({len(diff)} lines) ===")
print("\n".join(diff[:200]))
if len(diff) > 200:
    print(f"... ({len(diff)-200} more diff lines)")
