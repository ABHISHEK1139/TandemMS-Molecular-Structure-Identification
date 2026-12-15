import base64, json, zlib
from pathlib import Path

# 1. Diff youdian1s cell 37 vs 0.532 cell 37
nb_y = json.loads(Path("artifacts/scratch/kaggle_pulls/youdian1s_adduct_unlock/casmi26-a1b2-adduct-unlock.ipynb").read_text(encoding="utf-8"))
src_y = "".join(nb_y["cells"][37]["source"])
import re
m = re.search(r"'([A-Za-z0-9+/=]{100,})'", src_y)
if m:
    y37 = zlib.decompress(base64.b64decode(m.group(1))).decode("utf-8")
    c37 = Path("artifacts/scratch/nb_0532_cells/cell_37.py").read_text(encoding="utf-8")
    y_lines = y37.splitlines()
    c_lines = c37.splitlines()
    print(f"youdian1s cell37: {len(y_lines)}L vs 0.532 cell37: {len(c_lines)}L")
    import difflib
    diff = list(difflib.unified_diff(c_lines, y_lines, n=2))
    print("Diff lines:", len(diff))
    for ln in diff[:80]:
        print(" ", ln[:120])

# 2. Check v146-v155 submissions and fp_scorer_benchmark_v2 summary
for fn in ["v146_v150_submissions.json", "v151_v155_submissions.json"]:
    p = Path("artifacts/validation") / fn
    if p.is_file():
        print(f"\n=== {fn} ===")
        print(p.read_text(encoding="utf-8")[:1500])

# 3. Check cell_34_files/vt_runner.py lines 1-120
print("\n=== vt_runner.py summary ===")
vt_r = Path("artifacts/scratch/nb_0532_cells/cell_34_files/vt_runner.py").read_text(encoding="utf-8")
print(f"vt_runner.py: {len(vt_r.splitlines())}L")
vt_c = Path("artifacts/scratch/nb_0532_cells/cell_34_files/vt_core.py").read_text(encoding="utf-8")
print(f"vt_core.py: {len(vt_c.splitlines())}L")
for ln in vt_c.splitlines()[:60]:
    print(" ", ln[:115])
