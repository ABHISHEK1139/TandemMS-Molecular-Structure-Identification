import json
from pathlib import Path

path = Path("artifacts/validation/frag25_v22_synergy.json")
if path.exists():
    d = json.loads(path.read_text(encoding="utf-8"))
    for a in d.get("arms", []):
        lbl = a["label"]
        if any(k in lbl for k in ["Baseline", "r2_25, w=0.5", "r2_25, w=0.75", "w=0.75, mg=1.25", "w=1.0, mg=1.0"]):
            print(f"{lbl:50s} | MRR: {a['mrr25']} | R1: {a['r1']} | R5: {a['r5']} | Res1: {a['rescues_1']} | Dmg1: {a['damages_1']}")
