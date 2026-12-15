import json, math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = json.loads((ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_text(encoding="utf-8"))["rows"]
meta = json.loads((ROOT / "artifacts/scratch/np_gate_per_spec_meta.json").read_text(encoding="utf-8"))["by_raw_key14"]

FIORA_MODES = {"[M+H]+", "[M-H]-", "[M]+", "[M]-"}

# Check unique SMILES and unique (smiles, adduct, ce) for FIORA across DC/D1/D2 top-25
uniq_smis_all = set()
uniq_preds_all = set()
uniq_smis_neg = set()
uniq_preds_neg = set()
fiora_mids = 0
neg_mids = 0

for r in rows:
    rk = r["raw_truth_key14"]
    sps = meta[rk]["spectra"]
    conds = {(sp["adduct"], sp["ce_mean"]) for sp in sps if sp["adduct"] in FIORA_MODES and sp["ce_mean"] and 1.0 < sp["ce_mean"] <= 100.0}
    if not conds:
        continue
    fiora_mids += 1
    top25 = r["ordered_smiles"][:25]
    has_neg = any(ad in ("[M-H]-", "[M]-") for ad, _ in conds)
    if has_neg:
        neg_mids += 1
    for s in top25:
        uniq_smis_all.add(s)
        for ad, ev in conds:
            uniq_preds_all.add((s, ad, ev))
        if has_neg:
            uniq_smis_neg.add(s)
            for ad, ev in conds:
                uniq_preds_neg.add((s, ad, ev))

print(f"FIORA-covered rows across DC/D1/D2: {fiora_mids}/1836 | unique smiles(top25): {len(uniq_smis_all)} | unique (smi,ad,ce): {len(uniq_preds_all)}")
print(f"Neg-mode FIORA rows across DC/D1/D2: {neg_mids}/1836 | unique smiles(top25): {len(uniq_smis_neg)} | unique (smi,ad,ce): {len(uniq_preds_neg)}")

# Also check E1 multi-group rows across DC/D1/D2
def ce_bins(sp):
    vals = sp["collision_energy_ev"]
    if not vals: return None
    return tuple(sorted({10 * math.floor(v / 10.0) for v in vals if v >= 0}))

e1_strict_rks = set()
e1_nasafe_rks = set()
for rk, entry in meta.items():
    g_strict, g_na = set(), set()
    for sp in entry["spectra"]:
        pol = sp["ionization_mode"]
        ad = sp["adduct"]
        cb = ce_bins(sp)
        if cb is not None:
            g_strict.add((pol, ad, cb))
        g_na.add((pol, ad, cb if cb is not None else ("NA",)))
    if len(g_strict) >= 2: e1_strict_rks.add(rk)
    if len(g_na) >= 2: e1_nasafe_rks.add(rk)

print(f"E1 multi-group primary mols (>=2 groups): strict_CE={len(e1_strict_rks)}/613 | NA_safe={len(e1_nasafe_rks)}/613")
# How many spectra belong to those multi-group mols?
print("Specs in NA_safe multi-group mols:", sum(len(meta[rk]["spectra"]) for rk in e1_nasafe_rks))
