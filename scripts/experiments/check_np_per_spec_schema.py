import json, math
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

b_p = ROOT / "artifacts" / "mist_np_gate_20261212" / "baseline_rows.json"
b_raw = json.loads(b_p.read_text(encoding="utf-8"))
b = b_raw["rows"]

p_q = ROOT / "artifacts" / "mist_np_gate_20261212" / "primary_queries.json"
q_raw = json.loads(p_q.read_text(encoding="utf-8"))
q_rows = q_raw["rows"]
print("primary_queries rows:", len(q_rows))
q_by_rk = {str(r["raw_key14"]): r for r in q_rows}
print("unique raw_key14 in primary_queries:", len(q_by_rk))
print("sample spectra[0] keys:", list(q_rows[0]["spectra"][0].keys()))
print("baseline_rows tiers:", Counter(r["tier"] for r in b))

# Locate iter17 / mist score artifacts
for pat in ["artifacts/mist_np_gate_20261212/**/*", "artifacts/iter17_tail_20261214/**/*"]:
    for f in sorted(ROOT.glob(pat)):
        if f.is_file():
            print("artifact:", f.relative_to(ROOT), f.stat().st_size)

# Check tail result mapping schema
t_p = ROOT / "artifacts" / "iter17_tail_20261214" / "full" / "result.json"
if t_p.exists():
    t = json.loads(t_p.read_text(encoding="utf-8"))
    for k in ("recorded", "answers", "mapping"):
        if k in t:
            v = t[k]
            print(f"tail[{k}]:", type(v).__name__, len(v) if hasattr(v, "__len__") else v)
            if isinstance(v, dict) and v:
                fk = next(iter(v))
                print("  sample:", fk, str(v[fk])[:180])
            elif isinstance(v, list) and v:
                print("  sample:", str(v[0])[:180])

# Check train.parquet schema & overlap
tp = ROOT / "dataset" / "train.parquet"
pf = pq.ParquetFile(tp)
np_df = pq.read_table(
    tp,
    columns=["ingest_lib", "inchikey14", "adduct", "ionization_mode", "instrument_type",
             "precursor_mz", "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"],
    filters=[("ingest_lib", "in", ["enveda-np-examples", "masaryk"])],
).to_pandas()
print("\ntrain.parquet enveda-np-examples + masaryk rows:", len(np_df))

q_k14s = set(q_by_rk.keys())
sub = np_df[np_df["inchikey14"].astype(str).isin(q_k14s)].copy()
print("matched raw_key14s:", sub["inchikey14"].nunique(), "/", len(q_k14s), "matched spectra:", len(sub))

def ce_bin(val):
    if val is None:
        return "NA"
    try:
        arr = np.atleast_1d(val).astype(float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return "NA"
        v = float(np.mean(arr))
        return int(10 * math.floor(v / 10.0))
    except Exception:
        return "NA"

sub["ce_bin10"] = [ce_bin(v) for v in sub["collision_energy_ev"]]
sub["cond_grp"] = list(zip(sub["ionization_mode"].astype(str), sub["adduct"].astype(str), sub["ce_bin10"]))
grp_counts = sub.groupby("inchikey14")["cond_grp"].nunique()
print("multi-(pol,adduct,10eV_bin) molecules (>=2):", int((grp_counts >= 2).sum()), "/", len(grp_counts))
print("group count dist:", dict(sorted(grp_counts.value_counts().items())))
print("adducts in primary train subset:", sub["adduct"].value_counts().to_dict())
print("ionization_mode counts:", sub["ionization_mode"].value_counts().to_dict())
print("non-NA ce_bin10 rows:", int((sub["ce_bin10"] != "NA").sum()), "/", len(sub))
print("ce_bin10 dist (top 10):", sub["ce_bin10"].value_counts().head(10).to_dict())
print("instrument_type top 10:", sub["instrument_type"].value_counts(dropna=False).head(10).to_dict())

pq_spec_counts = Counter(len(r["spectra"]) for r in q_rows)
print("primary_queries spectra/mol counts:", dict(sorted(pq_spec_counts.items())))

exact_1to1 = 0
ambig = 0
unmatched = 0
pq_multi_grp_mols = 0
ice_cov_specs = 0
ice_cov_mols = 0
fiora_cov_specs = 0
fiora_cov_mols = 0
total_specs = 0
fiora_ce_rejected = 0
fiora_adduct_rejected = 0

for r in q_rows:
    rk = str(r["raw_key14"])
    t_sub = sub[sub["inchikey14"] == rk]
    mol_grps = set()
    has_ice = False
    has_fiora = False
    for sp in r["spectra"]:
        total_specs += 1
        pmz = float(sp["precursor_mz"])
        ad = str(sp["adduct"])
        pol = "positive" if ad.endswith("+") else "negative"
        if pol == "positive" and ad in ("[M+H]+", "[M+Na]+"):
            ice_cov_specs += 1
            has_ice = True
        m = t_sub[(t_sub["adduct"].astype(str) == ad) & (np.abs(t_sub["precursor_mz"].astype(float) - pmz) < 1e-4)]
        if len(m) == 1:
            exact_1to1 += 1
            mol_grps.add((str(m["ionization_mode"].iloc[0]), ad, m["ce_bin10"].iloc[0]))
        elif len(m) > 1:
            ambig += 1
            for idx in range(len(m)):
                mol_grps.add((str(m["ionization_mode"].iloc[idx]), ad, m["ce_bin10"].iloc[idx]))
        else:
            unmatched += 1
        if ad not in ("[M+H]+", "[M-H]-", "[M]+", "[M]-"):
            fiora_adduct_rejected += 1
        elif len(m):
            raw_ce = m["collision_energy_ev"].iloc[0]
            ce_ok = False
            if raw_ce is not None:
                arr = np.atleast_1d(raw_ce).astype(float)
                if len(arr) and np.isfinite(arr).all():
                    ev = float(arr.mean())
                    if 1.0 < ev <= 100.0:
                        ce_ok = True
            if ce_ok:
                fiora_cov_specs += 1
                has_fiora = True
            else:
                fiora_ce_rejected += 1
    if len(mol_grps) >= 2:
        pq_multi_grp_mols += 1
    if has_ice:
        ice_cov_mols += 1
    if has_fiora:
        fiora_cov_mols += 1

print(f"primary_queries.spectra <-> train.parquet: 1-to-1={exact_1to1}, 1-to-many={ambig}, unmatched={unmatched}")
print("primary_queries molecules with >=2 distinct (pol,adduct,ce_bin10) groups:", pq_multi_grp_mols, "/", len(q_rows))
print(f"NP gate coverage ({total_specs} specs / {len(q_rows)} mols):")
print(f"  ICE/GL ([M+H]+,[M+Na]+ pos): {ice_cov_specs}/{total_specs} specs, {ice_cov_mols}/{len(q_rows)} mols")
print(f"  FIORA ([M+H]+,[M-H]-,[M]+,[M]- & 1<CE<=100): {fiora_cov_specs}/{total_specs} specs, {fiora_cov_mols}/{len(q_rows)} mols (adduct_rej={fiora_adduct_rejected}, ce_rej={fiora_ce_rejected})")
