import json, math
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
COHORT = ROOT / "artifacts" / "mist_np_gate_20261212"

q_raw = json.loads((COHORT / "primary_queries.json").read_text(encoding="utf-8"))["rows"]
np_df = pq.read_table(
    ROOT / "dataset" / "train.parquet",
    columns=["ingest_lib", "inchikey14", "adduct", "ionization_mode", "instrument_type",
             "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
             "collision_energy_ev"],
    filters=[("ingest_lib", "in", ["enveda-np-examples", "masaryk"])],
).to_pandas()

by_ka = {}
for idx, r in np_df.iterrows():
    mzs = np.asarray(r["ms2_mzs"], dtype=np.float64)
    ints = np.asarray(r["ms2_normalized_intensities"], dtype=np.float64)
    ce_raw = r["collision_energy_ev"]
    ce_list = [float(x) for x in np.atleast_1d(ce_raw) if np.isfinite(float(x))] if ce_raw is not None else []
    by_ka.setdefault((str(r["inchikey14"]), str(r["adduct"])), []).append({
        "train_row": int(idx),
        "ingest_lib": str(r["ingest_lib"]),
        "ionization_mode": str(r["ionization_mode"]),
        "instrument_type": str(r["instrument_type"] or ""),
        "precursor_mz": float(r["precursor_mz"]),
        "num_peaks": int(len(mzs)),
        "mz0": float(mzs[0]) if len(mzs) else -1.0,
        "mz_sum": float(mzs.sum()) if len(mzs) else 0.0,
        "int_sum": float(ints.sum()) if len(ints) else 0.0,
        "collision_energy_ev": ce_list,
    })

out = {}
stats = {"matched_1to1": 0, "matched_tie": 0, "unmatched": 0, "total_specs": 0}
used_train_rows = set()
for r in q_raw:
    rk = str(r["raw_key14"])
    ok14 = str(r["official_key14"])
    specs_out = []
    for si, sp in enumerate(r["spectra"]):
        stats["total_specs"] += 1
        ad = str(sp["adduct"])
        pmz = float(sp["precursor_mz"])
        smzs = np.asarray(sp["mz"], dtype=np.float64)
        sints = np.asarray(sp["intensity"], dtype=np.float64)
        cands = [c for c in by_ka.get((rk, ad), []) if abs(c["precursor_mz"] - pmz) < 1e-4]
        scored = []
        for c in cands:
            if c["num_peaks"] == len(smzs):
                err = abs(c["mz_sum"] - float(smzs.sum())) + abs(c["int_sum"] - float(sints.sum())) + abs(c["mz0"] - (float(smzs[0]) if len(smzs) else -1.0))
                scored.append((err, c["train_row"] in used_train_rows, c))
        scored.sort(key=lambda t: (t[0], t[1]))
        best_err, _, best = scored[0]
        if len(scored) == 1 or (scored[0][0] < 1e-4 and (len(scored) == 1 or scored[1][0] > 1e-3)):
            stats["matched_1to1"] += 1
        elif best_err < 1e-2:
            stats["matched_tie"] += 1
        else:
            stats["unmatched"] += 1
        used_train_rows.add(best["train_row"])
        ce_vals = best["collision_energy_ev"]
        ce_bins = sorted({10 * math.floor(v / 10.0) for v in ce_vals if v >= 0}) if ce_vals else None
        specs_out.append({
            "spec_ordinal": si,
            "spectrum_id": f"{rk}__{si}",
            "adduct": ad,
            "precursor_mz": pmz,
            "ionization_mode": best["ionization_mode"],
            "instrument_type": best["instrument_type"],
            "ingest_lib": best["ingest_lib"],
            "collision_energy_ev": ce_vals,
            "ce_mean": float(np.mean(ce_vals)) if ce_vals else None,
            "ce_bins10": ce_bins,
            "match_err": float(best_err),
        })
    out[rk] = {
        "raw_key14": rk,
        "official_key14": ok14,
        "included_in_primary_metrics": bool(r["included_in_primary_metrics"]),
        "spectra": specs_out,
    }

out_path = ROOT / "artifacts" / "scratch" / "np_gate_per_spec_meta.json"
out_path.write_text(json.dumps({"stats": stats, "by_raw_key14": out}, indent=2), encoding="utf-8")
print("Wrote", out_path, "stats:", stats)
