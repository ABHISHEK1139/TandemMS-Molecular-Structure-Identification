from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiment_direct_vs_analog import _clean_numba, search_direct_numba
from src.core.candidate_retrieval import retrieve_candidates_union
from src.core.preprocessing_v3 import neutral_mass

OUT_DIR = ROOT / "artifacts" / "v4_clean"


@njit(cache=True, fastmath=True)
def _entropy_sim(qmz, qp, cmz, cp, tol):
    i = 0
    j = 0
    n = len(qmz)
    m = len(cmz)
    sa = 0.0
    for x in range(n):
        if qp[x] > 0:
            sa -= qp[x] * np.log(qp[x])
    sb = 0.0
    for x in range(m):
        if cp[x] > 0:
            sb -= cp[x] * np.log(cp[x])
    total = 0.0
    buf = np.empty(n + m, dtype=np.float64)
    b = 0
    while i < n and j < m:
        d = qmz[i] - cmz[j]
        if d < -tol:
            buf[b] = qp[i]
            i += 1
            b += 1
        elif d > tol:
            buf[b] = cp[j]
            j += 1
            b += 1
        else:
            buf[b] = qp[i] + cp[j]
            i += 1
            j += 1
            b += 1
    while i < n:
        buf[b] = qp[i]
        i += 1
        b += 1
    while j < m:
        buf[b] = cp[j]
        j += 1
        b += 1
    for x in range(b):
        total += buf[x]
    if total <= 0:
        return 0.0
    sab = 0.0
    for x in range(b):
        v = buf[x] / total
        if v > 0:
            sab -= v * np.log(v)
    return 1.0 - (2.0 * sab - sa - sb) / np.log(4.0)


@njit(cache=True, fastmath=True, parallel=True)
def _search(qmz, qp, rows, offsets, all_mz, all_it, tol):
    out = np.zeros(len(rows), dtype=np.float32)
    for k in range(len(rows)):
        c = rows[k]
        a = offsets[c]
        b = offsets[c + 1]
        if b <= a:
            continue
        cm, cp = _clean_numba(all_mz[a:b], all_it[a:b], 0.002, 256)
        if len(cm) == 0:
            continue
        out[k] = _entropy_sim(qmz, qp, cm, cp, tol)
    return out


def _rank(scores, keys, target_key):
    order = np.argsort(-scores, kind="mergesort")
    seen = set()
    ranked = []
    for index in order:
        key = str(keys[index])
        if key in seen:
            continue
        seen.add(key)
        ranked.append(key)
        if len(ranked) == 25:
            break
    return ranked.index(target_key) + 1 if target_key in ranked else 0


def main():
    candidate = pq.read_table(OUT_DIR / "candidate_union.parquet", columns=["inchikey", "inchikey14", "exact_mass", "source"]).to_pandas()
    reference_table = pq.read_table(OUT_DIR / "clean_v4_reference_library.parquet")
    reference = reference_table.to_pandas()
    mz_column = reference_table.column("peaks_mz").combine_chunks()
    int_column = reference_table.column("peaks_intensity").combine_chunks()
    offsets = mz_column.offsets.to_numpy().astype(np.int64)
    all_mz = mz_column.values.to_numpy(zero_copy_only=False).astype(np.float32)
    all_it = int_column.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_mass = reference["neutral_mass"].to_numpy(dtype=np.float64)
    ref_key = reference["inchikey"].astype(str).to_numpy()
    ref_order = np.argsort(ref_mass)
    sorted_ref_mass = ref_mass[ref_order]
    cand_mass = candidate["exact_mass"].to_numpy(dtype=np.float64)
    cand_key = candidate["inchikey"].astype(str).to_numpy()
    cand_key14 = candidate["inchikey14"].astype(str).to_numpy()
    queries = pq.read_table(OUT_DIR / "benchmark_v4_queries.parquet").to_pandas()
    records = []
    for _, row in queries.iterrows():
        prec = float(row["observed_precursor_mz"])
        adduct = str(row["observed_adduct"])
        mass = neutral_mass(prec, adduct)
        if mass is None or not np.isfinite(mass) or mass <= 0:
            mass = prec - 1.007825
        retrieved = retrieve_candidates_union(mass, cand_mass, precursor_mz=prec)
        pool_keys = cand_key[retrieved]
        pool_key14 = cand_key14[retrieved]
        true_key = str(row["true_inchikey"])
        true_key14 = true_key[:14]
        tol = mass * 20.0 / 1e6
        lo = int(np.searchsorted(sorted_ref_mass, mass - tol, side="left"))
        hi = int(np.searchsorted(sorted_ref_mass, mass + tol, side="right"))
        ref_rows = ref_order[lo:hi]
        direct = {}
        qm, qp = _clean_numba(np.asarray(row["observed_ms2_mzs"], dtype=np.float32), np.asarray(row["observed_ms2_intensities"], dtype=np.float32), 0.002, 256)
        if len(ref_rows) and len(qm):
            values = _search(qm, qp, ref_rows, offsets, all_mz, all_it, 0.015)
            for reference_row, value in zip(ref_rows, values):
                key = str(ref_key[reference_row])
                if value > direct.get(key, -1.0):
                    direct[key] = float(value)
        scores = np.array([direct.get(key, 0.0) for key in pool_keys], dtype=np.float32)
        ppm = np.abs(cand_mass[retrieved] - mass) / mass * 1e6
        scores = scores + np.maximum(0.0, 1.0 - ppm / 100.0)
        ranked = []
        seen = set()
        for index in np.argsort(-scores, kind="mergesort"):
            key = str(pool_key14[index])
            if key in seen:
                continue
            seen.add(key)
            ranked.append(key)
            if len(ranked) == 25:
                break
        rank = ranked.index(true_key14) + 1 if true_key14 in ranked else 0
        same_key14_decoys = sum(1 for key in pool_key14 if key == true_key14) - 1
        records.append({
            "group": str(row["group"]),
            "rank": rank,
            "rr": 1.0 / rank if 1 <= rank <= 25 else 0.0,
            "same_key14_decoys": int(same_key14_decoys),
            "pool_size": int(len(retrieved)),
            "true_in_pool": true_key14 in set(pool_key14),
            "top_key14": ranked[0] if ranked else "",
        })
    groups = defaultdict(list)
    for record in records:
        groups[record["group"]].append(record)
    summary = {}
    for group, items in groups.items():
        isomer = [x for x in items if x["same_key14_decoys"] > 0]
        non_isomer = [x for x in items if x["same_key14_decoys"] == 0]
        summary[group] = {
            "n": len(items),
            "mrr": float(np.mean([x["rr"] for x in items])),
            "isomer_n": len(isomer),
            "isomer_mrr": float(np.mean([x["rr"] for x in isomer])) if isomer else None,
            "non_isomer_n": len(non_isomer),
            "non_isomer_mrr": float(np.mean([x["rr"] for x in non_isomer])) if non_isomer else None,
            "mean_same_key14_decoys": float(np.mean([x["same_key14_decoys"] for x in items])),
            "true_in_pool_rate": float(np.mean([x["true_in_pool"] for x in items])),
        }
    payload = {"summary": summary, "records": records}
    with open(OUT_DIR / "isomer_diagnostic.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
