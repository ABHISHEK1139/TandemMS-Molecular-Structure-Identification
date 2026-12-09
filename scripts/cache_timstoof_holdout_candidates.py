"""Cache top-50 candidates + deterministic physical/external signals for 400 timsTOF holdout molecules.

Caches once (~10m) so downstream LOTUS np_map, Dual-Mode Sync, MetFrag-lite (frag_rescore),
and Reranker v2.3 ablations run in <15s without repeating 1.38M library/analog searches.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "artifacts" / "kernel_out_v93"))

import frag_rescore
import numpy as np
import pandas as pd

from scripts.measure_timstoof_ordering import (
    blind_library,
    enable_local_fpnet,
    load_cached,
    load_kernel,
)


def main() -> None:
    t0 = time.time()
    K = load_kernel()
    CFG = K.CFG
    enable_local_fpnet(K)
    K.load_neural_ensemble()
    pool, L, rep, rep_key, rep_nm = load_cached(K)

    holdout_dir = ROOT / "artifacts" / "timstoof_holdout"
    q_df = pd.read_parquet(holdout_dir / "queries.parquet")
    recs = [
        json.loads(line)
        for line in (holdout_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    truth_by_mid = {r["key14"]: r for r in recs}
    L, rep, rep_key, rep_nm = blind_library(L, rep, rep_key, rep_nm, [r["key14"] for r in recs])

    lotus_df = pd.read_parquet(ROOT / "artifacts" / "ref_datasets" / "lotus_np" / "lotus_structure_genus.parquet", columns=["ik14"])
    lotus_keys = set(lotus_df["ik14"].dropna().astype(str))
    np_table = pd.read_parquet(
        ROOT / "artifacts" / "ref_datasets" / "dmitriigluzdov_np_table" / "natural_products.parquet"
        if (ROOT / "artifacts" / "ref_datasets" / "dmitriigluzdov_np_table" / "natural_products.parquet").exists()
        else ROOT / "artifacts" / "ref_datasets" / "dmitriigluzdov_np_table" / "lotus_structure_genus.parquet"
    )
    print(f"Loaded {len(lotus_keys):,} LOTUS keys; np_table cols={list(np_table.columns)[:6]}", flush=True)

    adduct_masses = {
        "[M+H]+": 1.007276,
        "[M-H]-": -1.007276,
        "[M+CH2O2-H]-": 44.998201,
        "[M+Na]+": 22.989218,
        "[M+NH4]+": 18.033823,
        "[M+K]+": 38.963158,
        "[M+Cl]-": 34.969402,
    }

    q_df["nm"] = K.neutral_mass(q_df["precursor_mz"].values.astype(np.float64), q_df["adduct"].values)
    mols = list(q_df.groupby("molecule_id"))[:400]
    frag_cache: dict = {}
    try:
        frag_rescore.warmup()
    except Exception:
        pass

    rows = []
    for idx, (mid, sub) in enumerate(mols):
        clean_key = str(mid).rsplit("_", 1)[0]
        rec = truth_by_mid.get(clean_key)
        if rec is None:
            continue
        tk = rec["key14"]
        nms = sub["nm"].values[np.isfinite(sub["nm"].values)]
        if not len(nms):
            continue
        target = float(np.median(nms))
        target_cal = target * (1.0 - CFG.PPM_OFFSET / 1e6)

        # Dual-mode exact neutral mass
        pos = sub[sub["ionization_mode"].astype(str).str.lower().str.startswith("pos")]
        neg = sub[sub["ionization_mode"].astype(str).str.lower().str.startswith("neg")]
        is_dual = len(pos) > 0 and len(neg) > 0
        dual_target, dual_ppm = None, None
        if is_dual:
            p_nm = float(np.median(pos["precursor_mz"].values - pos["adduct"].map(adduct_masses).fillna(1.007276).values))
            n_nm = float(np.median(neg["precursor_mz"].values - neg["adduct"].map(adduct_masses).fillna(-1.007276).values))
            dual_ppm = abs(p_nm - n_nm) / max(p_nm, 1.0) * 1e6
            if dual_ppm < 4.0:
                dual_target = 0.5 * (p_nm + n_nm)

        specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]
        lib_hits = K.search_library_direct(L, specs, target_cal)
        analog_hits = K.search_analogs_shifted(L, specs, target_cal, rep, rep_key, rep_nm)
        ids, sims_l = [], []
        for kk, ss in analog_hits:
            i = pool.k2i.get(kk, -1)
            if i >= 0:
                ids.append(i)
                sims_l.append(ss)
        afp = pool.fps(np.array(ids)) if ids else None
        sims = np.array(sims_l, np.float32)

        cand = pool.window(target_cal, CFG.PPM_WIN)
        if not len(cand):
            cand = pool.window(target_cal, CFG.PPM_FALLBACK)
        if not len(cand):
            rows.append({"mid": str(mid), "tk": tk, "keys": [], "smis": [], "base_p": np.array([])})
            continue

        zlog = K.predict_model_logits(sub)
        cfp = pool.fps(cand)
        lv = np.array([lib_hits.get(pool.keys[c], 0.0) for c in cand], np.float32)
        d_max = float(lv.max()) if len(lv) else 0.0
        mass_ch = -np.abs(pool.mass[cand] - target_cal) / max(target_cal, 1e-9) * 1e6 / 100.0 + K.source_prior(pool.sources[cand])
        ap_vec = K._analog_max_similarity(cfp, afp, sims)
        fpnet_vec = K._fpnet_z_scores(cfp, zlog)
        base_p = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)

        order = np.argsort(-base_p, kind="mergesort")[:50]
        sel = cand[order]
        sel_keys = [str(pool.keys[c]) for c in sel]
        sel_smis = [str(pool.smiles[c]) for c in sel]
        sel_masses = pool.mass[sel].astype(np.float64)
        sel_sources = [str(pool.sources[c]) for c in sel]

        frag_specs = []
        for r in sub.itertuples(index=False):
            m = np.asarray(r.ms2_mzs, dtype=np.float64)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            ok = np.isfinite(m) & np.isfinite(it) & (it > 0)
            if ok.any():
                m, it = m[ok], it[ok]
                it = it / max(float(it.max()), 1e-12)
                frag_specs.append(
                    {
                        "mz": m,
                        "it": it,
                        "adduct": str(getattr(r, "adduct", "")),
                        "prec": float(r.precursor_mz),
                        "mode": 1 if "pos" in str(getattr(r, "ionization_mode", "pos")).lower() else -1,
                    }
                )
        fscores = frag_rescore.score_molecule(frag_specs, sel_smis[:25], cache=frag_cache)
        f_arr = np.array([float(v) if v is not None else np.nan for v in fscores], dtype=np.float32)
        lotus_arr = np.array([1 if k in lotus_keys else 0 for k in sel_keys], dtype=np.int8)

        rows.append(
            {
                "mid": str(mid),
                "tk": tk,
                "target": target,
                "target_cal": target_cal,
                "d_max": d_max,
                "is_dual": is_dual,
                "dual_target": dual_target,
                "dual_ppm": dual_ppm,
                "keys": sel_keys,
                "smis": sel_smis,
                "masses": sel_masses,
                "sources": sel_sources,
                "base_p": base_p[order].astype(np.float32),
                "lv": lv[order].astype(np.float32),
                "ap": ap_vec[order].astype(np.float32),
                "fpnet": fpnet_vec[order].astype(np.float32),
                "mass_ch": mass_ch[order].astype(np.float32),
                "frag25": f_arr,
                "lotus_hit": lotus_arr,
            }
        )
        if (idx + 1) % 50 == 0:
            print(f"[cache] {idx+1}/{len(mols)} molecules ({time.time()-t0:.1f}s)", flush=True)

    out_path = holdout_dir / "cand_top50_cache.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[cache] Saved {len(rows)} molecules to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
