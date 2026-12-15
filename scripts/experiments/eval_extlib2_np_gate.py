"""Audit and evaluate nakhun/casmi26-extlib2 on NP gate (strict key14 blinding + overlap audit)."""
import json, math, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
RDLogger.DisableLog("rdApp.*")

from scripts.evaluate_mist_np_pair import paired

EXT2_DIR = ROOT / "artifacts" / "ref_datasets" / "extlib2" / "extlib2"

ADDUCT_DELTA = {
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158, "[M+NH4]+": 18.033823, "[M+CH2O2-H]-": 44.998201,
    "[M+HCOO]-": 44.998201, "[M+CHO2]-": 44.998201, "[M+Cl]-": 34.969402,
    "[M-H2O+H]+": -17.003289, "[M+CH3COO]-": 59.013851,
}
POS_COMPAT = frozenset({"[M+H]+", "[M+NH4]+", "[M-H2O+H]+"})
NEG_COMPAT = frozenset({"[M-H]-", "[M+CH2O2-H]-", "[M+HCOO]-", "[M+CHO2]-", "[M+CH3COO]-"})

def is_adduct_compat(qa, ra):
    if qa and ra and qa == ra: return True
    if qa in POS_COMPAT and ra in POS_COMPAT: return True
    if qa in NEG_COMPAT and ra in NEG_COMPAT: return True
    return False

def calc_cosine(qm, qi, rm, ri, tol=0.015):
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, "left")
    j1 = np.searchsorted(rm, qm + tol, "right")
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    used_q, used_r = set(), set()
    score, matched = 0.0, 0
    for val, i, j in pairs:
        if i not in used_q and j not in used_r:
            used_q.add(i); used_r.add(j); score += val; matched += 1
    return float(score), matched

def main():
    t0 = time.perf_counter()
    meta_df = pd.read_parquet(EXT2_DIR / "ext2_meta.parquet")
    offsets = np.load(EXT2_DIR / "ext2_offsets.npy")
    mz_flat = np.load(EXT2_DIR / "ext2_mz_flat.npy", mmap_mode="r")
    in_flat = np.load(EXT2_DIR / "ext2_in_flat.npy", mmap_mode="r")
    print("ext2_meta columns:", list(meta_df.columns), "rows:", len(meta_df), flush=True)
    nist_mask = np.zeros(len(meta_df), dtype=bool)
    for col in ("source", "source_library", "library", "ingest_lib"):
        if col in meta_df.columns:
            print(f"  {col} counts:", meta_df[col].value_counts().head(10).to_dict(), flush=True)
            m_n = meta_df[col].astype(str).str.contains("NIST", case=False, na=False).values
            nist_mask |= m_n
            print(f"  {col} NIST-matching rows:", int(m_n.sum()), flush=True)
    # Also inspect exact NIST source labels and exclude them for Rule 750330 compliance!
    if "source" in meta_df.columns and nist_mask.any():
        print("  NIST source breakdown:", meta_df.loc[nist_mask, "source"].value_counts().to_dict(), flush=True)

    rows = json.loads((ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_text(encoding="utf-8"))["rows"]
    pq = json.loads((ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_text(encoding="utf-8"))["rows"]
    ov = json.loads((ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_text(encoding="utf-8"))
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    taut = rdMolStandardize.TautomerEnumerator()
    k14_cache, mw_cache = {}, {}
    def to_k14(smi):
        if smi not in k14_cache:
            m = Chem.MolFromSmiles(smi)
            k14_cache[smi] = Chem.MolToInchiKey(taut.Canonicalize(m))[:14] if m is not None else ""
        return k14_cache[smi]
    def exact_mw(smi):
        if smi not in mw_cache:
            m = Chem.MolFromSmiles(smi)
            mw_cache[smi] = float(CalcExactMolWt(m)) if m is not None else None
        return mw_cache[smi]

    # Check raw inchikey14 overlap between ext2_meta and the 613 primary NP truths
    np_raw_keys = {r["raw_key14"] for r in pq}
    np_off_keys = {r["official_key14"] for r in pq}
    ext_k14s = set(meta_df["inchikey14"].astype(str)) if "inchikey14" in meta_df.columns else set()
    print(f"extlib2 raw inchikey14 overlap with 613 NP queries: {len(np_raw_keys & ext_k14s)}/613 (off_keys overlap: {len(np_off_keys & ext_k14s)})", flush=True)

    # Sort ext2 by precursor_mz for binary search
    prec_arr = meta_df["precursor_mz"].astype(float).values
    smi_col = "normalized_smiles" if "normalized_smiles" in meta_df.columns else "smiles"
    smi_arr = meta_df[smi_col].astype(str).values
    mode_arr = meta_df["ionization_mode"].astype(str).values
    ad_arr = meta_df["adduct"].astype(str).values if "adduct" in meta_df.columns else np.full(len(meta_df), "")
    k14_arr = meta_df["inchikey14"].astype(str).values if "inchikey14" in meta_df.columns else np.full(len(meta_df), "")
    order = np.argsort(prec_arr, kind="stable")
    prec_s = prec_arr[order]

    # Match each of 613 primary NP queries against extlib2 (collect top hits, recording whether hit matches truth k14)
    specs_by_rk = {r["raw_key14"]: r["spectra"] for r in pq}
    off_by_rk = {r["raw_key14"]: r["official_key14"] for r in pq}
    hits_by_rk = {}  # rk -> list of (cos, k_match, smi, k14_raw, k14_off, is_truth_ref)

    for ri, (rk, sps) in enumerate(specs_by_rk.items()):
        ok14 = off_by_rk[rk]
        best_by_off = {}  # k14_off -> (cos, k_match, smi, is_truth_ref)
        for sp in sps:
            qm = np.asarray(sp["mz"], dtype=np.float64)
            qi = np.asarray(sp["intensity"], dtype=np.float64)
            prec = float(sp["precursor_mz"])
            qad = str(sp["adduct"])
            qmode = 1 if qad.endswith("+") else -1
            ok = (qm > 0) & (qi > 0) & (qm <= prec + 0.5)
            qm, qi = qm[ok], qi[ok]
            if len(qm) < 3: continue
            o = np.argsort(qm); qm, qi = qm[o], qi[o]
            qnm = prec - ADDUCT_DELTA.get(qad, 1.007276 * qmode)
            tol_mz = prec * 15e-6
            i0 = np.searchsorted(prec_s, prec - tol_mz, "left")
            i1 = np.searchsorted(prec_s, prec + tol_mz, "right")
            for idx_s in range(i0, i1):
                orig_idx = int(order[idx_s])
                if nist_mask[orig_idx]: continue
                rmode = 1 if "pos" in mode_arr[orig_idx].lower() else -1
                if rmode != qmode: continue
                if not is_adduct_compat(qad, str(ad_arr[orig_idx])): continue
                rsmi = str(smi_arr[orig_idx])
                mw = exact_mw(rsmi)
                if mw is None or abs(mw - qnm) / max(qnm, 1.0) * 1e6 > 15.0:
                    continue
                st = int(offsets[orig_idx]); en = int(offsets[orig_idx + 1]) if orig_idx + 1 < len(offsets) else len(mz_flat)
                rm = np.asarray(mz_flat[st:en], dtype=np.float64)
                ri_arr = np.asarray(in_flat[st:en], dtype=np.float64)
                msk = (rm > 0) & (ri_arr > 0)
                rm, ri_arr = rm[msk], ri_arr[msk]
                if len(rm) < 3: continue
                ro = np.argsort(rm); rm, ri_arr = rm[ro], ri_arr[ro]
                cos, km = calc_cosine(qm, qi, rm, ri_arr, tol=0.015)
                if cos >= 0.72 and km >= 4:
                    rk_ref = str(k14_arr[orig_idx])
                    ok_ref = to_k14(rsmi)
                    if not ok_ref: continue
                    is_truth = (rk_ref == rk) or (ok_ref == ok14)
                    prev = best_by_off.get(ok_ref)
                    if prev is None or cos > prev[0]:
                        best_by_off[ok_ref] = (cos, km, rsmi, is_truth)
        hits_by_rk[rk] = sorted([(v[0], v[1], v[2], k, v[3]) for k, v in best_by_off.items()], reverse=True)

    print(f"ExtLib2 matching complete in {time.perf_counter()-t0:.1f}s", flush=True)

    def eval_extlib2(tau1: float, tau2: float, blind_truth: bool, keep1: bool, lib_gate: float = 0.90):
        out_tiers = {}
        for t in ("DC", "D1", "D2"):
            eval_rows = []
            for r in rows:
                if r["tier"] != t: continue
                mid = r["mid"]; rk = r["raw_truth_key14"]; truth = r["truth_official_key14"]
                keys = list(r["ordered_official_keys"])
                changed = False
                eligible = False
                if r["d_max"] < lib_gate and len(keys) >= 1:
                    cands_hit = [h for h in hits_by_rk.get(rk, []) if not (blind_truth and h[4])]
                    if cands_hit:
                        eligible = True
                        cos, km, hsmi, hk, _ = cands_hit[0]
                        if cos >= tau1 and not keep1:
                            # Tier-1 Rank-1 promotion (with old leader pinned at rank 2, like cell_18)
                            if keys[0] != hk:
                                new_keys = [hk] + [k for k in keys if k != hk]
                                keys = new_keys[:max(len(r["ordered_official_keys"]), 1)]
                                changed = True
                        elif cos >= tau2:
                            # Tier-2 Rank-2 hedge (Rank 1 kept untouched)
                            if keys[0] != hk and (len(keys) < 2 or keys[1] != hk):
                                rest = [k for k in keys[1:] if k != hk]
                                keys = [keys[0], hk] + rest
                                keys = keys[:len(r["ordered_official_keys"])]
                                changed = True
                rk_after = keys.index(truth) + 1 if truth in keys else -1
                eval_rows.append(dict(
                    mid=mid, baseline_rank=r["baseline_rank"], mist_rank=rk_after,
                    changed=changed, eligible=eligible,
                    stable=not r["raw_identity_changed"], absent=truth in absent_212,
                ))
            out_tiers[t] = {
                "all": paired(eval_rows),
                "identity_stable": paired([x for x in eval_rows if x["stable"]]),
                "canopus_absent_212": paired([x for x in eval_rows if x["absent"]]),
            }
        return out_tiers

    arms = {
        "blinded_tier1_and_tier2_tau80_72": eval_extlib2(0.80, 0.72, blind_truth=True, keep1=False),
        "blinded_tier2_keep1_tau72": eval_extlib2(99.0, 0.72, blind_truth=True, keep1=True),
        "unblinded_tier1_and_tier2_tau80_72": eval_extlib2(0.80, 0.72, blind_truth=False, keep1=False),
        "unblinded_tier2_keep1_tau72": eval_extlib2(99.0, 0.72, blind_truth=False, keep1=True),
    }

    # Count truth vs decoy hits on D2 when unblinded vs blinded
    n_truth_hits_80 = sum(1 for rk, hs in hits_by_rk.items() if any(h[0] >= 0.80 and h[4] for h in hs))
    n_decoy_hits_80 = sum(1 for rk, hs in hits_by_rk.items() if hs and not hs[0][4] and hs[0][0] >= 0.80)
    n_decoy_hits_72 = sum(1 for rk, hs in hits_by_rk.items() if hs and not hs[0][4] and 0.72 <= hs[0][0] < 0.80)
    print(f"Primary hits summary: top1_truth>=0.80: {n_truth_hits_80} | top1_decoy>=0.80: {n_decoy_hits_80} | top1_decoy[0.72,0.80): {n_decoy_hits_72}")

    res = {
        "overlap": {"raw_key14": len(np_raw_keys & ext_k14s), "official_key14": len(np_off_keys & ext_k14s),
                    "top1_truth_hits_tau80": n_truth_hits_80, "top1_decoy_hits_tau80": n_decoy_hits_80, "top1_decoy_hits_72_80": n_decoy_hits_72},
        "arms": arms,
    }
    (ROOT / "artifacts/scratch/extlib2_np_eval_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for name, a in arms.items():
        dc, d1, d2 = a["DC"]["all"], a["D1"]["all"], a["D2"]["all"]
        print(f"  {name:36s} | DC={dc['delta_MRR@25']:+.5f} (r1_dmg={dc['rank1_damage']}, chg={dc['changed']}) | D1={d1['delta_MRR@25']:+.5f} | D2={d2['delta_MRR@25']:+.5f} (r1_dmg={d2['rank1_damage']}, chg={d2['changed']})")

if __name__ == "__main__":
    main()
