"""Task 2(a): Targeted / Conditional Pool Expansion, Tail >25 Rescue, and NP/Popularity/Formula Priors on Frozen NP Gate."""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

WORKTREE = pathlib.Path(__file__).resolve().parents[1]
MAIN = pathlib.Path(os.environ.get("CASMI_MAIN_DIR", r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry"))
ASSETS_ROOT = MAIN if (MAIN / "artifacts/mist_np_gate_20261212").exists() else WORKTREE

sys.path.insert(0, str(MAIN))
sys.path.insert(0, str(WORKTREE))
sys.path.insert(0, str(ASSETS_ROOT / "src" / "models"))
sys.path.insert(0, str(ASSETS_ROOT / "artifacts" / "ref_datasets" / "v4b" / "code"))
sys.path.insert(0, str(ASSETS_ROOT / "artifacts" / "ref_datasets" / "dreamsfp_d2"))

from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import FPNetEnsemble, score_candidates_fpnet
from casmi import chem as v4_chem, fpnet as v4_fpnet, spectra as v4_sp
import spec2mol_runtime as d2_rt

from scripts.evaluate_iter17_np import COVERED, TIERS, challenger
from scripts.evaluate_iter17_swap import swap
from scripts.evaluate_iter17_tail import EIGHT, FOUR
from scripts.evaluate_mist_np_pair import paired

TE = rdMolStandardize.TautomerEnumerator()


def official_key_and_formula(smi: str) -> tuple[str, str]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "", ""
    try:
        cm = TE.Canonicalize(m)
        k = Chem.MolToInchiKey(cm)[:14]
        f = rdMolDescriptors.CalcMolFormula(cm)
        return k, f
    except Exception:
        return "", ""


def z(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= 1e-8:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def compute_all_v163_signals(rows, spectra, device):
    """Recompute exact v163 per-slate signal (0..25) and per-slate D2 scores."""
    tail_res = json.loads((ASSETS_ROOT / "artifacts/iter17_tail_20261214/full/result.json").read_text(encoding="utf-8"))
    four_orig = json.loads((ASSETS_ROOT / "artifacts/iter17_local_20261214/scores.json").read_text(encoding="utf-8"))
    four_ext = json.loads((ASSETS_ROOT / "artifacts/iter17_local_20261214/tail_extension.json").read_text(encoding="utf-8"))

    slates_by_uid, key_by_uid = {}, {}
    row_by_mid = {r["mid"]: r for r in rows}
    for mid, uid in tail_res["mapping"].items():
        if uid not in slates_by_uid:
            r = row_by_mid[mid]
            slates_by_uid[uid] = r["ordered_smiles"][:25]
            key_by_uid[uid] = mid.rsplit("_", 1)[0]

    # Load DreamsFP D2 and score top-25 slates (plus keep model for external/tail)
    bits_10k = np.load(ASSETS_ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy")
    cache_fp = np.load(ASSETS_ROOT / "artifacts/cache/np1097_fp_cache.npz")
    uniq_smis_25 = sorted({s for ss in slates_by_uid.values() for s in ss})
    assert len(cache_fp["fp_mat"]) == len(uniq_smis_25), "np1097_fp_cache mismatch"
    smi2i = {s: i for i, s in enumerate(uniq_smis_25)}
    fp_mat_25, fp_ok_25 = cache_fp["fp_mat"], cache_fp["fp_ok"]
    fsum_25 = fp_mat_25.sum(axis=1).astype(np.float64)
    fnorm_25 = np.sqrt(np.maximum(1.0, fsum_25))

    d2_m = d2_rt.load_dreams_fp_safe(ASSETS_ROOT / "artifacts/ref_datasets/dreamsfp_d2/dreamsfp_d2.pt", device=device)
    uniq_qkeys = sorted(spectra.keys())
    items_s, map_s, items_m, map_m = [], [], [], []
    for qk in uniq_qkeys:
        sps = spectra[qk][:16]
        for sp in sps:
            pm, pi = v4_fpnet.prep_peaks(sp["mz"], sp["intensity"], sp["precursor_mz"])
            ad = sp["adduct"]
            md = 1.0 if ad.endswith("+") else -1.0
            items_s.append(dict(mz=pm, it=pi, prec=float(sp["precursor_mz"]), adduct_ix=v4_chem.adduct_index(ad),
                                ce=0.0, ce_known=0.0, n_merged=1, mode=md))
            map_s.append(qk)
        for md in (1.0, -1.0):
            grp = [x for x in sps if (1.0 if x["adduct"].endswith("+") else -1.0) == md]
            if not grp:
                continue
            mm, ii = v4_sp.merge_spectra([(x["mz"], x["intensity"]) for x in grp])
            prec = float(np.median([x["precursor_mz"] for x in grp]))
            pm, pi = v4_fpnet.prep_peaks(mm, ii, prec)
            ads = [x["adduct"] for x in grp]
            ad = max(ads, key=ads.count)
            items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=v4_chem.adduct_index(ad),
                                ce=0.0, ce_known=0.0, n_merged=min(len(grp), 8), mode=md))
            map_m.append(qk)

    with torch.inference_mode():
        sz = np.concatenate([d2_m(*v4_fpnet.collate(items_s[st:st+64], device))[0].float().cpu().numpy()
                             for st in range(0, len(items_s), 64)], 0)
        mz = np.concatenate([d2_m(*v4_fpnet.collate(items_m[st:st+64], device))[0].float().cpu().numpy()
                             for st in range(0, len(items_m), 64)], 0)
    by_s, by_m = {}, {}
    for k, v in zip(map_s, sz):
        by_s.setdefault(k, []).append(v)
    for k, v in zip(map_m, mz):
        by_m.setdefault(k, []).append(v)
    d2_z_by_qkey = {k: 0.5 * (np.mean(by_s[k], axis=0) + np.mean(by_m[k], axis=0)) for k in by_s}
    del d2_m
    torch.cuda.empty_cache()

    d2_scores_uid = {}
    for uid, ss in slates_by_uid.items():
        z64 = d2_z_by_qkey[key_by_uid[uid]].astype(np.float64)
        idxs = np.asarray([smi2i[s] for s in ss], np.int64)
        F = fp_mat_25[idxs].astype(np.float64)
        ok = fp_ok_25[idxs]
        p = 1.0 / (1.0 + np.exp(-np.clip(z64, -20.0, 20.0)))
        p2 = float((p * p).sum())
        fp_dot = F @ p
        dot = F @ z64
        tan = fp_dot / np.maximum(1e-9, fsum_25[idxs] + p2 - fp_dot)
        cos = dot / fnorm_25[idxs]
        tan[~ok] = np.nan
        cos[~ok] = np.nan
        d2_scores_uid[uid] = z(0.5 * z(tan) + 0.5 * z(cos))

    # Build v163 signal map (alpha_jn=0.65, w_d2=0.15, rrf=0.25)
    v163_sig = {}
    for uid, rec in tail_res["recorded"].items():
        ch = rec["channels"]
        mat = np.asarray([ch[m] for m in EIGHT], dtype=float)
        first_z = z((mat.T @ np.array(list(EIGHT.values()))).ravel())
        mid_ex = next(m for m, u in tail_res["mapping"].items() if u == uid)
        src = four_orig if mid_ex in four_orig["mapping"] else four_ext
        raw4 = src["scores"][src["mapping"][mid_ex]]
        norm4, w4 = [], []
        for wt, col in zip(FOUR, np.asarray(raw4, float).T):
            fin = np.isfinite(col)
            if fin.sum() >= 2 and col[fin].std() >= 1e-9:
                zc = np.zeros_like(col)
                zc[fin] = (col[fin] - col[fin].mean()) / col[fin].std()
                norm4.append(zc)
                w4.append(wt)
        sec_z = z(np.average(norm4, weights=w4, axis=0)) if w4 else first_z
        lin_12 = z(0.35 * first_z + 0.65 * sec_z)
        lin = z(0.85 * lin_12 + 0.15 * d2_scores_uid[uid])
        full_mat = np.vstack([mat] + ([norm4] if w4 else []) + [d2_scores_uid[uid]])
        ranks = (-full_mat).argsort(kind="stable", axis=1).argsort(axis=1)
        rrf_z = z((1.0 / (4.0 + ranks)).sum(axis=0))
        v163_sig[uid] = z(0.75 * lin + 0.25 * rrf_z)

    return tail_res, four_orig, v163_sig, d2_z_by_qkey, bits_10k


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gate_dir = ASSETS_ROOT / "artifacts/mist_np_gate_20261212"
    rows = json.loads((gate_dir / "baseline_rows.json").read_text(encoding="utf-8"))["rows"]
    specs = json.loads((gate_dir / "primary_queries.json").read_text(encoding="utf-8"))["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs if r["included_in_primary_metrics"]}
    ov = json.loads((ASSETS_ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_text(encoding="utf-8"))
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    # Cache query embeddings so future runs skip the 75s GPU pass
    qcache_path = MAIN / "artifacts/scratch/class3_query_embeddings.npz"
    qcache_path.parent.mkdir(parents=True, exist_ok=True)
    tail_res = json.loads((ASSETS_ROOT / "artifacts/iter17_tail_20261214/full/result.json").read_text(encoding="utf-8"))
    four_orig = json.loads((ASSETS_ROOT / "artifacts/iter17_local_20261214/scores.json").read_text(encoding="utf-8"))
    bits_10k = np.load(ASSETS_ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy")
    if qcache_path.is_file():
        print(f"[{time.time()-t0:.1f}s] Loading cached v163/D2/FPNet query embeddings...", flush=True)
        qc = np.load(qcache_path, allow_pickle=True)
        qkeys_c = list(qc["qkeys"])
        d2_z_by_qkey = {k: qc["d2_z"][i] for i, k in enumerate(qkeys_c)}
        fpnet_z_by_qkey = {k: qc["fpnet_z"][i] for i, k in enumerate(qkeys_c)}
        v163_sig = json.loads(str(qc["v163_sig_json"].item()))
        v163_sig = {k: np.asarray(v, dtype=np.float64) for k, v in v163_sig.items()}
    else:
        print(f"[{time.time()-t0:.1f}s] Computing v163 signals & D2 embeddings on {device}...", flush=True)
        tail_res, four_orig, v163_sig, d2_z_by_qkey, bits_10k = compute_all_v163_signals(rows, spectra, device)

        print(f"[{time.time()-t0:.1f}s] Computing 4-ckpt FPNet logits for 612 queries...", flush=True)
        fpnet_ckpts = [
            ASSETS_ROOT / "artifacts/fp_models/fp_single_aug.pt",
            ASSETS_ROOT / "artifacts/fp_models/fp_single_s2.pt",
            ASSETS_ROOT / "artifacts/fp_models/fp_merged_m1.pt",
            ASSETS_ROOT / "artifacts/fp_models/fp_merged_m2.pt",
        ]
        fpnet = FPNetEnsemble(fpnet_ckpts, device=device)
        fpnet_z_by_qkey = {}
        for qk, sps in spectra.items():
            zs = []
            for sp in sps[:4]:
                zl = fpnet.predict_logits([np.asarray(sp["mz"], np.float32)], [np.asarray(sp["intensity"], np.float32)],
                                          float(sp["precursor_mz"]), str(sp["adduct"]), None, 25.0,
                                          "positive" if str(sp["adduct"]).endswith("+") else "negative")
                zs.append(zl)
            fpnet_z_by_qkey[qk] = np.mean(zs, axis=0).astype(np.float32)
        del fpnet
        torch.cuda.empty_cache()

        qkeys_c = sorted(spectra.keys())
        np.savez_compressed(
            qcache_path,
            qkeys=np.array(qkeys_c),
            d2_z=np.stack([d2_z_by_qkey[k] for k in qkeys_c]),
            fpnet_z=np.stack([fpnet_z_by_qkey[k] for k in qkeys_c]),
            v163_sig_json=json.dumps({k: v.tolist() for k, v in v163_sig.items()}),
        )
        print(f"[{time.time()-t0:.1f}s] Saved query cache {qcache_path}", flush=True)

    # Load external pools: pubchemlite_curated + natural_products (~in_casmi_pool)
    pcl = pd.read_parquet(ASSETS_ROOT / "artifacts/coverage/pubchemlite_curated.parquet")
    np_tab = pd.read_parquet(ASSETS_ROOT / "artifacts/ref_datasets/dmitriigluzdov_np_table/natural_products.parquet")
    pop_tab = pd.read_csv(ASSETS_ROOT / "artifacts/ref_datasets/popularity/pool_popularity.csv")

    pop_by_k = {}
    for row in pop_tab.itertuples(index=False):
        pop_by_k[str(row.inchikey14)] = dict(
            log_sub=float(row.log1p_substances), log_pmid=float(row.log1p_pubmed),
            log_pat=float(row.log1p_patents), pop=float(row.pop),
            np_coco=int(row.np_coconut), np_lotus=int(row.np_lotus), np_npa=int(row.np_npatlas)
        )
    np_by_k = {}
    for row in np_tab.itertuples(index=False):
        d = dict(
            in_lotus=1 if row.in_lotus else 0,
            in_npatlas=1 if row.in_npatlas else 0,
            n_orgs=float(np.log1p(row.n_organisms)) if pd.notna(row.n_organisms) else 0.0,
            n_refs=float(np.log1p(row.n_references)) if pd.notna(row.n_references) else 0.0,
            log_sub=float(np.log1p(row.pubchem_substances)) if pd.notna(row.pubchem_substances) else 0.0,
            log_pmid=float(np.log1p(row.pubmed_articles)) if pd.notna(row.pubmed_articles) else 0.0,
            log_pat=float(np.log1p(row.patents)) if pd.notna(row.patents) else 0.0,
        )
        if row.scorer_key:
            np_by_k[str(row.scorer_key)] = d
        if row.ik14 and str(row.ik14) not in np_by_k:
            np_by_k[str(row.ik14)] = d

    # Prepare external structure mass index (PCL + NP not in pool)
    pcl_mass = pcl["exact_mass"].values.astype(np.float64)
    pcl_smi = pcl["canonical_smiles"].values.astype(str)
    np_ext = np_tab[(~np_tab["in_casmi_pool"]) & np_tab["mono_mass"].notna() & (np_tab["smiles"] != "")].copy()
    np_ext_mass = np_ext["mono_mass"].values.astype(np.float64)
    np_ext_smi = np_ext["smiles"].values.astype(str)

    # Collect SMILES needing 6930-fp, 10k-fp, official_key14, formula:
    # ONLY base top-25 + base >25 for rows with d_max < 0.80 or truth>25 + external PCL/NP 8.5ppm!
    # And use ordered_official_keys directly for base candidates (zero slow TE.Canonicalize on base!).
    print(f"[{time.time()-t0:.1f}s] Gathering candidate SMILES (base top-25 + tail>25 + PCL/NP 8.5ppm)...", flush=True)
    ext_by_qkey = {}
    all_needed_smiles = set()
    base_key_of_smi = {}
    for r in rows:
        top_n = 25
        for s, k in zip(r["ordered_smiles"][:top_n], r["ordered_official_keys"][:top_n]):
            all_needed_smiles.add(s)
            base_key_of_smi[s] = k
        if r["d_max"] < 0.80 or r["baseline_rank"] > 25:
            for s, k in zip(r["ordered_smiles"][25:], r["ordered_official_keys"][25:]):
                all_needed_smiles.add(s)
                base_key_of_smi[s] = k

    ext_smi_to_raw_meta = {}
    for s, k, f in zip(pcl["canonical_smiles"].astype(str), pcl["inchikey14"].astype(str), pcl["molecular_formula"].astype(str)):
        ext_smi_to_raw_meta[s] = (k, f, False)
    for s, k, sk, f in zip(np_ext["smiles"].astype(str), np_ext["ik14"].astype(str), np_ext["scorer_key"].astype(str), np_ext["formula"].astype(str)):
        ext_smi_to_raw_meta[s] = (sk or k, f, True)

    for qk, sps in spectra.items():
        m0 = neutral_mass(float(sps[0]["precursor_mz"]), str(sps[0]["adduct"]))
        m_pcl = (np.abs(pcl_mass - m0) / m0 * 1e6) <= 8.5
        m_np = (np.abs(np_ext_mass - m0) / m0 * 1e6) <= 8.5
        cands = list(dict.fromkeys(list(pcl_smi[m_pcl]) + list(np_ext_smi[m_np])))
        ext_by_qkey[qk] = cands
        for s in cands:
            all_needed_smiles.add(s)

    print(f"[{time.time()-t0:.1f}s] Computing 6930-fp, 10226-fp, key & formula for {len(all_needed_smiles):,} unique SMILES...", flush=True)
    bits_6930 = np.load(ASSETS_ROOT / "external_candidates/fp_bits.npy")
    m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m3_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)

    smi_list = sorted(all_needed_smiles)
    smi_idx = {s: i for i, s in enumerate(smi_list)}
    fp6930_mat = np.zeros((len(smi_list), len(bits_6930)), dtype=np.uint8)
    fp10k_mat = np.zeros((len(smi_list), len(bits_10k)), dtype=np.uint8)
    fp10k_ok = np.zeros(len(smi_list), dtype=bool)
    off_keys = [""] * len(smi_list)
    formulas = [""] * len(smi_list)

    # Load np1097_fp_cache ONCE before the loop!
    cache_fp_np = np.load(ASSETS_ROOT / "artifacts/cache/np1097_fp_cache.npz")
    cached_fp_arr = cache_fp_np["fp_mat"].astype(np.uint8)
    cached_ok_arr = cache_fp_np["fp_ok"].astype(bool)
    tail_res_smis = sorted({s for r in rows if r["mid"] in tail_res["mapping"] for s in r["ordered_smiles"][:25]})
    cache_10k_map = {}
    if len(tail_res_smis) == len(cached_fp_arr):
        for ii, s in enumerate(tail_res_smis):
            cache_10k_map[s] = (cached_fp_arr[ii], bool(cached_ok_arr[ii]))
    del cached_fp_arr, cached_ok_arr, cache_fp_np

    for i, s in enumerate(smi_list):
        if i % 10000 == 0 and i > 0:
            print(f"  [{time.time()-t0:.1f}s] processed {i}/{len(smi_list)} SMILES", flush=True)
        m = Chem.MolFromSmiles(s)
        if m is not None:
            m2 = m2_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            m3 = m3_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            rk = rk_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            mac = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
            fp6930_mat[i] = np.concatenate([m2, m3, rk, mac], dtype=np.uint8)[bits_6930]
            formulas[i] = rdMolDescriptors.CalcMolFormula(m)
        if s in cache_10k_map:
            fp10k_mat[i], fp10k_ok[i] = cache_10k_map[s]
        else:
            rf = v4_chem.raw_fingerprint(s)
            if rf is not None:
                fp10k_mat[i] = rf[bits_10k].astype(np.uint8)
                fp10k_ok[i] = True
        if s in base_key_of_smi:
            off_keys[i] = base_key_of_smi[s]
        elif s in ext_smi_to_raw_meta and ext_smi_to_raw_meta[s][2]:
            off_keys[i] = ext_smi_to_raw_meta[s][0]
        else:
            # External PCL SMILES (~2,400 total): run official TE.Canonicalize
            k, f = official_key_and_formula(s)
            off_keys[i] = k
            if f:
                formulas[i] = f

    fp10k_sum = fp10k_mat.sum(axis=1).astype(np.float64)
    fp10k_norm = np.sqrt(np.maximum(1.0, fp10k_sum))
    fp6930_sum = np.sqrt(np.maximum(1.0, fp6930_mat.sum(axis=1).astype(np.float64)))

    # Helper to compute neural scores for any list of SMILES for query qk
    def score_smiles_neural(qk: str, smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
        if not smis:
            return np.zeros(0), np.zeros(0)
        idxs = np.asarray([smi_idx[s] for s in smis], dtype=np.int64)
        # FPNet Bayes normalized
        zfp = fpnet_z_by_qkey[qk].astype(np.float64)
        s_fpnet = (fp6930_mat[idxs].astype(np.float64) @ zfp) / fp6930_sum[idxs]
        # D2 tan+cos
        zd2 = d2_z_by_qkey[qk].astype(np.float64)
        F = fp10k_mat[idxs].astype(np.float64)
        ok = fp10k_ok[idxs]
        p = 1.0 / (1.0 + np.exp(-np.clip(zd2, -20.0, 20.0)))
        p2 = float((p * p).sum())
        fdot = F @ p
        dot = F @ zd2
        tan = fdot / np.maximum(1e-9, fp10k_sum[idxs] + p2 - fdot)
        cos = dot / fp10k_norm[idxs]
        tan[~ok] = np.nan
        cos[~ok] = np.nan
        s_d2 = 0.5 * z(tan) + 0.5 * z(cos)
        return s_fpnet, s_d2

    # Helper to get prior vector for an official key
    def get_priors(key14: str) -> tuple[float, float, float, float, float, float]:
        # returns: (in_lotus, in_npatlas, log_orgs, log_refs, log_sub, pop)
        npd = np_by_k.get(key14, {})
        popd = pop_by_k.get(key14, {})
        in_lot = float(max(npd.get("in_lotus", 0), popd.get("np_lotus", 0)))
        in_npa = float(max(npd.get("in_npatlas", 0), popd.get("np_npa", 0)))
        l_org = float(npd.get("n_orgs", 0.0))
        l_ref = float(npd.get("n_refs", 0.0))
        l_sub = float(max(npd.get("log_sub", 0.0), popd.get("log_sub", 0.0)))
        pop_v = float(popd.get("pop", l_sub + float(npd.get("log_pmid", 0.0))))
        return in_lot, in_npa, l_org, l_ref, l_sub, pop_v

    # Compute exact v163 baseline ordering on all 1836 rows first
    by_tier = {t: [r for r in rows if r["tier"] == t] for t in TIERS}
    v163_orders = {}
    for t in TIERS:
        cohort = by_tier[t]
        contenders = []
        for r in cohort:
            mid = r["mid"]
            if mid not in four_orig["mapping"]:
                continue
            idx = four_orig["mapping"][mid]
            if not any(sp["adduct"] in COVERED for sp in spectra[mid.rsplit("_", 1)[0]]):
                pick = challenger(four_orig["slates"][idx], r["ordered_official_keys"][:25], four_orig["scores"][idx])
                if pick is not None:
                    contenders.append((pick[0], pick[1], mid, pick[2]))
        contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
        chosen = {mid: ci for _, _, mid, ci in contenders[:15]}
        for r in cohort:
            mid = r["mid"]
            keys = list(r["ordered_official_keys"])
            top = list(r["ordered_smiles"][:25])
            if mid in chosen:
                ci = chosen[mid]
                keys[:25] = swap(keys[:25], ci)
                top = swap(top, ci)
            if mid in tail_res["mapping"]:
                uid = tail_res["mapping"][mid]
                orig_top = r["ordered_smiles"][:25]
                s2i = {s: ii for ii, s in enumerate(orig_top)}
                sig_cur = np.asarray([v163_sig[uid][s2i[s]] for s in top], float)
                sc = 0.45 * sig_cur - np.log(np.arange(1, len(top) + 1))
                new_ord = [0] + sorted(range(1, len(top)), key=lambda ii: -sc[ii])
                keys[:len(top)] = [keys[ii] for ii in new_ord]
                top = [top[ii] for ii in new_ord]
            v163_orders[mid] = (keys, top)

    def summarize_eval(eval_rows):
        out = {}
        for cname, sub in [
            ("all", eval_rows),
            ("identity_stable", [x for x in eval_rows if x["stable"]]),
            ("canopus_absent_212", [x for x in eval_rows if x["absent"]]),
            ("canopus_absent_stable_199", [x for x in eval_rows if x["absent"] and x["stable"]]),
        ]:
            out[cname] = paired(sub)
        return out

    # =========================================================================
    # EXPERIMENT A1: Tail >25 Rescue (candidates in ordered_smiles[25:])
    # =========================================================================
    print(f"\n[{time.time()-t0:.1f}s] === EXPERIMENT A1: Base Tail (>25) Rescue ===")
    a1_results = {}
    for insert_slot in [10, 15, 20]:
        tier_res = {}
        for t in TIERS:
            ev_rows = []
            for r in by_tier[t]:
                mid = r["mid"]
                qk = mid.rsplit("_", 1)[0]
                keys, top = v163_orders[mid]
                keys = list(keys)
                tail_smis = r["ordered_smiles"][25:]
                tail_keys = r["ordered_official_keys"][25:]
                if r["d_max"] < 0.80 and len(top) == 25 and len(tail_smis) > 0:
                    all_smis = top + tail_smis
                    s_fp, s_d2 = score_smiles_neural(qk, all_smis)
                    comb = 0.5 * z(s_fp) + 0.5 * z(s_d2)
                    # Best tail candidate vs top[insert_slot-1]
                    tail_scores = comb[25:]
                    n_ins = min(3, len(tail_smis), 25 - insert_slot + 1)
                    best_tail_idx = np.argsort(-tail_scores)[:n_ins]
                    # Only replace slots from insert_slot-1..24 if tail beats slot score
                    new_top_keys = list(keys[:25])
                    slot_ptr = 24
                    for ti in best_tail_idx:
                        if tail_scores[ti] > comb[slot_ptr]:
                            new_top_keys[slot_ptr] = tail_keys[ti]
                            slot_ptr -= 1
                    keys = new_top_keys + tail_keys
                truth = r["truth_official_key14"]
                rk = keys[:25].index(truth) + 1 if truth in keys[:25] else (keys.index(truth) + 1 if truth in keys else -1)
                ev_rows.append(dict(mid=mid, baseline_rank=r["baseline_rank"], mist_rank=rk,
                                    changed=True, eligible=True,
                                    stable=not r["raw_identity_changed"], absent=truth in absent_212))
            tier_res[t] = summarize_eval(ev_rows)
        a1_results[f"slot_{insert_slot}"] = tier_res
        print(f"  slot_{insert_slot}: DC={tier_res['DC']['all']['delta_MRR@25']:+.5f} D1={tier_res['D1']['all']['delta_MRR@25']:+.5f} D2={tier_res['D2']['all']['delta_MRR@25']:+.5f}")

    # =========================================================================
    # EXPERIMENT A2: Conditional External Coverage Rescue (PCL + NP_not_in_pool)
    # =========================================================================
    print(f"\n[{time.time()-t0:.1f}s] === EXPERIMENT A2: Conditional External Coverage (PCL + NP) ===")
    # Deduplicate external candidates per query by official_key14 (and remove any key in base pool)
    # Note: for DX, we drop truth from base pool (simulated on D2 rows by removing truth_official_key14 from base ordered_smiles/keys!)
    # For DC_ext, we keep DC's base pool (which already dropped truth for 306 rows) and allow external PCL/NP!
    a2_results = {}
    for policy_name, dmax_gate, protect_k, margin_thr, max_add in [
        ("uncond_protect1_m0.0", 99.0, 1, 0.0, 5),
        ("cond0.80_protect1_m0.5", 0.80, 1, 0.5, 5),
        ("cond0.80_protect3_m0.0", 0.80, 3, 0.0, 5),
        ("cond0.80_protect5_m-0.5", 0.80, 5, -0.5, 5),
        ("cond0.80_protect0_m1.0_r1can", 0.80, 0, 1.0, 5),
        ("cond0.80_protect3_prior_m0.0", 0.80, 3, 0.0, 5),
    ]:
        use_prior = "prior" in policy_name
        # Evaluate on D1, D2 (dilution check!), DC_ext (coverage rescue on DC), and DX (all 612 truths removed from base pool!)
        arm_out = {}
        for mode in ["D1", "D2", "DC_ext", "DX"]:
            src_tier = "D2" if mode == "DX" else ("DC" if mode == "DC_ext" else mode)
            ev_rows = []
            for r in by_tier[src_tier]:
                mid = r["mid"]
                qk = mid.rsplit("_", 1)[0]
                truth = r["truth_official_key14"]
                keys, top = v163_orders[mid]
                keys = list(keys[:25])
                top = list(top)
                base_rk = r["baseline_rank"]

                if mode == "DX":
                    # Remove truth from base pool (simulating truth absent from base COCONUT/TRAIN/CHEBI)
                    keep_pairs = [(k, s) for k, s in zip(keys, top) if k != truth]
                    keys = [p[0] for p in keep_pairs]
                    top = [p[1] for p in keep_pairs]
                    base_rk = -1

                all_base_keys = set(r["ordered_official_keys"]) if mode != "DX" else (set(r["ordered_official_keys"]) - {truth})
                # Get deduplicated external candidates not in base pool
                ext_cands = []
                seen_ext = set()
                for s in ext_by_qkey[qk]:
                    ek = off_keys[smi_idx[s]]
                    if ek and ek not in all_base_keys and ek not in seen_ext:
                        seen_ext.add(ek)
                        ext_cands.append((ek, s))

                if ext_cands and r["d_max"] < dmax_gate and len(top) > 0:
                    ext_keys = [x[0] for x in ext_cands]
                    ext_smis = [x[1] for x in ext_cands]
                    all_smis = top + ext_smis
                    s_fp, s_d2 = score_smiles_neural(qk, all_smis)
                    neural = 0.5 * z(s_fp) + 0.5 * z(s_d2)
                    if use_prior:
                        all_ks = keys + ext_keys
                        np_flag = np.array([1.0 if (get_priors(k)[0] > 0 or get_priors(k)[1] > 0) else 0.0 for k in all_ks])
                        neural = neural + 0.35 * np_flag
                    base_sc = neural[:len(top)]
                    ext_sc = neural[len(top):]
                    # Top external candidates passing margin over protected baseline
                    ref_sc = base_sc[min(protect_k, len(base_sc) - 1)] if protect_k > 0 else base_sc[0]
                    cand_order = np.argsort(-ext_sc)
                    inserted = []
                    for ci in cand_order[:max_add]:
                        if ext_sc[ci] > ref_sc + margin_thr:
                            inserted.append((ext_sc[ci], ext_keys[ci], ext_smis[ci]))
                    if inserted:
                        # Place inserted candidates starting at protect_k (sorted by score vs remaining base slots)
                        # Specifically: protect keys[:protect_k], then merge rest by score (or insert at protect_k..24)
                        if protect_k == 0:
                            # Can even take rank 1 if ext_sc[ci] > base_sc[0] + margin_thr!
                            merged = [(base_sc[i], keys[i]) for i in range(len(keys))] + [(x[0], x[1]) for x in inserted]
                            merged.sort(key=lambda x: -x[0])
                            keys = [x[1] for x in merged[:25]]
                        else:
                            head = keys[:protect_k]
                            tail_merged = [(base_sc[i], keys[i]) for i in range(protect_k, len(keys))] + [(x[0], x[1]) for x in inserted]
                            tail_merged.sort(key=lambda x: -x[0])
                            keys = (head + [x[1] for x in tail_merged])[:25]

                rk = keys[:25].index(truth) + 1 if truth in keys[:25] else -1
                ev_rows.append(dict(mid=mid, baseline_rank=base_rk, mist_rank=rk,
                                    changed=True, eligible=True,
                                    stable=not r["raw_identity_changed"], absent=truth in absent_212))
            arm_out[mode] = summarize_eval(ev_rows)
        a2_results[policy_name] = arm_out
        print(f"  {policy_name:28s}: D1={arm_out['D1']['all']['delta_MRR@25']:+.5f} D2={arm_out['D2']['all']['delta_MRR@25']:+.5f} | DC_ext={arm_out['DC_ext']['all']['mist']['MRR@25']:.5f} (delta={arm_out['DC_ext']['all']['delta_MRR@25']:+.5f}) | DX_MRR={arm_out['DX']['all']['mist']['MRR@25']:.5f} (R25={arm_out['DX']['all']['mist']['Recall@25']:.4f}) | CA_DX={arm_out['DX']['canopus_absent_212']['mist']['MRR@25']:.5f}")

    # =========================================================================
    # EXPERIMENT A3: Priors on Frozen Base Top-25 (5-fold CV over truth_official_key14)
    # =========================================================================
    print(f"\n[{time.time()-t0:.1f}s] === EXPERIMENT A3: Formula-Consensus, NP & Popularity Priors (5-fold CV) ===")
    # Assign deterministic 5-fold over the 612 unique truth_official_key14
    all_truths = sorted({r["truth_official_key14"] for r in rows})
    fold_map = {k: i % 5 for i, k in enumerate(all_truths)}

    # Build candidate-level dataset for D2 (reference-blind) and DC (with truth masked/unmasked)
    # Train on D2 out-of-fold (or DC out-of-fold) so the model learns ranking weights without seeing test molecules!
    def extract_cand_table(tier_rows, use_v163_base=True):
        records = []
        for r in tier_rows:
            mid = r["mid"]
            qk = mid.rsplit("_", 1)[0]
            keys, top = v163_orders[mid] if use_v163_base else (r["ordered_official_keys"][:25], r["ordered_smiles"][:25])
            keys = list(keys[:25])
            top = list(top[:25])
            if not top:
                continue
            s_fp, s_d2 = score_smiles_neural(qk, top)
            z_fp = z(s_fp)
            z_d2 = z(s_d2)
            # v163_sig mapped to current order
            if mid in tail_res["mapping"]:
                uid = tail_res["mapping"][mid]
                orig_top = r["ordered_smiles"][:25]
                s2i = {s: ii for ii, s in enumerate(orig_top)}
                z_v163 = np.array([v163_sig[uid][s2i[s]] for s in top], dtype=np.float64)
            else:
                z_v163 = np.zeros(len(top), dtype=np.float64)

            # Formula consensus within top-25
            fms = [formulas[smi_idx[s]] for s in top]
            f_cnt = {}
            f_fp_sum = {}
            for fi, fm in enumerate(fms):
                f_cnt[fm] = f_cnt.get(fm, 0) + 1
                f_fp_sum[fm] = f_fp_sum.get(fm, 0.0) + max(0.0, z_fp[fi] + 1.0)
            z_fcnt = z(np.array([f_cnt[fm] for fm in fms], dtype=np.float64))
            z_fsum = z(np.array([f_fp_sum[fm] for fm in fms], dtype=np.float64))

            # NP & Pop priors
            prs = np.array([get_priors(k) for k in keys], dtype=np.float64) # (N, 6): lotus, npa, l_org, l_ref, l_sub, pop
            z_lot = prs[:, 0]
            z_npa = prs[:, 1]
            z_org = z(prs[:, 2])
            z_ref = z(prs[:, 3])
            z_sub = z(prs[:, 4])
            z_pop = z(prs[:, 5])

            ranks_cur = np.arange(1, len(top) + 1, dtype=np.float64)
            inv_log_rank = -np.log(ranks_cur)
            truth = r["truth_official_key14"]
            y = np.array([1 if k == truth else 0 for k in keys], dtype=np.int64)
            records.append(dict(
                mid=mid, fold=fold_map[truth], d_max=r["d_max"], truth=truth,
                baseline_rank=r["baseline_rank"], stable=not r["raw_identity_changed"],
                absent=truth in absent_212, keys=keys, y=y,
                feats=np.column_stack([inv_log_rank, z_v163, z_fp, z_d2, z_fcnt, z_fsum, z_lot, z_npa, z_org, z_ref, z_sub, z_pop])
            ))
        return records

    recs_by_tier = {t: extract_cand_table(by_tier[t], use_v163_base=True) for t in TIERS}
    # Feature groups:
    # 0: inv_log_rank, 1: z_v163, 2: z_fp, 3: z_d2
    # 4: z_fcnt, 5: z_fsum (formula consensus - doc free!)
    # 6: in_lotus, 7: in_npatlas, 8: z_org, 9: z_ref (NP biology)
    # 10: z_sub, 11: z_pop (PubChem popularity)
    feature_sets = {
        "formula_consensus_keep1": ([0, 1, 2, 3, 4, 5], True),
        "formula_consensus_unlock1_d80": ([0, 1, 2, 3, 4, 5], False),
        "np_bio_only_keep1": ([0, 1, 2, 3, 6, 7, 8, 9], True),
        "np_bio_only_unlock1_d80": ([0, 1, 2, 3, 6, 7, 8, 9], False),
        "np_plus_pop_keep1": ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], True),
        "np_plus_pop_unlock1_d80": ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], False),
    }

    a3_results = {}
    for fs_name, (cols, keep1) in feature_sets.items():
        # Train 5-fold CV LogisticRegression on D2 (where truth is present and reference-blind)
        # Apply OOF model to D2, DC, and D1 (with d_max < 0.80 guard when keep1=False)
        models_by_fold = {}
        for f in range(5):
            X_tr = np.vstack([rec["feats"][:, cols] for rec in recs_by_tier["D2"] if rec["fold"] != f])
            y_tr = np.concatenate([rec["y"] for rec in recs_by_tier["D2"] if rec["fold"] != f])
            clf = LogisticRegression(C=0.5, max_iter=500)
            clf.fit(X_tr, y_tr)
            models_by_fold[f] = clf

        tier_res = {}
        for t in TIERS:
            ev_rows = []
            for rec in recs_by_tier[t]:
                clf = models_by_fold[rec["fold"]]
                sc = clf.decision_function(rec["feats"][:, cols])
                keys = list(rec["keys"])
                if keep1 or rec["d_max"] >= 0.80:
                    ord_idx = [0] + sorted(range(1, len(keys)), key=lambda i: -sc[i])
                else:
                    ord_idx = sorted(range(len(keys)), key=lambda i: -sc[i])
                new_keys = [keys[i] for i in ord_idx]
                truth = rec["truth"]
                rk = new_keys.index(truth) + 1 if truth in new_keys else -1
                ev_rows.append(dict(mid=rec["mid"], baseline_rank=rec["baseline_rank"], mist_rank=rk,
                                    changed=True, eligible=True, stable=rec["stable"], absent=rec["absent"]))
            tier_res[t] = summarize_eval(ev_rows)
        a3_results[fs_name] = tier_res
        dc_a = tier_res["DC"]["all"]
        d1_a = tier_res["D1"]["all"]
        d2_a = tier_res["D2"]["all"]
        dc_ca = tier_res["DC"]["canopus_absent_212"]
        d2_ca = tier_res["D2"]["canopus_absent_212"]
        print(f"  {fs_name:30s}: DC={dc_a['delta_MRR@25']:+.5f} (dmg={dc_a['rank1_damage']}, res={dc_a['rescues']}) | D1={d1_a['delta_MRR@25']:+.5f} (dmg={d1_a['rank1_damage']}) | D2={d2_a['delta_MRR@25']:+.5f} (dmg={d2_a['rank1_damage']}) | CA: DC={dc_ca['delta_MRR@25']:+.5f} D2={d2_ca['delta_MRR@25']:+.5f}")

    # Save Task 2(a) summary
    out_path = MAIN / "artifacts/validation/swarm_class3_pool_priors_20261214.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"a1_tail_gt25": a1_results, "a2_conditional_coverage": a2_results, "a3_priors_5fold_cv": a3_results}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
