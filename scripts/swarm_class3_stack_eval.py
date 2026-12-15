"""Evaluate Class3DualContrastNet, 4-ckpt FPNet, and Pure Conditional PCL/NP Rescue on top of v164 (fix1_ens52_m0.35)."""
from __future__ import annotations

import json
import os
import pathlib
import pickle
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

MAIN = pathlib.Path(os.environ.get("CASMI_MAIN_DIR", r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry"))
_TMP = MAIN / "artifacts" / "scratch" / "tmp"
_TMP.mkdir(parents=True, exist_ok=True)
for _ev in ("TMP", "TEMP", "TMPDIR"):
    os.environ[_ev] = str(_TMP)

WORKTREE = pathlib.Path(__file__).resolve().parents[1]
ASSETS_ROOT = MAIN if (MAIN / "artifacts/mist_np_gate_20261212").exists() else WORKTREE

sys.path.insert(0, str(MAIN))
sys.path.insert(0, str(WORKTREE))
sys.path.insert(0, str(ASSETS_ROOT / "artifacts/swarm_v164_bundle"))
sys.path.insert(0, str(ASSETS_ROOT / "artifacts/ref_datasets/v4b/code"))

from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import ADDUCT_IX, prep_peaks
from casmi import chem as v4_chem
from meta_ranker_infer import Ens52MetaRanker, build_ens52_features
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger
from scripts.evaluate_iter17_swap import swap
from scripts.evaluate_mist_np_pair import paired
from scripts.swarm_class3_train_contrastive import Class3DualContrastNet, collate_spectra, N_BITS

TE = rdMolStandardize.TautomerEnumerator()


def z_norm(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= 1e-8:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gate_dir = ASSETS_ROOT / "artifacts/mist_np_gate_20261212"
    rows = json.loads((gate_dir / "baseline_rows.json").read_text(encoding="utf-8"))["rows"]
    specs_json = json.loads((gate_dir / "primary_queries.json").read_text(encoding="utf-8"))["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs_json if r["included_in_primary_metrics"]}
    ov = json.loads((ASSETS_ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_text(encoding="utf-8"))
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    with open(MAIN / "artifacts/scratch/swarm_meta_ranker_cache.pkl", "rb") as f:
        cache_list = pickle.load(f)
    cache_by_mid = {c["mid"]: c for c in cache_list}

    # Reconstruct exact GroupKFold split matching swarm_meta_ranker_export_bundle.py (all K >= 2 rows across cache_list)
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    grp_arr = np.array([c["truth_key"] for c in cache_list if len(c["keys25"]) >= 2 for _ in c["keys25"]])
    fold_of_truth = {}
    for f_idx, (_, val_idx) in enumerate(gkf.split(np.zeros(len(grp_arr)), np.zeros(len(grp_arr)), groups=grp_arr)):
        for k in np.unique(grp_arr[val_idx]):
            fold_of_truth[str(k)] = f_idx

    ranker = Ens52MetaRanker(ASSETS_ROOT / "artifacts/swarm_v164_bundle")
    four_orig = json.loads((ASSETS_ROOT / "artifacts/iter17_local_20261214/scores.json").read_text(encoding="utf-8"))

    # Compute exact Fix #1 v164 predictions & OOF orderings
    by_tier = {t: [r for r in rows if r["tier"] == t] for t in TIERS}
    c2a_chosen_by_tier = {}
    for t in TIERS:
        contenders = []
        for r in by_tier[t]:
            mid = r["mid"]
            if mid not in four_orig["mapping"]:
                continue
            idx = four_orig["mapping"][mid]
            if not any(sp["adduct"] in COVERED for sp in spectra[mid.rsplit("_", 1)[0]]):
                pick = challenger(four_orig["slates"][idx], r["ordered_official_keys"][:25], four_orig["scores"][idx])
                if pick is not None:
                    contenders.append((pick[0], pick[1], mid, pick[2]))
        contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
        c2a_chosen_by_tier[t] = {mid: ci for _, _, mid, ci in contenders[:15]}

    # Load Class3DualContrastNet + query cache (FPNet + D2)
    qcache = np.load(MAIN / "artifacts/scratch/class3_query_embeddings.npz", allow_pickle=True)
    qkeys_c = list(qcache["qkeys"])
    d2_z_by_qkey = {k: qcache["d2_z"][i] for i, k in enumerate(qkeys_c)}
    fpnet_z_by_qkey = {k: qcache["fpnet_z"][i] for i, k in enumerate(qkeys_c)}

    ck = torch.load(MAIN / "artifacts/scratch/class3_dual_contrast_net.pt", map_location="cpu", weights_only=True)
    c3_model = Class3DualContrastNet(d=256, layers=5, heads=8, proj_dim=256, drop=0.1).to(device)
    c3_model.load_state_dict(ck["model"])
    c3_model.eval()

    # Load external PCL & NP not in pool
    pcl = pd.read_parquet(ASSETS_ROOT / "artifacts/coverage/pubchemlite_curated.parquet")
    np_tab = pd.read_parquet(ASSETS_ROOT / "artifacts/ref_datasets/dmitriigluzdov_np_table/natural_products.parquet")
    pcl_mass = pcl["exact_mass"].values.astype(np.float64)
    pcl_smi = pcl["canonical_smiles"].values.astype(str)
    np_ext = np_tab[(~np_tab["in_casmi_pool"]) & np_tab["mono_mass"].notna() & (np_tab["smiles"] != "")].copy()
    np_ext_mass = np_ext["mono_mass"].values.astype(np.float64)
    np_ext_smi = np_ext["smiles"].values.astype(str)
    np_ext_sk = dict(zip(np_ext["smiles"].astype(str), np_ext["scorer_key"].astype(str)))

    ext_by_qkey = {}
    all_smis = {s for r in rows for s in r["ordered_smiles"][:25]}
    for qk, sps in spectra.items():
        m0 = neutral_mass(float(sps[0]["precursor_mz"]), str(sps[0]["adduct"]))
        m_pcl = (np.abs(pcl_mass - m0) / m0 * 1e6) <= 8.5
        m_np = (np.abs(np_ext_mass - m0) / m0 * 1e6) <= 8.5
        cands = list(dict.fromkeys(list(pcl_smi[m_pcl]) + list(np_ext_smi[m_np])))
        ext_by_qkey[qk] = cands
        all_smis.update(cands)

    print(f"[{time.time()-t0:.1f}s] Computing 6930/10226 FPs for {len(all_smis):,} base-top25 + ext SMILES...", flush=True)
    bits_6930 = np.load(ASSETS_ROOT / "external_candidates/fp_bits.npy")
    bits_10k = np.load(ASSETS_ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy")
    m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m3_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)

    smi_list = sorted(all_smis)
    smi_idx = {s: i for i, s in enumerate(smi_list)}
    fp6930 = np.zeros((len(smi_list), len(bits_6930)), dtype=np.uint8)
    fp10k = np.zeros((len(smi_list), len(bits_10k)), dtype=np.uint8)
    fp10k_ok = np.zeros(len(smi_list), dtype=bool)
    ext_key_map = {}

    base_key_map = {}
    for r in rows:
        for s, k in zip(r["ordered_smiles"][:25], r["ordered_official_keys"][:25]):
            base_key_map[s] = k

    cache_fp_np = np.load(ASSETS_ROOT / "artifacts/cache/np1097_fp_cache.npz")
    cached_fp_arr = cache_fp_np["fp_mat"].astype(np.uint8)
    cached_ok_arr = cache_fp_np["fp_ok"].astype(bool)
    tail_res = json.loads((ASSETS_ROOT / "artifacts/iter17_tail_20261214/full/result.json").read_text(encoding="utf-8"))
    tail_res_smis = sorted({s for r in rows if r["mid"] in tail_res["mapping"] for s in r["ordered_smiles"][:25]})
    cache_10k_map = {s: (cached_fp_arr[ii], bool(cached_ok_arr[ii])) for ii, s in enumerate(tail_res_smis)} if len(tail_res_smis) == len(cached_fp_arr) else {}
    del cached_fp_arr, cached_ok_arr, cache_fp_np

    for i, s in enumerate(smi_list):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            m2 = m2_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            m3 = m3_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            rk = rk_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            mac = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
            fp6930[i] = np.concatenate([m2, m3, rk, mac], dtype=np.uint8)[bits_6930]
        if s in cache_10k_map:
            fp10k[i], fp10k_ok[i] = cache_10k_map[s]
        else:
            rf = v4_chem.raw_fingerprint(s)
            if rf is not None:
                fp10k[i] = rf[bits_10k].astype(np.uint8)
                fp10k_ok[i] = True
        if s not in base_key_map:
            if s in np_ext_sk and np_ext_sk[s]:
                ext_key_map[s] = np_ext_sk[s]
            elif m is not None:
                try:
                    ext_key_map[s] = Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
                except Exception:
                    ext_key_map[s] = ""
            else:
                ext_key_map[s] = ""

    fp6930_norm = np.sqrt(np.maximum(1.0, fp6930.sum(axis=1).astype(np.float64)))
    fp10k_sum = fp10k.sum(axis=1).astype(np.float64)
    fp10k_norm = np.sqrt(np.maximum(1.0, fp10k_sum))

    # Encode all SMILES + spectra with Class3DualContrastNet
    with torch.inference_mode():
        z_mols = []
        for st in range(0, len(smi_list), 512):
            t_fp = torch.from_numpy(fp6930[st:st+512].astype(np.float32)).to(device)
            z_mols.append(c3_model.encode_molecule(t_fp).cpu().numpy())
        z_mols = np.concatenate(z_mols, axis=0)

        q_items, q_map = [], []
        for qk, sps in spectra.items():
            for sp in sps[:16]:
                pm, pi = prep_peaks(sp["mz"], sp["intensity"], float(sp["precursor_mz"]), max_peaks=96)
                ad_ix = ADDUCT_IX.get(str(sp["adduct"]), ADDUCT_IX["<unk>"])
                md = 1.0 if str(sp["adduct"]).endswith("+") else -1.0
                q_items.append((pm, pi, float(sp["precursor_mz"]), ad_ix, 25.0, 0.0, md))
                q_map.append(qk)
        q_z_list, q_fp_list = [], []
        for st in range(0, len(q_items), 256):
            zs, fpl = c3_model.encode_spectrum(*collate_spectra(q_items[st:st+256], device=device))
            q_z_list.append(zs.cpu().numpy())
            q_fp_list.append(fpl.cpu().numpy())
        q_z_all = np.concatenate(q_z_list, axis=0)
        q_fp_all = np.concatenate(q_fp_list, axis=0)

    c3_z_by_qk, c3_fp_by_qk = {}, {}
    for k, zv, fpv in zip(q_map, q_z_all, q_fp_all):
        c3_z_by_qk.setdefault(k, []).append(zv)
        c3_fp_by_qk.setdefault(k, []).append(fpv)
    c3_z_mean = {k: np.mean(v, axis=0) / max(1e-8, np.linalg.norm(np.mean(v, axis=0))) for k, v in c3_z_by_qk.items()}
    c3_fp_mean = {k: np.mean(v, axis=0) for k, v in c3_fp_by_qk.items()}

    def score_all_channels(qk: str, smis: list[str]):
        idxs = np.asarray([smi_idx[s] for s in smis], dtype=np.int64)
        # 4-ckpt FPNet
        zfp = fpnet_z_by_qkey[qk].astype(np.float64)
        s_fpnet = (fp6930[idxs].astype(np.float64) @ zfp) / fp6930_norm[idxs]
        # D2
        zd2 = d2_z_by_qkey[qk].astype(np.float64)
        F10 = fp10k[idxs].astype(np.float64)
        ok = fp10k_ok[idxs]
        p = 1.0 / (1.0 + np.exp(-np.clip(zd2, -20.0, 20.0)))
        p2 = float((p * p).sum())
        fdot = F10 @ p
        dot = F10 @ zd2
        tan = fdot / np.maximum(1e-9, fp10k_sum[idxs] + p2 - fdot)
        cos = dot / fp10k_norm[idxs]
        tan[~ok] = np.nan
        cos[~ok] = np.nan
        s_d2 = 0.5 * z_norm(tan) + 0.5 * z_norm(cos)
        # C3
        s_c3_cos = z_mols[idxs] @ c3_z_mean[qk]
        s_c3_fp = (fp6930[idxs].astype(np.float64) @ c3_fp_mean[qk]) / fp6930_norm[idxs]
        return s_fpnet, s_d2, s_c3_cos, s_c3_fp

    # Compute exact v164 OOF scores & orderings for all 1836 rows
    print(f"[{time.time()-t0:.1f}s] Computing exact v164 OOF baseline + stacking tests...", flush=True)
    v164_data = {}
    for t in TIERS:
        for r in by_tier[t]:
            mid = r["mid"]
            qk = mid.rsplit("_", 1)[0]
            top = list(r["ordered_smiles"][:25])
            keys = list(r["ordered_official_keys"][:25])
            K = len(top)
            c = cache_by_mid[mid]
            c2a_ci = c2a_chosen_by_tier[t].get(mid)
            if K >= 3 and r["d_max"] < 0.80:
                X52 = build_ens52_features(top, c["cos8"], c["jn4"], c["d2_tan"], c["d2_cos"])
                sc_v164 = ranker.predict_fold(X52, fold_of_truth[r["truth_official_key14"]])
                if c2a_ci is not None:
                    # Preserve C2a blind R1 swap: put c2a_ci first, rest sorted by sc_v164
                    ord_v164 = [c2a_ci] + sorted([i for i in range(K) if i != c2a_ci], key=lambda i: -sc_v164[i])
                else:
                    adj = sc_v164.copy()
                    adj[0] += 0.35
                    ord_v164 = sorted(range(K), key=lambda i: -adj[i])
            else:
                sc_v164 = np.zeros(K, dtype=np.float64)
                ord_v164 = list(range(K))

            s_fpnet, s_d2, s_c3_cos, s_c3_fp = score_all_channels(qk, top) if K >= 1 else (np.zeros(0),)*4
            v164_data[mid] = dict(
                r=r, qk=qk, top=top, keys=keys, K=K,
                sc_v164=sc_v164, ord_v164=ord_v164,
                c2a_locked=(c2a_ci is not None),
                s_fpnet=z_norm(s_fpnet), s_d2=z_norm(s_d2),
                s_c3_cos=z_norm(s_c3_cos), s_c3_fp=z_norm(s_c3_fp),
            )

    def summarize(ev_rows):
        return {
            "all": paired(ev_rows),
            "identity_stable": paired([x for x in ev_rows if x["stable"]]),
            "canopus_absent_212": paired([x for x in ev_rows if x["absent"]]),
            "canopus_absent_stable_199": paired([x for x in ev_rows if x["absent"] and x["stable"]]),
            "pos_only": paired([x for x in ev_rows if x["all_pos"]]),
            "neg_or_mixed": paired([x for x in ev_rows if not x["all_pos"]]),
        }

    # 1. Evaluate v164 exact, v164 + C3 + FPNet (5-fold OOF residual Logistic/blend on top of v164)
    stack_results = {}
    # Pure v164
    v164_res = {}
    for t in TIERS:
        ev = []
        for r in by_tier[t]:
            d = v164_data[r["mid"]]
            new_keys = [d["keys"][i] for i in d["ord_v164"]]
            truth = r["truth_official_key14"]
            rk = new_keys.index(truth) + 1 if truth in new_keys else -1
            ev.append(dict(mid=r["mid"], baseline_rank=r["baseline_rank"], mist_rank=rk,
                           changed=True, eligible=True, stable=not r["raw_identity_changed"],
                           absent=truth in absent_212, all_pos=r["all_positive"]))
        v164_res[t] = summarize(ev)
    stack_results["v164_fix1_ens52_m035"] = v164_res

    # Test additive linear blends + 5-fold OOF residual on top of v164 (only for d_max < 0.80 & K >= 3)
    for label, w_fp, w_c3cos, w_c3fp, r1_margin in [
        ("v164_plus_c3_0.15", 0.0, 0.10, 0.05, 0.35),
        ("v164_plus_c3_negonly_0.25", 0.0, 0.17, 0.08, 0.35),
        ("v164_plus_fpnet_0.15", 0.15, 0.0, 0.0, 0.35),
        ("v164_plus_fpnet0.15_c3_0.10", 0.15, 0.07, 0.03, 0.35),
    ]:
        arm = {}
        neg_only = "negonly" in label
        for t in TIERS:
            ev = []
            for r in by_tier[t]:
                d = v164_data[r["mid"]]
                K = d["K"]
                if K >= 3 and r["d_max"] < 0.80:
                    sc = d["sc_v164"].copy()
                    if (not neg_only) or (not r["all_positive"]):
                        sc = sc + w_fp * d["s_fpnet"] + w_c3cos * d["s_c3_cos"] + w_c3fp * d["s_c3_fp"]
                    if d["c2a_locked"]:
                        ci = d["ord_v164"][0]
                        ord_idx = [ci] + sorted([i for i in range(K) if i != ci], key=lambda i: -sc[i])
                    else:
                        adj = sc.copy()
                        adj[0] += r1_margin
                        ord_idx = sorted(range(K), key=lambda i: -adj[i])
                else:
                    ord_idx = d["ord_v164"]
                new_keys = [d["keys"][i] for i in ord_idx]
                truth = r["truth_official_key14"]
                rk = new_keys.index(truth) + 1 if truth in new_keys else -1
                ev.append(dict(mid=r["mid"], baseline_rank=r["baseline_rank"], mist_rank=rk,
                               changed=True, eligible=True, stable=not r["raw_identity_changed"],
                               absent=truth in absent_212, all_pos=r["all_positive"]))
            arm[t] = summarize(ev)
        stack_results[label] = arm

    # 2. Pure Conditional External Coverage (PCL + NP) layered on top of v164 WITHOUT altering base-vs-base order!
    ext_on_v164 = {}
    for pname, dmax_gate, protect_k, margin_thr, max_add, use_c3 in [
        ("v164_ext_prot1_m0.5", 0.80, 1, 0.5, 5, False),
        ("v164_ext_prot3_m0.0", 0.80, 3, 0.0, 5, False),
        ("v164_ext_prot5_m-0.5", 0.80, 5, -0.5, 5, False),
        ("v164_ext_prot1_m0.5_c3", 0.80, 1, 0.5, 5, True),
        ("v164_ext_prot0_m1.2_c3", 0.80, 0, 1.2, 5, True),
    ]:
        arm = {}
        for mode in ["D1", "D2", "DC_ext", "DX"]:
            src_tier = "D2" if mode == "DX" else ("DC" if mode == "DC_ext" else mode)
            ev = []
            for r in by_tier[src_tier]:
                mid = r["mid"]
                d = v164_data[mid]
                qk = d["qk"]
                truth = r["truth_official_key14"]
                # Start from exact v164 ordering!
                keys = [d["keys"][i] for i in d["ord_v164"]]
                top = [d["top"][i] for i in d["ord_v164"]]
                base_rk = r["baseline_rank"]
                if mode == "DX":
                    keep_pairs = [(k, s) for k, s in zip(keys, top) if k != truth]
                    keys = [p[0] for p in keep_pairs]
                    top = [p[1] for p in keep_pairs]
                    base_rk = -1

                all_base_keys = set(r["ordered_official_keys"]) if mode != "DX" else (set(r["ordered_official_keys"]) - {truth})
                ext_cands = []
                seen_ext = set()
                for s in ext_by_qkey[qk]:
                    ek = ext_key_map.get(s, "")
                    if ek and ek not in all_base_keys and ek not in seen_ext:
                        seen_ext.add(ek)
                        ext_cands.append((ek, s))

                if ext_cands and r["d_max"] < dmax_gate and len(top) > 0:
                    ext_keys = [x[0] for x in ext_cands]
                    ext_smis = [x[1] for x in ext_cands]
                    all_smis = top + ext_smis
                    s_fp, s_d2, s_c3c, s_c3f = score_all_channels(qk, all_smis)
                    if use_c3:
                        neural = 0.40 * z_norm(s_fp) + 0.40 * z_norm(s_d2) + 0.20 * z_norm(0.65 * z_norm(s_c3c) + 0.35 * z_norm(s_c3f))
                    else:
                        neural = 0.50 * z_norm(s_fp) + 0.50 * z_norm(s_d2)
                    base_sc = neural[:len(top)]
                    ext_sc = neural[len(top):]
                    ref_idx = min(protect_k, len(base_sc) - 1) if protect_k > 0 else 0
                    ref_sc = base_sc[ref_idx]
                    picks = []
                    for ci in np.argsort(-ext_sc)[:max_add]:
                        if ext_sc[ci] > ref_sc + margin_thr:
                            picks.append((ext_sc[ci], ext_keys[ci]))
                    if picks:
                        # PURE INSERTION: preserve exact base order for head AND remaining base tail!
                        # Insert passing external candidates at protect_k (or rank 0 if protect_k==0) without reshuffling base!
                        picks.sort(key=lambda x: -x[0])
                        ins_keys = [x[1] for x in picks]
                        new_keys = keys[:protect_k] + ins_keys + keys[protect_k:]
                        keys = new_keys[:25]

                rk = keys[:25].index(truth) + 1 if truth in keys[:25] else -1
                ev.append(dict(mid=mid, baseline_rank=base_rk, mist_rank=rk,
                               changed=True, eligible=True, stable=not r["raw_identity_changed"],
                               absent=truth in absent_212, all_pos=r["all_positive"]))
            arm[mode] = summarize(ev)
        ext_on_v164[pname] = arm

    print("\n=== STACKING C3 / FPNet ON TOP OF v164 (fix1_ens52_m0.35) ===")
    for k, res in stack_results.items():
        dc, d1, d2 = res["DC"], res["D1"], res["D2"]
        print(f"  {k:28s}: DC={dc['all']['delta_MRR@25']:+.5f} (CA={dc['canopus_absent_212']['delta_MRR@25']:+.5f}, neg={dc['neg_or_mixed']['delta_MRR@25']:+.5f}, dmg={dc['all']['rank1_damage']}) | D1={d1['all']['delta_MRR@25']:+.5f} (dmg={d1['all']['rank1_damage']}) | D2={d2['all']['delta_MRR@25']:+.5f} (CA={d2['canopus_absent_212']['delta_MRR@25']:+.5f}, neg={d2['neg_or_mixed']['delta_MRR@25']:+.5f}, dmg={d2['all']['rank1_damage']})")

    print("\n=== PURE CONDITIONAL PCL/NP INSERTION ON TOP OF v164 (BASE ORDER PRESERVED) ===")
    for k, arm in ext_on_v164.items():
        d1 = arm["D1"]["all"]
        d2 = arm["D2"]["all"]
        dce = arm["DC_ext"]["all"]
        dx = arm["DX"]["all"]
        dxc = arm["DX"]["canopus_absent_212"]
        print(f"  {k:24s}: D1={d1['delta_MRR@25']:+.5f} (v164={v164_res['D1']['all']['delta_MRR@25']:+.5f}) D2={d2['delta_MRR@25']:+.5f} (v164={v164_res['D2']['all']['delta_MRR@25']:+.5f}) | DC_ext={dce['mist']['MRR@25']:.5f} (d={dce['delta_MRR@25']:+.5f}) | DX={dx['mist']['MRR@25']:.5f} (R25={dx['mist']['Recall@25']:.4f}, CA_DX={dxc['mist']['MRR@25']:.5f})")

    out = {"stack_on_v164": stack_results, "pure_conditional_ext_on_v164": ext_on_v164}
    out_p = MAIN / "artifacts/validation/swarm_class3_stack_20261214.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[{time.time()-t0:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
