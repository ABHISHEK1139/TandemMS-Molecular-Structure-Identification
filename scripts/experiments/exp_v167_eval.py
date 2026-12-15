"""Evaluate v165, v166 (with exact C2a fix1 + bootstrap CIs) and v167 (Conditional PCL+NP Rescue on top of v166/v165)."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

MAIN_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN_ROOT))
sys.path.insert(0, str(MAIN_ROOT / "src/models"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(MAIN_ROOT / "artifacts/ref_datasets/v4b/code"))
sys.path.insert(0, str(MAIN_ROOT / "artifacts/ref_datasets/dreamsfp_d2"))
sys.path.insert(0, str(MAIN_ROOT / "artifacts/ref_datasets/scorer_x1full"))

import exp_v165_v166_tune as base_exp  # noqa: E402
from src.core.preprocessing_v3 import neutral_mass  # noqa: E402
from src.models.fpnet import ADDUCT_IX, prep_peaks  # noqa: E402
from casmi import chem as v4_chem, fpnet as v4_fpnet, spectra as v4_spmod  # noqa: E402
import spec2mol_runtime as dreams_rt  # noqa: E402
from spec2mol_np import Spec2MolNP  # noqa: E402
from scripts.swarm_class3_train_contrastive import Class3DualContrastNet, collate_spectra  # noqa: E402
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger  # noqa: E402
from scripts.evaluate_iter17_swap import swap  # noqa: E402
from scripts.evaluate_mist_np_pair import paired  # noqa: E402

spec_ab = importlib.util.spec_from_file_location("abl", MAIN_ROOT / "scripts/swarm_meta_ranker_ablation.py")
abl = importlib.util.module_from_spec(spec_ab)
spec_ab.loader.exec_module(abl)

TE = rdMolStandardize.TautomerEnumerator()
TE.SetMaxTautomers(50)


def main():
    t0 = time.time()
    device = "cuda"
    rows = pickle.loads(base_exp.CACHE_PATH.read_bytes())
    raw_rows = json.loads(base_exp.RAW_ROWS.read_bytes())["rows"]
    specs = {r["raw_key14"]: r["spectra"] for r in json.loads(base_exp.SPECS_JSON.read_bytes())["rows"] if r["included_in_primary_metrics"]}
    extra = pickle.loads(base_exp.EXTRA_PKL.read_bytes())
    e1_data = json.loads(base_exp.E1_PS_PATH.read_bytes())
    ps_meta = json.loads(base_exp.PS_META_PATH.read_bytes())["by_raw_key14"]
    fiora_mean = json.loads(base_exp.FIORA_PATH.read_bytes())["mean"]
    ov = json.loads((MAIN_ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_bytes())
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    # Exact C2a blind chosen
    four_orig = json.loads((MAIN_ROOT / "artifacts/iter17_local_20261214/scores.json").read_bytes())
    c2a_chosen = {}
    for t in TIERS:
        contenders = []
        for r in raw_rows:
            if r["tier"] != t or r["mid"] not in four_orig["mapping"]:
                continue
            mid = r["mid"]
            idx = four_orig["mapping"][mid]
            if not any(sp["adduct"] in COVERED for sp in specs[mid.rsplit("_", 1)[0]]):
                pick = challenger(four_orig["slates"][idx], r["ordered_official_keys"][:25], four_orig["scores"][idx])
                if pick is not None:
                    contenders.append((pick[0], pick[1], mid, pick[2]))
        contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
        for _, _, mid, ci in contenders[:15]:
            c2a_chosen[mid] = ci

    # PCL + non-pool NP external candidates
    pcl = pd.read_parquet(MAIN_ROOT / "artifacts/coverage/pubchemlite_curated.parquet")
    np_tab = pd.read_parquet(MAIN_ROOT / "artifacts/ref_datasets/dmitriigluzdov_np_table/natural_products.parquet")
    pcl_mass = pcl["exact_mass"].values.astype(np.float64)
    pcl_smi = pcl["canonical_smiles"].values.astype(str)
    np_ext = np_tab[(~np_tab["in_casmi_pool"]) & np_tab["mono_mass"].notna() & (np_tab["smiles"] != "")].copy()
    np_ext_mass = np_ext["mono_mass"].values.astype(np.float64)
    np_ext_smi = np_ext["smiles"].values.astype(str)
    np_ext_sk = dict(zip(np_ext["smiles"].astype(str), np_ext["scorer_key"].astype(str)))

    ext_by_qk = {}
    all_smis = {s for r in raw_rows for s in r["ordered_smiles"][:25]}
    for qk, sps in specs.items():
        m0 = neutral_mass(float(sps[0]["precursor_mz"]), str(sps[0]["adduct"]))
        m_pcl = (np.abs(pcl_mass - m0) / m0 * 1e6) <= 8.5
        m_np = (np.abs(np_ext_mass - m0) / m0 * 1e6) <= 8.5
        cands = list(dict.fromkeys(list(pcl_smi[m_pcl]) + list(np_ext_smi[m_np])))
        ext_by_qk[qk] = cands
        all_smis.update(cands)

    smi_list = sorted(all_smis)
    smi_idx = {s: i for i, s in enumerate(smi_list)}

    # Build 6930 and 10226 FPs for top25 + ext
    bits_6930 = np.load(MAIN_ROOT / "external_candidates/fp_bits.npy")
    bits_10k = np.load(MAIN_ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy")
    m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m3_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)

    fp6930 = np.zeros((len(smi_list), len(bits_6930)), dtype=np.uint8)
    fp10k = np.zeros((len(smi_list), len(bits_10k)), dtype=np.uint8)
    fp10k_ok = np.zeros(len(smi_list), dtype=bool)
    ext_key_map = {}
    base_key_map = {s: k for r in raw_rows for s, k in zip(r["ordered_smiles"][:25], r["ordered_official_keys"][:25])}

    for i, s in enumerate(smi_list):
        m = Chem.MolFromSmiles(s) if s and s not in ("C", "CC", "CCC") else None
        if m is not None:
            m2 = m2_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            m3 = m3_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            rk = rk_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            mac = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
            fp6930[i] = np.concatenate([m2, m3, rk, mac], dtype=np.uint8)[bits_6930]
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
    print(f"[{time.time()-t0:.1f}s] Built FPs for {len(smi_list)} SMILES", flush=True)

    # Encode queries + molecules on D2, Spec2Mol-NP, Class3DualContrastNet
    qcache = np.load(MAIN_ROOT / "artifacts/scratch/class3_query_embeddings.npz", allow_pickle=True)
    qkeys_c = list(qcache["qkeys"])
    d2_z_by_qk = {k: qcache["d2_z"][i] for i, k in enumerate(qkeys_c)}

    # Spec2Mol-NP
    ck_s2m = torch.load(MAIN_ROOT / "artifacts/spec2mol_np/best.pt", map_location="cpu", weights_only=False)
    cfg_s2m = ck_s2m.get("cfg", {"nbits": 10226, "d": 320, "layers": 6, "heads": 8, "embed_dim": 256})
    s2m_m = Spec2MolNP(**cfg_s2m).to(device).eval()
    s2m_m.load_state_dict(ck_s2m["model"])

    items_s, map_s, items_m, map_m = [], [], [], []
    for qk, sps in specs.items():
        sps_u = sps[:16]
        for sp in sps_u:
            pm, pi = v4_fpnet.prep_peaks(sp["mz"], sp["intensity"], sp["precursor_mz"])
            ad = sp["adduct"]
            md = 1.0 if ad.endswith("+") else -1.0
            items_s.append(dict(mz=pm, it=pi, prec=float(sp["precursor_mz"]), adduct_ix=v4_chem.adduct_index(ad), ce=0.0, ce_known=0.0, n_merged=1, mode=md))
            map_s.append(qk)
        for md in (1.0, -1.0):
            grp = [x for x in sps_u if (1.0 if x["adduct"].endswith("+") else -1.0) == md]
            if not grp:
                continue
            mm, ii = v4_spmod.merge_spectra([(x["mz"], x["intensity"]) for x in grp])
            prec = float(np.median([x["precursor_mz"] for x in grp]))
            pm, pi = v4_fpnet.prep_peaks(mm, ii, prec)
            ads = [x["adduct"] for x in grp]
            ad = max(ads, key=ads.count)
            items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=v4_chem.adduct_index(ad), ce=0.0, ce_known=0.0, n_merged=min(len(grp), 8), mode=md))
            map_m.append(qk)

    with torch.inference_mode():
        sz_l, sz_z = [], []
        for st in range(0, len(items_s), 64):
            a, b, _ = s2m_m.encode_spectra(*v4_fpnet.collate(items_s[st:st + 64], device))
            sz_l.append(a.float().cpu().numpy()); sz_z.append(b.float().cpu().numpy())
        mz_l, mz_z = [], []
        for st in range(0, len(items_m), 64):
            a, b, _ = s2m_m.encode_spectra(*v4_fpnet.collate(items_m[st:st + 64], device))
            mz_l.append(a.float().cpu().numpy()); mz_z.append(b.float().cpu().numpy())
        sz_l, sz_z = np.concatenate(sz_l, 0), np.concatenate(sz_z, 0)
        mz_l, mz_z = np.concatenate(mz_l, 0), np.concatenate(mz_z, 0)
        bsl, bsz, bml, bmz = {}, {}, {}, {}
        for k, a, b in zip(map_s, sz_l, sz_z):
            bsl.setdefault(k, []).append(a); bsz.setdefault(k, []).append(b)
        for k, a, b in zip(map_m, mz_l, mz_z):
            bml.setdefault(k, []).append(a); bmz.setdefault(k, []).append(b)
        s2m_fp_qk = {k: 0.5 * (np.mean(bsl[k], 0) + np.mean(bml[k], 0)) for k in bsl}
        s2m_zv_qk = {}
        for k in bsz:
            zv = 0.5 * (np.mean(bsz[k], 0) + np.mean(bmz[k], 0))
            s2m_zv_qk[k] = zv / max(1e-8, float(np.linalg.norm(zv)))
        m_s2m = np.concatenate([s2m_m.encode_molecules(torch.as_tensor(fp10k[st:st + 2048].astype(np.float32), device=device)).float().cpu().numpy() for st in range(0, len(smi_list), 2048)], 0)
    del s2m_m; torch.cuda.empty_cache()

    # Class3DualContrastNet
    ck_c3 = torch.load(MAIN_ROOT / "artifacts/scratch/class3_dual_contrast_net.pt", map_location="cpu", weights_only=True)
    c3_m = Class3DualContrastNet(d=256, layers=5, heads=8, proj_dim=256, drop=0.1).to(device).eval()
    c3_m.load_state_dict(ck_c3["model"])
    with torch.inference_mode():
        m_c3 = np.concatenate([c3_m.encode_molecule(torch.from_numpy(fp6930[st:st + 512].astype(np.float32)).to(device)).cpu().numpy() for st in range(0, len(smi_list), 512)], 0)
        q_items, q_map = [], []
        for qk, sps in specs.items():
            for sp in sps[:16]:
                pm, pi = prep_peaks(sp["mz"], sp["intensity"], float(sp["precursor_mz"]), max_peaks=96)
                ad_ix = ADDUCT_IX.get(str(sp["adduct"]), ADDUCT_IX["<unk>"])
                md = 1.0 if str(sp["adduct"]).endswith("+") else -1.0
                q_items.append((pm, pi, float(sp["precursor_mz"]), ad_ix, 25.0, 0.0, md))
                q_map.append(qk)
        qz_l, qfp_l = [], []
        for st in range(0, len(q_items), 256):
            zs, fpl = c3_m.encode_spectrum(*collate_spectra(q_items[st:st + 256], device=device))
            qz_l.append(zs.cpu().numpy()); qfp_l.append(fpl.cpu().numpy())
        qz_all, qfp_all = np.concatenate(qz_l, 0), np.concatenate(qfp_l, 0)
        bz, bfp = {}, {}
        for k, zv, fv in zip(q_map, qz_all, qfp_all):
            bz.setdefault(k, []).append(zv); bfp.setdefault(k, []).append(fv)
        c3_zv_qk = {k: np.mean(v, 0) / max(1e-8, np.linalg.norm(np.mean(v, 0))) for k, v in bz.items()}
        c3_fp_qk = {k: np.mean(v, 0) for k, v in bfp.items()}
    del c3_m; torch.cuda.empty_cache()

    def score_3chan(qk: str, smis: list[str]):
        idxs = np.asarray([smi_idx[s] for s in smis], dtype=np.int64)
        # D2
        zd2 = d2_z_by_qk[qk].astype(np.float64)
        F10 = fp10k[idxs].astype(np.float64)
        ok = fp10k_ok[idxs]
        p = 1.0 / (1.0 + np.exp(-np.clip(zd2, -20.0, 20.0)))
        p2 = float((p * p).sum())
        fdot = F10 @ p
        tan = fdot / np.maximum(1e-9, fp10k_sum[idxs] + p2 - fdot)
        cos = (F10 @ zd2) / fp10k_norm[idxs]
        tan[~ok] = np.nan; cos[~ok] = np.nan
        s_d2 = base_exp.z_vec(0.5 * base_exp.z_vec(tan) + 0.5 * base_exp.z_vec(cos))
        # Spec2Mol-NP
        sfp = F10 @ s2m_fp_qk[qk].astype(np.float64)
        sct = m_s2m[idxs].astype(np.float64) @ s2m_zv_qk[qk].astype(np.float64)
        sfp[~ok] = np.nan; sct[~ok] = np.nan
        s_s2m = base_exp.z_vec(0.5 * base_exp.z_vec(sfp) + 0.5 * base_exp.z_vec(sct))
        # Class3
        c3c = m_c3[idxs] @ c3_zv_qk[qk]
        c3f = (fp6930[idxs].astype(np.float64) @ c3_fp_qk[qk]) / fp6930_norm[idxs]
        s_c3 = base_exp.z_vec(0.65 * base_exp.z_vec(c3c) + 0.35 * base_exp.z_vec(c3f))
        return s_d2, s_s2m, s_c3

    # Build X79 & X90 and run v165 + v166 OOF predictions
    X57, meta, fn57 = abl.build_features(rows, domain_invariant=True)
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    keep52 = [i for i, n in enumerate(fn57) if n not in drop_cols]
    X52 = X57[:, keep52]
    fn52 = [fn57[i] for i in keep52]
    uniq_s_top = {s for r in raw_rows for s in r["ordered_smiles"][:25]}
    props = {s: base_exp.mol_props_ext(s) for s in uniq_s_top}
    rich_rows, e1_rows, ext_rows = [], [], []
    pair_mats = {}
    tok_by_mid = e1_data["tok_by_mid"]
    nps = {uid: {int(si): d for si, d in ps.items()} for uid, ps in e1_data["neural_ps"].items()}

    pos = 0
    sig_idx = fn52.index("sig_v163")
    cos8w_idx = fn52.index("cos8_w")
    jn4w_idx = fn52.index("jn4_w")
    d2f_idx = fn52.index("d2_fz")
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2:
            continue
        x_sl = X52[pos:pos + K]; pos += K
        top25 = raw_rows[ri]["ordered_smiles"][:25]
        mid, rk = r["mid"], r["raw_key"]
        sig = x_sl[:, sig_idx].astype(np.float64)
        c8w = np.nan_to_num(x_sl[:, cos8w_idx].astype(np.float64), nan=0.0)
        j4w = np.nan_to_num(x_sl[:, jn4w_idx].astype(np.float64), nan=0.0)
        d2f = x_sl[:, d2f_idx].astype(np.float64)
        pinf = [props[s] for s in top25]
        forms, fps, descs = [p[0] for p in pinf], [p[1] for p in pinf], np.stack([p[2] for p in pinf], 0)
        tan_mat, sf_mat = np.eye(K), np.eye(K)
        for i in range(K):
            for j in range(i + 1, K):
                sf = 1.0 if (forms[i] and forms[i] == forms[j]) else 0.0
                sf_mat[i, j] = sf_mat[j, i] = sf
                if fps[i] is not None and fps[j] is not None:
                    tan_mat[i, j] = tan_mat[j, i] = float(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
        mws = r["mws"].astype(np.float64)
        pair_mats[ri] = np.stack([tan_mat, sf_mat, np.abs(mws[:, None] - mws[None, :]) / 50.0], -1).astype(np.float32)
        w_tan = tan_mat ** 2; np.fill_diagonal(w_tan, 0.0); w_sum = np.maximum(1e-6, w_tan.sum(1))
        nbr_sig, nbr_d2, nbr_c8, nbr_j4 = (w_tan @ sig) / w_sum, (w_tan @ d2f) / w_sum, (w_tan @ c8w) / w_sum, (w_tan @ j4w) / w_sum
        t5 = np.argsort(-sig)[:min(5, K)]; wt5 = np.exp(np.clip(sig[t5], -3, 3))
        tan_wt5 = (tan_mat[:, t5] @ wt5) / max(1e-6, wt5.sum())
        fc = {}; [fc.__setitem__(f, fc.get(f, 0) + 1) for f in forms]
        r1_maj = float(forms[0] == max(fc, key=fc.get))
        rank_in_sf, diff_best_sf, sf_frac = np.zeros(K), np.zeros(K), np.zeros(K)
        for i in range(K):
            si = [j for j in range(K) if sf_mat[i, j] > 0.5]
            sf_frac[i] = len(si) / float(K)
            rank_in_sf[i] = float(np.sum(sig[si] > sig[i])) / max(1.0, len(si) - 1.0)
            oth = [sig[j] for j in si if j != i]
            diff_best_sf[i] = sig[i] - (max(oth) if oth else sig[i])
        cols = ([r["cos8"][:, c] for c in range(8)] if (r["has_tail"] and np.isfinite(r["cos8"]).all()) else []) + [
            base_exp.z_vec(r["jn4"][:, c]) for c in range(4) if np.isfinite(r["jn4"][:, c]).sum() >= 2 and np.nanstd(r["jn4"][:, c]) >= 1e-9
        ] + ([d2f] if np.isfinite(r["d2_fused"]).sum() >= 2 else [])
        if len(cols) >= 2:
            rks = (-np.stack(cols, 1)).argsort(kind="stable", axis=0).argsort(0)
            n_top1, n_top3 = np.mean(rks == 0, 1), np.mean(rks < 3, 1)
            cos8_std = np.std(r["cos8"], 1) if (r["has_tail"] and np.isfinite(r["cos8"]).all()) else np.zeros(K)
        else:
            n_top1 = n_top3 = cos8_std = np.zeros(K)
        sig_gap_other = np.array([sig[i] - np.max(np.delete(sig, i)) for i in range(K)])
        desc_diff_r1 = descs - descs[0:1, :]
        e1_feat = np.zeros((K, 5), dtype=np.float64)
        uid = tok_by_mid.get(mid)
        if uid and uid in nps and rk in ps_meta:
            ps, sps, groups = nps[uid], ps_meta[rk]["spectra"], {}
            for si_i, sp in enumerate(sps):
                if si_i in ps:
                    groups.setdefault((sp["ionization_mode"], sp["adduct"], tuple(sp["ce_bins10"]) if sp.get("ce_bins10") else ("NA",)), []).append(si_i)
            g_sc = []
            for sis in groups.values():
                ag = np.full((len(sis), K), np.nan)
                for is_i, si_i in enumerate(sis):
                    for ci, sm in enumerate(top25):
                        if sm in ps[si_i] and ps[si_i][sm] is not None:
                            ag[is_i, ci] = float(ps[si_i][sm])
                gm = np.nanmean(ag, 0)
                if np.isfinite(gm).sum() >= 2 and np.nanstd(gm) >= 1e-8:
                    g_sc.append(base_exp.z_vec(gm))
            if g_sc:
                G = np.stack(g_sc, 0); diffs = G - G[:, 0:1]
                e1_feat[:, 0], e1_feat[:, 1], e1_feat[:, 2], e1_feat[:, 3], e1_feat[:, 4] = float(len(g_sc)) / 5.0, np.mean(diffs > 0, 0), np.min(diffs, 0), np.median(diffs, 0), np.std(G, 0)
        uid_ex = extra["uid_by_mid"][mid]
        s2m_fp = base_exp.z_vec(extra["scores_by_model"]["spec2mol_fp"][uid_ex][:K])
        s2m_ct = base_exp.z_vec(extra["scores_by_model"]["spec2mol_ct"][uid_ex][:K])
        idxs_t = np.asarray([smi_idx[s] for s in top25], dtype=np.int64)
        qk = mid.rsplit("_", 1)[0]
        c3c = base_exp.z_vec(m_c3[idxs_t] @ c3_zv_qk[qk])
        c3f = base_exp.z_vec((fp6930[idxs_t].astype(np.float64) @ c3_fp_qk[qk]) / fp6930_norm[idxs_t])
        f_dict = fiora_mean.get(mid, {}); f_raw = np.array([f_dict.get(s, np.nan) for s in top25])
        has_f = float(np.isfinite(f_raw).sum() >= 2 and np.nanstd(f_raw) >= 1e-8)
        f_z = base_exp.z_vec(f_raw) if has_f else np.zeros(K)
        for i in range(K):
            rich_rows.append([nbr_sig[i], nbr_sig[i]-nbr_sig[0], nbr_d2[i], nbr_c8[i], nbr_j4[i], tan_wt5[i], tan_wt5[i]-tan_wt5[0], r1_maj, sf_frac[i], rank_in_sf[i], diff_best_sf[i], n_top1[i], n_top3[i], cos8_std[i], sig_gap_other[i], d2f[i]-d2f[0]-(c8w[i]-c8w[0]), *desc_diff_r1[i].tolist()])
            e1_rows.append(e1_feat[i].tolist())
            ext_rows.append([s2m_fp[i], s2m_fp[i]-s2m_fp[0], s2m_ct[i], s2m_ct[i]-s2m_ct[0], c3c[i], c3c[i]-c3c[0], c3f[i], c3f[i]-c3f[0], f_z[i], f_z[i]-f_z[0], has_f])

    X79 = np.hstack([X52, np.asarray(rich_rows, np.float32), np.asarray(e1_rows, np.float32)])
    X90 = np.hstack([X79, np.asarray(ext_rows, np.float32)])

    ri_arr, y_arr, grp_arr = np.array([m[0] for m in meta]), np.array([m[2] for m in meta], np.int32), np.array([m[4] for m in meta])
    slate_ris = sorted(set(ri_arr.tolist()))
    sl_slices = {}
    for k in range(len(meta)):
        sl_slices.setdefault(int(ri_arr[k]), []).append(k)

    def run_ens(X, train_tiers):
        lgb_rk = lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
        lgb_cl = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
        lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
        mlp_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=42, early_stopping=True))
        p_rk, _ = abl.cv_predict(rows, X, meta, lgb_rk, use_ranker=True, train_tiers=train_tiers)
        p_cl, _ = abl.cv_predict(rows, X, meta, lgb_cl, use_ranker=False, train_tiers=train_tiers)
        p_lr, _ = abl.cv_predict(rows, X, meta, lr_b, use_ranker=False, train_tiers=train_tiers)
        p_mp, _ = abl.cv_predict(rows, X, meta, mlp_b, use_ranker=False, train_tiers=train_tiers)
        pz = lambda d: {ri: base_exp.z_vec(v) for ri, v in d.items()}
        p1, p2, p3, p4 = pz(p_rk), pz(p_cl), pz(p_lr), pz(p_mp)
        return {ri: 0.35 * p1[ri] + 0.35 * p2[ri] + 0.15 * p3[ri] + 0.15 * p4[ri] for ri in p1}

    def run_st(X_mat, epochs=40, seeds=(0, 1, 2, 3, 4), pw_w=0.25):
        gkf = GroupKFold(n_splits=5)
        pred_by_ri = {ri: np.zeros(len(rows[ri]["keys25"]), dtype=np.float64) for ri in slate_ris}
        for tr_idx, va_idx in gkf.split(X_mat, y_arr, groups=grp_arr):
            imp, scl = SimpleImputer(strategy="median"), StandardScaler()
            X_tr = scl.fit_transform(imp.fit_transform(X_mat[tr_idx]))
            X_va = scl.transform(imp.transform(X_mat[va_idx]))
            X_all = np.zeros((len(X_mat), X_tr.shape[1]), dtype=np.float32)
            X_all[tr_idx], X_all[va_idx] = X_tr, X_va
            tr_ris_pos = [ri for ri in sorted({int(ri_arr[k]) for k in tr_idx}) if any(y_arr[k] == 1 for k in sl_slices[ri])]
            va_ris = sorted({int(ri_arr[k]) for k in va_idx})
            def make_batch(ris):
                B = len(ris); xb, eb, yb, pb = np.zeros((B, 25, X_all.shape[1]), np.float32), np.zeros((B, 25, 25, 3), np.float32), np.zeros((B, 25), np.float32), np.ones((B, 25), bool)
                for bi, ri in enumerate(ris):
                    ks = sl_slices[ri]; K = len(ks); xb[bi, :K] = X_all[ks]; eb[bi, :K, :K] = pair_mats[ri]; yb[bi, :K] = y_arr[ks]; pb[bi, :K] = False
                return torch.tensor(xb, device=device), torch.tensor(eb, device=device), torch.tensor(yb, device=device), torch.tensor(pb, device=device)
            vx, ve, vy, vp = make_batch(va_ris)
            fold_va = np.zeros((len(va_ris), 25), dtype=np.float64)
            for sd in seeds:
                torch.manual_seed(100 + sd)
                net = base_exp.SetRankerNet(X_all.shape[1], d=96, heads=4, layers=2, drop=0.20).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
                rng = np.random.default_rng(100 + sd)
                for _ in range(epochs):
                    net.train(); perm = rng.permutation(len(tr_ris_pos))
                    for st in range(0, len(perm), 64):
                        b_ris = [tr_ris_pos[i] for i in perm[st:st + 64]]
                        bx, be, by, bp = make_batch(b_ris)
                        logits = net(bx, be, bp).masked_fill(bp, -1e9)
                        ce_loss = -(by * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                        pos_sc = (logits * by).sum(dim=-1)
                        hard_neg = logits.masked_fill((by > 0.5) | bp, -1e9).max(dim=-1).values
                        loss = ce_loss + pw_w * F.softplus(0.5 - (pos_sc - hard_neg)).mean()
                        opt.zero_grad(); loss.backward(); opt.step()
                    sched.step()
                net.eval()
                with torch.inference_mode():
                    fold_va += net(vx, ve, vp).cpu().numpy() / len(seeds)
            for bi, ri in enumerate(va_ris):
                pred_by_ri[ri] = base_exp.z_vec(fold_va[bi, :len(sl_slices[ri])])
        return pred_by_ri

    e79_all, e79_d2 = run_ens(X79, ("DC", "D1", "D2")), run_ens(X79, ("D2",))
    st79 = run_st(X79)
    e90_all, e90_d2 = run_ens(X90, ("DC", "D1", "D2")), run_ens(X90, ("D2",))

    sc_v165 = {ri: 0.75 * (0.55 * e79_all[ri] + 0.45 * e79_d2[ri]) + 0.25 * st79[ri] for ri in e79_all}
    sc_v166 = {ri: 0.65 * (0.55 * e90_all[ri] + 0.45 * e90_d2[ri]) + 0.35 * st79[ri] for ri in e90_all}

    def eval_with_c2a_and_ext(sc_dict, margin, ext_cfg=None):
        modes = ("DC", "D1", "D2", "DC_ext", "DX") if ext_cfg else ("DC", "D1", "D2")
        out = {}
        for mode in modes:
            src_t = "D2" if mode == "DX" else ("DC" if mode == "DC_ext" else mode)
            ev = []
            for ri, r in enumerate(rows):
                if r["tier"] != src_t:
                    continue
                mid = r["mid"]
                rr = raw_rows[ri]
                qk = mid.rsplit("_", 1)[0]
                truth = r["truth_key"]
                K = len(r["keys25"])
                keys = list(r["keys25"])
                top = list(rr["ordered_smiles"][:25])
                if K >= 3 and r["d_max"] < 0.80 and ri in sc_dict:
                    sc = sc_dict[ri]
                    if mid in c2a_chosen:
                        base_ord = swap(list(range(K)), c2a_chosen[mid])
                        ord_idx = [base_ord[0]] + sorted(base_ord[1:], key=lambda i: -sc[i])
                    else:
                        adj = sc.copy(); adj[0] += margin
                        ord_idx = sorted(range(K), key=lambda i: -adj[i])
                    keys = [keys[i] for i in ord_idx]
                    top = [top[i] for i in ord_idx]
                base_rk = r["baseline_rank"]
                if mode == "DX":
                    kp = [(k, s) for k, s in zip(keys, top) if k != truth]
                    keys, top = [p[0] for p in kp], [p[1] for p in kp]
                    base_rk = -1

                if ext_cfg is not None and mode in ("D1", "D2", "DC_ext", "DX") and r["d_max"] < 0.80 and len(top) > 0:
                    prot_k, m_thr, max_add = ext_cfg
                    all_base = set(rr["ordered_official_keys"]) if mode != "DX" else (set(rr["ordered_official_keys"]) - {truth})
                    ext_cands, seen = [], set()
                    for s in ext_by_qk[qk]:
                        ek = ext_key_map.get(s, "")
                        if ek and ek not in all_base and ek not in seen:
                            seen.add(ek); ext_cands.append((ek, s))
                    if ext_cands:
                        all_smis_m = top + [x[1] for x in ext_cands]
                        sd2, ss2m, sc3 = score_3chan(qk, all_smis_m)
                        neural = base_exp.z_vec(0.40 * sd2 + 0.35 * ss2m + 0.25 * sc3)
                        base_sc, ext_sc = neural[:len(top)], neural[len(top):]
                        ref_sc = base_sc[min(prot_k, len(base_sc) - 1)] if prot_k > 0 else base_sc[0]
                        picks = [(ext_sc[ci], ext_cands[ci][0]) for ci in np.argsort(-ext_sc)[:max_add] if ext_sc[ci] > ref_sc + m_thr]
                        if picks:
                            picks.sort(key=lambda x: -x[0])
                            keys = (keys[:prot_k] + [p[1] for p in picks] + keys[prot_k:])[:25]

                rk = keys[:25].index(truth) + 1 if truth in keys[:25] else (base_rk if (mode in ("DC", "D1", "D2") and base_rk > 25) else -1)
                ev.append(dict(mid=mid, baseline_rank=base_rk, mist_rank=rk, changed=True, eligible=True, stable=r["stable"], absent=truth in absent_212))
            out[mode] = {
                "all": paired(ev),
                "identity_stable": paired([x for x in ev if x["stable"]]),
                "canopus_absent_212": paired([x for x in ev if x["absent"]]),
            }
        return out

    print("\n=== EXACT C2a FIX1 VERIFICATION (v165 & v166) ===")
    for name, scd, mg in [("v165_fix1 (m=0.35)", sc_v165, 0.35), ("v166_fix1 (m=0.30)", sc_v166, 0.30)]:
        r = eval_with_c2a_and_ext(scd, mg, ext_cfg=None)
        for t in ("DC", "D1", "D2"):
            s, st, ca = r[t]["all"], r[t]["identity_stable"], r[t]["canopus_absent_212"]
            print(f"  {name:20s} {t}: dMRR={s['delta_MRR@25']:+.5f} ci={[round(x,5) for x in s['paired_bootstrap_95pct_delta_MRR@25']]} st={st['delta_MRR@25']:+.5f} ca={ca['delta_MRR@25']:+.5f} R@1={s['mist']['Recall@1']:.4f} dmg={s['rank1_damage']} res={s['rescues']}", flush=True)

    print("\n=== v167 CONDITIONAL PCL+NP RESCUE (D2 + Spec2Mol + Class3) ON TOP OF v166/v165 ===")
    for bname, scd, mg in [("v165", sc_v165, 0.35), ("v166", sc_v166, 0.30)]:
        for prot_k, m_thr, max_add in [(1, 0.5, 5), (1, 0.3, 5), (0, 1.2, 3)]:
            r = eval_with_c2a_and_ext(scd, mg, ext_cfg=(prot_k, m_thr, max_add))
            d1, d2, dce, dx = r["D1"]["all"], r["D2"]["all"], r["DC_ext"]["all"], r["DX"]["all"]
            print(f"  {bname}+ext(p={prot_k},m={m_thr},k={max_add}): D1={d1['delta_MRR@25']:+.5f}(dmg={d1['rank1_damage']}) D2={d2['delta_MRR@25']:+.5f}(dmg={d2['rank1_damage']}) | DC_ext={dce['mist']['MRR@25']:.5f}(d={dce['delta_MRR@25']:+.5f},R25={dce['mist']['Recall@25']:.4f}) | DX={dx['mist']['MRR@25']:.5f}(R1={dx['mist']['Recall@1']:.4f},R25={dx['mist']['Recall@25']:.4f})", flush=True)


if __name__ == "__main__":
    main()
