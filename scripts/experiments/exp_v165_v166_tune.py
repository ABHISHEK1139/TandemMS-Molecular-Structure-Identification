"""Evaluate v165 (Zero-New-Weights SetT-E1-MultiTier) & v166 (+Spec2Mol-NP +Class3DualContrast +FIORA) on 5-fold GroupKFold NP Gate."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

MAIN_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN_ROOT))
sys.path.insert(0, str(MAIN_ROOT / "artifacts/ref_datasets/v4b/code"))

from src.models.fpnet import ADDUCT_IX, prep_peaks
from scripts.swarm_class3_train_contrastive import Class3DualContrastNet, collate_spectra
from scripts.evaluate_mist_np_pair import paired

spec_ab = importlib.util.spec_from_file_location("abl", MAIN_ROOT / "scripts/swarm_meta_ranker_ablation.py")
abl = importlib.util.module_from_spec(spec_ab)
spec_ab.loader.exec_module(abl)

CACHE_PATH = MAIN_ROOT / "artifacts/scratch/swarm_meta_ranker_cache.pkl"
RAW_ROWS = MAIN_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json"
SPECS_JSON = MAIN_ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json"
EXTRA_PKL = MAIN_ROOT / "artifacts/scratch/np_extra_scores_20261214.pkl"
E1_PS_PATH = MAIN_ROOT / "artifacts/scratch/e1_per_spec_neural_scores.json"
PS_META_PATH = MAIN_ROOT / "artifacts/scratch/np_gate_per_spec_meta.json"
FIORA_PATH = MAIN_ROOT / "artifacts/scratch/fiora_np_per_spec_scores.json"

MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def z_vec(x, eps=1e-8):
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= eps:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def mol_props_ext(s):
    m = Chem.MolFromSmiles(s) if s and s not in ("C", "CC", "CCC") else None
    if m is None:
        return "", None, np.zeros(6, dtype=np.float64)
    f = rdMolDescriptors.CalcMolFormula(m)
    fp = MORGAN.GetFingerprint(m)
    desc = np.array([
        float(m.GetNumHeavyAtoms()),
        float(rdMolDescriptors.CalcNumRings(m)),
        float(rdMolDescriptors.CalcNumAromaticRings(m)),
        float(rdMolDescriptors.CalcNumHBD(m)),
        float(rdMolDescriptors.CalcNumHBA(m)),
        float(rdMolDescriptors.CalcTPSA(m)) / 100.0,
    ], dtype=np.float64)
    return f, fp, desc


class SetRankerNet(nn.Module):
    def __init__(self, in_dim, d=96, heads=4, layers=2, drop=0.20):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU())
        self.edge_proj = nn.Sequential(nn.Linear(3, heads), nn.GELU(), nn.Linear(heads, heads))
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "n1": nn.LayerNorm(d),
                "qkv": nn.Linear(d, 3 * d),
                "out": nn.Linear(d, d),
                "n2": nn.LayerNorm(d),
                "ff": nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d)),
            }) for _ in range(layers)
        ])
        self.heads = heads
        self.d = d
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, x, edge, pad):
        B, K, _ = x.shape
        h = self.in_proj(x)
        eb = self.edge_proj(edge).permute(0, 3, 1, 2)
        mask = pad[:, None, None, :].expand(B, self.heads, K, K)
        for lyr in self.layers:
            y = lyr["n1"](h)
            q, k, v = lyr["qkv"](y).view(B, K, 3, self.heads, self.d // self.heads).permute(2, 0, 3, 1, 4)
            attn = (q @ k.transpose(-2, -1)) / np.sqrt(self.d // self.heads) + eb
            attn = attn.masked_fill(mask, -1e9)
            w = torch.softmax(attn, dim=-1)
            o = (w @ v).transpose(1, 2).reshape(B, K, self.d)
            h = h + self.drop(lyr["out"](o))
            h = h + self.drop(lyr["ff"](lyr["n2"](h)))
        return self.head(h).squeeze(-1)


def compute_c3_scores(raw_rows, spectra):
    device = "cuda"
    bits_6930 = np.load(MAIN_ROOT / "external_candidates/fp_bits.npy")
    m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m3_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)

    uniq_s = sorted({s for r in raw_rows for s in r["ordered_smiles"][:25]})
    s2i = {s: i for i, s in enumerate(uniq_s)}
    fp6930 = np.zeros((len(uniq_s), len(bits_6930)), dtype=np.uint8)
    for i, s in enumerate(uniq_s):
        m = Chem.MolFromSmiles(s) if s and s not in ("C", "CC", "CCC") else None
        if m is not None:
            m2 = m2_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            m3 = m3_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            rk = rk_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            mac = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
            fp6930[i] = np.concatenate([m2, m3, rk, mac], dtype=np.uint8)[bits_6930]
    fp_norm = np.sqrt(np.maximum(1.0, fp6930.sum(axis=1).astype(np.float64)))

    ck = torch.load(MAIN_ROOT / "artifacts/scratch/class3_dual_contrast_net.pt", map_location="cpu", weights_only=True)
    net = Class3DualContrastNet(d=256, layers=5, heads=8, proj_dim=256, drop=0.1).to(device).eval()
    net.load_state_dict(ck["model"])
    with torch.inference_mode():
        zm = np.concatenate([
            net.encode_molecule(torch.from_numpy(fp6930[st:st + 512].astype(np.float32)).to(device)).cpu().numpy()
            for st in range(0, len(uniq_s), 512)
        ], axis=0)
        q_items, q_map = [], []
        for qk, sps in spectra.items():
            for sp in sps[:16]:
                pm, pi = prep_peaks(sp["mz"], sp["intensity"], float(sp["precursor_mz"]), max_peaks=96)
                ad_ix = ADDUCT_IX.get(str(sp["adduct"]), ADDUCT_IX["<unk>"])
                md = 1.0 if str(sp["adduct"]).endswith("+") else -1.0
                q_items.append((pm, pi, float(sp["precursor_mz"]), ad_ix, 25.0, 0.0, md))
                q_map.append(qk)
        qz_l, qfp_l = [], []
        for st in range(0, len(q_items), 256):
            zs, fpl = net.encode_spectrum(*collate_spectra(q_items[st:st + 256], device=device))
            qz_l.append(zs.cpu().numpy())
            qfp_l.append(fpl.cpu().numpy())
        qz_all = np.concatenate(qz_l, axis=0)
        qfp_all = np.concatenate(qfp_l, axis=0)
    del net
    torch.cuda.empty_cache()

    bz, bfp = {}, {}
    for k, zv, fv in zip(q_map, qz_all, qfp_all):
        bz.setdefault(k, []).append(zv)
        bfp.setdefault(k, []).append(fv)
    cz = {k: np.mean(v, axis=0) / max(1e-8, np.linalg.norm(np.mean(v, axis=0))) for k, v in bz.items()}
    cfp = {k: np.mean(v, axis=0) for k, v in bfp.items()}

    out = {}
    for r in raw_rows:
        top = r["ordered_smiles"][:25]
        if len(top) < 2:
            continue
        qk = r["mid"].rsplit("_", 1)[0]
        idxs = np.array([s2i[s] for s in top], dtype=np.int64)
        sc_cos = zm[idxs] @ cz[qk]
        sc_fp = (fp6930[idxs].astype(np.float64) @ cfp[qk]) / fp_norm[idxs]
        out[r["mid"]] = (z_vec(sc_cos), z_vec(sc_fp))
    return out


def main():
    t0 = time.time()
    rows = pickle.loads(CACHE_PATH.read_bytes())
    raw_rows = json.loads(RAW_ROWS.read_bytes())["rows"]
    specs = {r["raw_key14"]: r["spectra"] for r in json.loads(SPECS_JSON.read_bytes())["rows"] if r["included_in_primary_metrics"]}
    extra = pickle.loads(EXTRA_PKL.read_bytes())
    e1_data = json.loads(E1_PS_PATH.read_bytes())
    ps_meta = json.loads(PS_META_PATH.read_bytes())["by_raw_key14"]
    fiora_mean = json.loads(FIORA_PATH.read_bytes())["mean"]

    c3_by_mid = compute_c3_scores(raw_rows, specs)
    print(f"Computed C3 scores for {len(c3_by_mid)} rows ({time.time()-t0:.1f}s)")

    X57, meta, fn57 = abl.build_features(rows, domain_invariant=True)
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    keep52 = [i for i, n in enumerate(fn57) if n not in drop_cols]
    X52 = X57[:, keep52]
    fn52 = [fn57[i] for i in keep52]

    uniq_s = {s for r in raw_rows for s in r["ordered_smiles"][:25]}
    props = {s: mol_props_ext(s) for s in uniq_s}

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
        x_sl = X52[pos:pos + K]
        pos += K
        top25 = raw_rows[ri]["ordered_smiles"][:25]
        mid = r["mid"]
        rk = r["raw_key"]

        sig = x_sl[:, sig_idx].astype(np.float64)
        c8w = np.nan_to_num(x_sl[:, cos8w_idx].astype(np.float64), nan=0.0)
        j4w = np.nan_to_num(x_sl[:, jn4w_idx].astype(np.float64), nan=0.0)
        d2f = x_sl[:, d2f_idx].astype(np.float64)

        pinf = [props[s] for s in top25]
        forms = [p[0] for p in pinf]
        fps = [p[1] for p in pinf]
        descs = np.stack([p[2] for p in pinf], axis=0)

        tan_mat = np.eye(K, dtype=np.float64)
        sf_mat = np.eye(K, dtype=np.float64)
        for i in range(K):
            for j in range(i + 1, K):
                sf = 1.0 if (forms[i] and forms[i] == forms[j]) else 0.0
                sf_mat[i, j] = sf_mat[j, i] = sf
                if fps[i] is not None and fps[j] is not None:
                    t = float(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
                    tan_mat[i, j] = tan_mat[j, i] = t
        mws = r["mws"].astype(np.float64)
        mw_mat = np.abs(mws[:, None] - mws[None, :]) / 50.0
        pair_mats[ri] = np.stack([tan_mat, sf_mat, mw_mat], axis=-1).astype(np.float32)

        w_tan = tan_mat ** 2
        np.fill_diagonal(w_tan, 0.0)
        w_sum = np.maximum(1e-6, w_tan.sum(axis=1))
        nbr_sig = (w_tan @ sig) / w_sum
        nbr_d2 = (w_tan @ d2f) / w_sum
        nbr_c8 = (w_tan @ c8w) / w_sum
        nbr_j4 = (w_tan @ j4w) / w_sum

        top5_idx = np.argsort(-sig)[:min(5, K)]
        w_top5 = np.exp(np.clip(sig[top5_idx], -3, 3))
        tan_wt5 = (tan_mat[:, top5_idx] @ w_top5) / max(1e-6, w_top5.sum())

        f_counts = {}
        for f in forms:
            f_counts[f] = f_counts.get(f, 0) + 1
        maj_f = max(f_counts, key=f_counts.get)
        r1_is_maj = float(forms[0] == maj_f)

        rank_in_sf = np.zeros(K)
        diff_best_sf = np.zeros(K)
        sf_frac = np.zeros(K)
        for i in range(K):
            same_idxs = [j for j in range(K) if sf_mat[i, j] > 0.5]
            sf_frac[i] = len(same_idxs) / float(K)
            s_vals = sig[same_idxs]
            rank_in_sf[i] = float(np.sum(s_vals > sig[i])) / max(1.0, len(same_idxs) - 1.0)
            others = [sig[j] for j in same_idxs if j != i]
            diff_best_sf[i] = sig[i] - (max(others) if others else sig[i])

        cols = []
        if r["has_tail"] and np.isfinite(r["cos8"]).all():
            for c in range(8):
                cols.append(r["cos8"][:, c])
        for c in range(4):
            col = r["jn4"][:, c]
            if np.isfinite(col).sum() >= 2 and np.nanstd(col) >= 1e-9:
                cols.append(z_vec(col))
        if np.isfinite(r["d2_fused"]).sum() >= 2:
            cols.append(d2f)
        if len(cols) >= 2:
            M = np.stack(cols, axis=1)
            rks = (-M).argsort(kind="stable", axis=0).argsort(axis=0)
            n_top1 = np.mean(rks == 0, axis=1)
            n_top3 = np.mean(rks < 3, axis=1)
            cos8_std = np.std(r["cos8"], axis=1) if (r["has_tail"] and np.isfinite(r["cos8"]).all()) else np.zeros(K)
        else:
            n_top1 = n_top3 = cos8_std = np.zeros(K)

        sig_gap_other = np.zeros(K)
        for i in range(K):
            oth = np.max(np.delete(sig, i))
            sig_gap_other[i] = sig[i] - oth

        desc_diff_r1 = descs - descs[0:1, :]

        e1_feat = np.zeros((K, 5), dtype=np.float64)
        uid = tok_by_mid.get(mid)
        if uid and uid in nps and rk in ps_meta:
            ps = nps[uid]
            sps = ps_meta[rk]["spectra"]
            groups = {}
            for si, sp in enumerate(sps):
                if si not in ps:
                    continue
                ce_b = tuple(sp["ce_bins10"]) if sp.get("ce_bins10") else ("NA",)
                gk = (sp["ionization_mode"], sp["adduct"], ce_b)
                groups.setdefault(gk, []).append(si)
            if groups:
                g_scores = []
                for sis in groups.values():
                    arr_g = np.full((len(sis), K), np.nan)
                    for idx_s, si in enumerate(sis):
                        d = ps[si]
                        for ci, sm in enumerate(top25):
                            if sm in d and d[sm] is not None:
                                arr_g[idx_s, ci] = float(d[sm])
                    g_mean = np.nanmean(arr_g, axis=0)
                    if np.isfinite(g_mean).sum() >= 2 and np.nanstd(g_mean) >= 1e-8:
                        g_scores.append(z_vec(g_mean))
                if g_scores:
                    G = np.stack(g_scores, axis=0)
                    ng = len(g_scores)
                    diffs = G - G[:, 0:1]
                    e1_feat[:, 0] = float(ng) / 5.0
                    e1_feat[:, 1] = np.mean(diffs > 0, axis=0)
                    e1_feat[:, 2] = np.min(diffs, axis=0)
                    e1_feat[:, 3] = np.median(diffs, axis=0)
                    e1_feat[:, 4] = np.std(G, axis=0)

        uid_ex = extra["uid_by_mid"][mid]
        s2m_fp = z_vec(extra["scores_by_model"]["spec2mol_fp"][uid_ex][:K])
        s2m_ct = z_vec(extra["scores_by_model"]["spec2mol_ct"][uid_ex][:K])
        c3_cos, c3_fp = c3_by_mid[mid]
        f_dict = fiora_mean.get(mid, {})
        f_raw = np.array([f_dict.get(s, np.nan) for s in top25], dtype=np.float64)
        has_fiora = float(np.isfinite(f_raw).sum() >= 2 and np.nanstd(f_raw) >= 1e-8)
        f_z = z_vec(f_raw) if has_fiora else np.zeros(K)

        for i in range(K):
            rich_rows.append([
                nbr_sig[i], nbr_sig[i] - nbr_sig[0], nbr_d2[i], nbr_c8[i], nbr_j4[i],
                tan_wt5[i], tan_wt5[i] - tan_wt5[0],
                r1_is_maj, sf_frac[i], rank_in_sf[i], diff_best_sf[i],
                n_top1[i], n_top3[i], cos8_std[i], sig_gap_other[i],
                d2f[i] - d2f[0] - (c8w[i] - c8w[0]),
                *desc_diff_r1[i].tolist(),
            ])
            e1_rows.append(e1_feat[i].tolist())
            ext_rows.append([
                s2m_fp[i], s2m_fp[i] - s2m_fp[0],
                s2m_ct[i], s2m_ct[i] - s2m_ct[0],
                c3_cos[i], c3_cos[i] - c3_cos[0],
                c3_fp[i], c3_fp[i] - c3_fp[0],
                f_z[i], f_z[i] - f_z[0], has_fiora,
            ])

    X_rich_e1 = np.hstack([X52, np.asarray(rich_rows, dtype=np.float32), np.asarray(e1_rows, dtype=np.float32)])
    X_mm = np.hstack([X_rich_e1, np.asarray(ext_rows, dtype=np.float32)])
    print(f"X_rich_e1={X_rich_e1.shape}, X_mm={X_mm.shape} ({time.time()-t0:.1f}s)")

    def run_ens(X, train_tiers=("DC", "D1", "D2")):
        lgb_rk = lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
        lgb_cl = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
        lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
        mlp_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=42, early_stopping=True))
        p_rk, _ = abl.cv_predict(rows, X, meta, lgb_rk, use_ranker=True, train_tiers=train_tiers)
        p_cl, _ = abl.cv_predict(rows, X, meta, lgb_cl, use_ranker=False, train_tiers=train_tiers)
        p_lr, _ = abl.cv_predict(rows, X, meta, lr_b, use_ranker=False, train_tiers=train_tiers)
        p_mp, _ = abl.cv_predict(rows, X, meta, mlp_b, use_ranker=False, train_tiers=train_tiers)
        pz = lambda d: {ri: z_vec(v) for ri, v in d.items()}
        p1, p2, p3, p4 = pz(p_rk), pz(p_cl), pz(p_lr), pz(p_mp)
        return {ri: 0.35 * p1[ri] + 0.35 * p2[ri] + 0.15 * p3[ri] + 0.15 * p4[ri] for ri in p1}

    ri_arr = np.array([m[0] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    grp_arr = np.array([m[4] for m in meta])
    tier_arr = np.array([m[3] for m in meta])
    slate_ris = sorted(set(ri_arr.tolist()))
    sl_slices = {}
    for k in range(len(meta)):
        sl_slices.setdefault(int(ri_arr[k]), []).append(k)

    def run_set_transformer(X_mat, epochs=40, seeds=(0, 1, 2, 3, 4), train_tiers=("DC", "D1", "D2"), pw_w=0.25):
        dev = "cuda"
        gkf = GroupKFold(n_splits=5)
        tier_mask = np.isin(tier_arr, train_tiers)
        pred_by_ri = {ri: np.zeros(len(rows[ri]["keys25"]), dtype=np.float64) for ri in slate_ris}
        for tr_idx, va_idx in gkf.split(X_mat, y_arr, groups=grp_arr):
            tr_idx_f = tr_idx[tier_mask[tr_idx]]
            imp = SimpleImputer(strategy="median")
            scl = StandardScaler()
            X_tr = scl.fit_transform(imp.fit_transform(X_mat[tr_idx_f]))
            X_va = scl.transform(imp.transform(X_mat[va_idx]))
            X_all = np.zeros((len(X_mat), X_tr.shape[1]), dtype=np.float32)
            X_all[tr_idx_f] = X_tr
            X_all[va_idx] = X_va

            tr_ris = sorted({int(ri_arr[k]) for k in tr_idx_f})
            va_ris = sorted({int(ri_arr[k]) for k in va_idx})
            tr_ris_pos = [ri for ri in tr_ris if any(y_arr[k] == 1 for k in sl_slices[ri])]

            def make_batch(ris):
                B = len(ris)
                Kmax = 25
                xb = np.zeros((B, Kmax, X_all.shape[1]), np.float32)
                eb = np.zeros((B, Kmax, Kmax, 3), np.float32)
                yb = np.zeros((B, Kmax), np.float32)
                pb = np.ones((B, Kmax), bool)
                for bi, ri in enumerate(ris):
                    ks = sl_slices[ri]
                    K = len(ks)
                    xb[bi, :K] = X_all[ks]
                    eb[bi, :K, :K] = pair_mats[ri]
                    yb[bi, :K] = y_arr[ks]
                    pb[bi, :K] = False
                return (
                    torch.tensor(xb, device=dev),
                    torch.tensor(eb, device=dev),
                    torch.tensor(yb, device=dev),
                    torch.tensor(pb, device=dev),
                )

            vx, ve, vy, vp = make_batch(va_ris)
            fold_va_preds = np.zeros((len(va_ris), 25), dtype=np.float64)
            for sd in seeds:
                torch.manual_seed(100 + sd)
                net = SetRankerNet(X_all.shape[1], d=96, heads=4, layers=2, drop=0.20).to(dev)
                opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
                rng = np.random.default_rng(100 + sd)
                for ep in range(epochs):
                    net.train()
                    perm = rng.permutation(len(tr_ris_pos))
                    for st in range(0, len(perm), 64):
                        b_ris = [tr_ris_pos[i] for i in perm[st:st + 64]]
                        bx, be, by, bp = make_batch(b_ris)
                        logits = net(bx, be, bp).masked_fill(bp, -1e9)
                        ce_loss = -(by * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                        # Pairwise margin loss between truth and top decoy
                        pos_sc = (logits * by).sum(dim=-1)
                        neg_logits = logits.masked_fill((by > 0.5) | bp, -1e9)
                        hard_neg = neg_logits.max(dim=-1).values
                        pw_loss = F.softplus(0.5 - (pos_sc - hard_neg)).mean()
                        loss = ce_loss + pw_w * pw_loss
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    sched.step()
                net.eval()
                with torch.inference_mode():
                    fold_va_preds += net(vx, ve, vp).cpu().numpy() / len(seeds)
            for bi, ri in enumerate(va_ris):
                K = len(sl_slices[ri])
                pred_by_ri[ri] = z_vec(fold_va_preds[bi, :K])
        return pred_by_ri

    def show(label, pred_by_ri, mg=0.35):
        res = abl.evaluate(rows, pred_by_ri, r1_margin=mg, shield_dmax=0.80)
        dc, d1, d2 = res["DC"]["all"], res["D1"]["all"], res["D2"]["all"]
        ca = res["DC"]["canopus_absent_212"]
        st = res["DC"]["identity_stable"]
        print(f"{label:45s} | DC={dc['delta_MRR@25']:+.5f}(st={st['delta_MRR@25']:+.5f},r1={dc['mist']['Recall@1']:.3f},dmg={dc['rank1_damage']}) | CA212={ca['delta_MRR@25']:+.5f} | D1={d1['delta_MRR@25']:+.5f}(dmg={d1['rank1_damage']}) | D2={d2['delta_MRR@25']:+.5f}", flush=True)

    # v165 candidates (zero new checkpoints)
    e_all_79 = run_ens(X_rich_e1, ("DC", "D1", "D2"))
    e_d2_79 = run_ens(X_rich_e1, ("D2",))
    st_all_79 = run_set_transformer(X_rich_e1, train_tiers=("DC", "D1", "D2"))
    st_d2_79 = run_set_transformer(X_rich_e1, train_tiers=("D2",))

    # v166 candidates (+s2m +c3 +fiora)
    e_all_mm = run_ens(X_mm, ("DC", "D1", "D2"))
    e_d2_mm = run_ens(X_mm, ("D2",))

    print("\n=== v165 CANDIDATES (Zero New Weights) ===")
    show("ens79 All-tier", e_all_79, 0.35)
    show("ens79 D2-only", e_d2_79, 0.35)
    show("SetT79 All-tier (5-seed)", st_all_79, 0.35)
    for w_d2 in (0.30, 0.45):
        for w_st in (0.25, 0.35):
            b = {ri: (1 - w_st) * ((1 - w_d2) * e_all_79[ri] + w_d2 * e_d2_79[ri]) + w_st * st_all_79[ri] for ri in e_all_79}
            for mg in (0.30, 0.35):
                show(f"v165 wd2={w_d2:.2f} wst={w_st:.2f} m={mg:.2f}", b, mg)
    for w_d2 in (0.35,):
        for w_st in (0.30,):
            b = {ri: (1 - w_st) * ((1 - w_d2) * e_all_79[ri] + w_d2 * e_d2_79[ri]) + w_st * (0.65 * st_all_79[ri] + 0.35 * st_d2_79[ri]) for ri in e_all_79}
            show("v165 both-SetT wd2=0.35 wst=0.30 m=0.35", b, 0.35)

    print("\n=== v166 CANDIDATES (+Spec2Mol-NP +Class3 +FIORA) ===")
    show("ens90_mm All-tier", e_all_mm, 0.35)
    show("ens90_mm D2-only", e_d2_mm, 0.35)
    for w_d2 in (0.30, 0.45):
        for w_st in (0.25, 0.35):
            b = {ri: (1 - w_st) * ((1 - w_d2) * e_all_mm[ri] + w_d2 * e_d2_mm[ri]) + w_st * st_all_79[ri] for ri in e_all_mm}
            for mg in (0.30, 0.35):
                show(f"v166 wd2={w_d2:.2f} wst={w_st:.2f} m={mg:.2f}", b, mg)


if __name__ == "__main__":
    main()
