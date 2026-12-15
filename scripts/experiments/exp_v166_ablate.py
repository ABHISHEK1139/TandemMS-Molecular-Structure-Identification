"""Quick ablation for v166 (with/without FIORA, SetT on 83 dense feats) and v167 (Conditional PCL+NP rescue)."""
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
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAIN_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp_v165_v166_tune as base_exp  # noqa: E402

spec_ab = importlib.util.spec_from_file_location("abl", MAIN_ROOT / "scripts/swarm_meta_ranker_ablation.py")
abl = importlib.util.module_from_spec(spec_ab)
spec_ab.loader.exec_module(abl)


def main():
    t0 = time.time()
    rows = pickle.loads(base_exp.CACHE_PATH.read_bytes())
    raw_rows = json.loads(base_exp.RAW_ROWS.read_bytes())["rows"]
    specs = {r["raw_key14"]: r["spectra"] for r in json.loads(base_exp.SPECS_JSON.read_bytes())["rows"] if r["included_in_primary_metrics"]}
    extra = pickle.loads(base_exp.EXTRA_PKL.read_bytes())
    e1_data = json.loads(base_exp.E1_PS_PATH.read_bytes())
    ps_meta = json.loads(base_exp.PS_META_PATH.read_bytes())["by_raw_key14"]
    fiora_mean = json.loads(base_exp.FIORA_PATH.read_bytes())["mean"]

    c3_by_mid = base_exp.compute_c3_scores(raw_rows, specs)
    X57, meta, fn57 = abl.build_features(rows, domain_invariant=True)
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    keep52 = [i for i, n in enumerate(fn57) if n not in drop_cols]
    X52 = X57[:, keep52]
    fn52 = [fn57[i] for i in keep52]

    uniq_s = {s for r in raw_rows for s in r["ordered_smiles"][:25]}
    props = {s: base_exp.mol_props_ext(s) for s in uniq_s}

    rich_rows, e1_rows, s2m_c3_rows, fiora_rows = [], [], [], []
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
                    t = float(base_exp.DataStructs.TanimotoSimilarity(fps[i], fps[j]))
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
                cols.append(base_exp.z_vec(col))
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

        sig_gap_other = np.array([sig[i] - np.max(np.delete(sig, i)) for i in range(K)])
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
                        g_scores.append(base_exp.z_vec(g_mean))
                if g_scores:
                    G = np.stack(g_scores, axis=0)
                    diffs = G - G[:, 0:1]
                    e1_feat[:, 0] = float(len(g_scores)) / 5.0
                    e1_feat[:, 1] = np.mean(diffs > 0, axis=0)
                    e1_feat[:, 2] = np.min(diffs, axis=0)
                    e1_feat[:, 3] = np.median(diffs, axis=0)
                    e1_feat[:, 4] = np.std(G, axis=0)

        uid_ex = extra["uid_by_mid"][mid]
        s2m_fp = base_exp.z_vec(extra["scores_by_model"]["spec2mol_fp"][uid_ex][:K])
        s2m_ct = base_exp.z_vec(extra["scores_by_model"]["spec2mol_ct"][uid_ex][:K])
        c3_cos, c3_fp = c3_by_mid[mid]
        f_dict = fiora_mean.get(mid, {})
        f_raw = np.array([f_dict.get(s, np.nan) for s in top25], dtype=np.float64)
        has_fiora = float(np.isfinite(f_raw).sum() >= 2 and np.nanstd(f_raw) >= 1e-8)
        f_z = base_exp.z_vec(f_raw) if has_fiora else np.zeros(K)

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
            s2m_c3_rows.append([
                s2m_fp[i], s2m_fp[i] - s2m_fp[0],
                s2m_ct[i], s2m_ct[i] - s2m_ct[0],
                c3_cos[i], c3_cos[i] - c3_cos[0],
                c3_fp[i], c3_fp[i] - c3_fp[0],
            ])
            fiora_rows.append([f_z[i], f_z[i] - f_z[0], has_fiora])

    X79 = np.hstack([X52, np.asarray(rich_rows, np.float32), np.asarray(e1_rows, np.float32)])
    X87 = np.hstack([X79, np.asarray(s2m_c3_rows, np.float32)])  # NO FIORA (all dense!)
    X90 = np.hstack([X87, np.asarray(fiora_rows, np.float32)])   # + FIORA

    ri_arr = np.array([m[0] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    grp_arr = np.array([m[4] for m in meta])
    tier_arr = np.array([m[3] for m in meta])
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
        dev = "cuda"
        gkf = GroupKFold(n_splits=5)
        pred_by_ri = {ri: np.zeros(len(rows[ri]["keys25"]), dtype=np.float64) for ri in slate_ris}
        for tr_idx, va_idx in gkf.split(X_mat, y_arr, groups=grp_arr):
            imp = SimpleImputer(strategy="median")
            scl = StandardScaler()
            X_tr = scl.fit_transform(imp.fit_transform(X_mat[tr_idx]))
            X_va = scl.transform(imp.transform(X_mat[va_idx]))
            X_all = np.zeros((len(X_mat), X_tr.shape[1]), dtype=np.float32)
            X_all[tr_idx] = X_tr
            X_all[va_idx] = X_va
            tr_ris_pos = [ri for ri in sorted({int(ri_arr[k]) for k in tr_idx}) if any(y_arr[k] == 1 for k in sl_slices[ri])]
            va_ris = sorted({int(ri_arr[k]) for k in va_idx})

            def make_batch(ris):
                B = len(ris)
                xb = np.zeros((B, 25, X_all.shape[1]), np.float32)
                eb = np.zeros((B, 25, 25, 3), np.float32)
                yb = np.zeros((B, 25), np.float32)
                pb = np.ones((B, 25), bool)
                for bi, ri in enumerate(ris):
                    ks = sl_slices[ri]
                    K = len(ks)
                    xb[bi, :K] = X_all[ks]
                    eb[bi, :K, :K] = pair_mats[ri]
                    yb[bi, :K] = y_arr[ks]
                    pb[bi, :K] = False
                return torch.tensor(xb, device=dev), torch.tensor(eb, device=dev), torch.tensor(yb, device=dev), torch.tensor(pb, device=dev)

            vx, ve, vy, vp = make_batch(va_ris)
            fold_va = np.zeros((len(va_ris), 25), dtype=np.float64)
            for sd in seeds:
                torch.manual_seed(100 + sd)
                net = base_exp.SetRankerNet(X_all.shape[1], d=96, heads=4, layers=2, drop=0.20).to(dev)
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

    def show(label, pred_by_ri, mg=0.35):
        res = abl.evaluate(rows, pred_by_ri, r1_margin=mg, shield_dmax=0.80)
        dc, d1, d2 = res["DC"]["all"], res["D1"]["all"], res["D2"]["all"]
        ca = res["DC"]["canopus_absent_212"]
        st = res["DC"]["identity_stable"]
        print(f"{label:45s} | DC={dc['delta_MRR@25']:+.5f}(st={st['delta_MRR@25']:+.5f},r1={dc['mist']['Recall@1']:.3f},dmg={dc['rank1_damage']}) | CA212={ca['delta_MRR@25']:+.5f} | D1={d1['delta_MRR@25']:+.5f}(dmg={d1['rank1_damage']}) | D2={d2['delta_MRR@25']:+.5f}", flush=True)

    e87_all = run_ens(X87, ("DC", "D1", "D2"))
    e87_d2 = run_ens(X87, ("D2",))
    st87 = run_st(X87)
    e90_all = run_ens(X90, ("DC", "D1", "D2"))
    e90_d2 = run_ens(X90, ("D2",))

    print("\n=== X87 (NO FIORA: s2m + c3 dense) ===")
    show("ens87 All-tier", e87_all, 0.35)
    show("SetT87 All-tier", st87, 0.35)
    for wd2 in (0.35, 0.45):
        for wst in (0.25, 0.35):
            b = {ri: (1 - wst) * ((1 - wd2) * e87_all[ri] + wd2 * e87_d2[ri]) + wst * st87[ri] for ri in e87_all}
            for mg in (0.30, 0.35):
                show(f"87(noFiora) wd2={wd2:.2f} wst={wst:.2f} m={mg:.2f}", b, mg)

    print("\n=== X90 (+FIORA, using SetT87!) ===")
    for wd2 in (0.35, 0.45):
        for wst in (0.25, 0.35):
            b = {ri: (1 - wst) * ((1 - wd2) * e90_all[ri] + wd2 * e90_d2[ri]) + wst * st87[ri] for ri in e90_all}
            for mg in (0.30, 0.35):
                show(f"90(+Fiora)+SetT87 wd2={wd2:.2f} wst={wst:.2f} m={mg:.2f}", b, mg)


if __name__ == "__main__":
    main()
