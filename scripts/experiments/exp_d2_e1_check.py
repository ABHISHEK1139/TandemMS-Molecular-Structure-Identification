"""Verify E1 per-spectrum features computed directly from DreamsFP D2 + EM-FPFormer/SpecConv/FragDiff (inside Cell 41, zero Cell 35 edits!)."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

MAIN_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN_ROOT))
sys.path.insert(0, str(MAIN_ROOT / "src/models"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(MAIN_ROOT / "artifacts/ref_datasets/v4b/code"))
sys.path.insert(0, str(MAIN_ROOT / "artifacts/ref_datasets/dreamsfp_d2"))

import exp_v165_v166_tune as base_exp  # noqa: E402
from casmi import chem as v4_chem, fpnet as v4_fpnet  # noqa: E402
import spec2mol_runtime as dreams_rt  # noqa: E402
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger  # noqa: E402
from scripts.evaluate_iter17_swap import swap  # noqa: E402
from scripts.evaluate_mist_np_pair import paired  # noqa: E402

spec_ab = importlib.util.spec_from_file_location("abl", MAIN_ROOT / "scripts/swarm_meta_ranker_ablation.py")
abl = importlib.util.module_from_spec(spec_ab)
spec_ab.loader.exec_module(abl)


def main():
    t0 = time.time()
    device = "cuda"
    rows = pickle.loads(base_exp.CACHE_PATH.read_bytes())
    raw_rows = json.loads(base_exp.RAW_ROWS.read_bytes())["rows"]
    specs = {r["raw_key14"]: r["spectra"] for r in json.loads(base_exp.SPECS_JSON.read_bytes())["rows"] if r["included_in_primary_metrics"]}
    ps_meta = json.loads(base_exp.PS_META_PATH.read_bytes())["by_raw_key14"]
    ov = json.loads((MAIN_ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_bytes())
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    # Compute per-spectrum DreamsFP D2 logits for all unique qkeys
    bits_10k = np.load(MAIN_ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy")
    uniq_s = sorted({s for r in raw_rows for s in r["ordered_smiles"][:25]})
    smi2i = {s: i for i, s in enumerate(uniq_s)}
    fp10k = np.zeros((len(uniq_s), len(bits_10k)), dtype=np.float32)
    fp_ok = np.zeros(len(uniq_s), dtype=bool)
    for i, s in enumerate(uniq_s):
        rf = v4_chem.raw_fingerprint(s)
        if rf is not None:
            fp10k[i] = rf[bits_10k].astype(np.float32)
            fp_ok[i] = True
    fsum = fp10k.sum(1).astype(np.float64)
    fnorm = np.sqrt(np.maximum(1.0, fsum))

    d2_m = dreams_rt.load_dreams_fp_safe(MAIN_ROOT / "artifacts/ref_datasets/dreamsfp_d2/dreamsfp_d2.pt", device=device)
    uniq_qks = sorted(specs.keys())
    items_s, map_s = [], []
    for qk in uniq_qks:
        for si, sp in enumerate(specs[qk][:16]):
            pm, pi = v4_fpnet.prep_peaks(sp["mz"], sp["intensity"], sp["precursor_mz"])
            ad = sp["adduct"]
            md = 1.0 if ad.endswith("+") else -1.0
            items_s.append(dict(mz=pm, it=pi, prec=float(sp["precursor_mz"]), adduct_ix=v4_chem.adduct_index(ad), ce=0.0, ce_known=0.0, n_merged=1, mode=md))
            map_s.append((qk, si))
    with torch.inference_mode():
        sz = np.concatenate([d2_m(*v4_fpnet.collate(items_s[st:st + 64], device))[0].float().cpu().numpy() for st in range(0, len(items_s), 64)], 0)
    del d2_m; torch.cuda.empty_cache()

    d2_ps_logits = {}
    for (qk, si), lg in zip(map_s, sz):
        d2_ps_logits.setdefault(qk, {})[si] = lg.astype(np.float64)

    # Also compute per-spectrum EM-FPFormer + SpecConv logits? Let's test D2-only per-spec E1 first!
    # Cache d2_ps_logits for fast reuse!
    np.savez(MAIN_ROOT / "artifacts/scratch/d2_per_spec_logits_np.npz", qks=np.array([k for k, _ in map_s]), sis=np.array([si for _, si in map_s]), logits=sz)
    print(f"Computed per-spectrum D2 logits ({len(sz)} spectra) in {time.time()-t0:.1f}s")

    # Build X_rich + D2-E1 features
    X57, meta, fn57 = abl.build_features(rows, domain_invariant=True)
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    keep52 = [i for i, n in enumerate(fn57) if n not in drop_cols]
    X52 = X57[:, keep52]
    fn52 = [fn57[i] for i in keep52]

    props = {s: base_exp.mol_props_ext(s) for s in uniq_s}
    rich_rows, d2e1_rows = [], []
    pair_mats = {}
    pos = 0
    sig_idx, c8w_idx, j4w_idx, d2f_idx = fn52.index("sig_v163"), fn52.index("cos8_w"), fn52.index("jn4_w"), fn52.index("d2_fz")

    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2:
            continue
        x_sl = X52[pos:pos + K]; pos += K
        top25 = raw_rows[ri]["ordered_smiles"][:25]
        mid, rk = r["mid"], r["raw_key"]
        sig = x_sl[:, sig_idx].astype(np.float64)
        c8w = np.nan_to_num(x_sl[:, c8w_idx].astype(np.float64), nan=0.0)
        j4w = np.nan_to_num(x_sl[:, j4w_idx].astype(np.float64), nan=0.0)
        d2f = x_sl[:, d2f_idx].astype(np.float64)
        pinf = [props[s] for s in top25]
        forms, fps, descs = [p[0] for p in pinf], [p[1] for p in pinf], np.stack([p[2] for p in pinf], 0)
        tan_mat, sf_mat = np.eye(K), np.eye(K)
        for i in range(K):
            for j in range(i + 1, K):
                sf = 1.0 if (forms[i] and forms[i] == forms[j]) else 0.0
                sf_mat[i, j] = sf_mat[j, i] = sf
                if fps[i] is not None and fps[j] is not None:
                    tan_mat[i, j] = tan_mat[j, i] = float(base_exp.DataStructs.TanimotoSimilarity(fps[i], fps[j]))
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

        # D2 per-spectrum E1 features!
        e1_feat = np.zeros((K, 5), dtype=np.float64)
        qk = mid.rsplit("_", 1)[0]
        if qk in d2_ps_logits and rk in ps_meta:
            idxs_t = np.asarray([smi2i[s] for s in top25], dtype=np.int64)
            F10 = fp10k[idxs_t].astype(np.float64)
            ok = fp_ok[idxs_t]
            sps = ps_meta[rk]["spectra"]
            groups = {}
            for si_i, sp in enumerate(sps):
                if si_i in d2_ps_logits[qk]:
                    groups.setdefault((sp["ionization_mode"], sp["adduct"], tuple(sp["ce_bins10"]) if sp.get("ce_bins10") else ("NA",)), []).append(si_i)
            g_sc = []
            for sis in groups.values():
                z64 = np.mean([d2_ps_logits[qk][si_i] for si_i in sis], axis=0)
                p = 1.0 / (1.0 + np.exp(-np.clip(z64, -20.0, 20.0)))
                p2 = float((p * p).sum())
                fdot = F10 @ p
                tan = fdot / np.maximum(1e-9, fsum[idxs_t] + p2 - fdot)
                cos = (F10 @ z64) / fnorm[idxs_t]
                tan[~ok] = np.nan; cos[~ok] = np.nan
                sc_g = base_exp.z_vec(0.5 * base_exp.z_vec(tan) + 0.5 * base_exp.z_vec(cos))
                if np.isfinite(sc_g).sum() >= 2 and np.std(sc_g) >= 1e-8:
                    g_sc.append(sc_g)
            if g_sc:
                G = np.stack(g_sc, 0); diffs = G - G[:, 0:1]
                e1_feat[:, 0], e1_feat[:, 1], e1_feat[:, 2], e1_feat[:, 3], e1_feat[:, 4] = float(len(g_sc)) / 5.0, np.mean(diffs > 0, 0), np.min(diffs, 0), np.median(diffs, 0), np.std(G, 0)

        for i in range(K):
            rich_rows.append([nbr_sig[i], nbr_sig[i]-nbr_sig[0], nbr_d2[i], nbr_c8[i], nbr_j4[i], tan_wt5[i], tan_wt5[i]-tan_wt5[0], r1_maj, sf_frac[i], rank_in_sf[i], diff_best_sf[i], n_top1[i], n_top3[i], cos8_std[i], sig_gap_other[i], d2f[i]-d2f[0]-(c8w[i]-c8w[0]), *desc_diff_r1[i].tolist()])
            d2e1_rows.append(e1_feat[i].tolist())

    X79_d2e1 = np.hstack([X52, np.asarray(rich_rows, np.float32), np.asarray(d2e1_rows, np.float32)])

    import lightgbm as lgb
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import torch.nn.functional as F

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

    e_all, e_d2 = run_ens(X79_d2e1, ("DC", "D1", "D2")), run_ens(X79_d2e1, ("D2",))
    st = run_st(X79_d2e1)
    sc = {ri: 0.75 * (0.55 * e_all[ri] + 0.45 * e_d2[ri]) + 0.25 * st[ri] for ri in e_all}
    res = abl.evaluate(rows, sc, r1_margin=0.35, shield_dmax=0.80)
    for t in ("DC", "D1", "D2"):
        s, st_s, ca = res[t]["all"], res[t]["identity_stable"], res[t]["canopus_absent_212"]
        print(f"D2-E1 v165 {t}: dMRR={s['delta_MRR@25']:+.5f} st={st_s['delta_MRR@25']:+.5f} ca={ca['delta_MRR@25']:+.5f} R@1={s['mist']['Recall@1']:.4f} dmg={s['rank1_damage']}", flush=True)


if __name__ == "__main__":
    main()
