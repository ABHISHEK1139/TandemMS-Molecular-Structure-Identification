"""Independent Audit of Class-3 Experiment A3 (#36):
1. Where natural-product-knowledge-table / pubchem-popularity-prior / formula_consensus run in Kaggle 0.532 notebook.
2. Curated NP benchmark bias (truths vs top-25 decoys in LOTUS / NPAtlas / PubChem popularity).
3. Exact decomposition of formula_consensus_keep1 / unlock1_d80 vs v163 and additivity on top of fix1_ens52_m0.35.
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAIN_ROOT = Path(__file__).resolve().parents[2]
WORKTREE_R1 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN_ROOT))

_abl_spec = importlib.util.spec_from_file_location("abl", WORKTREE_R1 / "scripts" / "swarm_meta_ranker_ablation.py")
_abl = importlib.util.module_from_spec(_abl_spec)
_abl_spec.loader.exec_module(_abl)

_ev_spec = importlib.util.spec_from_file_location("ev", WORKTREE_R1 / "scripts" / "swarm_meta_ranker_eval.py")
_ev = importlib.util.module_from_spec(_ev_spec)
_ev_spec.loader.exec_module(_ev)

TIERS = ("DC", "D1", "D2")
COHORTS = ("all", "identity_stable", "canopus_absent_212", "canopus_absent_stable_199")


def z(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= 1e-8:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def audit_kaggle_priors_usage():
    print("=== 1. KAGGLE 0.532 NOTEBOOK USAGE OF NP TABLE & POPULARITY PRIOR ===")
    nb = json.loads((MAIN_ROOT / "artifacts/ref_kernels/casmi_20261214/3/how-to-reach-silver-casmi26-0-532-reproduction.ipynb").read_text(encoding="utf-8"))
    for idx, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        hits = []
        for ln, line in enumerate(src.splitlines()):
            low = line.lower()
            if any(k in low for k in ["pop_w", "np_w", "pool_popularity", "natural_products", "docprior", "lotus", "npatlas", "submission_pre_n1c", "submission_pre_overlay"]):
                hits.append(f"L{ln}: {line.strip()[:120]}")
        if hits:
            print(f"Cell {idx} ({len(src)} chars): {hits[:6]}")


def audit_benchmark_bias(rows):
    print("\n=== 2. CURATED BENCHMARK SELECTION BIAS (D2: 612 TRUTHS vs TOP-25 DECOYS) ===")
    np_tab = pd.read_parquet(MAIN_ROOT / "artifacts/ref_datasets/dmitriigluzdov_np_table/natural_products.parquet")
    pop_tab = pd.read_csv(MAIN_ROOT / "artifacts/ref_datasets/popularity/pool_popularity.csv")

    pop_by_k = {
        str(r.inchikey14): dict(
            log_sub=float(r.log1p_substances), log_pmid=float(r.log1p_pubmed),
            log_pat=float(r.log1p_patents), pop=float(r.pop),
            np_coco=int(r.np_coconut), np_lotus=int(r.np_lotus), np_npa=int(r.np_npatlas),
        )
        for r in pop_tab.itertuples(index=False)
    }
    np_by_k = {}
    for r in np_tab.itertuples(index=False):
        d = dict(
            in_lotus=1 if r.in_lotus else 0,
            in_npatlas=1 if r.in_npatlas else 0,
            n_orgs=float(np.log1p(r.n_organisms)) if pd.notna(r.n_organisms) else 0.0,
            n_refs=float(np.log1p(r.n_references)) if pd.notna(r.n_references) else 0.0,
            log_sub=float(np.log1p(r.pubchem_substances)) if pd.notna(r.pubchem_substances) else 0.0,
            log_pmid=float(np.log1p(r.pubmed_articles)) if pd.notna(r.pubmed_articles) else 0.0,
            log_pat=float(np.log1p(r.patents)) if pd.notna(r.patents) else 0.0,
        )
        if r.scorer_key:
            np_by_k[str(r.scorer_key)] = d
        if r.ik14 and str(r.ik14) not in np_by_k:
            np_by_k[str(r.ik14)] = d

    def get_priors(k):
        npd = np_by_k.get(k, {})
        popd = pop_by_k.get(k, {})
        return (
            float(max(npd.get("in_lotus", 0), popd.get("np_lotus", 0))),
            float(max(npd.get("in_npatlas", 0), popd.get("np_npa", 0))),
            float(npd.get("n_orgs", 0.0)),
            float(npd.get("n_refs", 0.0)),
            float(max(npd.get("log_sub", 0.0), popd.get("log_sub", 0.0))),
            float(popd.get("log_pmid", npd.get("log_pmid", 0.0))),
            float(popd.get("log_pat", npd.get("log_pat", 0.0))),
            float(popd.get("pop", 0.0)),
        )

    truth_vecs, decoy_vecs, decoy_r1_vecs = [], [], []
    for r in rows:
        if r["tier"] != "D2":
            continue
        truth = r["truth_key"]
        for i, k in enumerate(r["keys25"]):
            v = get_priors(k)
            if k == truth:
                truth_vecs.append(v)
            else:
                decoy_vecs.append(v)
                if i == 0:
                    decoy_r1_vecs.append(v)

    T = np.array(truth_vecs)
    D = np.array(decoy_vecs)
    D1 = np.array(decoy_r1_vecs)
    names = ["in_lotus", "in_npatlas", "log1p_orgs", "log1p_refs", "log1p_sub", "log1p_pmid", "log1p_pat", "pop"]
    for j, nm in enumerate(names):
        print(f"  {nm:12s}: truth_mean={T[:, j].mean():.4f} vs all_decoy_mean={D[:, j].mean():.4f} (ratio={T[:, j].mean()/max(1e-6, D[:, j].mean()):.2f}x) | wrong_R1_mean={D1[:, j].mean():.4f}")


def audit_formula_consensus(rows):
    print("\n=== 3. FORMULA CONSENSUS DECOMPOSITION & ADDITIVITY ON fix1_ens52_m0.35 ===")
    raw_rows = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"]
    v163_eval, v163_ranks = _ev.v163_reference_orders(rows)
    a3_json = json.loads((MAIN_ROOT / "artifacts/validation/swarm_class3_pool_priors_20261214.json").read_bytes())["a3_priors_5fold_cv"]
    print("A3 saved formula_consensus_keep1 vs v163:")
    for t in TIERS:
        fc_k1 = a3_json["formula_consensus_keep1"][t]["all"]["delta_MRR@25"]
        v3 = v163_eval[t]["all"]["delta_MRR@25"]
        fc_un = a3_json["formula_consensus_unlock1_d80"][t]["all"]["delta_MRR@25"]
        print(f"  {t}: v163={v3:+.5f} | fc_keep1={fc_k1:+.5f} (diff={fc_k1 - v3:+.5f}) | fc_unlock1_d80={fc_un:+.5f}")

    # Now compute pure top-25 formula consensus features (f_cnt_z, f_v163_sum_z) and test adding to ens52!
    XA, meta, fnames_A = _abl.build_features(rows, domain_invariant=True)
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    keep_52 = [i for i, n in enumerate(fnames_A) if n not in drop_cols]
    X52 = XA[:, keep_52]

    # Build pure formula consensus columns aligned to meta
    f_cache = {}
    def get_f(s):
        if s not in f_cache:
            m = Chem.MolFromSmiles(s)
            f_cache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
        return f_cache[s]

    extra_fc = []
    sig_idx = fnames_A.index("sig_v163")
    pos = 0
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2:
            continue
        sig_v = XA[pos:pos + K, sig_idx].astype(np.float64)
        pos += K
        top = raw_rows[ri]["ordered_smiles"][:25]
        fms = [get_f(s) for s in top]
        fc, fsum = {}, {}
        for i, fm in enumerate(fms):
            fc[fm] = fc.get(fm, 0) + 1
            fsum[fm] = fsum.get(fm, 0.0) + max(0.0, sig_v[i] + 1.0)
        z_fcnt = z(np.array([fc[fm] for fm in fms], dtype=np.float64))
        z_fsum = z(np.array([fsum[fm] for fm in fms], dtype=np.float64))
        z_fcnt_diff = z_fcnt - z_fcnt[0]
        z_fsum_diff = z_fsum - z_fsum[0]
        for i in range(K):
            extra_fc.append([z_fcnt[i], z_fsum[i], z_fcnt_diff[i], z_fsum_diff[i]])
    X_fc = np.asarray(extra_fc, dtype=np.float32)
    X56 = np.hstack([X52, X_fc])

    lgb_rk_b = lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lgb_clf_b = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
    mlp_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=42, early_stopping=True))

    def eval_oof_fix1(X_mat):
        p_rk, _ = _abl.cv_predict(rows, X_mat, meta, lgb_rk_b, use_ranker=True)
        p_clf, _ = _abl.cv_predict(rows, X_mat, meta, lgb_clf_b, use_ranker=False)
        p_lr, _ = _abl.cv_predict(rows, X_mat, meta, lr_b, use_ranker=False)
        p_mlp, _ = _abl.cv_predict(rows, X_mat, meta, mlp_b, use_ranker=False)
        p_ens = {ri: 0.35 * _abl.z_vec(p_rk[ri]) + 0.35 * _abl.z_vec(p_clf[ri]) + 0.15 * _abl.z_vec(p_lr[ri]) + 0.15 * _abl.z_vec(p_mlp[ri]) for ri in p_rk}

        four_orig = json.loads((MAIN_ROOT / "artifacts/iter17_local_20261214/scores.json").read_bytes())
        from scripts.evaluate_iter17_np import challenger
        from scripts.evaluate_iter17_swap import swap
        specs_raw = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_bytes())["rows"]
        spectra = {r["raw_key14"]: r["spectra"] for r in specs_raw if r["included_in_primary_metrics"]}
        COVERED = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+"}
        c2a_chosen = {}
        for t in TIERS:
            contenders = []
            for ri, r in enumerate(rows):
                if r["tier"] != t or r["mid"] not in four_orig["mapping"]:
                    continue
                idx = four_orig["mapping"][r["mid"]]
                if not any(sp["adduct"] in COVERED for sp in spectra[r["mid"].rsplit("_", 1)[0]]):
                    pick = challenger(four_orig["slates"][idx], r["keys25"], four_orig["scores"][idx])
                    if pick is not None:
                        contenders.append((pick[0], pick[1], r["mid"], pick[2]))
            contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
            for _, _, mid, ci in contenders[:15]:
                c2a_chosen[mid] = ci

        orders = {}
        for ri, r in enumerate(rows):
            K = len(r["keys25"])
            if K < 3 or r["d_max"] >= 0.80 or ri not in p_ens:
                continue
            sc = p_ens[ri]
            if r["mid"] in c2a_chosen:
                ord_ix = swap(list(range(K)), c2a_chosen[r["mid"]])
                orders[ri] = [ord_ix[0]] + sorted(ord_ix[1:], key=lambda i: -sc[i])
            else:
                adj = sc.copy()
                adj[0] += 0.35
                orders[ri] = sorted(range(K), key=lambda i: -adj[i])
        res, _ = _ev.evaluate_orders(rows, orders, v163_ranks)
        return res

    r52 = eval_oof_fix1(X52)
    r56 = eval_oof_fix1(X56)
    for lbl, res in [("fix1_ens52_m0.35", r52), ("fix1_ens52+4formula_consensus_m0.35", r56)]:
        print(f"\n[{lbl}]")
        for t in TIERS:
            a = res[t]["all"]
            ab = res[t]["canopus_absent_212"]
            print(f"  {t:2s}: all={a['delta_MRR@25']:+.5f} (v163 {a['delta_vs_v163_MRR@25']:+.5f}) | ab212={ab['delta_MRR@25']:+.5f} | totR1={a['rescues_total_to_1']} dmg={a['rank1_damage']}")


def main():
    audit_kaggle_priors_usage()
    with (MAIN_ROOT / "artifacts/scratch/swarm_meta_ranker_cache.pkl").open("rb") as f:
        rows = pickle.load(f)
    audit_benchmark_bias(rows)
    audit_formula_consensus(rows)


if __name__ == "__main__":
    main()
