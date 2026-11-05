"""Sweep the meta-ranker configuration against the deployed 31-feature layout.

The competition kernel fits its GBDT rankers at run time from the public
rank_train.npz, so hyperparameters, class priors, seed counts and GBM depth are
free to change: no feature-distribution shift, no retraining of anything else.
This script refits the ranker on the cached deployed feature matrix and scores
the V30 scoring path (ranker posterior + calibrated direct shield) on Layer A and
the external guard layers B and C.

Reads artifacts/validation/ms2deep_rule_sweep_cache.npz (fields X_dep, p_dep,
direct_sim, ms2d_direct_sim, offsets, true_pos) plus its metadata json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "artifacts/validation/ms2deep_rule_sweep_cache.npz"
META = ROOT / "artifacts/validation/ms2deep_rule_sweep_cache_meta.json"
TRAIN = ROOT / "artifacts/ranker_public/rank_train.npz"
OUT = ROOT / "artifacts/validation/ranker_config_sweep_results.json"

N_FEAT = 31

CONFIGS = {
    # name: (priors, seeds, gbm_params)
    "current (0.35/0.45/0.55, 4 seeds, d6 it500 lr.03 leaf80 l2=1.0)": (
        (0.35, 0.45, 0.55), (0, 1, 2, 3),
        dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)),
    "prvsiyan (0.30/0.60, 4 seeds, d6 it450 lr.035 leaf80 l2=1.0)": (
        (0.30, 0.60), (0, 1, 2, 3),
        dict(max_depth=6, max_iter=450, learning_rate=0.035, min_samples_leaf=80, l2_regularization=1.0)),
    "enurs5 (0.35/0.55, 4 seeds, d8 it160 lr.035 leaf50 l2=0.3)": (
        (0.35, 0.55), (0, 1, 42, 777),
        dict(max_depth=8, max_iter=160, learning_rate=0.035, min_samples_leaf=50, l2_regularization=0.3)),
    "enurs5 params, current priors": (
        (0.35, 0.45, 0.55), (0, 1, 42, 777),
        dict(max_depth=8, max_iter=160, learning_rate=0.035, min_samples_leaf=50, l2_regularization=0.3)),
    "current params, 6 seeds": (
        (0.35, 0.45, 0.55), (0, 1, 2, 3, 4, 5),
        dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)),
    "deeper d8 it500 lr.03 leaf80 l2=1.0": (
        (0.35, 0.45, 0.55), (0, 1, 2, 3),
        dict(max_depth=8, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)),
    "shallower d4 it800 lr.03 leaf120 l2=1.0": (
        (0.35, 0.45, 0.55), (0, 1, 2, 3),
        dict(max_depth=4, max_iter=800, learning_rate=0.03, min_samples_leaf=120, l2_regularization=1.0)),
    "wider priors 0.25/0.50/0.75": (
        (0.25, 0.50, 0.75), (0, 1, 2, 3),
        dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)),
    "no class reweighting (prior=0.5)": (
        (0.50,), (0, 1, 2, 3),
        dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)),
    "it300 lr.05 leaf60 l2=0.5 d6": (
        (0.35, 0.45, 0.55), (0, 1, 2, 3),
        dict(max_depth=6, max_iter=300, learning_rate=0.05, min_samples_leaf=60, l2_regularization=0.5)),
    "enurs5 params + wider priors 0.25/0.50/0.75": (
        (0.25, 0.50, 0.75), (0, 1, 42, 777),
        dict(max_depth=8, max_iter=160, learning_rate=0.035, min_samples_leaf=50, l2_regularization=0.3)),
    "enurs5 params + 6 seeds": (
        (0.35, 0.45, 0.55), (0, 1, 2, 3, 42, 777),
        dict(max_depth=8, max_iter=160, learning_rate=0.035, min_samples_leaf=50, l2_regularization=0.3)),
    "enurs5 params + wider priors + 6 seeds": (
        (0.25, 0.50, 0.75), (0, 1, 2, 3, 42, 777),
        dict(max_depth=8, max_iter=160, learning_rate=0.035, min_samples_leaf=50, l2_regularization=0.3)),
    "d8 it250 lr.03 leaf60 l2=0.5 (middle ground)": (
        (0.35, 0.45, 0.55), (0, 1, 2, 3),
        dict(max_depth=8, max_iter=250, learning_rate=0.03, min_samples_leaf=60, l2_regularization=0.5)),
}


def load_cache():
    z = np.load(CACHE)
    meta = json.loads(META.read_text())
    off = z["offsets"]
    qs = []
    for i in range(len(meta)):
        a, b = int(off[i]), int(off[i + 1])
        qs.append({
            "X": z["X_dep"][a:b],
            "direct": z["direct_sim"][a:b].astype(np.float64),
            "ms2d": z["ms2d_direct_sim"][a:b].astype(np.float64),
            "true_pos": int(z["true_pos"][i]),
            "layer": meta[i]["layer"],
            "cohort": meta[i]["cohort"],
        })
    return qs


def shield(p, direct, ms2d):
    sc = np.asarray(p, np.float64).copy()
    if sc.size == 0:
        return sc
    top = int(np.argmax(direct))
    if direct[top] >= 0.85 and ms2d[top] >= 0.75:
        sc[top] += 10.0
    elif direct[top] >= 0.70:
        sc[top] += 1.5
    return sc


def evaluate(qs, models):
    for d in qs:
        p = np.mean([m.predict_proba(d["X"])[:, 1] for m in models], axis=0)
        d["score"] = shield(p, d["direct"], d["ms2d"])

    def m(fk=None, fv=None):
        rr, h1 = [], []
        for d in qs:
            if fk and d[fk] != fv:
                continue
            tp = d["true_pos"]
            if tp < 0:
                rr.append(0.0); h1.append(0.0)
                continue
            sc = d["score"]
            rank = int(np.sum(sc > sc[tp])) + 1
            rr.append(1.0 / rank if rank <= 25 else 0.0)
            h1.append(1.0 if rank == 1 else 0.0)
        return (float(np.mean(rr)) if rr else 0.0), (float(np.mean(h1)) if h1 else 0.0)

    a, h = m("layer", "Layer A")
    b, _ = m("layer", "Layer B")
    c, _ = m("layer", "Layer C")
    c1, _ = m("cohort", "C1")
    c2, _ = m("cohort", "C2")
    c3, _ = m("cohort", "C3")
    return {"LayerA": a, "C1": c1, "C2": c2, "C3": c3, "LayerB": b, "LayerC": c, "Hit1": h}


def main():
    qs = load_cache()
    tz = np.load(TRAIN)
    Xtr = tz["X"][:, :N_FEAT]
    ytr, mtr = tz["Y"], tz["M"]
    print(f"Cached queries: {len(qs)}   training instances: {Xtr.shape}\n")

    results = {}
    for name, (priors, seeds, gbm) in CONFIGS.items():
        models = []
        for w1 in priors:
            W = np.where(mtr == 0, w1, 1.0 - w1)
            for sd in seeds:
                params = dict(gbm)
                params["random_state"] = sd
                models.append(HistGradientBoostingClassifier(**params).fit(Xtr, ytr, sample_weight=W))
        r = evaluate(qs, models)
        results[name] = r
        print(f"{name:<62} | A {r['LayerA']:.4f} | C1 {r['C1']:.4f} | C2 {r['C2']:.4f} | C3 {r['C3']:.4f} | B {r['LayerB']:.4f} | C {r['LayerC']:.4f} | H1 {r['Hit1']:.4f} | {len(models)} models")

    base = results["current (0.35/0.45/0.55, 4 seeds, d6 it500 lr.03 leaf80 l2=1.0)"]
    print("\n" + "=" * 132)
    print("RANKED BY LAYER A  (guardrail: Layer B and Layer C must not drop more than 0.01)")
    print("-" * 132)
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["LayerA"]):
        ok = r["LayerB"] >= base["LayerB"] - 0.01 and r["LayerC"] >= base["LayerC"] - 0.01
        d = r["LayerA"] - base["LayerA"]
        print(f"{name:<62} | A {r['LayerA']:.4f} ({d:+.4f}) | B {r['LayerB']:.4f} | C {r['LayerC']:.4f} | H1 {r['Hit1']:.4f}{'' if ok else '   <-- guardrail'}")

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
