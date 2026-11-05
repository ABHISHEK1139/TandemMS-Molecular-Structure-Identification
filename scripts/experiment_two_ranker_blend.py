"""Two-ranker rank-space blend, the most replicated fusion in the strong kernels.

megayak, enurs5 and biodbtail all rank with two GBDTs over the same evidence and
blend them in within-molecule RANK space:

    out = w * (1 - rank_norm(a)) + (1 - w) * (1 - rank_norm(b)) + 1e-6 * a

Ranker A includes the fingerprint channel; ranker B deliberately excludes it,
because megayak showed the FPNet weights leak: MRR 0.49 on held-out molecules
but 0.76-0.82 on library structures the model has already seen, so a ranker
trained on those rows over-trusts the fingerprint channel.

Here ranker B is obtained without any external artifact by masking the
fingerprint-dependent columns of the public rank_train.npz to a constant at both
training and inference time, which reproduces "the fingerprint channel is not
available". Blending happens in rank space, so it is invariant to the posterior
scale that broke the V31 residual.

Reads artifacts/validation/ms2deep_rule_sweep_cache.npz (X_dep, direct_sim,
ms2d_direct_sim, offsets, true_pos) and artifacts/ranker_public/rank_train.npz.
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
OUT = ROOT / "artifacts/validation/two_ranker_blend_results.json"

N_FEAT = 31

# Columns of assemble_features that are functions of the FPNet logits vector
# (mfeat block) or of the FPNet rank ordering mr (xfeat block). Masking these
# makes the "no fingerprint channel" ranker without needing a separate dataset.
FP_COLS = [15, 16, 17, 18, 19, 20, 25, 26, 28, 30]

KEEP_COLS = [c for c in range(N_FEAT) if c not in FP_COLS]

CURRENT_GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03,
                   min_samples_leaf=80, l2_regularization=1.0)
ENURS_GBM = dict(max_depth=8, max_iter=160, learning_rate=0.035,
                 min_samples_leaf=50, l2_regularization=0.3)


def rank_norm(x):
    n = len(x)
    if n <= 1:
        return np.zeros(n)
    return (np.argsort(np.argsort(x)) / (n - 1.0)).astype(np.float64)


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


def load():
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
            "layer": meta[i]["layer"], "cohort": meta[i]["cohort"],
        })
    return qs


def fit(priors, seeds, gbm, X, y, m):
    out = []
    for w1 in priors:
        W = np.where(m == 0, w1, 1.0 - w1)
        for sd in seeds:
            p = dict(gbm); p["random_state"] = sd
            out.append(HistGradientBoostingClassifier(**p).fit(X, y, sample_weight=W))
    return out


def score(qs, A, B, w):
    """Blend in rank space.

    megayak's published form is  out = w*(1-rank_norm(a)) + (1-w)*(1-rank_norm(b))
    + 1e-6*a, which is a COST that is sorted ascending. Expressing the same
    ordering as a utility that is sorted descending gives rank_norm instead of
    1-rank_norm, which is what is used here.
    """
    for d in qs:
        pa = np.mean([m.predict_proba(d["X"])[:, 1] for m in A], axis=0)
        if B is None or w >= 1.0:
            blended = rank_norm(pa) + 1e-6 * pa
        else:
            pb = np.mean([m.predict_proba(d["X"][:, KEEP_COLS])[:, 1] for m in B], axis=0)
            blended = w * rank_norm(pa) + (1.0 - w) * rank_norm(pb) + 1e-6 * pa
        d["score"] = shield(blended, d["direct"], d["ms2d"])


def metrics(qs):
    def m(fk=None, fv=None):
        rr, h1 = [], []
        for d in qs:
            if fk and d[fk] != fv:
                continue
            tp = d["true_pos"]
            if tp < 0:
                rr.append(0.0); h1.append(0.0)
                continue
            s = d["score"]
            r = int(np.sum(s > s[tp])) + 1
            rr.append(1.0 / r if r <= 25 else 0.0)
            h1.append(1.0 if r == 1 else 0.0)
        return (float(np.mean(rr)) if rr else 0.0), (float(np.mean(h1)) if h1 else 0.0)
    a, h = m("layer", "Layer A")
    b, _ = m("layer", "Layer B")
    c, _ = m("layer", "Layer C")
    c1, _ = m("cohort", "C1")
    c2, _ = m("cohort", "C2")
    c3, _ = m("cohort", "C3")
    return {"LayerA": a, "C1": c1, "C2": c2, "C3": c3, "LayerB": b, "LayerC": c, "Hit1": h}


def show(tag, r, base=None):
    d = "" if base is None else f" ({r['LayerA']-base['LayerA']:+.4f})"
    print(f"{tag:<46} | A {r['LayerA']:.4f}{d:<10} | C1 {r['C1']:.4f} | C2 {r['C2']:.4f} | C3 {r['C3']:.4f} | B {r['LayerB']:.4f} | C {r['LayerC']:.4f} | H1 {r['Hit1']:.4f}")


def main():
    qs = load()
    tz = np.load(TRAIN)
    X = tz["X"][:, :N_FEAT]
    y, m = tz["Y"], tz["M"]
    Xb = X[:, KEEP_COLS].copy()
    for j in range(Xb.shape[1]):
        if KEEP_COLS[j] in FP_COLS:
            Xb[:, j] = 0.0

    results = {}

    print(f"Training instances {X.shape}; no-FP ranker keeps {len(KEEP_COLS)} of {N_FEAT} columns\n")

    for gbm_name, gbm in (("current", CURRENT_GBM), ("enurs5", ENURS_GBM)):
        A = fit((0.35, 0.45, 0.55), (0, 1, 2, 3), gbm, X, y, m)
        score(qs, A, None, 1.0)
        base = metrics(qs)
        results[f"{gbm_name} GBM | ranker A only (w=1.00)"] = base
        show(f"{gbm_name} GBM | ranker A only", base)

        B = fit((0.35, 0.55), (0, 1), gbm, Xb, y, m)
        score(qs, A, B, 0.0)
        bonly = metrics(qs)
        results[f"{gbm_name} GBM | ranker B only (no FP channel)"] = bonly
        show(f"{gbm_name} GBM | ranker B only (no FP)", bonly, base)

        for w in (0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.50):
            score(qs, A, B, w)
            r = metrics(qs)
            results[f"{gbm_name} GBM | blend w={w:.2f}"] = r
            show(f"{gbm_name} GBM | blend w={w:.2f}", r, base)
        print()

    ranked = sorted(results.items(), key=lambda kv: -kv[1]["LayerA"])
    print("=" * 128)
    print("TOP 8 BLENDS BY LAYER A")
    print("-" * 128)
    for tag, r in ranked[:8]:
        print(f"{tag:<46} | A {r['LayerA']:.4f} | B {r['LayerB']:.4f} | C {r['LayerC']:.4f} | H1 {r['Hit1']:.4f}")

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
