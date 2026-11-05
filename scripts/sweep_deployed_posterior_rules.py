"""Sweep ranking rules against the DEPLOYED posterior (competition ranker).

The 25-feature proxy posterior in artifacts/validation/ms2deep_rule_sweep_cache.npz
predicted +0.029 MRR@25 for a posterior residual that actually cost -0.052 on
Kaggle, because an absolute additive residual is only meaningful relative to the
posterior scale it was tuned on. This script re-runs the same rules against the
posterior produced by the exact competition ranker (12 bagged models, 31-feature
assembly) and adds scale-invariant formulations whose weights are expressed in
units of the posterior's own spread.

Reads the same cache, using the `p_dep` field.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "artifacts/validation/ms2deep_rule_sweep_cache.npz"
META = ROOT / "artifacts/validation/ms2deep_rule_sweep_cache_meta.json"
OUT = ROOT / "artifacts/validation/deployed_posterior_rule_sweep_results.json"


def _rank_norm(x):
    nc = len(x)
    if nc <= 1:
        return np.zeros_like(x)
    return (np.argsort(np.argsort(x)) / (nc - 1.0)).astype(np.float64)


def _z(x):
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def load():
    z = np.load(CACHE)
    meta = json.loads(META.read_text())
    off = z["offsets"]
    out = []
    for i in range(len(meta)):
        a, b = int(off[i]), int(off[i + 1])
        out.append({
            "direct": z["direct_sim"][a:b].astype(np.float64),
            "ms2d": z["ms2d_direct_sim"][a:b].astype(np.float64),
            "fpnet": z["raw_fpnet"][a:b].astype(np.float64),
            "p_proxy": z["p_gbdt"][a:b].astype(np.float64),
            "p_dep": z["p_dep"][a:b].astype(np.float64),
            "true_pos": int(z["true_pos"][i]),
            "layer": meta[i]["layer"],
            "cohort": meta[i]["cohort"],
        })
    return out


def shield(p, direct, ms2d):
    sc = np.asarray(p, np.float64).copy()
    if sc.size == 0:
        return sc
    top = int(np.argmax(direct))
    d_max = float(direct[top])
    if d_max >= 0.85 and ms2d[top] >= 0.75:
        sc[top] += 10.0
    elif d_max >= 0.70:
        sc[top] += 1.5
    return sc


def score_all(queries, builder, key):
    for d in queries:
        d["score"] = builder(d)
    def m(filter_key=None, filter_val=None):
        rr, h1 = [], []
        for d in queries:
            if filter_key and d[filter_key] != filter_val:
                continue
            tp = d["true_pos"]
            if tp < 0:
                rr.append(0.0); h1.append(0.0)
                continue
            sc = d["score"]
            rank = int(np.sum(sc > sc[tp])) + 1
            rr.append(1.0 / rank if rank <= 25 else 0.0)
            h1.append(1.0 if rank == 1 else 0.0)
        return float(np.mean(rr)) if rr else 0.0, float(np.mean(h1)) if h1 else 0.0
    a, h = m("layer", "Layer A")
    b, _ = m("layer", "Layer B")
    c, _ = m("layer", "Layer C")
    c1, _ = m("cohort", "C1")
    c2, _ = m("cohort", "C2")
    c3, _ = m("cohort", "C3")
    return {"LayerA": a, "C1": c1, "C2": c2, "C3": c3, "LayerB": b, "LayerC": c, "Hit1": h}


def line(tag, r):
    print(f"{tag:<54} | A {r['LayerA']:.4f} | C1 {r['C1']:.4f} | C2 {r['C2']:.4f} | C3 {r['C3']:.4f} | B {r['LayerB']:.4f} | C {r['LayerC']:.4f} | H1 {r['Hit1']:.4f}")


def main():
    qs = load()
    print(f"Loaded {len(qs)} cached queries with proxy and deployed posteriors.\n")
    results = {}

    print("=== Posterior scale comparison (why absolute residuals did not transfer) ===")
    sd_proxy = float(np.mean([np.std(d["p_proxy"]) for d in qs if len(d["p_proxy"]) > 1]))
    sd_dep = float(np.mean([np.std(d["p_dep"]) for d in qs if len(d["p_dep"]) > 1]))
    rng_dep = float(np.mean([np.ptp(d["p_dep"]) for d in qs if len(d["p_dep"]) > 1]))
    print(f"mean within-pool std: proxy={sd_proxy:.5f}  deployed={sd_dep:.5f}  ratio={sd_proxy/max(sd_dep,1e-9):.2f}x")
    print(f"mean within-pool range of deployed posterior: {rng_dep:.5f}")
    print("A residual of +1.50*max(0, ms2d-0.45) spans up to 0.83 absolute, i.e. "
          f"{0.83/max(sd_dep,1e-9):.0f}x the deployed within-pool spread.\n")

    print("=== Base configurations ===")
    base_dep = score_all(qs, lambda d: shield(d["p_dep"], d["direct"], d["ms2d"]), "p_dep")
    results["BASE deployed posterior + V30 shield"] = base_dep
    line("BASE deployed posterior + V30 shield", base_dep)
    base_proxy = score_all(qs, lambda d: shield(d["p_proxy"], d["direct"], d["ms2d"]), "p_proxy")
    results["BASE proxy posterior + V30 shield"] = base_proxy
    line("BASE proxy posterior + V30 shield", base_proxy)
    no_shield = score_all(qs, lambda d: np.asarray(d["p_dep"], np.float64).copy(), "p_dep")
    results["deployed posterior, no shield"] = no_shield
    line("deployed posterior, no shield", no_shield)

    print("\n=== Re-test the V31 rule on the DEPLOYED posterior (should now regress) ===")
    v31 = score_all(qs, lambda d: shield(d["p_dep"], d["direct"], d["ms2d"])
                    + 0.15 * _z(d["fpnet"])
                    + 1.50 * np.maximum(0.0, d["ms2d"] - 0.45) * (d["direct"] >= 0.50), "p_dep")
    results["V31 rule on deployed posterior"] = v31
    line("V31 rule on deployed posterior", v31)
    print(f"delta vs base: {v31['LayerA'] - base_dep['LayerA']:+.4f}")

    print("\n=== Scale-invariant: weight expressed in units of posterior spread ===")
    best = None
    for src_name, src in (("ms2d", lambda d: d["ms2d"]), ("fpnet", lambda d: d["fpnet"])):
        for g in (0.05, 0.30, 0.50):
            for w in (0.05, 0.10, 0.20, 0.35, 0.50):
                def bld(d, src=src, g=g, w=w):
                    base = shield(d["p_dep"], d["direct"], d["ms2d"])
                    r = _z(src(d))
                    spread = float(np.std(base))
                    if spread <= 1e-12:
                        return base
                    return base + (w * spread) * r * ((d["direct"] >= g) if src_name == "ms2d" else 1.0)
                r = score_all(qs, bld, "p_dep")
                tag = f"INV {src_name} g={g} w={w}"
                if best is None or r["LayerA"] > best[1]["LayerA"]:
                    best = (tag, r)
                if r["LayerA"] > base_dep["LayerA"] + 0.002:
                    results[tag] = r
                    line(tag, r)
    print(f"Best scale-invariant: {best[0]} -> A {best[1]['LayerA']:.4f} "
          f"B {best[1]['LayerB']:.4f} C {best[1]['LayerC']:.4f} H1 {best[1]['Hit1']:.4f}")
    results["BEST scale-invariant " + best[0]] = best[1]

    print("\n=== Rank-fusion (fully monotone, no magnitude assumption) ===")
    for w in (0.05, 0.10, 0.20, 0.30):
        def bld(d, w=w):
            base = shield(d["p_dep"], d["direct"], d["ms2d"])
            return base + (w * float(np.std(base))) * _rank_norm(d["ms2d"]) * (d["direct"] >= 0.50)
        r = score_all(qs, bld, "p_dep")
        tag = f"RANKFUSE ms2d w={w}"
        results[tag] = r
        line(tag, r)

    ranked = sorted(results.items(), key=lambda kv: -kv[1]["LayerA"])
    print("\n" + "=" * 130)
    print("TOP 10 OVERALL (guardrail: LayerB and LayerC must not fall below base)")
    print("-" * 130)
    for tag, r in ranked[:10]:
        ok = r["LayerB"] >= base_dep["LayerB"] - 0.02 and r["LayerC"] >= base_dep["LayerC"] - 0.02
        print(f"{tag:<54} | A {r['LayerA']:.4f} | B {r['LayerB']:.4f} | C {r['LayerC']:.4f} | H1 {r['Hit1']:.4f}{'' if ok else '   <-- regression'}")

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
